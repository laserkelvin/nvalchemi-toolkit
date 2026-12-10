# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Domain-parallel gate for the staged CuTe Ewald reciprocal.

Two gloo ranks share one GPU. Each rank holds a halo-padded block: its owned
atoms, then ghost copies of some atoms the other rank owns. The handlers that
``EwaldModelWrapper.distribution_spec`` declares for the stage-1 op (an owned
slice of positions, charges and batch index, and an all-reduce of the three
outputs) are installed on the real ``alchemiops`` op, and the inputs are halo
ShardTensors. Stage 2 then runs on the whole padded block. Every atom's
energy, force and charge gradient, owned or ghost, and the virial of each
system must match the monolithic reciprocal of the whole batch.
"""

from __future__ import annotations

import os
import tempfile
import warnings
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="the staged Ewald reciprocal runs on CUDA only (CuTe)",
)

WORLD_SIZE = 2
N_GHOSTS = 3


@dataclass
class _HaloMeta:
    """The fields of the halo metadata that the stage-1 handler reads."""

    n_owned: int
    n_padded: int


def _system(n_systems: int, dtype: torch.dtype) -> dict[str, torch.Tensor]:
    """Batched rattled NaCl lattices (64 atoms each) with shared k-vectors, on CUDA."""
    from _electrostatics import build_nacl
    from nvalchemiops.torch.interactions.electrostatics.k_vectors import (
        generate_k_vectors_ewald_summation,
    )
    from nvalchemiops.torch.interactions.electrostatics.parameters import (
        estimate_ewald_parameters,
    )

    box = 11.2
    parts = [build_nacl(4, box, dtype=dtype, seed=s) for s in range(n_systems)]
    positions = torch.cat([p[0] for p in parts]).cuda()
    charges = torch.cat([p[3] for p in parts]).cuda()
    cell = torch.stack([p[4] for p in parts]).cuda()
    batch_idx = torch.repeat_interleave(
        torch.arange(n_systems, dtype=torch.int32), parts[0][0].shape[0]
    ).cuda()
    params = estimate_ewald_parameters(
        positions[: parts[0][0].shape[0]], cell[:1], batch_idx=None, accuracy=1e-6
    )
    alpha = float(params.alpha.reshape(-1)[0])
    kc = float(params.reciprocal_space_cutoff.reshape(-1)[0])
    k = generate_k_vectors_ewald_summation(cell[:1], kc).to(dtype)
    return {
        "positions": positions,
        "charges": charges,
        "cell": cell,
        "batch_idx": batch_idx,
        "alpha": torch.full((n_systems,), alpha, dtype=dtype, device="cuda"),
        "k_vectors": k.expand(n_systems, -1, -1).contiguous(),
    }


def _partition(batch_idx: torch.Tensor, rank: int) -> tuple[torch.Tensor, int]:
    """Return the padded rows of ``rank`` and its owned count.

    Rank ``r`` owns the atoms with an even (``r=0``) or odd (``r=1``) index
    inside their system, grouped by system. Its ghosts are the first
    ``N_GHOSTS`` atoms that the other rank owns in the last system, so the
    padded batch index stays nondecreasing.
    """
    local = torch.cat(
        [
            torch.arange(int(c), device=batch_idx.device)
            for c in torch.bincount(batch_idx.long())
        ]
    )
    owned = (local % WORLD_SIZE == rank).nonzero(as_tuple=True)[0]
    last = int(batch_idx.max().item())
    other = ((local % WORLD_SIZE != rank) & (batch_idx == last)).nonzero(as_tuple=True)[
        0
    ]
    return torch.cat([owned, other[:N_GHOSTS]]), owned.numel()


def _reference(data: dict[str, torch.Tensor]) -> tuple[torch.Tensor, ...]:
    from nvalchemiops.torch.interactions.electrostatics.ewald import (
        ewald_reciprocal_space,
    )

    with warnings.catch_warnings():
        # The direct outputs are deprecated in nvalchemiops; they are the reference here.
        warnings.simplefilter("ignore", DeprecationWarning)
        return ewald_reciprocal_space(
            positions=data["positions"],
            charges=data["charges"],
            cell=data["cell"],
            k_vectors=data["k_vectors"],
            alpha=data["alpha"],
            batch_idx=data["batch_idx"],
            compute_forces=True,
            compute_charge_gradients=True,
            compute_virial=True,
        )


def _install_spec_handlers() -> list[tuple[Any, dict]]:
    """Install the stage-1 handlers of ``EwaldModelWrapper``'s halo spec."""
    from nvalchemi.models._ops.electrostatics.ewald import (  # noqa: F401
        ewald_compute_partial_structure_factors,
    )
    from nvalchemi.models.ewald import EwaldModelWrapper

    spec = EwaldModelWrapper(cutoff=5.0).distribution_spec()
    installed = [
        (adapter, adapter.install())
        for adapter in spec.distribution.custom_ops
        if "ewald_compute_partial_structure_factors" in str(adapter.op)
    ]
    assert len(installed) == 2, [str(a.op) for a in spec.distribution.custom_ops]
    return installed


def _worker(rank: int, store_path: str, dtype_name: str, n_systems: int) -> None:
    from torch.distributed.device_mesh import DeviceMesh

    from nvalchemi.distributed._core.shard_tensor import ShardTensor
    from nvalchemi.distributed.helpers import to_local
    from nvalchemi.distributed.spec import SPEC_EWALD_HALO
    from nvalchemi.models._ops.electrostatics.ewald import (
        ewald_compute_partial_structure_factors,
        ewald_reciprocal_space_from_structure_factors,
    )

    torch.cuda.set_device(0)
    store = dist.FileStore(store_path, WORLD_SIZE)
    # Both device classes on gloo: the two ranks share one GPU, which NCCL rejects.
    dist.init_process_group(
        backend="cpu:gloo,cuda:gloo", store=store, rank=rank, world_size=WORLD_SIZE
    )
    installed = []
    try:
        dtype = getattr(torch, dtype_name)
        data = _system(n_systems, dtype)
        e_ref, f_ref, dq_ref, v_ref = _reference(data)
        rows, n_owned = _partition(data["batch_idx"], rank)
        mesh = DeviceMesh("cuda", list(range(WORLD_SIZE)), mesh_dim_names=("domain",))
        meta = _HaloMeta(n_owned=n_owned, n_padded=rows.numel())
        config = SimpleNamespace(mesh=mesh)

        def halo(t: torch.Tensor) -> ShardTensor:
            return ShardTensor.wrap(
                t, mesh=mesh, spec=SPEC_EWALD_HALO, meta=meta, config=config
            )

        positions = halo(data["positions"][rows])
        charges = halo(data["charges"][rows])
        batch_idx = halo(data["batch_idx"][rows])
        installed = _install_spec_handlers()

        real_sf, imag_sf, total_charge = ewald_compute_partial_structure_factors(
            positions, charges, data["cell"], data["k_vectors"], data["alpha"],
            batch_idx=batch_idx,
        )  # fmt: skip
        e, f, dq, v = ewald_reciprocal_space_from_structure_factors(
            positions, charges, data["cell"], data["k_vectors"], data["alpha"],
            real_sf, imag_sf, total_charge, batch_idx=batch_idx,
            compute_forces=True, compute_charge_gradients=True, compute_virial=True,
        )  # fmt: skip

        tol = (
            {"rtol": 1e-4, "atol": 1e-5}
            if dtype == torch.float32
            else {"rtol": 1e-9, "atol": 1e-10}
        )
        # The reduced factors and total charge are those of the whole batch.
        _, _, qtot_ref = ewald_compute_partial_structure_factors(
            data["positions"], data["charges"], data["cell"], data["k_vectors"],
            data["alpha"], batch_idx=data["batch_idx"],
        )  # fmt: skip
        torch.testing.assert_close(
            to_local(total_charge), qtot_ref, rtol=0.0, atol=1e-12
        )
        torch.testing.assert_close(e, e_ref[rows].to(e.dtype), **tol)
        torch.testing.assert_close(f, f_ref[rows].to(f.dtype), **tol)
        torch.testing.assert_close(dq, dq_ref[rows].to(dq.dtype), **tol)
        torch.testing.assert_close(v.reshape(v_ref.shape), v_ref.to(v.dtype), **tol)
    finally:
        for adapter, memento in installed:
            adapter.restore(memento)
        dist.destroy_process_group()


@pytest.mark.parametrize("n_systems", [1, 2])
@pytest.mark.parametrize("dtype_name", ["float32", "float64"])
def test_staged_reciprocal_matches_monolithic_2ranks(dtype_name, n_systems):
    """Two halo ranks reproduce the monolithic reciprocal for every padded atom."""
    pytest.importorskip("nvalchemiops")
    with tempfile.TemporaryDirectory(prefix="nvalchemi-ewald-dd-") as tmp:
        mp.spawn(
            _worker,
            args=(os.path.join(tmp, "store"), dtype_name, n_systems),
            nprocs=WORLD_SIZE,
        )
