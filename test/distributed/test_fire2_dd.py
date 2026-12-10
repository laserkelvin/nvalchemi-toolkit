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
"""FIRE2 geometry optimizer under :class:`DomainParallel` — CPU/gloo gates.

FIRE2's velocity mixing and timestep adaptation are gated by *global* per-system
sums (``v·f``, ``v·v``, ``f·f``) over **all** atoms, and its step is clamped by
the largest atom displacement of each system. Under domain decomposition each
rank owns a spatial slice, so the dynamics coordinator hands the FIRE2 ops the
partial-system hooks of nvalchemiops (``reduce_partials`` and
``reduce_max_norm``), which reduce both across the mesh between the kernel
stages. The variable-cell step also gets the whole-system atom counts that scale
the cell force.

Three levels of gate, all on CPU with gloo:

* **reduction math** — the coordinator's ``_make_global_fire2_step`` /
  ``_make_global_fire2_step_cell`` wrappers, applied to two real shards (one rank
  holds no atom of the second system), give the single-process FIRE2 step on the
  whole batch: same reduced sums and largest step, and the same positions,
  velocities, cell, ``alpha``, ``dt`` and ``nsteps_inc``.
* **end-to-end descent** — ``DomainParallel(FIRE2(LJ))`` relaxes the cluster
  and ends at the energy of the single-process FIRE2 relaxation.
* **same-geometry force correctness** — save every gathered frame from a
  distributed FIRE2 trajectory, then replay those exact positions through
  single-process LJ. Distributed energy and forces must match the replay,
  including frames where ownership migration is deferred.
"""

from __future__ import annotations

import os
from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed import DeviceMesh

from nvalchemi.data import AtomicData, Batch

# FIRE2 settings for the LJ cluster. FIRE2 has no masses, so dt = 0.3 here moves
# the argon atoms about as far per step as FIRE's dt = 2.0 with the argon mass.
FIRE2_LJ = dict(
    dt=0.3,
    tmax=3.0,
    tmin=0.005,
    maxstep=0.2,
    delaystep=5,
    dtgrow=1.1,
    dtshrink=0.5,
    alpha0=0.1,
    alphashrink=0.99,
)

# ======================================================================
# gloo harness (mirrors test_domain_parallel.py)
# ======================================================================


def _init_gloo(rank: int, world_size: int, port: str) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = port
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    # physicsnemo's gloo all-to-all shim (reused from the distributed tests).
    import physicsnemo.distributed.utils as pn_utils

    def _impl(tensor, indices, sizes, dim=0, group=None):
        cs = dist.get_world_size(group=group)
        r = dist.get_rank(group=group)
        x_send = [tensor[idx].contiguous() for idx in indices]
        x_recv = []
        shape = list(tensor.shape)
        for i in range(cs):
            shape[dim] = sizes[i][r]
            x_recv.append(torch.empty(shape, dtype=tensor.dtype, device=tensor.device))
        ops = []
        for i in range(cs):
            if i == r:
                x_recv[i].copy_(x_send[i])
            else:
                if x_send[i].numel() > 0:
                    ops.append(dist.isend(x_send[i], dst=i, group=group))
                if x_recv[i].numel() > 0:
                    ops.append(dist.irecv(x_recv[i], src=i, group=group))
        for op in ops:
            op.wait()
        return torch.cat(x_recv, dim=dim)

    pn_utils.indexed_all_to_all_v_wrapper = _impl


def _worker(rank: int, world_size: int, port: str, fn_name: str, *args: Any) -> None:
    _init_gloo(rank, world_size, port)
    try:
        globals()[fn_name](rank, world_size, *args)
    finally:
        dist.destroy_process_group()


def _spawn(world_size: int, port: str, fn_name: str, *args: Any) -> None:
    mp.spawn(_worker, args=(world_size, port, fn_name, *args), nprocs=world_size)


def _halo_strategy(mesh, rank):
    """Real :class:`HaloStrategy` for the reduction wrappers; a 2-rank CPU mesh
    routes ``reduce_system`` through an all_reduce over its gloo group."""
    from nvalchemi.distributed._core.storage_policy import HaloStoragePolicy
    from nvalchemi.distributed.config import DomainConfig as _DC
    from nvalchemi.distributed.strategy import HaloStrategy

    return HaloStrategy(HaloStoragePolicy(), _DC(cutoff=5.0, mesh=mesh), rank)


# ======================================================================
# Level 1 — reduction math: two shards with the coordinator wrappers take the
# single-process FIRE2 step.
#
# System 0 has atoms 0-7 and system 1 atoms 8-11. Rank 0 owns atoms 0-5 (part of
# system 0, none of system 1); rank 1 owns atoms 6-11.
# ======================================================================

_N_ATOMS, _N_SYS, _SPLIT = 12, 2, 6
# The Warp FIRE2 kernels write the new alpha, dt and nsteps_inc of a system
# through its first atom, while the later atom chunks of the same launch read
# alpha and dt again; on CPU the chunks run in order, so they mix with values
# updated twice, and the result depends on where the atoms start, on one rank or
# another. With these settings the update keeps alpha and dt (alpha starts at
# alpha0, no growth or shrink, no maxstep clamp), so the steps compare exactly.
# The reduced sums and the largest step are still compared directly.
_HP = dict(
    delaystep=2,
    dtgrow=1.0,
    dtshrink=1.0,
    alphashrink=1.0,
    alpha0=0.1,
    tmax=1.0,
    tmin=0.01,
    maxstep=10.0,
)


def _fire2_state(dtype=torch.float64) -> dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(11)

    def rnd(*shape):
        return torch.randn(*shape, generator=gen, dtype=dtype)

    return {
        "positions": 3.0 * rnd(_N_ATOMS, 3),
        "velocities": 0.1 * rnd(_N_ATOMS, 3),
        "forces": rnd(_N_ATOMS, 3),
        "batch_idx": torch.tensor([0] * 8 + [1] * 4, dtype=torch.int32),
        "alpha": torch.full((_N_SYS,), 0.1, dtype=dtype),
        "dt": torch.tensor([0.2, 0.3], dtype=dtype),
        "nsteps_inc": torch.tensor([3, 0], dtype=torch.int32),
        "cell": torch.diag_embed(torch.tensor([[9.0, 10.0, 11.0], [8.0, 9.0, 10.0]]))
        .to(dtype)
        .contiguous(),
        "cell_velocities": 0.01 * torch.tril(rnd(_N_SYS, 3, 3)),
        "cell_force": 0.5 * torch.tril(rnd(_N_SYS, 3, 3)),
    }


_ATOM_KEYS = ("positions", "velocities", "forces", "batch_idx")


def _shard(state: dict, rank: int) -> dict:
    lo, hi = (0, _SPLIT) if rank == 0 else (_SPLIT, _N_ATOMS)
    return {
        k: (v[lo:hi] if k in _ATOM_KEYS else v).clone().contiguous()
        for k, v in state.items()
    }


_SCRATCH_KEYS = ("vf", "v_sumsq", "f_sumsq", "max_norm")


def _scratch(dtype=torch.float64) -> dict[str, torch.Tensor]:
    return {k: torch.zeros(_N_SYS, dtype=dtype) for k in _SCRATCH_KEYS}


def _coord_args(s: dict) -> tuple:
    return (
        s["positions"],
        s["velocities"],
        s["forces"],
        s["batch_idx"],
        s["alpha"],
        s["dt"],
        s["nsteps_inc"],
    )


def _cell_args(s: dict) -> tuple:
    return (
        s["positions"],
        s["velocities"],
        s["forces"],
        s["cell"],
        s["cell_velocities"],
        s["cell_force"],
        s["batch_idx"],
        s["alpha"],
        s["dt"],
        s["nsteps_inc"],
    )


def _check_shard(shard: dict, ref: dict, rank: int, keys: tuple[str, ...]) -> None:
    lo, hi = (0, _SPLIT) if rank == 0 else (_SPLIT, _N_ATOMS)
    for key in keys:
        want = ref[key][lo:hi] if key in _ATOM_KEYS else ref[key]
        torch.testing.assert_close(
            shard[key],
            want,
            rtol=1e-12,
            atol=1e-14,
            msg=lambda m, key=key: f"{key} on rank {rank}: {m}",
        )


def _fire2_reduction_worker(rank: int, world_size: int) -> None:
    import nvalchemi.distributed._dynamics_coordinator as dcm
    import nvalchemi.dynamics._ops.fire as fire_ops

    mesh = DeviceMesh("cpu", list(range(world_size)), mesh_dim_names=("domain",))
    strat = _halo_strategy(mesh, rank)
    state_keys = ("positions", "velocities", "alpha", "dt", "nsteps_inc")

    # Coordinate step. After the call the buffers hold the sums the mixing used
    # and the largest step: whole-system values on every rank.
    ref, ref_bufs = _fire2_state(), _scratch()
    fire_ops.fire2_step_coord(*_coord_args(ref), **ref_bufs, **_HP)
    shard, bufs = _shard(_fire2_state(), rank), _scratch()
    wrapped = dcm._make_global_fire2_step(fire_ops.fire2_step_coord, strat)
    wrapped(*_coord_args(shard), **bufs, **_HP)
    _check_shard(
        {**shard, **bufs}, {**ref, **ref_bufs}, rank, (*state_keys, *_SCRATCH_KEYS)
    )

    # Variable-cell step: the replicated cell rows enter the sums once, and the
    # whole-system atom counts scale the cell force on both ranks.
    ref, ref_bufs = _fire2_state(), _scratch()
    fire_ops.fire2_step_coord_cell(*_cell_args(ref), **ref_bufs, **_HP)
    shard, bufs = _shard(_fire2_state(), rank), _scratch()
    wrapped = dcm._make_global_fire2_step_cell(fire_ops.fire2_step_coord_cell, strat)
    wrapped(*_cell_args(shard), **bufs, **_HP)
    cell_keys = (*state_keys, "cell", "cell_velocities", *_SCRATCH_KEYS)
    _check_shard({**shard, **bufs}, {**ref, **ref_bufs}, rank, cell_keys)


@pytest.mark.cpu_gloo_ops
def test_fire2_coordinator_matches_single_process_step_2ranks() -> None:
    """The coordinator's FIRE2 wrappers, run on two shards, take the same
    coordinate and variable-cell step as one process on the whole batch."""
    _spawn(2, "29750", "_fire2_reduction_worker")


# ======================================================================
# Level 2 — end-to-end: DomainParallel(FIRE2(LJ)) relaxes like bare FIRE2.
# ======================================================================


def _build_lj_cluster(n_per_side: int = 6, dtype: torch.dtype = torch.float64):
    """Open-cell argon cluster, perturbed off the minimum so FIRE2 has a
    non-trivial relaxation. Box sized to the atoms so the spatial bisection puts
    real owned atoms on every rank; ``n_per_side=6`` (216 atoms) with the 5 Å
    LJ cutoff below is wide enough that each rank has genuinely-remote atoms (not
    a degenerate full-halo partition)."""
    spacing = 2 ** (1.0 / 6.0) * 3.40 * 1.05
    coords = torch.arange(n_per_side, dtype=dtype) * spacing
    gx, gy, gz = torch.meshgrid(coords, coords, coords, indexing="ij")
    positions = torch.stack([gx.flatten(), gy.flatten(), gz.flatten()], dim=-1)
    positions = positions + 0.05 * torch.randn(
        positions.shape, dtype=dtype, generator=torch.Generator().manual_seed(3)
    )
    n = positions.shape[0]
    atomic_numbers = torch.full((n,), 18, dtype=torch.long)
    masses = torch.full((n,), 39.948, dtype=dtype)
    box = (n_per_side - 1) * spacing + spacing
    cell = torch.eye(3, dtype=dtype) * box
    pbc = torch.zeros(3, dtype=torch.bool)
    return positions, atomic_numbers, masses, cell, pbc


def _make_fire2_lj(mesh_or_none, cutoff=5.0, alphashrink=0.99, dtgrow=1.1):
    """LJ model, FIRE2 optimizer with a neighbor hook, and the DD config."""
    from nvalchemi.distributed.config import DomainConfig as _DC
    from nvalchemi.dynamics.base import DynamicsStage
    from nvalchemi.dynamics.optimizers.fire2 import FIRE2
    from nvalchemi.hooks.neighbor_list import NeighborListHook
    from nvalchemi.models.lj import LennardJonesModelWrapper

    model = LennardJonesModelWrapper(epsilon=0.0104, sigma=3.40, cutoff=cutoff)
    hp = {**FIRE2_LJ, "alphashrink": alphashrink, "dtgrow": dtgrow}
    fire2 = FIRE2(
        model=model,
        hooks=[
            NeighborListHook(
                config=model.model_config.neighbor_config,
                skin=0.0,
                stage=DynamicsStage.BEFORE_COMPUTE,
            )
        ],
        **hp,
    )
    cfg = None
    if mesh_or_none is not None:
        cfg = _DC(cutoff=float(model.cutoff), skin=0.0, mesh=mesh_or_none)
    return model, fire2, cfg


def _full_cluster_batch() -> Batch:
    dtype = torch.float64
    positions, atomic_numbers, masses, cell, pbc = _build_lj_cluster()
    n = positions.shape[0]
    data = AtomicData(
        atomic_numbers=atomic_numbers,
        positions=positions.clone(),
        atomic_masses=masses,
        forces=torch.zeros(n, 3, dtype=dtype),
        energy=torch.zeros(1, 1, dtype=dtype),
        cell=cell.unsqueeze(0),
        pbc=pbc.unsqueeze(0),
    )
    data.add_node_property("velocities", torch.zeros(n, 3, dtype=dtype))
    return Batch.from_data_list([data])


def _bare_fire2_relax(n_steps: int, alphashrink=0.99, dtgrow=1.1):
    """Single-process bare-FIRE2 reference relaxation → (E0, final_batch)."""
    from nvalchemi.neighbors import compute_neighbors

    model, fire2, _ = _make_fire2_lj(None, alphashrink=alphashrink, dtgrow=dtgrow)
    batch = _full_cluster_batch()
    fire2._ensure_state_initialized(batch)
    compute_neighbors(batch, config=model.model_config.neighbor_config)
    batch.forces = model(batch)["forces"].detach()
    e0 = float(model(batch)["energy"].sum().item())
    for _ in range(n_steps):
        batch, _ = fire2.step(batch)
    return e0, batch


def _lj_energy(batch: Batch) -> float:
    """Single-process LJ energy of *batch* at its current positions."""
    from nvalchemi.neighbors import compute_neighbors

    model, _, _ = _make_fire2_lj(None)
    compute_neighbors(batch, config=model.model_config.neighbor_config)
    return float(model(batch)["energy"].sum().item())


def _fire2_e2e_worker(rank: int, world_size: int, n_steps: int) -> None:
    from nvalchemi.distributed.domain_parallel import DomainParallel

    mesh = DeviceMesh("cpu", list(range(world_size)), mesh_dim_names=("domain",))
    _, dist_fire2, cfg = _make_fire2_lj(mesh)
    dp = DomainParallel(dynamics=dist_fire2, config=cfg)
    local_batch = dp.partition(_full_cluster_batch() if rank == 0 else None)

    # The DistributedModel consolidates energy during ``step``; the first step's
    # energy is the (near-)initial value, the last step's the relaxed value.
    energies = []
    for _ in range(n_steps):
        local_batch, _ = dp.step(local_batch)
        energies.append(float(local_batch.energy.sum().item()))

    if rank != 0:
        return

    e_first, e_final = energies[0], energies[-1]
    assert e_final < e_first, (
        f"DomainParallel(FIRE2) did not relax: E_first={e_first:.6f} "
        f"E_final={e_final:.6f}"
    )
    # Relaxation should be broadly downhill (allow small FIRE2 overshoots).
    assert e_final <= min(energies[: max(1, n_steps // 4)]), (
        "DomainParallel(FIRE2) energy did not decrease over the run"
    )
    # Same relaxation as one process: every rank mixed against the whole-system
    # sums, so only the summation order differs.
    ref_e = _lj_energy(_bare_fire2_relax(n_steps)[1])
    assert abs(e_final - ref_e) <= 1e-5 * abs(ref_e) + 1e-6, (
        f"DomainParallel(FIRE2) ended at {e_final:.8f}, bare FIRE2 at {ref_e:.8f}"
    )
    assert ref_e < e_first


@pytest.mark.cpu_gloo_ops
def test_fire2_lj_2ranks_end_to_end() -> None:
    """``DomainParallel(FIRE2(LJ))`` runs to completion on a genuinely-decomposed
    argon cluster, relaxes it, and ends at the bare FIRE2 energy."""
    _spawn(2, "29752", "_fire2_e2e_worker", 200)


# ======================================================================
# Level 3 — same-geometry correctness through a FIRE2 trajectory.
#
# The trajectory places atoms near the rank split and reaches deferred-migration
# states. Save every gathered DD frame, then replay those fixed positions through
# a single-process LJ model. This checks distributed energy and forces without
# comparing two separately evolved trajectories.
# ======================================================================


def _fire2_same_geometry_worker(rank: int, world_size: int, n_steps: int) -> None:
    from nvalchemi.distributed.domain_parallel import DomainParallel
    from nvalchemi.neighbors import compute_neighbors

    n = _build_lj_cluster()[0].shape[0]
    mesh = DeviceMesh("cpu", list(range(world_size)), mesh_dim_names=("domain",))
    _, dist_fire2, cfg = _make_fire2_lj(mesh, alphashrink=1.0, dtgrow=1.0)
    dp = DomainParallel(dynamics=dist_fire2, config=cfg)
    local_batch = dp.partition(_full_cluster_batch() if rank == 0 else None)
    assert dp._sharded_batch is not None
    assert dp._sharded_batch.partitioner is not None

    saw_deferred_owner = torch.zeros(1, dtype=torch.int32)
    trajectory: list[tuple[Batch, torch.Tensor, torch.Tensor]] = []

    for _ in range(n_steps):
        local_batch, _ = dp.step(local_batch)
        natural_owner = dp._sharded_batch.partitioner.assign_atoms_to_ranks(
            local_batch.positions
        )
        saw_deferred_owner |= (natural_owner != rank).any().to(torch.int32).view(1)

        distributed_energy = local_batch.energy.sum().detach().clone()
        full_step = dp.gather(local_batch, dst=0)

        if rank != 0:
            continue

        assert full_step is not None
        assert full_step.num_nodes == n
        trajectory.append(
            (
                full_step,
                distributed_energy,
                full_step.forces.detach().clone(),
            )
        )

    # Finish every step/gather collective before replaying frames on rank 0.
    dist.all_reduce(saw_deferred_owner, op=dist.ReduceOp.MAX)
    if rank != 0:
        return

    assert bool(saw_deferred_owner.item()), (
        "the FIRE2 fixture never entered a deferred-ownership state"
    )
    assert len(trajectory) == n_steps

    # Replay the saved DD trajectory without advancing another FIRE2 optimizer:
    # each reference calculation sees exactly the positions from that DD frame.
    reference_model, _, _ = _make_fire2_lj(None)
    for step, (
        reference_batch,
        distributed_energy,
        distributed_forces,
    ) in enumerate(trajectory, start=1):
        compute_neighbors(
            reference_batch,
            config=reference_model.model_config.neighbor_config,
        )
        reference = reference_model(reference_batch)

        reference_energy = reference["energy"].sum().detach()
        reference_forces = reference["forces"].detach()
        torch.testing.assert_close(
            distributed_energy,
            reference_energy,
            rtol=1e-10,
            atol=1e-12,
            msg=f"distributed energy differs at the same geometry on step {step}",
        )
        torch.testing.assert_close(
            distributed_forces,
            reference_forces,
            rtol=1e-10,
            atol=1e-12,
            msg=f"distributed forces differ at the same geometry on step {step}",
        )


@pytest.mark.cpu_gloo_ops
def test_fire2_lj_2ranks_same_geometry() -> None:
    """Replay a saved DD FIRE2 trajectory through single-process LJ and compare
    energy and forces at every identical-position frame."""
    _spawn(2, "29753", "_fire2_same_geometry_worker", 30)
