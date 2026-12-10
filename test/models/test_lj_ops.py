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
"""Parity tests for the LJ custom ops of ``nvalchemi/models/_ops/lj.py``.

The ops call ``nvalchemiops.torch.interactions.lj.lennard_jones``, which runs
CuTe on CUDA only since Phase X, so these tests run on CUDA. The reference is
a brute-force PyTorch LJ in float64 on CPU: half of each pair energy goes to
each atom, the forces are ``-dE/dr`` and the virial is the strain virial
``W = -dE/d(strain)``, the conventions of the nvalchemiops binding.
"""

from __future__ import annotations

import functools

import pytest
import torch

pytest.importorskip("nvalchemiops.torch.interactions.lj")

from nvalchemi.models._ops.lj import (  # noqa: E402
    lj_energy_forces_batch,
    lj_energy_forces_virial_batch,
)

EPSILON = 0.0104
SIGMA = 3.40
CUTOFF = 7.0


# nvalchemiops runs LJ on CUDA only (Q-tk-10).
requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="nvalchemiops runs LJ on CUDA only"
)


def _tolerance(dtype: torch.dtype) -> dict:
    if dtype == torch.float32:
        return {"rtol": 1e-4, "atol": 1e-5}
    return {"rtol": 1e-9, "atol": 1e-10}


def _neighbor_matrix(
    positions: torch.Tensor,
    cells: torch.Tensor,
    batch_idx: torch.Tensor,
    cutoff: float,
    half: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Brute-force periodic neighbor matrix over the 27 nearest images."""
    n = positions.shape[0]
    rows: list[list[tuple[int, tuple[int, int, int]]]] = [[] for _ in range(n)]
    pos = positions.double().cpu()
    cell = cells.double().cpu()
    bidx = batch_idx.cpu()
    images = [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)]
    for i in range(n):
        for j in range(n):
            if bidx[i] != bidx[j]:
                continue
            for img in images:
                if i == j and img == (0, 0, 0):
                    continue
                if half and (j < i or (j == i and img < (0, 0, 0))):
                    continue
                shift = torch.tensor(img, dtype=torch.float64) @ cell[bidx[i]]
                if torch.linalg.norm(pos[j] + shift - pos[i]) < cutoff:
                    rows[i].append((j, img))
    k = max(1, max(len(r) for r in rows))
    matrix = torch.full((n, k), n, dtype=torch.int32)
    shifts = torch.zeros((n, k, 3), dtype=torch.int32)
    counts = torch.zeros(n, dtype=torch.int32)
    for i, row in enumerate(rows):
        counts[i] = len(row)
        for slot, (j, img) in enumerate(row):
            matrix[i, slot] = j
            shifts[i, slot] = torch.tensor(img, dtype=torch.int32)
    return matrix, shifts, counts


@functools.cache
def _cpu_system(half: bool) -> dict:
    """Two periodic argon-like systems of 8 and 12 atoms, slightly jittered."""
    gen = torch.Generator().manual_seed(7)
    sizes = (8, 12)
    edge = 10.5
    positions, cells, batch = [], [], []
    for s, count in enumerate(sizes):
        grid = torch.stack(
            torch.meshgrid(*(torch.arange(3.0),) * 3, indexing="ij"), dim=-1
        ).reshape(-1, 3)[:count]
        jitter = 0.2 * torch.rand(count, 3, generator=gen, dtype=torch.float64)
        positions.append(grid * (edge / 3.0) + jitter)
        cells.append(torch.eye(3, dtype=torch.float64) * (edge + 0.3 * s))
        batch.append(torch.full((count,), s, dtype=torch.int32))
    positions = torch.cat(positions)
    cells = torch.stack(cells)
    batch_idx = torch.cat(batch)
    matrix, shifts, counts = _neighbor_matrix(positions, cells, batch_idx, CUTOFF, half)
    return {
        "positions": positions,
        "cells": cells,
        "neighbor_matrix": matrix,
        "neighbor_matrix_shifts": shifts,
        "num_neighbors": counts,
        "batch_idx": batch_idx,
        "fill_value": positions.shape[0],
    }


def _system(device: str, dtype: torch.dtype, half: bool) -> dict:
    """The systems of :func:`_cpu_system` on ``device``, floats in ``dtype``."""
    out = {}
    for key, value in _cpu_system(half).items():
        if isinstance(value, torch.Tensor):
            value = value.to(
                device=device, dtype=dtype if value.is_floating_point() else None
            )
        out[key] = value
    return out


def _reference(sys: dict, switch_width: float, half: bool) -> tuple[torch.Tensor, ...]:
    """Per-atom energies, forces and per-system virial of a brute-force LJ.

    Float64 on CPU, from the neighbor matrix of ``sys``. The C2 switch is that
    of the nvalchemiops pair terms. Returns tensors in the dtype and on the
    device of ``sys["positions"]``.
    """
    positions = sys["positions"]
    pos = positions.detach().double().cpu().requires_grad_(True)
    cells = sys["cells"].double().cpu()
    bidx = sys["batch_idx"].long().cpu()
    matrix = sys["neighbor_matrix"].long().cpu()
    shifts = sys["neighbor_matrix_shifts"].double().cpu()
    counts = sys["num_neighbors"].long().cpu()
    n, k = matrix.shape
    strain = torch.zeros(cells.shape[0], 3, 3, dtype=torch.float64, requires_grad=True)
    deform = torch.eye(3, dtype=torch.float64) + strain
    # r' = (1 + strain) r, for the atoms and the lattice vectors (rows of the cell).
    pos_s = torch.einsum("nab,nb->na", deform[bidx], pos)
    cells_s = cells @ deform.transpose(1, 2)
    rows = torch.arange(n).unsqueeze(1).expand(n, k)
    valid = (torch.arange(k).unsqueeze(0) < counts.unsqueeze(1)) & (
        matrix < sys["fill_value"]
    )
    i, j, shift = rows[valid], matrix[valid], shifts[valid]
    rij = pos_s[j] + torch.einsum("pa,pab->pb", shift, cells_s[bidx[i]]) - pos_s[i]
    r = torch.linalg.norm(rij, dim=1)
    keep = (r < CUTOFF) & (r * r >= 1e-10)
    i, j, r = i[keep], j[keep], r[keep]
    s6 = (SIGMA * SIGMA / (r * r)) ** 3
    pair = 4.0 * EPSILON * (s6 * s6 - s6)
    if switch_width > 0.0:
        r_on = max(CUTOFF - switch_width, 0.0)
        x = ((r - r_on) / (CUTOFF - r_on)).clamp(0.0, 1.0)
        pair = pair * (1.0 - 10.0 * x**3 + 15.0 * x**4 - 6.0 * x**5)
    energies = torch.zeros(n, dtype=torch.float64).index_add(0, i, 0.5 * pair)
    if half:
        # Each pair is listed once: the other half of its energy goes to j.
        energies = energies.index_add(0, j, 0.5 * pair)
    grad_pos, grad_strain = torch.autograd.grad(energies.sum(), (pos, strain))
    out = (energies, -grad_pos, -grad_strain.reshape(-1, 9))
    return tuple(t.to(device=positions.device, dtype=positions.dtype) for t in out)


def _op_kwargs(sys: dict, switch_width: float, half: bool) -> dict:
    return {
        "positions": sys["positions"],
        "cells": sys["cells"],
        "neighbor_matrix": sys["neighbor_matrix"],
        "neighbor_matrix_shifts": sys["neighbor_matrix_shifts"],
        "num_neighbors": sys["num_neighbors"],
        "batch_idx": sys["batch_idx"],
        "fill_value": sys["fill_value"],
        "epsilon": EPSILON,
        "sigma": SIGMA,
        "cutoff": CUTOFF,
        "switch_width": switch_width,
        "half_list": half,
    }


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("half", [True, False])
@pytest.mark.parametrize("switch_width", [0.0, 1.0])
class TestLJOpsMatchReference:
    """The ops give the energies, forces and virials of a brute-force LJ."""

    def test_energy_forces(self, dtype, half, switch_width):
        """``lj_energy_forces_batch`` matches the reference energies and forces."""
        sys = _system("cuda", dtype, half)
        energies, forces = lj_energy_forces_batch(**_op_kwargs(sys, switch_width, half))
        ref_energies, ref_forces, _ = _reference(sys, switch_width, half)
        tol = _tolerance(dtype)
        assert energies.dtype == dtype and forces.dtype == dtype
        torch.testing.assert_close(energies, ref_energies, **tol)
        torch.testing.assert_close(forces, ref_forces, **tol)
        assert float(energies.abs().sum()) > 0.0

    def test_energy_forces_virial(self, dtype, half, switch_width):
        """``lj_energy_forces_virial_batch`` matches the reference per-system virial."""
        sys = _system("cuda", dtype, half)
        energies, forces, virials = lj_energy_forces_virial_batch(
            **_op_kwargs(sys, switch_width, half)
        )
        ref_energies, ref_forces, ref_virials = _reference(sys, switch_width, half)
        tol = _tolerance(dtype)
        assert virials.shape == (sys["cells"].shape[0], 9)
        torch.testing.assert_close(energies, ref_energies, **tol)
        torch.testing.assert_close(forces, ref_forces, **tol)
        torch.testing.assert_close(virials, ref_virials.reshape(-1, 9), **tol)

    def test_per_atom_virial_rows_sum_to_system_virial(self, dtype, half, switch_width):
        """One "system" per atom (the wrapper's stress path) sums to the reference virial."""
        device = "cuda"
        sys = _system(device, dtype, half)
        n = sys["positions"].shape[0]
        kwargs = _op_kwargs(sys, switch_width, half)
        kwargs["batch_idx"] = torch.arange(n, device=device, dtype=torch.int32)
        kwargs["cells"] = sys["cells"].index_select(0, sys["batch_idx"].long())
        _, forces, atom_virials = lj_energy_forces_virial_batch(**kwargs)
        systems = sys["cells"].shape[0]
        virials = torch.zeros(systems, 9, dtype=dtype, device=device).index_add_(
            0, sys["batch_idx"].long(), atom_virials
        )
        _, ref_forces, ref_virials = _reference(sys, switch_width, half)
        tol = _tolerance(dtype)
        torch.testing.assert_close(forces, ref_forces, **tol)
        torch.testing.assert_close(virials, ref_virials.reshape(-1, 9), **tol)


class TestLJOpsCompile:
    """The ops keep their fake kernels."""

    def test_fake_shapes(self):
        """Under fake tensors the ops return the declared shapes."""
        from torch._subclasses.fake_tensor import FakeTensorMode

        sys = _system("cpu", torch.float32, True)
        with FakeTensorMode() as mode:
            fake = {
                k: mode.from_tensor(v) if isinstance(v, torch.Tensor) else v
                for k, v in sys.items()
            }
            e, f, v = lj_energy_forces_virial_batch(**_op_kwargs(fake, 0.0, True))
            assert e.shape == (20,) and f.shape == (20, 3) and v.shape == (2, 9)
