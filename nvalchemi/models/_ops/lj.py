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
r"""PyTorch custom ops wrapping the nvalchemiops Lennard-Jones binding.

Exposes two ``torch.library`` operators:

``nvalchemi::lj_energy_forces_batch``
    Compute per-atom LJ energies and forces for a batched collection of
    atomic systems using the dense neighbor-matrix format.

``nvalchemi::lj_energy_forces_virial_batch``
    Same as above, additionally returning the per-system virial tensor
    needed for NPT/NPH pressure coupling.

Both operators call :func:`nvalchemiops.torch.interactions.lj.lennard_jones`,
which runs the CuTe pair kernels on CUDA and the Warp kernels otherwise.
They are registered with fake implementations so they work with
``torch.compile``.  They do **not** register autograd formulas — forces and
virials are computed analytically inside the kernels.

Sign Convention
---------------
The LJ kernels produce the virial

.. math::

    W = -\frac{\partial E}{\partial \epsilon}

The model wrapper converts this to tensile-positive Cauchy stress

.. math::

    \sigma = -\frac{W}{V}

and stores it in ``batch.stress``.

Notes
-----
* Internal math is performed in float64 for numerical stability; inputs and
  outputs match the dtype of ``positions`` (float32 or float64).
* The neighbor matrix must use **global** atom indices (:math:`0 \ldots N_{\text{total}}-1`).
* ``fill_value`` is the sentinel used to pad short rows in the neighbor
  matrix; pass ``batch.num_nodes`` (total atoms across all systems).
"""

from __future__ import annotations

import torch
from torch import Tensor


def _run_lj(
    positions: Tensor,
    cells: Tensor,
    neighbor_matrix: Tensor,
    neighbor_matrix_shifts: Tensor,
    num_neighbors: Tensor,
    batch_idx: Tensor,
    fill_value: int,
    epsilon: float,
    sigma: float,
    cutoff: float,
    switch_width: float,
    half_list: bool,
    compute_virial: bool,
) -> tuple[Tensor, ...]:
    """Call the nvalchemiops LJ binding with one system per row of ``cells``.

    Passing ``num_systems`` explicitly keeps the binding from reading
    ``batch_idx.max()`` on the host. The binding is imported on the first
    call: in nvalchemiops 0.6 its import loads the electrostatics modules
    too, which costs seconds that ``import nvalchemi.models`` should not pay.
    """
    from nvalchemiops.torch.interactions.lj import (  # noqa: PLC0415
        lennard_jones,
    )

    out = lennard_jones(
        positions.contiguous(),
        cells.contiguous(),
        epsilon,
        sigma,
        cutoff,
        batch_idx=batch_idx.contiguous(),
        neighbor_matrix=neighbor_matrix.contiguous(),
        neighbor_matrix_shifts=neighbor_matrix_shifts.contiguous(),
        num_neighbors=num_neighbors.contiguous(),
        fill_value=fill_value,
        switch_width=switch_width,
        half_neighbor_list=half_list,
        compute_forces=True,
        compute_virial=compute_virial,
        num_systems=cells.shape[0],
    )
    return tuple(t.detach() for t in out)


# ---------------------------------------------------------------------------
# lj_energy_forces_batch
# ---------------------------------------------------------------------------


@torch.library.custom_op("nvalchemi::lj_energy_forces_batch", mutates_args={})
def lj_energy_forces_batch(
    positions: Tensor,
    cells: Tensor,
    neighbor_matrix: Tensor,
    neighbor_matrix_shifts: Tensor,
    num_neighbors: Tensor,
    batch_idx: Tensor,
    fill_value: int,
    epsilon: float,
    sigma: float,
    cutoff: float,
    switch_width: float,
    half_list: bool,
) -> tuple[Tensor, Tensor]:
    r"""Compute LJ energies and forces for a batch of systems.

    Parameters
    ----------
    positions : Tensor, shape (N, 3), float32 or float64
        Concatenated atom positions for all systems.
    cells : Tensor, shape (B, 3, 3), same dtype as positions
        Unit-cell matrices, one per system.  Pass identity matrices for
        non-periodic systems (shifts will be zero so the cell is unused).
    neighbor_matrix : Tensor, shape (N, max_neighbors), int32
        Global atom indices of neighbors, padded with ``fill_value``.
    neighbor_matrix_shifts : Tensor, shape (N, max_neighbors, 3), int32
        Integer lattice-shift vectors for each neighbor entry.  Pass zeros
        for non-periodic systems.
    num_neighbors : Tensor, shape (N,), int32
        Number of valid neighbors per atom.
    batch_idx : Tensor, shape (N,), int32
        System index (:math:`0 \ldots B-1`) for each atom.
    fill_value : int
        Padding sentinel used in ``neighbor_matrix`` rows; typically
        ``batch.num_nodes`` (total atoms).
    epsilon : float
        LJ well-depth parameter (eV or chosen energy unit).
    sigma : float
        LJ zero-crossing distance (Å or chosen length unit).
    cutoff : float
        Interaction cutoff radius (same length unit as positions).
    switch_width : float
        Width of the C2-continuous switching region applied between
        ``cutoff - switch_width`` and ``cutoff``.  Use ``0.0`` to disable.
    half_list : bool
        ``True`` when the neighbor matrix is a half list (each pair once,
        Newton's third law applied); ``False`` for full lists.

    Returns
    -------
    atomic_energies : Tensor, shape (N,)
        Per-atom LJ energies.  Sum over atoms in each system for total energy.
    forces : Tensor, shape (N, 3)
        Per-atom forces.
    """
    atomic_energies, forces = _run_lj(
        positions,
        cells,
        neighbor_matrix,
        neighbor_matrix_shifts,
        num_neighbors,
        batch_idx,
        fill_value,
        epsilon,
        sigma,
        cutoff,
        switch_width,
        half_list,
        compute_virial=False,
    )
    return atomic_energies, forces


@lj_energy_forces_batch.register_fake
def _lj_energy_forces_batch_fake(
    positions: Tensor,
    cells: Tensor,
    neighbor_matrix: Tensor,
    neighbor_matrix_shifts: Tensor,
    num_neighbors: Tensor,
    batch_idx: Tensor,
    fill_value: int,
    epsilon: float,
    sigma: float,
    cutoff: float,
    switch_width: float,
    half_list: bool,
) -> tuple[Tensor, Tensor]:
    N = positions.shape[0]
    return (
        torch.empty(N, dtype=positions.dtype, device=positions.device),
        torch.empty(N, 3, dtype=positions.dtype, device=positions.device),
    )


# ---------------------------------------------------------------------------
# lj_energy_forces_virial_batch
# ---------------------------------------------------------------------------


@torch.library.custom_op("nvalchemi::lj_energy_forces_virial_batch", mutates_args={})
def lj_energy_forces_virial_batch(
    positions: Tensor,
    cells: Tensor,
    neighbor_matrix: Tensor,
    neighbor_matrix_shifts: Tensor,
    num_neighbors: Tensor,
    batch_idx: Tensor,
    fill_value: int,
    epsilon: float,
    sigma: float,
    cutoff: float,
    switch_width: float,
    half_list: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    r"""Compute LJ energies, forces, and per-system virials.

    Parameters and first two return values are identical to
    :func:`lj_energy_forces_batch`.

    Returns
    -------
    atomic_energies : Tensor, shape (N,)
    forces : Tensor, shape (N, 3)
    virials : Tensor, shape (B, 9)
        Flattened per-system virial tensors in row-major order
        ``[xx, xy, xz, yx, yy, yz, zx, zy, zz]`` with the sign convention
        :math:`W = -\sum \mathbf{r}_{ij} \otimes \mathbf{F}_{ij}`.
    """
    atomic_energies, forces, virials = _run_lj(
        positions,
        cells,
        neighbor_matrix,
        neighbor_matrix_shifts,
        num_neighbors,
        batch_idx,
        fill_value,
        epsilon,
        sigma,
        cutoff,
        switch_width,
        half_list,
        compute_virial=True,
    )
    return atomic_energies, forces, virials


@lj_energy_forces_virial_batch.register_fake
def _lj_energy_forces_virial_batch_fake(
    positions: Tensor,
    cells: Tensor,
    neighbor_matrix: Tensor,
    neighbor_matrix_shifts: Tensor,
    num_neighbors: Tensor,
    batch_idx: Tensor,
    fill_value: int,
    epsilon: float,
    sigma: float,
    cutoff: float,
    switch_width: float,
    half_list: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    N = positions.shape[0]
    B = cells.shape[0]
    return (
        torch.empty(N, dtype=positions.dtype, device=positions.device),
        torch.empty(N, 3, dtype=positions.dtype, device=positions.device),
        torch.empty(B, 9, dtype=positions.dtype, device=positions.device),
    )
