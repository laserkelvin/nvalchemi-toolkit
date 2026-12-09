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
"""
PyTorch bindings for the FIRE2 optimizer kernels.

Delegates to the PyTorch bindings in :mod:`nvalchemiops.torch.dynamics.fire2`
(CuTe on CUDA, Warp otherwise), so the functions accept plain
``torch.Tensor`` arguments. The bindings register their own
``torch.library`` custom ops.

FIRE v1 (``fire_step``, ``fire_update``) is gone: the toolkit relaxes with
FIRE2 and L-BFGS.

Functions
---------
fire2_step_coord
    FIRE2 coordinate-only step.
fire2_step_coord_cell
    FIRE2 variable-cell step.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
from nvalchemiops.torch.dynamics.fire2 import (
    fire2_step_coord as _fire2_coord,
)
from nvalchemiops.torch.dynamics.fire2 import (
    fire2_step_coord_cell as _fire2_coord_cell,
)
from nvalchemiops.torch.dynamics.fire2 import (
    fire2_step_coord_cell_apply as _fire2_cell_apply,
)
from nvalchemiops.torch.dynamics.fire2 import (
    fire2_step_coord_cell_couple as _fire2_cell_couple,
)
from nvalchemiops.torch.dynamics.fire2 import (
    fire2_step_coord_cell_mix as _fire2_cell_mix,
)

__all__ = [
    "fire2_step_coord",
    "fire2_step_coord_cell",
]


def fire2_step_coord(
    positions: torch.Tensor,
    velocities: torch.Tensor,
    forces: torch.Tensor,
    batch_idx: torch.Tensor,
    alpha: torch.Tensor,
    dt: torch.Tensor,
    nsteps_inc: torch.Tensor,
    *,
    vf: torch.Tensor | None = None,
    v_sumsq: torch.Tensor | None = None,
    f_sumsq: torch.Tensor | None = None,
    max_norm: torch.Tensor | None = None,
    delaystep: int = 60,
    dtgrow: float = 1.05,
    dtshrink: float = 0.75,
    alphashrink: float = 0.985,
    alpha0: float = 0.09,
    tmax: float = 0.08,
    tmin: float = 0.005,
    maxstep: float = 0.1,
    reduce_partials: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], None]
    | None = None,
    reduce_max_norm: Callable[[torch.Tensor], None] | None = None,
) -> None:
    r"""Full FIRE2 coordinate-only optimization step.

    Delegates to :func:`nvalchemiops.torch.dynamics.fire2.fire2_step_coord`.
    Modifies *positions*, *velocities*, *alpha*, *dt*, and *nsteps_inc*
    in-place.

    Parameters
    ----------
    positions : torch.Tensor
        Atomic positions ``[N, 3]``, float32 or float64.
    velocities : torch.Tensor
        Atomic velocities ``[N, 3]``, same dtype.
    forces : torch.Tensor
        Atomic forces ``[N, 3]``, same dtype.
    batch_idx : torch.Tensor
        Per-atom system index ``[N]``, int32, non-decreasing.
    alpha : torch.Tensor
        Per-system FIRE2 mixing parameter ``[M]``, same dtype.
    dt : torch.Tensor
        Per-system adaptive timestep ``[M]``, same dtype.
    nsteps_inc : torch.Tensor
        Per-system consecutive positive-power step counter ``[M]``, int32.
    vf : torch.Tensor, optional
        Scratch buffer ``[M]`` for :math:`\sum \mathbf{F}\cdot\mathbf{v}`; allocated if None.
    v_sumsq : torch.Tensor, optional
        Scratch buffer ``[M]`` for :math:`\sum \mathbf{v}\cdot\mathbf{v}`; allocated if None.
    f_sumsq : torch.Tensor, optional
        Scratch buffer ``[M]`` for :math:`\sum \mathbf{F}\cdot\mathbf{F}`; allocated if None.
    max_norm : torch.Tensor, optional
        Scratch buffer ``[M]`` for max force norm; allocated if None.
    delaystep : int
        Minimum steps before parameter adaptation.  Default 60.
    dtgrow : float
        Timestep growth factor.  Default 1.05.
    dtshrink : float
        Timestep shrink factor.  Default 0.75.
    alphashrink : float
        Alpha decrease factor.  Default 0.985.
    alpha0 : float
        Initial mixing parameter.  Default 0.09.
    tmax : float
        Maximum timestep.  Default 0.08.
    tmin : float
        Minimum timestep.  Default 0.005.
    maxstep : float
        Maximum displacement per step.  Default 0.1.
    reduce_partials : callable, optional
        Called in place with the per-system ``(vf, v_sumsq, f_sumsq)`` sums
        over the atoms given, before they drive the mixing. A caller that
        holds part of each system (domain decomposition) sums them across
        its peers here.
    reduce_max_norm : callable, optional
        Called in place with the per-system ``max_norm`` before it clamps
        the step. A caller that holds part of each system takes the maximum
        across its peers here.
    """
    _fire2_coord(
        positions,
        velocities,
        forces,
        batch_idx,
        alpha,
        dt,
        nsteps_inc,
        vf=vf,
        v_sumsq=v_sumsq,
        f_sumsq=f_sumsq,
        max_norm=max_norm,
        delaystep=delaystep,
        dtgrow=dtgrow,
        dtshrink=dtshrink,
        alphashrink=alphashrink,
        alpha0=alpha0,
        tmax=tmax,
        tmin=tmin,
        maxstep=maxstep,
        reduce_partials=reduce_partials,
        reduce_max_norm=reduce_max_norm,
    )


def fire2_step_coord_cell(
    positions: torch.Tensor,
    velocities: torch.Tensor,
    forces: torch.Tensor,
    cell: torch.Tensor,
    cell_velocities: torch.Tensor,
    cell_force: torch.Tensor,
    batch_idx: torch.Tensor,
    alpha: torch.Tensor,
    dt: torch.Tensor,
    nsteps_inc: torch.Tensor,
    *,
    vf: torch.Tensor | None = None,
    v_sumsq: torch.Tensor | None = None,
    f_sumsq: torch.Tensor | None = None,
    max_norm: torch.Tensor | None = None,
    delaystep: int = 60,
    dtgrow: float = 1.05,
    dtshrink: float = 0.75,
    alphashrink: float = 0.985,
    alpha0: float = 0.09,
    tmax: float = 0.08,
    tmin: float = 0.005,
    maxstep: float = 0.1,
    cell_force_scale: float = 1.0,
    reduce_partials: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], None]
    | None = None,
    reduce_max_norm: Callable[[torch.Tensor], None] | None = None,
    global_atom_counts: torch.Tensor | None = None,
) -> None:
    r"""Full FIRE2 variable-cell optimization step.

    Simultaneously relaxes atomic coordinates and cell degrees of freedom.
    Delegates to :func:`nvalchemiops.torch.dynamics.fire2.fire2_step_coord_cell`.
    With a hook, it runs the three phases of that step instead
    (``fire2_step_coord_cell_mix``, ``_couple`` and ``_apply``), with
    *reduce_partials* after the atom sums and *reduce_max_norm* between the
    couple and apply phases.
    Modifies *positions*, *velocities*, *cell*, *cell_velocities*, *alpha*,
    *dt*, and *nsteps_inc* in-place.

    Parameters
    ----------
    positions : torch.Tensor
        Atomic positions ``[N, 3]``, float32 or float64.
    velocities : torch.Tensor
        Atomic velocities ``[N, 3]``, same dtype.
    forces : torch.Tensor
        Atomic forces ``[N, 3]``, same dtype.
    cell : torch.Tensor
        Per-system cell matrix ``[M, 3, 3]``, same dtype.
    cell_velocities : torch.Tensor
        Per-system cell velocity h_dot ``[M, 3, 3]``, same dtype.
    cell_force : torch.Tensor
        Per-system cell force (from stress) ``[M, 3, 3]``, same dtype.
        Compute via :func:`~nvalchemi.dynamics._ops.npt_nph.stress_to_cell_force`.
    batch_idx : torch.Tensor
        Per-atom system index ``[N]``, int32, non-decreasing.
    alpha : torch.Tensor
        Per-system FIRE2 mixing parameter ``[M]``, same dtype.
    dt : torch.Tensor
        Per-system adaptive timestep ``[M]``, same dtype.
    nsteps_inc : torch.Tensor
        Per-system consecutive positive-power step counter ``[M]``, int32.
    vf : torch.Tensor, optional
        Scratch buffer ``[M]`` for :math:`\sum \mathbf{F}\cdot\mathbf{v}`; allocated if None.
    v_sumsq : torch.Tensor, optional
        Scratch buffer ``[M]`` for :math:`\sum \mathbf{v}\cdot\mathbf{v}`; allocated if None.
    f_sumsq : torch.Tensor, optional
        Scratch buffer ``[M]`` for :math:`\sum \mathbf{F}\cdot\mathbf{F}`; allocated if None.
    max_norm : torch.Tensor, optional
        Scratch buffer ``[M]`` for max force norm; allocated if None.
    delaystep, dtgrow, dtshrink, alphashrink, alpha0, tmax, tmin, maxstep
        FIRE2 hyperparameters (same semantics as :func:`fire2_step_coord`).
    cell_force_scale : float
        Multiplier on the atom count normalizing cell forces.  Default 1.0.
    reduce_partials : callable, optional
        Called in place with the per-system ``(vf, v_sumsq, f_sumsq)`` sums
        over the atoms given, before the cell rows are added and the mix
        runs. A caller that holds part of each system sums them across its
        peers here; the replicated cell rows are then counted once.
    reduce_max_norm : callable, optional
        Called in place with the per-system ``max_norm`` of the coupled
        displacement, before it clamps the step.
    global_atom_counts : torch.Tensor, optional
        Whole-system atom counts ``[M]``, int32. They scale the cell force in
        place of the local counts; required with *reduce_partials*.
    """
    if (
        reduce_partials is not None
        or reduce_max_norm is not None
        or global_atom_counts is not None
    ):
        # The three phases share the reduction buffers, so allocate any the
        # caller left out.
        M = alpha.shape[0]
        vf, v_sumsq, f_sumsq, max_norm = (
            torch.zeros(M, dtype=positions.dtype, device=positions.device)
            if buf is None
            else buf
            for buf in (vf, v_sumsq, f_sumsq, max_norm)
        )
        _fire2_cell_mix(
            positions,
            velocities,
            forces,
            cell,
            cell_velocities,
            cell_force,
            batch_idx,
            alpha,
            dt,
            nsteps_inc,
            vf=vf,
            v_sumsq=v_sumsq,
            f_sumsq=f_sumsq,
            max_norm=max_norm,
            delaystep=delaystep,
            dtgrow=dtgrow,
            dtshrink=dtshrink,
            alphashrink=alphashrink,
            alpha0=alpha0,
            tmax=tmax,
            tmin=tmin,
            cell_force_scale=cell_force_scale,
            reduce_partials=reduce_partials,
            global_atom_counts=global_atom_counts,
        )
        _fire2_cell_couple(
            positions, velocities, cell, cell_velocities, dt, vf, batch_idx, max_norm
        )
        if reduce_max_norm is not None:
            reduce_max_norm(max_norm)
        _fire2_cell_apply(
            positions,
            velocities,
            cell,
            cell_velocities,
            dt,
            vf,
            batch_idx,
            max_norm,
            maxstep=maxstep,
            whole_system_sums=reduce_partials is not None,
        )
        return
    _fire2_coord_cell(
        positions,
        velocities,
        forces,
        cell,
        cell_velocities,
        cell_force,
        batch_idx,
        alpha,
        dt,
        nsteps_inc,
        vf=vf,
        v_sumsq=v_sumsq,
        f_sumsq=f_sumsq,
        max_norm=max_norm,
        delaystep=delaystep,
        dtgrow=dtgrow,
        dtshrink=dtshrink,
        alphashrink=alphashrink,
        alpha0=alpha0,
        tmax=tmax,
        tmin=tmin,
        maxstep=maxstep,
        cell_force_scale=cell_force_scale,
    )
