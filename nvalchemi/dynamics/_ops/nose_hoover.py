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
r"""
PyTorch bindings for Nosé-Hoover chain (NHC) NVT integrator kernels.

Wraps the Nosé-Hoover functions of
:mod:`nvalchemiops.torch.dynamics.thermostats` (CuTe on CUDA, Warp
otherwise) as ``torch.library.custom_op`` operations, enabling correct
behaviour under ``torch.compile`` and PyTorch's autograd infrastructure.

The NHC thermostat uses Yoshida-Suzuki factorization with the
Martyna-Tobias-Klein (MTK) equations for time-reversible integration.

Functions
---------
nhc_compute_masses
    Compute chain masses :math:`Q_k` from temperature and coupling time :math:`\tau_T`.
nhc_chain_update
    Propagate the NHC system, scaling particle velocities in-place.
nhc_velocity_half_step
    Apply half-step velocity kick: :math:`v \mathrel{+}= 0.5\,(F/m)\,dt`.
nhc_position_update
    Apply full-step position update: :math:`r \mathrel{+}= v\,dt`.
"""

from __future__ import annotations

import torch
import torch.library
from nvalchemiops.torch.dynamics.thermostats import (
    nhc_compute_masses as _nhc_compute_masses,
)
from nvalchemiops.torch.dynamics.thermostats import (
    nhc_position_update as _nhc_pos_update,
)
from nvalchemiops.torch.dynamics.thermostats import (
    nhc_thermostat_chain_update as _nhc_chain_update,
)
from nvalchemiops.torch.dynamics.thermostats import (
    nhc_velocity_half_step as _nhc_vel_half,
)

__all__ = [
    "nhc_compute_masses",
    "nhc_chain_update",
    "nhc_velocity_half_step",
    "nhc_position_update",
]


def nhc_compute_masses(
    temperature: torch.Tensor,
    thermostat_time: torch.Tensor,
    masses: torch.Tensor,
    batch_idx: torch.Tensor,
    chain_length: int,
) -> torch.Tensor:
    r"""Compute Nosé-Hoover chain masses :math:`Q_k` for each system.

    Uses the standard MTK formula:
    :math:`Q_1 = N_f\, k_BT\, \tau_T^{2}`, :math:`Q_k = k_BT\, \tau_T^{2}` for :math:`k > 1`.

    .. note::
        The underlying kernel takes scalar *ndof*, *target_temp*, and *tau*
        arguments, so for heterogeneous batches the first system's values are
        used as the representative parameters.  All systems in the batch must
        share the same temperature and coupling time for correct results.

    .. note::
        Workaround: toolkit-ops ``nhc_compute_masses`` defaults to
        ``device="cuda:0"`` when no device is given.  We pass it explicitly.

    Parameters
    ----------
    temperature : torch.Tensor
        Per-system target temperature in Kelvin ``[M]``.
    thermostat_time : torch.Tensor
        Per-system thermostat coupling time :math:`\tau_T` ``[M]``, same dtype.
    masses : torch.Tensor
        Per-atom masses ``[N]``, same dtype.  Used to determine :math:`N_f`.
    batch_idx : torch.Tensor
        Per-atom system index ``[N]``, int32, non-decreasing.
    chain_length : int
        Number of links in the Nosé-Hoover chain.

    Returns
    -------
    torch.Tensor
        Chain masses ``[M, chain_length]``, same dtype as *temperature*.
    """
    M = temperature.shape[0]
    counts = torch.bincount(batch_idx, minlength=M).to(torch.int32)
    ndof = (counts * 3).contiguous()

    # Q is the output buffer; the binding fills it and returns it.
    Q = torch.zeros(M, chain_length, dtype=temperature.dtype, device=temperature.device)
    return _nhc_compute_masses(
        ndof,
        temperature.contiguous(),
        thermostat_time.contiguous(),
        chain_length,
        Q,
    )


@torch.library.custom_op(
    "nvalchemi::nhc_chain_update",
    mutates_args={
        "velocities",
        "eta",
        "eta_dot",
        "ke2",
        "total_scale",
        "step_scale",
        "dt_chain",
    },
)
def nhc_chain_update(
    velocities: torch.Tensor,
    masses: torch.Tensor,
    eta: torch.Tensor,
    eta_dot: torch.Tensor,
    Q: torch.Tensor,
    temperature: torch.Tensor,
    dt: torch.Tensor,
    ndof: torch.Tensor,
    ke2: torch.Tensor,
    total_scale: torch.Tensor,
    step_scale: torch.Tensor,
    dt_chain: torch.Tensor,
    batch_idx: torch.Tensor,
    compute_ke: bool = True,
) -> None:
    r"""Propagate the Nosé-Hoover chain and scale particle velocities.

    Applies Yoshida-Suzuki factorization to advance the chain variables
    (``eta``, ``eta_dot``) and rescales particle velocities by the
    accumulated thermostat factor.  Modifies *velocities*, *eta*, *eta_dot*,
    and scratch tensors in-place.

    Parameters
    ----------
    velocities : torch.Tensor
        Atomic velocities ``[N, 3]``, float32 or float64.
    masses : torch.Tensor
        Atomic masses ``[N]``, same dtype.
    eta : torch.Tensor
        Chain positions ``[M, C]``, same dtype.  Updated in-place.
    eta_dot : torch.Tensor
        Chain velocities ``[M, C]``, same dtype.  Updated in-place.
    Q : torch.Tensor
        Chain masses ``[M, C]``, same dtype.
    temperature : torch.Tensor
        Per-system target temperature in Kelvin ``[M]``, same dtype.
    dt : torch.Tensor
        Per-system timestep ``[M]``, same dtype.
    ndof : torch.Tensor
        Per-system degrees of freedom ``[M]``, same float dtype as *velocities*.
    ke2 : torch.Tensor
        Buffer ``[M]``, same dtype.  Read as the reduced :math:`\sum m\, v^{2}`
        when ``compute_ke=False``, not used otherwise.
    total_scale : torch.Tensor
        Scratch buffer ``[M]``, same dtype.  Kept in the op signature only:
        the nvalchemiops binding allocates its own scratch.
    step_scale : torch.Tensor
        Scratch buffer ``[M]``, same dtype.  Kept in the op signature only.
    dt_chain : torch.Tensor
        Scratch buffer ``[M]``, same dtype.  Kept in the op signature only.
    batch_idx : torch.Tensor
        Per-atom system index ``[N]``, int32, non-decreasing.
    compute_ke : bool, optional
        When True (default) the kernel computes :math:`\mathrm{ke2} = \sum m\, v^{2}` internally from
        *velocities*.  When False the caller-supplied *ke2* is used as-is — the
        domain-parallel path fills it with the mesh-global :math:`2\,\mathrm{KE}` so the thermostat
        couples to the whole system rather than a single rank's owned shard.
    """
    # The binding owns the Yoshida-Suzuki scratch, so total_scale, step_scale
    # and dt_chain stay in the op schema only; ke2 is read when compute_ke is
    # False (the domain-parallel seam).
    _nhc_chain_update(
        velocities,
        masses,
        eta,
        eta_dot,
        Q,  # eta_mass
        temperature,  # target_temp
        dt,
        ndof.to(dtype=velocities.dtype),
        batch_idx,
        ke2=ke2,
        compute_ke=compute_ke,
    )


@nhc_chain_update.register_fake
def _nhc_chain_update_fake(
    velocities,
    masses,
    eta,
    eta_dot,
    Q,
    temperature,
    dt,
    ndof,
    ke2,
    total_scale,
    step_scale,
    dt_chain,
    batch_idx,
    compute_ke=True,
) -> None:
    pass


@torch.library.custom_op(
    "nvalchemi::nhc_velocity_half_step", mutates_args={"velocities"}
)
def nhc_velocity_half_step(
    velocities: torch.Tensor,
    forces: torch.Tensor,
    masses: torch.Tensor,
    dt: torch.Tensor,
    batch_idx: torch.Tensor,
) -> None:
    r"""Apply NHC half-step velocity kick: :math:`v \mathrel{+}= 0.5\,(F/m)\,dt`.

    Modifies *velocities* in-place.

    Parameters
    ----------
    velocities : torch.Tensor
        Atomic velocities ``[N, 3]``, float32 or float64.
    forces : torch.Tensor
        Atomic forces ``[N, 3]``, same dtype.
    masses : torch.Tensor
        Atomic masses ``[N]``, same dtype.
    dt : torch.Tensor
        Per-system timestep ``[M]``, same dtype.
    batch_idx : torch.Tensor
        Per-atom system index ``[N]``, int32, non-decreasing.
    """
    _nhc_vel_half(velocities, forces, masses, dt, batch_idx)


@nhc_velocity_half_step.register_fake
def _nhc_velocity_half_step_fake(velocities, forces, masses, dt, batch_idx) -> None:
    pass


@torch.library.custom_op("nvalchemi::nhc_position_update", mutates_args={"positions"})
def nhc_position_update(
    positions: torch.Tensor,
    velocities: torch.Tensor,
    dt: torch.Tensor,
    batch_idx: torch.Tensor,
) -> None:
    r"""Apply NHC full-step position update: :math:`r \mathrel{+}= v\,dt`.

    Modifies *positions* in-place.

    Parameters
    ----------
    positions : torch.Tensor
        Atomic positions ``[N, 3]``, float32 or float64.
    velocities : torch.Tensor
        Atomic velocities ``[N, 3]``, same dtype.
    dt : torch.Tensor
        Per-system timestep ``[M]``, same dtype.
    batch_idx : torch.Tensor
        Per-atom system index ``[N]``, int32, non-decreasing.
    """
    _nhc_pos_update(positions, velocities, dt, batch_idx)


@nhc_position_update.register_fake
def _nhc_position_update_fake(positions, velocities, dt, batch_idx) -> None:
    pass
