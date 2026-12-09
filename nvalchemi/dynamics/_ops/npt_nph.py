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
PyTorch bindings for NPT and NPH barostat/pressure kernels.

Wraps the PyTorch bindings of :mod:`nvalchemiops.torch.dynamics.thermostats`
and ``stress_to_cell_force`` of :mod:`nvalchemiops.torch.dynamics.utils`
(CuTe on CUDA, Warp otherwise) as ``torch.library.custom_op`` operations,
enabling correct behaviour under ``torch.compile`` and PyTorch's autograd
infrastructure.

The NPT integrator uses the Martyna-Tobias-Klein (MTK) equations with a
Nosé-Hoover chain thermostat coupled to the particle and barostat DOFs.
NPH omits the thermostat, allowing temperature to fluctuate.

The bindings pick the barostat mode from the shape of the target pressure,
as the Warp launchers pick it from the array dtype: ``[M]`` isotropic,
``[M, 3]`` anisotropic and ``[M, 3, 3]`` triclinic. Anisotropic and
triclinic barostat and velocity steps run on Warp inside the bindings.

Functions
---------
compute_kinetic_tensor
    Accumulate the per-system kinetic tensor :math:`\sum_i m_i \mathbf{v}_i \otimes \mathbf{v}_i` (vec9 row-major).
compute_pressure_tensor
    Compute the full instantaneous pressure tensor :math:`P = (\mathrm{KE} + \mathrm{virial}) / V`.
compute_scalar_pressure
    Compute scalar pressure :math:`P = \mathrm{Tr}(P_\mathrm{tensor}) / 3`.
compute_barostat_mass
    Compute barostat inertia :math:`W = (N_f + d)\, k_BT\, \tau_P^{2}`.
nph_barostat_half_step
    NPH cell-velocity half-step (no thermostat drag term).
nph_velocity_half_step
    NPH particle velocity half-step coupled to barostat strain rate.
npt_barostat_half_step
    NPT cell-velocity half-step (no thermostat drag).
npt_thermostat_half_step
    NHC thermostat half-step used in NPT (updates chain variables).
npt_velocity_half_step
    NPT particle velocity half-step coupled to both thermostat and barostat.
npt_position_update
    Full-step position update including cell strain: shared by NPT/NPH.
npt_cell_update
    Full-step cell matrix update: shared by NPT/NPH.
stress_to_cell_force
    Convert stress tensor to cell force for variable-cell optimization.
"""

from __future__ import annotations

import torch
import torch.library
from nvalchemiops.torch.dynamics.thermostats import (
    compute_barostat_mass as _compute_baro_mass,
)
from nvalchemiops.torch.dynamics.thermostats import (
    compute_kinetic_tensor as _compute_KT,
)
from nvalchemiops.torch.dynamics.thermostats import (
    compute_pressure_tensor as _compute_P,
)
from nvalchemiops.torch.dynamics.thermostats import (
    compute_scalar_pressure as _compute_P_scalar,
)
from nvalchemiops.torch.dynamics.thermostats import (
    nph_barostat_half_step as _nph_baro_half,
)
from nvalchemiops.torch.dynamics.thermostats import (
    nph_velocity_half_step as _nph_vel_half,
)
from nvalchemiops.torch.dynamics.thermostats import (
    npt_barostat_half_step as _npt_baro_half,
)
from nvalchemiops.torch.dynamics.thermostats import (
    npt_cell_update as _npt_cell_update,
)
from nvalchemiops.torch.dynamics.thermostats import (
    npt_position_update as _npt_pos_update,
)
from nvalchemiops.torch.dynamics.thermostats import (
    npt_thermostat_half_step as _npt_thermo_half,
)
from nvalchemiops.torch.dynamics.thermostats import (
    npt_velocity_half_step as _npt_vel_half,
)
from nvalchemiops.torch.dynamics.utils import (
    stress_to_cell_force as _stress_to_cell,
)

__all__ = [
    "compute_kinetic_tensor",
    "compute_pressure_tensor",
    "compute_scalar_pressure",
    "compute_barostat_mass",
    "nph_barostat_half_step",
    "nph_velocity_half_step",
    "npt_barostat_half_step",
    "npt_thermostat_half_step",
    "npt_velocity_half_step",
    "npt_position_update",
    "npt_cell_update",
    "stress_to_cell_force",
]


@torch.library.custom_op(
    "nvalchemi::compute_kinetic_tensor",
    mutates_args={"kinetic_tensors"},
)
def compute_kinetic_tensor(
    velocities: torch.Tensor,
    masses: torch.Tensor,
    kinetic_tensors: torch.Tensor,
    batch_idx: torch.Tensor,
) -> None:
    r"""Fill ``kinetic_tensors[s]`` with :math:`\sum_{i \in s} m_i \mathbf{v}_i \otimes \mathbf{v}_i` (vec9 row-major),
    the kinetic contribution to the pressure tensor, in-place.

    This is the same accumulation :func:`compute_pressure_tensor` runs
    internally; exposed standalone so the domain-parallel path can compute the
    per-rank kinetic tensor, mesh-sum it, and feed the global result back via
    ``compute_pressure_tensor(..., compute_kinetic=False)`` — keeping the kinetic
    term consistent with the single-process kernel.

    Parameters
    ----------
    velocities : torch.Tensor
        Atomic velocities ``[N, 3]``, float32 or float64.
    masses : torch.Tensor
        Per-atom masses ``[N]``, same dtype.
    kinetic_tensors : torch.Tensor
        Output buffer ``[M, 9]``, same dtype.  Zeroed and filled by the kernel.
    batch_idx : torch.Tensor
        Per-atom system index ``[N]``, int32, non-decreasing.
    """
    _compute_KT(velocities, masses, kinetic_tensors, batch_idx)


@compute_kinetic_tensor.register_fake
def _compute_kinetic_tensor_fake(
    velocities, masses, kinetic_tensors, batch_idx
) -> None:
    pass


@torch.library.custom_op(
    "nvalchemi::compute_pressure_tensor",
    mutates_args={"kinetic_tensors", "pressure_tensors", "volumes"},
)
def compute_pressure_tensor(
    velocities: torch.Tensor,
    masses: torch.Tensor,
    virial: torch.Tensor,
    cell: torch.Tensor,
    kinetic_tensors: torch.Tensor,
    pressure_tensors: torch.Tensor,
    volumes: torch.Tensor,
    batch_idx: torch.Tensor,
    compute_kinetic: bool = True,
) -> torch.Tensor:
    r"""Compute the full instantaneous pressure tensor for each system.

    .. math::

        P = (\mathrm{KE}_\mathrm{tensor} + \mathrm{virial}) / V

    Pre-allocated scratch arrays (*kinetic_tensors*, *pressure_tensors*,
    *volumes*) are zeroed internally before use; allocate them once and
    reuse across steps to avoid repeated GPU allocation.

    Parameters
    ----------
    velocities : torch.Tensor
        Atomic velocities ``[N, 3]``, float32 or float64.
    masses : torch.Tensor
        Per-atom masses ``[N]``, same dtype.
    virial : torch.Tensor
        Per-system virial tensor :math:`W = -dE/d\varepsilon` ``[M, 3, 3]``
        in eV, same dtype.
    cell : torch.Tensor
        Per-system cell matrix ``[M, 3, 3]``, same dtype.
    kinetic_tensors : torch.Tensor
        Scratch buffer ``[M, 9]``, same dtype.  Zeroed by kernel.
        Must be 2-D ``[M, 9]``, not ``[M, 3, 3]``.
    pressure_tensors : torch.Tensor
        Output buffer ``[M, 9]``, same dtype.  Written by kernel.
    volumes : torch.Tensor
        Scratch buffer ``[M]``, same dtype. Zeroed by kernel.
    batch_idx : torch.Tensor
        Per-atom system index ``[N]``, int32, non-decreasing.
    compute_kinetic : bool, optional
        When True (default) the kernel computes the kinetic tensor
        :math:`\sum m\, \mathbf{v} \otimes \mathbf{v}` internally from *velocities*.  When False the
        caller-supplied *kinetic_tensors* is used as-is — the domain-parallel
        path fills it with the mesh-global kinetic tensor so the pressure
        couples to the whole system (the virial term is already global).

    Returns
    -------
    torch.Tensor
        Pressure tensor ``[M, 9]`` (vec9 layout), same dtype as *velocities*.
    """
    M = virial.shape[0]
    _compute_P(
        velocities,
        masses,
        virial.reshape(M, 9).contiguous(),
        cell,
        kinetic_tensors,
        pressure_tensors,
        volumes,
        batch_idx,
        compute_kinetic=compute_kinetic,
    )
    # A custom op must not return one of its inputs, so return a copy of the
    # [M, 9] buffer the binding filled.
    return pressure_tensors.clone()


@compute_pressure_tensor.register_fake
def _compute_pressure_tensor_fake(
    velocities,
    masses,
    virial,
    cell,
    kinetic_tensors,
    pressure_tensors,
    volumes,
    batch_idx,
) -> torch.Tensor:
    M = virial.shape[0]
    return velocities.new_empty(M, 9)


@torch.library.custom_op(
    "nvalchemi::compute_scalar_pressure",
    mutates_args={"scalar_pressures"},
)
def compute_scalar_pressure(
    pressure_tensor: torch.Tensor,
    scalar_pressures: torch.Tensor,
) -> None:
    r"""Compute scalar pressure as :math:`\mathrm{Tr}(P) / 3` for each system in-place.

    Parameters
    ----------
    pressure_tensor : torch.Tensor
        Full pressure tensor ``[M, 9]`` (vec9 row-major layout), float32 or
        float64.
    scalar_pressures : torch.Tensor
        Output buffer ``[M]``, same dtype.  Written in-place.
    """
    _compute_P_scalar(pressure_tensor, scalar_pressures)


@compute_scalar_pressure.register_fake
def _compute_scalar_pressure_fake(pressure_tensor, scalar_pressures) -> None:
    pass


@torch.library.custom_op(
    "nvalchemi::compute_barostat_mass",
    mutates_args={"masses_out"},
)
def compute_barostat_mass(
    temperature: torch.Tensor,
    barostat_time: torch.Tensor,
    num_atoms_per_system: torch.Tensor,
    masses_out: torch.Tensor,
) -> None:
    r"""Compute barostat inertia :math:`W = (N_f + d)\, k_BT\, \tau_P^{2}` in-place.

    Parameters
    ----------
    temperature : torch.Tensor
        Per-system temperature in Kelvin ``[M]``, float32 or float64.
    barostat_time : torch.Tensor
        Per-system barostat coupling time :math:`\tau_P` ``[M]``, same dtype.
    num_atoms_per_system : torch.Tensor
        Number of atoms per system ``[M]``, int32.
    masses_out : torch.Tensor
        Output buffer ``[M]``, same dtype.  Written in-place.
    """
    dtype = masses_out.dtype
    _compute_baro_mass(
        temperature.to(dtype),
        barostat_time.to(dtype),
        num_atoms_per_system,
        masses_out,
    )


@compute_barostat_mass.register_fake
def _compute_barostat_mass_fake(
    temperature, barostat_time, num_atoms_per_system, masses_out
) -> None:
    pass


@torch.library.custom_op(
    "nvalchemi::nph_barostat_half_step", mutates_args={"cell_velocity"}
)
def nph_barostat_half_step(
    cell_velocity: torch.Tensor,
    pressure_tensor: torch.Tensor,
    target_pressure: torch.Tensor,
    volumes: torch.Tensor,
    W: torch.Tensor,
    kinetic_energy: torch.Tensor,
    num_atoms_per_system: torch.Tensor,
    dt: torch.Tensor,
) -> None:
    r"""NPH barostat cell-velocity half-step.

    Updates :math:`\dot{h}` via
    :math:`\ddot{h} = (V/W)(P_{\mathrm{inst}} - P_{\mathrm{ext}})`
    (no thermostat drag).
    Modifies *cell_velocity* in-place.

    Parameters
    ----------
    cell_velocity : torch.Tensor
        Per-system cell velocity matrix :math:`\dot{h}` ``[M, 3, 3]``,
        float32/float64.
    pressure_tensor : torch.Tensor
        Instantaneous pressure tensor ``[M, 9]`` (vec9 row-major), same dtype.
    target_pressure : torch.Tensor
        Target pressure ``[M]`` (isotropic), ``[M, 3]`` (anisotropic),
        or ``[M, 3, 3]`` (triclinic).
    volumes : torch.Tensor
        Per-system cell volumes ``[M]``, same dtype.
    W : torch.Tensor
        Barostat inertia ``[M]``, same dtype.
    kinetic_energy : torch.Tensor
        Per-system kinetic energy ``[M]``, same dtype.
    num_atoms_per_system : torch.Tensor
        Number of atoms per system ``[M]``, int32.
    dt : torch.Tensor
        Per-system timestep ``[M]``, same dtype.
    """
    _nph_baro_half(
        cell_velocity,
        pressure_tensor,
        target_pressure,
        volumes,
        W,
        kinetic_energy,
        num_atoms_per_system,
        dt,
    )


@nph_barostat_half_step.register_fake
def _nph_barostat_half_step_fake(
    cell_velocity,
    pressure_tensor,
    target_pressure,
    volumes,
    W,
    kinetic_energy,
    num_atoms_per_system,
    dt,
) -> None:
    pass


@torch.library.custom_op(
    "nvalchemi::nph_velocity_half_step", mutates_args={"velocities"}
)
def nph_velocity_half_step(
    velocities: torch.Tensor,
    masses: torch.Tensor,
    forces: torch.Tensor,
    cell_velocity: torch.Tensor,
    volumes: torch.Tensor,
    num_atoms_per_system: torch.Tensor,
    dt: torch.Tensor,
    batch_idx: torch.Tensor,
    cells_inv: torch.Tensor,
    pressure_mode: str = "isotropic",
) -> None:
    r"""NPH particle velocity half-step coupled to barostat strain rate.

    Applies
    :math:`v \mathrel{+}= 0.5\,(F/m - (1 + 1/N_f)\,\dot{\varepsilon}\cdot v)\,dt`
    where :math:`\dot{\varepsilon} = \dot{h}\cdot h^{-1}`.
    Modifies *velocities* in-place.

    Parameters
    ----------
    velocities : torch.Tensor
        Atomic velocities ``[N, 3]``, float32 or float64.
    masses : torch.Tensor
        Atomic masses ``[N]``, same dtype.
    forces : torch.Tensor
        Atomic forces ``[N, 3]``, same dtype.
    cell_velocity : torch.Tensor
        Per-system cell velocity :math:`\dot{h}` ``[M, 3, 3]``, same dtype.
    volumes : torch.Tensor
        Per-system cell volumes ``[M]``, same dtype.
    num_atoms_per_system : torch.Tensor
        Number of atoms per system ``[M]``, int32.
    dt : torch.Tensor
        Per-system timestep ``[M]``, same dtype.
    batch_idx : torch.Tensor
        Per-atom system index ``[N]``, int32, non-decreasing.
    cells_inv : torch.Tensor
        Pre-computed inverse cell matrices ``[M, 3, 3]``, same dtype.
    pressure_mode : str, optional
        Pressure control mode: ``"isotropic"``, ``"anisotropic"``,
        or ``"triclinic"``.  Default ``"isotropic"``.
    """
    # The binding ignores ``volumes`` and ``cells_inv``: ``cell_velocity`` is
    # the strain rate. ``num_atoms`` is the single-system count of the Warp
    # signature; the batched kernels read ``num_atoms_per_system``.
    _nph_vel_half(
        velocities,
        masses,
        forces,
        cell_velocity,
        None,
        num_atoms_per_system,
        dt,
        batch_idx=batch_idx,
        num_atoms_per_system=num_atoms_per_system,
        mode=pressure_mode,
    )


@nph_velocity_half_step.register_fake
def _nph_velocity_half_step_fake(
    velocities,
    masses,
    forces,
    cell_velocity,
    volumes,
    num_atoms_per_system,
    dt,
    batch_idx,
    cells_inv,
    pressure_mode="isotropic",
) -> None:
    pass


@torch.library.custom_op(
    "nvalchemi::npt_barostat_half_step", mutates_args={"cell_velocity"}
)
def npt_barostat_half_step(
    cell_velocity: torch.Tensor,
    pressure_tensor: torch.Tensor,
    target_pressure: torch.Tensor,
    volumes: torch.Tensor,
    W: torch.Tensor,
    kinetic_energy: torch.Tensor,
    num_atoms_per_system: torch.Tensor,
    dt: torch.Tensor,
) -> None:
    r"""NPT barostat cell-velocity half-step.

    Updates :math:`\dot{h}` via
    :math:`\ddot{h} = (V/W)(P_{\mathrm{inst}} - P_{\mathrm{ext}})`.
    Canonical MTK puts no
    thermostat drag in this half-step; the particle/barostat NHC chains are
    applied as separate Trotter operators by the caller.
    Modifies *cell_velocity* in-place.

    Parameters
    ----------
    cell_velocity : torch.Tensor
        Per-system cell velocity :math:`\dot{h}` ``[M, 3, 3]``, float32/float64.
    pressure_tensor : torch.Tensor
        Instantaneous pressure ``[M, 9]`` (vec9 row-major), same dtype.
    target_pressure : torch.Tensor
        Target pressure ``[M]`` (isotropic), ``[M, 3]`` (anisotropic),
        or ``[M, 3, 3]`` (triclinic).
    volumes : torch.Tensor
        Per-system cell volumes ``[M]``, same dtype.
    W : torch.Tensor
        Barostat inertia ``[M]``, same dtype.
    kinetic_energy : torch.Tensor
        Per-system kinetic energy ``[M]``, same dtype.
    num_atoms_per_system : torch.Tensor
        Number of atoms per system ``[M]``, int32.
    dt : torch.Tensor
        Per-system timestep ``[M]``, same dtype.
    """
    _npt_baro_half(
        cell_velocity,
        pressure_tensor,
        target_pressure,
        volumes,
        W,
        kinetic_energy,
        num_atoms_per_system,
        dt,
    )


@npt_barostat_half_step.register_fake
def _npt_barostat_half_step_fake(
    cell_velocity,
    pressure_tensor,
    target_pressure,
    volumes,
    W,
    kinetic_energy,
    num_atoms_per_system,
    dt,
) -> None:
    pass


@torch.library.custom_op(
    "nvalchemi::npt_thermostat_half_step",
    mutates_args={"eta", "eta_dot"},
)
def npt_thermostat_half_step(
    eta: torch.Tensor,
    eta_dot: torch.Tensor,
    kinetic_energy: torch.Tensor,
    temperature: torch.Tensor,
    thermostat_masses: torch.Tensor,
    num_atoms_per_system: torch.Tensor,
    chain_length: int,
    dt: torch.Tensor,
) -> None:
    """NPT NHC thermostat half-step for particle or cell DOFs.

    Propagates the chain variables (*eta*, *eta_dot*) based on the current
    kinetic energy.  Particle velocity scaling is performed by the caller
    after this function using the updated chain velocities.
    Modifies *eta* and *eta_dot* in-place.

    Parameters
    ----------
    eta : torch.Tensor
        Chain positions ``[M, C]``, float32 or float64.
    eta_dot : torch.Tensor
        Chain velocities ``[M, C]``, same dtype.
    kinetic_energy : torch.Tensor
        Per-system kinetic energy ``[M]``, same dtype.
    temperature : torch.Tensor
        Per-system temperature in Kelvin ``[M]``, same dtype.
    thermostat_masses : torch.Tensor
        Chain masses ``[M, C]``, same dtype.
    num_atoms_per_system : torch.Tensor
        Number of atoms per system ``[M]``, int32.
    chain_length : int
        Number of links in the chain.
    dt : torch.Tensor
        Per-system timestep ``[M]``, same dtype.
    """
    _npt_thermo_half(
        eta,
        eta_dot,
        kinetic_energy,
        temperature.to(eta.dtype),
        thermostat_masses,
        num_atoms_per_system,
        chain_length,
        dt,
    )


@npt_thermostat_half_step.register_fake
def _npt_thermostat_half_step_fake(
    eta,
    eta_dot,
    kinetic_energy,
    temperature,
    thermostat_masses,
    num_atoms_per_system,
    chain_length,
    dt,
) -> None:
    pass


@torch.library.custom_op(
    "nvalchemi::npt_velocity_half_step", mutates_args={"velocities"}
)
def npt_velocity_half_step(
    velocities: torch.Tensor,
    masses: torch.Tensor,
    forces: torch.Tensor,
    cell_velocity: torch.Tensor,
    volumes: torch.Tensor,
    eta_dots: torch.Tensor,
    num_atoms_per_system: torch.Tensor,
    dt: torch.Tensor,
    batch_idx: torch.Tensor,
    cells_inv: torch.Tensor,
    pressure_mode: str = "isotropic",
) -> None:
    r"""NPT particle velocity half-step coupled to thermostat and barostat.

    Applies
    :math:`v \mathrel{+}= 0.5\,(F/m - (1 + 1/N_f)\,\dot{\varepsilon}\cdot v - \dot{\eta}_1\cdot v)\,dt`.
    Modifies *velocities* in-place.

    Parameters
    ----------
    velocities : torch.Tensor
        Atomic velocities ``[N, 3]``, float32 or float64.
    masses : torch.Tensor
        Atomic masses ``[N]``, same dtype.
    forces : torch.Tensor
        Atomic forces ``[N, 3]``, same dtype.
    cell_velocity : torch.Tensor
        Per-system cell velocity :math:`\dot{h}` ``[M, 3, 3]``, same dtype.
    volumes : torch.Tensor
        Per-system cell volumes ``[M]``, same dtype.
    eta_dots : torch.Tensor
        Full NHC chain velocities ``[M, chain_length]``, same dtype.
        The kernel reads only ``eta_dots[:, 0]`` (first chain link).
    num_atoms_per_system : torch.Tensor
        Number of atoms per system ``[M]``, int32.
    dt : torch.Tensor
        Per-system timestep ``[M]``, same dtype.
    batch_idx : torch.Tensor
        Per-atom system index ``[N]``, int32, non-decreasing.
    cells_inv : torch.Tensor
        Pre-computed inverse cell matrices ``[M, 3, 3]``, same dtype.
    pressure_mode : str, optional
        Pressure control mode: ``"isotropic"``, ``"anisotropic"``,
        or ``"triclinic"``.  Default ``"isotropic"``.
    """
    # As in nph_velocity_half_step: ``volumes`` and ``cells_inv`` are ignored,
    # and ``num_atoms`` takes the per-system counts.
    _npt_vel_half(
        velocities,
        masses,
        forces,
        cell_velocity,
        None,
        eta_dots,
        num_atoms_per_system,
        dt,
        batch_idx=batch_idx,
        num_atoms_per_system=num_atoms_per_system,
        mode=pressure_mode,
    )


@npt_velocity_half_step.register_fake
def _npt_velocity_half_step_fake(
    velocities,
    masses,
    forces,
    cell_velocity,
    volumes,
    eta_dots,
    num_atoms_per_system,
    dt,
    batch_idx,
    cells_inv,
    pressure_mode="isotropic",
) -> None:
    pass


@torch.library.custom_op("nvalchemi::npt_position_update", mutates_args={"positions"})
def npt_position_update(
    positions: torch.Tensor,
    velocities: torch.Tensor,
    cell: torch.Tensor,
    cell_velocity: torch.Tensor,
    dt: torch.Tensor,
    cells_inv: torch.Tensor,
    batch_idx: torch.Tensor,
) -> None:
    r"""Full-step position update including cell strain; shared by NPT/NPH.

    Computes :math:`r(t+dt) = r(t) + (v + \dot{\varepsilon}\cdot r)\,dt`
    where :math:`\dot{\varepsilon} = \dot{h}\cdot h^{-1}`.
    Modifies *positions* in-place.

    Parameters
    ----------
    positions : torch.Tensor
        Atomic positions ``[N, 3]``, float32 or float64.
    velocities : torch.Tensor
        Atomic velocities ``[N, 3]``, same dtype.
    cell : torch.Tensor
        Per-system cell matrix ``[M, 3, 3]``, same dtype.
    cell_velocity : torch.Tensor
        Per-system cell velocity :math:`\dot{h}` ``[M, 3, 3]``, same dtype.
    dt : torch.Tensor
        Per-system timestep ``[M]``, same dtype.
    cells_inv : torch.Tensor
        Pre-computed inverse cell matrices ``[M, 3, 3]``, same dtype.
        Used for fractional-coordinate updates.
    batch_idx : torch.Tensor
        Per-atom system index ``[N]``, int32, non-decreasing.
    """
    # ``cells_inv`` is ignored by the binding (``cell_velocity`` is the strain
    # rate), so it is not passed on.
    _npt_pos_update(
        positions,
        velocities,
        cell,
        cell_velocity,
        dt,
        batch_idx=batch_idx,
    )


@npt_position_update.register_fake
def _npt_position_update_fake(
    positions, velocities, cell, cell_velocity, dt, cells_inv, batch_idx
) -> None:
    pass


@torch.library.custom_op("nvalchemi::npt_cell_update", mutates_args={"cell"})
def npt_cell_update(
    cell: torch.Tensor,
    cell_velocity: torch.Tensor,
    dt: torch.Tensor,
) -> None:
    r"""Full-step cell matrix update: :math:`h(t+dt) = h(t) + \dot{h}\,dt`.

    Shared by NPT and NPH. Modifies *cell* in-place.

    Parameters
    ----------
    cell : torch.Tensor
        Per-system cell matrix ``[M, 3, 3]``, float32 or float64.
    cell_velocity : torch.Tensor
        Per-system cell velocity :math:`\dot{h}` ``[M, 3, 3]``, same dtype.
    dt : torch.Tensor
        Per-system timestep ``[M]``, same dtype.
    """
    _npt_cell_update(cell, cell_velocity, dt)


@npt_cell_update.register_fake
def _npt_cell_update_fake(cell, cell_velocity, dt) -> None:
    pass


@torch.library.custom_op("nvalchemi::stress_to_cell_force", mutates_args=())
def stress_to_cell_force(
    stress: torch.Tensor,
    cell: torch.Tensor,
    volume: torch.Tensor,
    keep_aligned: bool = True,
) -> torch.Tensor:
    r"""Convert tensile-positive Cauchy stress to cell force.

    .. math::

        F_\mathrm{cell} = -V \sigma (h^{-1})^\mathrm{T}

    Used by variable-cell FIRE/FIRE2 optimizers to obtain the force on
    the cell degrees of freedom from the model's stress output.

    Parameters
    ----------
    stress : torch.Tensor
        Per-system tensile-positive Cauchy stress tensor ``[M, 3, 3]``,
        float32 or float64.
    cell : torch.Tensor
        Per-system cell matrix ``[M, 3, 3]``, same dtype.
    volume : torch.Tensor
        Per-system cell volume ``[M]``, same dtype.
    keep_aligned : bool, optional
        If True, enforce lower-triangular symmetry on the cell force.
        Default True.

    Returns
    -------
    torch.Tensor
        Cell force ``[M, 3, 3]``, same dtype as *stress*.
    """
    M = stress.shape[0]
    cell_force = torch.empty(M, 3, 3, dtype=stress.dtype, device=stress.device)
    # The op has no autograd formula; hand the binding plain detached tensors.
    _stress_to_cell(
        stress.detach().contiguous(),
        cell.detach().contiguous(),
        volume.detach().contiguous(),
        cell_force,
        keep_aligned=keep_aligned,
    )
    return cell_force


@stress_to_cell_force.register_fake
def _stress_to_cell_force_fake(stress, cell, volume, keep_aligned=True) -> torch.Tensor:
    return stress.new_empty(stress.shape[0], 3, 3)
