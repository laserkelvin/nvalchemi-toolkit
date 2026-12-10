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

r"""Ewald reciprocal-space staged bindings.

Splits the monolithic ``nvalchemiops`` ``ewald_reciprocal_space`` into two
stages so distributed callers can insert a cross-rank reduction between them:

- :func:`ewald_compute_partial_structure_factors` — per-rank partial
  green-weighted structure factors
  :math:`\tilde{S}(k) = G(k)\,\sum_i q_i \exp(i\,\mathbf{k}\cdot\mathbf{r}_i)` and total
  charge :math:`Q = \sum_i q_i`. Registered as a ``torch.library.custom_op`` so
  the distributed layer can intercept it and run *owned-slice x fill x
  all-reduce* (each atom is owned by one rank, and :math:`G(k)` depends only on
  globally-replicated :math:`k^{2}, V, \alpha` so it is identical on every rank
  — the reduce commutes with the green weight).
- :func:`ewald_reciprocal_space_from_structure_factors` — per-atom reciprocal
  energy + optional forces / charge gradients / virial of the local atoms from
  the globally-reduced structure factors, with the self and background
  corrections taken from the reduced total charge.

Both stages call the staged CuTe reciprocal of ``nvalchemiops``
(``ewald_partial_structure_factors`` and
``ewald_reciprocal_from_structure_factors`` of
``nvalchemiops.torch.interactions.electrostatics.toolkit_api``), so they run on
CUDA devices that CuTe supports. With the structure factors of the whole
system, each atom's outputs match the monolithic call.
"""

from __future__ import annotations

import warnings
from typing import Any

import torch
from nvalchemiops.torch.interactions.electrostatics.toolkit_api import (
    InjectChargeGrad,
    ewald_partial_structure_factors,
    ewald_reciprocal_from_structure_factors,
)

__all__ = [
    "ewald_compute_partial_structure_factors",
    "ewald_reciprocal_space_from_structure_factors",
    "ewald_reciprocal_contribution",
]


def _normalize(
    cell: torch.Tensor, k_vectors: torch.Tensor, num_systems: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Coerce ``cell`` to ``(S, 3, 3)`` and ``k_vectors`` to ``(S, K, 3)``."""
    if cell.dim() == 2:
        cell = cell.reshape(1, 3, 3)
    if k_vectors.dim() == 2:
        k_vectors = k_vectors.reshape(1, -1, 3)
    if k_vectors.shape[0] == 1 and num_systems > 1:
        k_vectors = k_vectors.expand(num_systems, -1, 3).contiguous()
    return cell, k_vectors


# ======================================================================
# Stage 1 — partial green-weighted structure factors (autograd custom ops)
# ======================================================================
#
# Forward runs stage 1 of the nvalchemiops staged reciprocal; backward pulls
# dL/dS~(k) back to the positions and charges through the same call (its
# adjoint runs on the CuTe compute kernel). ``cell`` / ``k_vectors`` /
# ``alpha`` enter S~(k) only through the detached Green's function, so they
# get no gradient here.


def _fill(
    positions: torch.Tensor,
    charges: torch.Tensor,
    cell_3d: torch.Tensor,
    k_vectors_3d: torch.Tensor,
    alpha: torch.Tensor,
    batch_idx: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run stage 1 on the given atoms: ``(real_sf, imag_sf, total_charge)``, fp64."""
    max_atoms = None
    if batch_idx is not None and positions.shape[0] > 0:
        # Bound the atoms of one system, so the fill launches no idle blocks.
        counts = torch.bincount(batch_idx.to(torch.int64), minlength=cell_3d.shape[0])
        max_atoms = int(counts.max().item())
    return ewald_partial_structure_factors(
        positions,
        charges,
        cell_3d,
        k_vectors_3d,
        alpha,
        batch_idx,
        max_atoms_per_system=max_atoms,
    )


def _fill_vjp(
    needs_input_grad: tuple[bool, ...],
    cotangents: tuple[torch.Tensor | None, ...],
    positions: torch.Tensor,
    charges: torch.Tensor,
    cell_3d: torch.Tensor,
    k_vectors_3d: torch.Tensor,
    alpha: torch.Tensor,
    batch_idx: torch.Tensor | None,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Gradients of ``(positions, charges)`` for the cotangents of stage 1."""
    need_r, need_q = needs_input_grad[0], needs_input_grad[1]
    if not (need_r or need_q):
        return None, None
    with torch.enable_grad():
        pos = positions.detach().requires_grad_(need_r)
        chg = charges.detach().requires_grad_(need_q)
        outputs = _fill(pos, chg, cell_3d, k_vectors_3d, alpha, batch_idx)
        pairs = [(o, g) for o, g in zip(outputs, cotangents) if g is not None]
        if not pairs:
            return None, None
        wrt = [t for t, need in ((pos, need_r), (chg, need_q)) if need]
        grads = list(
            torch.autograd.grad(
                [o for o, _ in pairs],
                wrt,
                [g for _, g in pairs],
                allow_unused=True,
            )
        )
    grad_pos = grads.pop(0) if need_r else None
    grad_chg = grads.pop(0) if need_q else None
    return grad_pos, grad_chg


@torch.library.custom_op(
    "alchemiops::_ewald_compute_partial_structure_factors", mutates_args=()
)
def _ewald_compute_partial_structure_factors(
    positions: torch.Tensor,
    charges: torch.Tensor,
    cell: torch.Tensor,
    k_vectors: torch.Tensor,
    alpha: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Internal: single-system partial green-weighted structure factors."""
    cell_3d, k_vectors_3d = _normalize(cell, k_vectors, 1)
    return _fill(positions, charges, cell_3d, k_vectors_3d, alpha, None)


@_ewald_compute_partial_structure_factors.register_fake
def _fake_ewald_compute_partial_structure_factors(
    positions: torch.Tensor,
    charges: torch.Tensor,
    cell: torch.Tensor,
    k_vectors: torch.Tensor,
    alpha: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    num_k = k_vectors.shape[-2]
    return (
        positions.new_empty(num_k, dtype=torch.float64),
        positions.new_empty(num_k, dtype=torch.float64),
        positions.new_empty(1, dtype=torch.float64),
    )


def _setup_ctx_single(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
    ctx.save_for_backward(*inputs)


def _backward_single(
    ctx: Any, g_re: torch.Tensor, g_im: torch.Tensor, g_tot: torch.Tensor
) -> tuple[torch.Tensor | None, torch.Tensor | None, None, None, None]:
    positions, charges, cell, k_vectors, alpha = ctx.saved_tensors
    cell_3d, k_vectors_3d = _normalize(cell, k_vectors, 1)
    grad_pos, grad_chg = _fill_vjp(
        ctx.needs_input_grad,
        (g_re, g_im, g_tot),
        positions,
        charges,
        cell_3d,
        k_vectors_3d,
        alpha,
        None,
    )
    return grad_pos, grad_chg, None, None, None


_ewald_compute_partial_structure_factors.register_autograd(
    _backward_single, setup_context=_setup_ctx_single
)


@torch.library.custom_op(
    "alchemiops::_batch_ewald_compute_partial_structure_factors", mutates_args=()
)
def _batch_ewald_compute_partial_structure_factors(
    positions: torch.Tensor,
    charges: torch.Tensor,
    cell: torch.Tensor,
    k_vectors: torch.Tensor,
    alpha: torch.Tensor,
    batch_idx: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Internal: batched partial green-weighted structure factors."""
    cell_3d, k_vectors_3d = _normalize(cell, k_vectors, cell.shape[0])
    return _fill(positions, charges, cell_3d, k_vectors_3d, alpha, batch_idx)


@_batch_ewald_compute_partial_structure_factors.register_fake
def _fake_batch_ewald_compute_partial_structure_factors(
    positions: torch.Tensor,
    charges: torch.Tensor,
    cell: torch.Tensor,
    k_vectors: torch.Tensor,
    alpha: torch.Tensor,
    batch_idx: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    num_systems = cell.shape[0]
    num_k = k_vectors.shape[-2]
    return (
        positions.new_empty(num_systems, num_k, dtype=torch.float64),
        positions.new_empty(num_systems, num_k, dtype=torch.float64),
        positions.new_empty(num_systems, dtype=torch.float64),
    )


def _setup_ctx_batch(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
    ctx.save_for_backward(*inputs)


def _backward_batch(
    ctx: Any, g_re: torch.Tensor, g_im: torch.Tensor, g_tot: torch.Tensor
) -> tuple[torch.Tensor | None, torch.Tensor | None, None, None, None, None]:
    positions, charges, cell, k_vectors, alpha, batch_idx = ctx.saved_tensors
    cell_3d, k_vectors_3d = _normalize(cell, k_vectors, cell.shape[0])
    grad_pos, grad_chg = _fill_vjp(
        ctx.needs_input_grad,
        (g_re, g_im, g_tot),
        positions,
        charges,
        cell_3d,
        k_vectors_3d,
        alpha,
        batch_idx,
    )
    return grad_pos, grad_chg, None, None, None, None


_batch_ewald_compute_partial_structure_factors.register_autograd(
    _backward_batch, setup_context=_setup_ctx_batch
)


# ======================================================================
# Public staged API
# ======================================================================


def ewald_compute_partial_structure_factors(
    positions: torch.Tensor,
    charges: torch.Tensor,
    cell: torch.Tensor,
    k_vectors: torch.Tensor,
    alpha: torch.Tensor,
    batch_idx: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    r"""Compute per-rank partial green-weighted :math:`\tilde{S}(k)` and total charge.

    Runs stage 1 of the staged CuTe reciprocal of ``nvalchemiops`` over the
    given atoms and returns its per-rank partials; distributed callers
    all-reduce these across ranks before passing them to
    :func:`ewald_reciprocal_space_from_structure_factors`. The outputs are
    differentiable in ``positions`` and ``charges``.

    Returns ``(real_sf, imag_sf, total_charge)`` with shapes ``(K,)`` /
    ``(B, K)``, same, and ``(1,)`` / ``(B,)`` for single vs batched. Always
    ``float64``.
    """
    is_batch = batch_idx is not None
    if is_batch and k_vectors.dim() == 2:
        k_vectors = k_vectors.unsqueeze(0)
    elif not is_batch and k_vectors.dim() == 3 and k_vectors.shape[0] == 1:
        k_vectors = k_vectors.squeeze(0)

    if is_batch:
        return _batch_ewald_compute_partial_structure_factors(
            positions, charges, cell, k_vectors, alpha, batch_idx
        )
    return _ewald_compute_partial_structure_factors(
        positions, charges, cell, k_vectors, alpha
    )


def ewald_reciprocal_space_from_structure_factors(
    positions: torch.Tensor,
    charges: torch.Tensor,
    cell: torch.Tensor,
    k_vectors: torch.Tensor,
    alpha: torch.Tensor,
    real_sf: torch.Tensor,
    imag_sf: torch.Tensor,
    total_charge: torch.Tensor,
    batch_idx: torch.Tensor | None = None,
    compute_forces: bool = False,
    compute_charge_gradients: bool = False,
    compute_virial: bool = False,
    hybrid_forces: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, ...]:
    r"""Compute per-atom reciprocal-space quantities from pre-reduced :math:`\tilde{S}(k)`.

    Flags and return-tuple layout mirror the monolithic
    ``ewald_reciprocal_space`` — same ``(energies, [forces], [charge_grads],
    [virial])`` ordering — so callers can swap between the two without changing
    surrounding code. The only difference is that the structure factors + total
    charge are provided as inputs (from stage 1 or a cross-rank all-reduce).

    Runs stage 2 of the staged CuTe reciprocal of ``nvalchemiops``. Energies,
    forces, charge gradients and virial come from the globally-reduced
    :math:`\tilde{S}(k)`, and the self / background corrections use the
    external ``total_charge``. All outputs are direct values. When
    ``charges`` requires grad, the full :math:`\partial E/\partial q` is
    wired into the energy via ``InjectChargeGrad``; positions, cell and the
    structure factors get no gradient through this call. ``hybrid_forces``
    is kept for the signature of the monolithic call and does not change
    the outputs.
    """
    # Stage 2 runs raw kernels that read plain storage, so any ShardTensor
    # input must be localized to its owned+ghost block first — otherwise the
    # kernel reads a global-shaped extent off a local buffer. ``to_local`` is
    # a no-op on plain (single-GPU) tensors.
    from nvalchemi.distributed.helpers import to_local  # noqa: PLC0415

    positions = to_local(positions)
    charges = to_local(charges)
    cell = to_local(cell)
    k_vectors = to_local(k_vectors)
    alpha = to_local(alpha)
    real_sf = to_local(real_sf)
    imag_sf = to_local(imag_sf)
    total_charge = to_local(total_charge)
    batch_idx = to_local(batch_idx)

    is_batch = batch_idx is not None
    if is_batch and k_vectors.dim() == 2:
        k_vectors = k_vectors.unsqueeze(0)
    elif not is_batch and k_vectors.dim() == 3 and k_vectors.shape[0] == 1:
        k_vectors = k_vectors.squeeze(0)

    num_systems = cell.shape[0] if cell.dim() == 3 else 1
    cell_3d, k_vectors_3d = _normalize(cell, k_vectors, num_systems)
    inject = charges.requires_grad
    want_charge_grad = compute_charge_gradients or inject
    out = ewald_reciprocal_from_structure_factors(
        positions,
        charges,
        cell_3d,
        k_vectors_3d,
        alpha,
        real_sf,
        imag_sf,
        total_charge,
        batch_idx,
        compute_forces=compute_forces,
        compute_charge_gradients=want_charge_grad,
        compute_virial=compute_virial,
    )
    # (energies, [forces], [charge_grads], [virial]), in that order.
    out = [out] if isinstance(out, torch.Tensor) else list(out)
    energies = out[0]
    if inject:
        charge_grads = out[2 if compute_forces else 1]
        energies = InjectChargeGrad.apply(energies, charges, charge_grads, batch_idx)
    result = [energies]
    if compute_forces:
        result.append(out[1])
    if compute_charge_gradients:
        result.append(out[2 if compute_forces else 1])
    if compute_virial:
        result.append(out[-1])
    return result[0] if len(result) == 1 else tuple(result)


# ======================================================================
# Reciprocal-contribution dispatcher (backend selection, incl. DD)
# ======================================================================


def _owned_charge_mask(charges: torch.Tensor, n_owned: Any) -> torch.Tensor:
    """Zero ghost/dead rows (>= n_owned) of a charge vector via a fixed-shape
    mask rather than a ``[:n_owned]`` slice, keeping the shape stable under
    compile. ``n_owned`` may be a runtime tensor (compiled) or a Python int."""
    rowidx = torch.arange(charges.shape[0], device=charges.device)
    return charges * (rowidx < n_owned).to(charges.dtype)


def _reciprocal_torch_local(
    positions: torch.Tensor,
    charges: torch.Tensor,
    cell: torch.Tensor,
    k_vectors: torch.Tensor,
    alpha: torch.Tensor,
    batch_idx: torch.Tensor | None,
) -> torch.Tensor:
    """Single-process autograd-native reciprocal per-atom energy.

    The staged structure-factor form, differentiable in positions, charges **and**
    the cell. The monolithic kernel reaches the cell only through a detached
    Green's function, so a virial taken by strain-autograd through it is
    incomplete; this path carries that dependence.

    Parameters
    ----------
    positions, charges, cell, k_vectors, alpha : torch.Tensor
        Standard reciprocal-space inputs.
    batch_idx : torch.Tensor | None
        Per-atom system index, or ``None`` for a single system.

    Returns
    -------
    torch.Tensor
        Per-atom reciprocal energy.
    """
    from nvalchemi.models._ops.electrostatics.ewald_recip_torch import (  # noqa: PLC0415
        ewald_energy_from_structure_factors,
        ewald_partial_structure_factors,
    )

    real_sf, imag_sf, total_charge = ewald_partial_structure_factors(
        positions, charges, cell, k_vectors, alpha, batch_idx=batch_idx
    )
    return ewald_energy_from_structure_factors(
        positions,
        charges,
        cell,
        k_vectors,
        alpha,
        real_sf,
        imag_sf,
        total_charge,
        batch_idx=batch_idx,
    )


def _reciprocal_torch_dd(
    positions: torch.Tensor,
    charges: torch.Tensor,
    cell: torch.Tensor,
    k_vectors: torch.Tensor,
    alpha: torch.Tensor,
    batch_idx: torch.Tensor | None,
    ctx: Any,
) -> torch.Tensor:
    r"""Autograd-native reciprocal per-atom energy for the compiled DD path.

    Owned-only partial green-weighted :math:`\tilde{S}(k)` -> cross-rank all-reduce -> per-atom
    energy from the global :math:`\tilde{S}`. Pure Torch so it is compile-traceable and autograd
    yields the exact force.
    """
    from nvalchemi.distributed._core.compile_routing import (  # noqa: PLC0415
        get_compile_routing,
    )
    from nvalchemi.distributed._core.gather_primitives import (  # noqa: PLC0415
        distributed_all_reduce,
    )
    from nvalchemi.models._ops.electrostatics.ewald_recip_torch import (  # noqa: PLC0415
        ewald_energy_from_structure_factors,
        ewald_partial_structure_factors,
    )

    config = ctx.halo_config
    routing = get_compile_routing()
    n_owned = routing[3] if routing is not None else int(ctx.halo_meta.n_owned)
    owned_charges = _owned_charge_mask(charges, n_owned)
    real_sf, imag_sf, total_charge = ewald_partial_structure_factors(
        positions, owned_charges, cell, k_vectors, alpha, batch_idx=batch_idx
    )
    real_sf = distributed_all_reduce(real_sf, config)
    imag_sf = distributed_all_reduce(imag_sf, config)
    total_charge = distributed_all_reduce(total_charge, config)
    return ewald_energy_from_structure_factors(
        positions,
        charges,
        cell,
        k_vectors,
        alpha,
        real_sf,
        imag_sf,
        total_charge,
        batch_idx=batch_idx,
    )


def ewald_reciprocal_contribution(
    positions: torch.Tensor,
    charges: torch.Tensor,
    cell: torch.Tensor,
    k_vectors: torch.Tensor,
    alpha: torch.Tensor,
    batch_idx: torch.Tensor,
    num_systems: int,
    compute_forces: bool,
    compute_virial: bool,
    hybrid_forces: bool,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    r"""Per-atom reciprocal energy (+ kernel forces/virial), backend chosen here.

    The kernel reciprocal writes its forces directly and is not differentiable, so
    an energy-only forward (forces wanted via autograd) needs a differentiable
    reciprocal instead. Picks, transparently to the caller:

    * energy-only under domain decomposition -> Torch staged :math:`\tilde{S}` (compile-safe,
      cross-rank all-reduced);
    * energy-only single-GPU with a grad-bearing cell -> the staged
      ``_reciprocal_torch_local`` (the only form differentiable in the cell);
    * energy-only single-GPU otherwise -> the monolithic ``ewald_reciprocal_space``;
    * forces/virial requested, single process -> the monolithic
      ``ewald_reciprocal_space`` with its direct forces / virial (CuTe on CUDA);
    * forces/virial requested under domain decomposition -> the staged CuTe
      structure factors (the spec's halo handlers reduce :math:`\tilde{S}` across
      ranks).

    The CuTe reciprocal kernels take the batched path only, so the eager
    monolithic calls pass the batch index also for a single system.

    Returns ``(e_recip, f_recip|None, v_recip|None)``.
    """
    from nvalchemi.distributed._core.context import current_dd_context  # noqa: PLC0415

    # Single-system batches pass batch_idx=None to the differentiable paths to
    # avoid a data-dependent ``nonzero`` (a graph break under compile).
    bidx = batch_idx if num_systems > 1 else None
    # The kernel reciprocal only attaches dE/dq under ``hybrid_forces``; without it
    # the energy must come from a backend that is differentiable in the charges.
    autograd_recip = not hybrid_forces or (not compute_forces and not compute_virial)
    ctx = current_dd_context()
    dd_active = ctx is not None and getattr(ctx, "is_distributed", False)

    if autograd_recip and ctx is not None and getattr(ctx, "is_halo", False):
        return (
            _reciprocal_torch_dd(positions, charges, cell, k_vectors, alpha, bidx, ctx),
            None,
            None,
        )
    if autograd_recip and cell.requires_grad:
        # A live cell means the caller differentiates w.r.t. it (a strain-autograd
        # virial); only the staged form carries that dependence.
        return (
            _reciprocal_torch_local(positions, charges, cell, k_vectors, alpha, bidx),
            None,
            None,
        )
    if autograd_recip or not dd_active:
        from nvalchemiops.torch.interactions.electrostatics.ewald import (  # noqa: PLC0415
            ewald_reciprocal_space,
        )

        # A traced call keeps batch_idx=None for one system (see above); an
        # eager one passes it, so the call can run the CuTe kernels.
        recip_idx = bidx if torch.compiler.is_compiling() else batch_idx
    if autograd_recip:
        e_recip = ewald_reciprocal_space(
            positions,
            charges,
            cell,
            k_vectors,
            alpha,
            batch_idx=recip_idx,
            compute_forces=False,
            hybrid_forces=False,
        )
        return e_recip, None, None
    if not dd_active:
        # Single process: the monolithic call computes the direct forces /
        # virial (hybrid_forces is set here). Only a domain-decomposed forward
        # needs the staged structure factors, which its halo handlers reduce
        # across ranks.
        with warnings.catch_warnings():
            # The monolithic direct outputs are deprecated in nvalchemiops in
            # favour of autograd; EwaldModelWrapper(hybrid_forces=True) asks
            # for them on purpose.
            warnings.simplefilter("ignore", DeprecationWarning)
            recip = ewald_reciprocal_space(
                positions=positions,
                charges=charges,
                cell=cell,
                k_vectors=k_vectors,
                alpha=alpha,
                batch_idx=recip_idx,
                compute_forces=compute_forces,
                compute_virial=compute_virial,
                hybrid_forces=hybrid_forces,
            )
        # (energies, [forces], [virial]), in that order.
        recip = (recip,) if isinstance(recip, torch.Tensor) else tuple(recip)
        f = recip[1] if compute_forces and len(recip) > 1 else None
        idx = 2 if compute_forces else 1
        v = recip[idx] if compute_virial and len(recip) > idx else None
        return recip[0], f, v

    real_sf, imag_sf, total_charge = ewald_compute_partial_structure_factors(
        positions, charges, cell, k_vectors, alpha, batch_idx=batch_idx
    )
    recip = ewald_reciprocal_space_from_structure_factors(
        positions,
        charges,
        cell,
        k_vectors,
        alpha,
        real_sf,
        imag_sf,
        total_charge,
        batch_idx=batch_idx,
        compute_forces=compute_forces,
        compute_virial=compute_virial,
        hybrid_forces=hybrid_forces,
    )
    if isinstance(recip, torch.Tensor):
        return recip, None, None
    recip = list(recip)
    f = recip[1] if compute_forces else None
    v = recip[-1] if compute_virial else None
    return recip[0], f, v
