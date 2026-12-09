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
"""CUDA parity of the dynamics custom ops against the Warp kernels.

The ops of ``nvalchemi.dynamics._ops`` and the hook helpers call the
``nvalchemiops.torch.dynamics`` bindings under the default backend, which
runs CuTe on CUDA when the CuTe extra is installed. Each test runs one op on
CUDA and the same binding with ``backend="warp"`` on copies of the inputs,
and compares the results. ``test_ops.py`` covers the same ops on CPU, where
both sides run Warp.

When ``cutlass`` is importable and the GPU is sm_80 or newer, the tests also
check that the op resolved to CuTe, through the resolve observers of
``nvalchemiops``.
"""

from __future__ import annotations

import importlib.util
import warnings

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA parity needs a GPU"
)

pytest.importorskip("nvalchemiops.torch.dynamics.utils")

from nvalchemiops.torch.dynamics import integrators as ops_int  # noqa: E402
from nvalchemiops.torch.dynamics import thermostats as ops_thermo  # noqa: E402
from nvalchemiops.torch.dynamics import utils as ops_utils  # noqa: E402

SIZES = (5, 7, 4)


def _expect_cute() -> bool:
    if importlib.util.find_spec("cutlass") is None:
        return False
    return torch.cuda.get_device_capability() >= (8, 0)


@pytest.fixture
def resolved():
    """Record ``(op, resolved)`` of every backend resolution in the test."""
    backend = pytest.importorskip("nvalchemiops._internal.backend")
    seen: list[tuple[str, str]] = []

    def observer(op: str, requested: str, result: str) -> None:
        seen.append((op, result))

    backend.RESOLVE_OBSERVERS.append(observer)
    yield seen
    backend.RESOLVE_OBSERVERS.remove(observer)


def _check_cute(seen: list[tuple[str, str]]) -> None:
    """Every default-backend resolution in ``seen`` ran CuTe (if CuTe can run)."""
    if not _expect_cute():
        return
    assert seen, "no nvalchemiops backend resolution was observed"
    assert all(r == "cute" for _, r in seen), seen


def _tol(dtype: torch.dtype) -> dict:
    if dtype == torch.float32:
        return {"rtol": 1e-4, "atol": 1e-5}
    return {"rtol": 1e-10, "atol": 1e-12}


def _warp(fn, *args, **kwargs):
    with warnings.catch_warnings():
        # The binding warns on an explicit backend= with a FutureWarning.
        warnings.simplefilter("ignore", DeprecationWarning)
        warnings.simplefilter("ignore", FutureWarning)
        return fn(*args, backend="warp", **kwargs)


def _state(dtype: torch.dtype, seed: int = 0) -> dict:
    gen = torch.Generator().manual_seed(seed)
    n = sum(SIZES)
    m = len(SIZES)
    dev = torch.device("cuda")

    def rnd(*shape, scale=1.0):
        return (scale * torch.randn(*shape, generator=gen, dtype=torch.float64)).to(
            device=dev, dtype=dtype
        )

    batch_idx = torch.cat(
        [torch.full((s,), i, dtype=torch.int32) for i, s in enumerate(SIZES)]
    ).to(dev)
    return {
        "positions": rnd(n, 3, scale=3.0),
        "velocities": rnd(n, 3, scale=0.05),
        "forces": rnd(n, 3, scale=0.5),
        "masses": (1.0 + torch.rand(n, generator=gen, dtype=torch.float64)).to(
            device=dev, dtype=dtype
        ),
        "dt": torch.tensor([0.5, 1.0, 0.75], dtype=dtype, device=dev),
        "kT": torch.tensor([0.025, 0.03, 0.02], dtype=dtype, device=dev),
        "friction": torch.tensor([0.01, 0.02, 0.05], dtype=dtype, device=dev),
        "batch_idx": batch_idx,
        "num_systems": m,
        "counts": torch.tensor(SIZES, dtype=torch.int32, device=dev),
    }


def _clone(state: dict) -> dict:
    return {
        k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in state.items()
    }


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
class TestIntegratorOps:
    """Velocity Verlet and Langevin."""

    def test_vv_position_update(self, dtype, resolved):
        """``vv_position_update`` matches Warp."""
        from nvalchemi.dynamics._ops.velocity_verlet import vv_position_update

        s = _state(dtype)
        r = _clone(s)
        vv_position_update(
            s["positions"],
            s["velocities"],
            s["forces"],
            s["masses"],
            s["dt"],
            s["batch_idx"],
        )
        _check_cute(resolved)
        _warp(
            ops_int.velocity_verlet_position_update,
            r["positions"], r["velocities"], r["forces"], r["masses"], r["dt"],
            r["batch_idx"],
        )  # fmt: skip
        torch.testing.assert_close(s["positions"], r["positions"], **_tol(dtype))
        torch.testing.assert_close(s["velocities"], r["velocities"], **_tol(dtype))

    def test_vv_velocity_finalize(self, dtype, resolved):
        """``vv_velocity_finalize`` matches Warp."""
        from nvalchemi.dynamics._ops.velocity_verlet import vv_velocity_finalize

        s = _state(dtype)
        r = _clone(s)
        vv_velocity_finalize(
            s["velocities"], s["forces"], s["masses"], s["dt"], s["batch_idx"]
        )
        _check_cute(resolved)
        _warp(
            ops_int.velocity_verlet_velocity_finalize,
            r["velocities"], r["forces"], r["masses"], r["dt"], r["batch_idx"],
        )  # fmt: skip
        torch.testing.assert_close(s["velocities"], r["velocities"], **_tol(dtype))

    def test_langevin_half_step(self, dtype, resolved):
        """``langevin_half_step`` draws the Warp noise for the same seed."""
        from nvalchemi.dynamics._ops.langevin import langevin_half_step

        s = _state(dtype)
        r = _clone(s)
        langevin_half_step(
            s["positions"], s["velocities"], s["forces"], s["masses"], s["dt"],
            s["kT"], s["friction"], 1234, s["batch_idx"],
        )  # fmt: skip
        _check_cute(resolved)
        _warp(
            ops_int.langevin_baoab_half_step,
            r["positions"], r["velocities"], r["forces"], r["masses"], r["dt"],
            r["kT"], r["friction"], 1234, r["batch_idx"],
        )  # fmt: skip
        torch.testing.assert_close(s["positions"], r["positions"], **_tol(dtype))
        torch.testing.assert_close(s["velocities"], r["velocities"], **_tol(dtype))

    def test_langevin_finalize(self, dtype, resolved):
        """``langevin_finalize`` matches Warp."""
        from nvalchemi.dynamics._ops.langevin import langevin_finalize

        s = _state(dtype)
        r = _clone(s)
        langevin_finalize(
            s["velocities"], s["forces"], s["masses"], s["dt"], s["batch_idx"]
        )
        _check_cute(resolved)
        _warp(
            ops_int.langevin_baoab_finalize,
            r["velocities"], r["forces"], r["masses"], r["dt"], r["batch_idx"],
        )  # fmt: skip
        torch.testing.assert_close(s["velocities"], r["velocities"], **_tol(dtype))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
class TestNoseHooverOps:
    """Nose-Hoover chain pieces."""

    CHAIN = 3

    def _chain(self, s: dict):
        from nvalchemi.dynamics._ops.nose_hoover import nhc_compute_masses

        tau = torch.full_like(s["kT"], 10.0)
        q = nhc_compute_masses(s["kT"], tau, s["masses"], s["batch_idx"], self.CHAIN)
        m = s["num_systems"]
        eta = torch.zeros(m, self.CHAIN, dtype=s["dt"].dtype, device="cuda")
        eta_dot = 0.01 * torch.ones_like(eta)
        return q, eta, eta_dot, tau

    def test_compute_masses(self, dtype, resolved):
        """``nhc_compute_masses`` matches Warp."""
        s = _state(dtype)
        q, _, _, tau = self._chain(s)
        _check_cute(resolved)
        ref = torch.zeros_like(q)
        _warp(
            ops_thermo.nhc_compute_masses,
            s["counts"] * 3,
            s["kT"],
            tau,
            self.CHAIN,
            ref,
        )
        torch.testing.assert_close(q, ref, **_tol(dtype))

    @pytest.mark.parametrize("compute_ke", [True, False])
    def test_chain_update(self, dtype, compute_ke, resolved):
        """``nhc_chain_update`` matches Warp, also with a caller ``ke2``."""
        from nvalchemi.dynamics._ops.nose_hoover import nhc_chain_update

        s = _state(dtype)
        q, eta, eta_dot, _ = self._chain(s)
        resolved.clear()
        m = s["num_systems"]
        ndof = s["counts"] * 3
        ke2 = torch.zeros(m, dtype=dtype, device="cuda").index_add_(
            0,
            s["batch_idx"].long(),
            s["masses"] * (s["velocities"] ** 2).sum(-1),
        )
        r = _clone(s)
        r_eta, r_eta_dot = eta.clone(), eta_dot.clone()
        scratch = [torch.zeros(m, dtype=dtype, device="cuda") for _ in range(3)]
        nhc_chain_update(
            s["velocities"], s["masses"], eta, eta_dot, q, s["kT"], s["dt"], ndof,
            ke2.clone(), *scratch, s["batch_idx"], compute_ke=compute_ke,
        )  # fmt: skip
        _check_cute(resolved)
        _warp(
            ops_thermo.nhc_thermostat_chain_update,
            r["velocities"], r["masses"], r_eta, r_eta_dot, q, r["kT"], r["dt"],
            ndof.to(dtype), r["batch_idx"], ke2=ke2.clone(), compute_ke=compute_ke,
        )  # fmt: skip
        torch.testing.assert_close(s["velocities"], r["velocities"], **_tol(dtype))
        torch.testing.assert_close(eta, r_eta, **_tol(dtype))
        torch.testing.assert_close(eta_dot, r_eta_dot, **_tol(dtype))

    def test_velocity_half_step_and_position_update(self, dtype, resolved):
        """The NHC kick and drift match Warp."""
        from nvalchemi.dynamics._ops.nose_hoover import (
            nhc_position_update,
            nhc_velocity_half_step,
        )

        s = _state(dtype)
        r = _clone(s)
        nhc_velocity_half_step(
            s["velocities"], s["forces"], s["masses"], s["dt"], s["batch_idx"]
        )
        nhc_position_update(s["positions"], s["velocities"], s["dt"], s["batch_idx"])
        _check_cute(resolved)
        _warp(
            ops_thermo.nhc_velocity_half_step,
            r["velocities"], r["forces"], r["masses"], r["dt"], r["batch_idx"],
        )  # fmt: skip
        _warp(
            ops_thermo.nhc_position_update,
            r["positions"], r["velocities"], r["dt"], r["batch_idx"],
        )  # fmt: skip
        torch.testing.assert_close(s["velocities"], r["velocities"], **_tol(dtype))
        torch.testing.assert_close(s["positions"], r["positions"], **_tol(dtype))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
class TestThermostatUtilOps:
    """Kinetic energy, temperature, centre-of-mass removal and rescaling."""

    def test_compute_kinetic_energy_and_temperature(self, dtype, resolved):
        """Kinetic energy and temperature match Warp."""
        from nvalchemi.dynamics._ops.thermostat_utils import (
            compute_kinetic_energy,
            compute_temperature,
        )

        s = _state(dtype)
        ke = compute_kinetic_energy(
            s["velocities"], s["masses"], s["batch_idx"], s["num_systems"]
        )
        temp = compute_temperature(ke, s["counts"])
        _check_cute(resolved)
        ref_ke = torch.zeros_like(ke)
        _warp(
            ops_utils.compute_kinetic_energy,
            s["velocities"], s["masses"], ref_ke, s["batch_idx"],
        )  # fmt: skip
        ref_t = torch.zeros_like(ke)
        _warp(ops_utils.compute_temperature, ref_ke, ref_t, s["counts"])
        torch.testing.assert_close(ke, ref_ke, **_tol(dtype))
        torch.testing.assert_close(temp, ref_t, **_tol(dtype))

    def test_remove_com_motion(self, dtype, resolved):
        """Centre-of-mass removal matches Warp and zeroes the momentum."""
        from nvalchemi.dynamics._ops.thermostat_utils import remove_com_motion

        s = _state(dtype)
        r = _clone(s)
        remove_com_motion(
            s["velocities"], s["masses"], s["batch_idx"], s["num_systems"]
        )
        _check_cute(resolved)
        m = s["num_systems"]
        _warp(
            ops_utils.remove_com_motion,
            r["velocities"], r["masses"],
            torch.zeros(m, 3, dtype=dtype, device="cuda"),
            torch.zeros(m, dtype=dtype, device="cuda"),
            torch.zeros(m, 3, dtype=dtype, device="cuda"),
            r["batch_idx"],
        )  # fmt: skip
        torch.testing.assert_close(s["velocities"], r["velocities"], **_tol(dtype))
        momentum = torch.zeros(m, 3, dtype=dtype, device="cuda").index_add_(
            0, s["batch_idx"].long(), s["masses"][:, None] * s["velocities"]
        )
        assert float(momentum.abs().max()) < (1e-5 if dtype == torch.float32 else 1e-12)

    def test_velocity_rescale(self, dtype, resolved):
        """Per-system rescaling matches Warp."""
        from nvalchemi.dynamics._ops.thermostat_utils import velocity_rescale

        s = _state(dtype)
        r = _clone(s)
        scale = torch.tensor([0.9, 1.1, 1.0], dtype=dtype, device="cuda")
        velocity_rescale(s["velocities"], scale, s["batch_idx"])
        _check_cute(resolved)
        _warp(ops_thermo.velocity_rescale, r["velocities"], scale, r["batch_idx"])
        torch.testing.assert_close(s["velocities"], r["velocities"], **_tol(dtype))

    def test_initialize_velocities_runs_on_cuda(self, dtype):
        """Velocity initialization (Warp inside the binding) gives the target T."""
        from nvalchemi.dynamics._ops.thermostat_utils import initialize_velocities
        from nvalchemi.dynamics._units import KB_EV

        s = _state(dtype)
        temperature = torch.tensor([300.0, 150.0, 600.0], dtype=dtype, device="cuda")
        initialize_velocities(
            s["velocities"], s["masses"], temperature, s["batch_idx"], random_seed=3
        )
        ke = torch.zeros(s["num_systems"], dtype=dtype, device="cuda").index_add_(
            0,
            s["batch_idx"].long(),
            0.5 * s["masses"] * (s["velocities"] ** 2).sum(-1),
        )
        measured = 2.0 * ke / (3.0 * s["counts"].to(dtype) * KB_EV)
        torch.testing.assert_close(measured, temperature, rtol=1e-3, atol=1e-2)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
class TestCellAndHookOps:
    """Cell alignment, the periodic wrap and the hook reductions."""

    def _cells(self, dtype):
        gen = torch.Generator().manual_seed(5)
        base = torch.eye(3, dtype=torch.float64) * 8.0
        tilt = 0.8 * torch.rand(len(SIZES), 3, 3, generator=gen, dtype=torch.float64)
        return (base + tilt).to(device="cuda", dtype=dtype)

    def test_align_cell(self, dtype, resolved):
        """``align_cell`` gives the Warp cell, rotation and positions."""
        from nvalchemi.dynamics._ops.cell_align import align_cell

        s = _state(dtype)
        cell = self._cells(dtype)
        positions, ref_positions = s["positions"], s["positions"].clone()
        ref_cell = cell.clone()
        transform = align_cell(positions, cell, s["batch_idx"])
        _check_cute(resolved)
        ref_t = torch.eye(3, dtype=dtype, device="cuda").repeat(len(SIZES), 1, 1)
        _warp(ops_utils.align_cell, ref_positions, ref_cell, ref_t, s["batch_idx"])
        torch.testing.assert_close(cell, ref_cell, **_tol(dtype))
        torch.testing.assert_close(transform, ref_t, **_tol(dtype))
        torch.testing.assert_close(positions, ref_positions, **_tol(dtype))
        assert float(torch.triu(cell, 1).abs().max()) < 1e-5

    def test_wrap_positions_into_cell(self, dtype, resolved):
        """The periodic hook wrap matches the Warp wrap."""
        from nvalchemi.hooks.periodic import wrap_positions_into_cell

        s = _state(dtype)
        cell = self._cells(dtype)
        pbc = torch.ones(len(SIZES), 3, dtype=torch.bool, device="cuda")
        positions = s["positions"] * 4.0
        ref = positions.clone()
        wrap_positions_into_cell(positions, cell, pbc, s["batch_idx"])
        _check_cute(resolved)
        cell_t = cell.transpose(-2, -1).contiguous()
        inv = torch.zeros_like(cell_t)
        _warp(ops_utils.compute_cell_inverse, cell_t, inv)
        _warp(ops_utils.wrap_positions_to_cell, ref, cell_t, inv, s["batch_idx"])
        torch.testing.assert_close(positions, ref, **_tol(dtype))

    def test_hook_kinetic_energy(self, dtype, resolved):
        """``kinetic_energy_per_graph`` matches the Warp kinetic energy."""
        from nvalchemi.dynamics.hooks._utils import kinetic_energy_per_graph

        s = _state(dtype)
        ke = kinetic_energy_per_graph(
            s["velocities"],
            s["masses"][:, None],
            s["batch_idx"].long(),
            s["num_systems"],
        )
        _check_cute(resolved)
        ref = torch.zeros(s["num_systems"], dtype=dtype, device="cuda")
        _warp(
            ops_utils.compute_kinetic_energy,
            s["velocities"], s["masses"], ref, s["batch_idx"],
        )  # fmt: skip
        torch.testing.assert_close(ke.squeeze(-1), ref, **_tol(dtype))

    @pytest.mark.parametrize("reduce", ["sum", "amax", "amin", "mean"])
    def test_hook_segment_reductions(self, dtype, reduce, resolved):
        """``scatter_reduce_per_graph`` matches ``torch.scatter_reduce``."""
        from nvalchemi.dynamics.hooks._utils import scatter_reduce_per_graph

        s = _state(dtype)
        values = s["velocities"].norm(dim=-1)
        idx = s["batch_idx"].long()
        out = scatter_reduce_per_graph(values, idx, s["num_systems"], reduce=reduce)
        _check_cute(resolved)
        ref = torch.zeros(s["num_systems"], dtype=dtype, device="cuda").scatter_reduce(
            0, idx, values, reduce=reduce, include_self=False
        )
        torch.testing.assert_close(out, ref, **_tol(dtype))


MODES = ("isotropic", "anisotropic", "triclinic")


def _target_pressures(mode: str, dtype: torch.dtype) -> torch.Tensor:
    """Target pressures of the three shapes that pick the barostat mode."""
    m = len(SIZES)
    iso = torch.tensor([1.0e-4, 2.0e-4, 5.0e-5], dtype=torch.float64)
    if mode == "isotropic":
        out = iso
    elif mode == "anisotropic":
        out = iso[:, None] * torch.tensor([1.0, 0.5, 2.0], dtype=torch.float64)
    else:
        sym = torch.tensor(
            [[1.0, 0.1, -0.2], [0.1, 0.5, 0.3], [-0.2, 0.3, 2.0]],
            dtype=torch.float64,
        )
        out = iso[:, None, None] * sym.expand(m, 3, 3)
    return out.to(device="cuda", dtype=dtype).contiguous()


def _barostat_state(dtype: torch.dtype, seed: int = 1) -> dict:
    """Per-system barostat inputs for three systems on CUDA."""
    s = _state(dtype, seed)
    gen = torch.Generator().manual_seed(seed + 100)
    m = s["num_systems"]

    def rnd(*shape, scale=1.0):
        return (scale * torch.randn(*shape, generator=gen, dtype=torch.float64)).to(
            device="cuda", dtype=dtype
        )

    cell = torch.diag_embed(
        torch.tensor([[10.0, 11.0, 12.0]] * m, dtype=torch.float64)
    ) + torch.tril(0.3 * torch.rand(m, 3, 3, generator=gen, dtype=torch.float64), -1)
    cell = cell.to(device="cuda", dtype=dtype)
    s.update(
        cell=cell,
        volumes=torch.linalg.det(cell).abs(),
        cell_velocity=rnd(m, 3, 3, scale=1.0e-4),
        pressure_tensor=rnd(m, 9, scale=1.0e-3),
        virial=rnd(m, 3, 3, scale=0.1),
        W=torch.tensor([120.0, 80.0, 150.0], dtype=dtype, device="cuda"),
        ke=torch.tensor([0.10, 0.20, 0.05], dtype=dtype, device="cuda"),
        eta=rnd(m, 3, scale=0.01),
        eta_dot=rnd(m, 3, scale=0.01),
        Q=(50.0 + torch.rand(m, 3, generator=gen, dtype=torch.float64)).to(
            device="cuda", dtype=dtype
        ),
        stress=rnd(m, 3, 3, scale=1.0e-3),
    )
    return s


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
class TestNptNphOps:
    """NPT and NPH pieces against the bindings on Warp, in all three modes.

    Isotropic calls run CuTe. The binding keeps the anisotropic and triclinic
    barostat and velocity steps on Warp (P1), so those calls check parity
    only.
    """

    def test_compute_kinetic_tensor(self, dtype, resolved):
        """``compute_kinetic_tensor`` matches Warp."""
        from nvalchemi.dynamics._ops.npt_nph import compute_kinetic_tensor

        s = _barostat_state(dtype)
        out = torch.zeros(s["num_systems"], 9, dtype=dtype, device="cuda")
        compute_kinetic_tensor(s["velocities"], s["masses"], out, s["batch_idx"])
        _check_cute(resolved)
        ref = torch.zeros_like(out)
        _warp(
            ops_thermo.compute_kinetic_tensor,
            s["velocities"], s["masses"], ref, s["batch_idx"],
        )  # fmt: skip
        torch.testing.assert_close(out, ref, **_tol(dtype))

    @pytest.mark.parametrize("compute_kinetic", [True, False])
    def test_compute_pressure_and_scalar_pressure(
        self, dtype, compute_kinetic, resolved
    ):
        """Pressure tensor (both kinetic seams) and scalar pressure match Warp."""
        from nvalchemi.dynamics._ops.npt_nph import (
            compute_pressure_tensor,
            compute_scalar_pressure,
        )

        s = _barostat_state(dtype)
        m = s["num_systems"]
        kin = torch.rand(m, 9, dtype=dtype, device="cuda") * 1.0e-2
        kin_ref = kin.clone()
        scratch = torch.zeros(m, 9, dtype=dtype, device="cuda")
        p = compute_pressure_tensor(
            s["velocities"], s["masses"], s["virial"], s["cell"], kin, scratch,
            s["volumes"].clone(), s["batch_idx"], compute_kinetic=compute_kinetic,
        )  # fmt: skip
        scalar = torch.zeros(m, dtype=dtype, device="cuda")
        compute_scalar_pressure(p, scalar)
        _check_cute(resolved)
        ref = torch.zeros(m, 9, dtype=dtype, device="cuda")
        _warp(
            ops_thermo.compute_pressure_tensor,
            s["velocities"], s["masses"], s["virial"].reshape(m, 9).contiguous(),
            s["cell"], kin_ref, ref, s["volumes"].clone(), s["batch_idx"],
            compute_kinetic=compute_kinetic,
        )  # fmt: skip
        ref_scalar = torch.zeros_like(scalar)
        _warp(ops_thermo.compute_scalar_pressure, ref, ref_scalar)
        torch.testing.assert_close(p, ref, **_tol(dtype))
        torch.testing.assert_close(scalar, ref_scalar, **_tol(dtype))
        assert p.data_ptr() != scratch.data_ptr()

    def test_compute_barostat_mass(self, dtype, resolved):
        """``compute_barostat_mass`` matches Warp."""
        from nvalchemi.dynamics._ops.npt_nph import compute_barostat_mass

        s = _barostat_state(dtype)
        tau = torch.tensor([100.0, 200.0, 50.0], dtype=dtype, device="cuda")
        out = torch.zeros(s["num_systems"], dtype=dtype, device="cuda")
        compute_barostat_mass(s["kT"], tau, s["counts"], out)
        _check_cute(resolved)
        ref = torch.zeros_like(out)
        _warp(ops_thermo.compute_barostat_mass, s["kT"], tau, s["counts"], ref)
        torch.testing.assert_close(out, ref, **_tol(dtype))

    def test_npt_thermostat_half_step(self, dtype, resolved):
        """The NPT chain half step matches Warp."""
        from nvalchemi.dynamics._ops.npt_nph import npt_thermostat_half_step

        s = _barostat_state(dtype)
        eta, eta_dot = s["eta"].clone(), s["eta_dot"].clone()
        npt_thermostat_half_step(
            eta, eta_dot, s["ke"], s["kT"], s["Q"], s["counts"], 3, s["dt"]
        )
        _check_cute(resolved)
        ref_eta, ref_eta_dot = s["eta"].clone(), s["eta_dot"].clone()
        _warp(
            ops_thermo.npt_thermostat_half_step,
            ref_eta, ref_eta_dot, s["ke"], s["kT"], s["Q"], s["counts"], 3, s["dt"],
        )  # fmt: skip
        torch.testing.assert_close(eta, ref_eta, **_tol(dtype))
        torch.testing.assert_close(eta_dot, ref_eta_dot, **_tol(dtype))

    @pytest.mark.parametrize("mode", MODES)
    @pytest.mark.parametrize("ensemble", ["npt", "nph"])
    def test_barostat_half_step(self, dtype, mode, ensemble, resolved):
        """Both barostat half steps match Warp for every target shape."""
        from nvalchemi.dynamics._ops import npt_nph

        op = getattr(npt_nph, f"{ensemble}_barostat_half_step")
        ref_op = getattr(ops_thermo, f"{ensemble}_barostat_half_step")
        s = _barostat_state(dtype)
        target = _target_pressures(mode, dtype)
        cv = s["cell_velocity"].clone()
        op(
            cv, s["pressure_tensor"], target, s["volumes"], s["W"], s["ke"],
            s["counts"], s["dt"],
        )  # fmt: skip
        if mode == "isotropic":
            _check_cute(resolved)
        ref = s["cell_velocity"].clone()
        _warp(
            ref_op, ref, s["pressure_tensor"], target, s["volumes"], s["W"], s["ke"],
            s["counts"], s["dt"],
        )  # fmt: skip
        torch.testing.assert_close(cv, ref, **_tol(dtype))
        assert not torch.equal(cv, s["cell_velocity"])

    @pytest.mark.parametrize("mode", MODES)
    @pytest.mark.parametrize("ensemble", ["npt", "nph"])
    def test_velocity_half_step(self, dtype, mode, ensemble, resolved):
        """Both velocity half steps match Warp in every pressure mode."""
        from nvalchemi.dynamics._ops import npt_nph

        s = _barostat_state(dtype)
        v = s["velocities"].clone()
        cells_inv = torch.linalg.inv(s["cell"])
        common = (s["counts"], s["dt"], s["batch_idx"], cells_inv)
        if ensemble == "npt":
            npt_nph.npt_velocity_half_step(
                v, s["masses"], s["forces"], s["cell_velocity"], s["volumes"],
                s["eta_dot"], *common, mode,
            )  # fmt: skip
        else:
            npt_nph.nph_velocity_half_step(
                v, s["masses"], s["forces"], s["cell_velocity"], s["volumes"],
                *common, mode,
            )  # fmt: skip
        if mode == "isotropic":
            _check_cute(resolved)
        ref = s["velocities"].clone()
        kwargs = dict(
            dt=s["dt"], batch_idx=s["batch_idx"], num_atoms_per_system=s["counts"],
            mode=mode,
        )  # fmt: skip
        if ensemble == "npt":
            _warp(
                ops_thermo.npt_velocity_half_step,
                ref, s["masses"], s["forces"], s["cell_velocity"],
                eta_dots=s["eta_dot"], num_atoms=s["counts"], **kwargs,
            )  # fmt: skip
        else:
            _warp(
                ops_thermo.nph_velocity_half_step,
                ref, s["masses"], s["forces"], s["cell_velocity"],
                num_atoms=s["counts"], **kwargs,
            )  # fmt: skip
        torch.testing.assert_close(v, ref, **_tol(dtype))

    def test_position_and_cell_update(self, dtype, resolved):
        """The strain-coupled position update and the cell update match Warp."""
        from nvalchemi.dynamics._ops.npt_nph import (
            npt_cell_update,
            npt_position_update,
        )

        s = _barostat_state(dtype)
        pos, cell = s["positions"].clone(), s["cell"].clone()
        cells_inv = torch.linalg.inv(cell)
        npt_position_update(
            pos, s["velocities"], cell, s["cell_velocity"], s["dt"], cells_inv,
            s["batch_idx"],
        )  # fmt: skip
        npt_cell_update(cell, s["cell_velocity"], s["dt"])
        _check_cute(resolved)
        ref_pos, ref_cell = s["positions"].clone(), s["cell"].clone()
        _warp(
            ops_thermo.npt_position_update,
            ref_pos, s["velocities"], ref_cell, s["cell_velocity"], s["dt"],
            batch_idx=s["batch_idx"],
        )  # fmt: skip
        _warp(ops_thermo.npt_cell_update, ref_cell, s["cell_velocity"], s["dt"])
        torch.testing.assert_close(pos, ref_pos, **_tol(dtype))
        torch.testing.assert_close(cell, ref_cell, **_tol(dtype))

    @pytest.mark.parametrize("keep_aligned", [True, False])
    def test_stress_to_cell_force(self, dtype, keep_aligned, resolved):
        """``stress_to_cell_force`` matches Warp."""
        from nvalchemi.dynamics._ops.npt_nph import stress_to_cell_force

        s = _barostat_state(dtype)
        out = stress_to_cell_force(
            s["stress"], s["cell"], s["volumes"], keep_aligned=keep_aligned
        )
        _check_cute(resolved)
        ref = torch.zeros_like(out)
        _warp(
            ops_utils.stress_to_cell_force,
            s["stress"], s["cell"], s["volumes"], ref, keep_aligned,
        )  # fmt: skip
        torch.testing.assert_close(out, ref, **_tol(dtype))


class _HarmonicStressModel(torch.nn.Module):
    """Harmonic forces about a fixed point and a fixed per-system stress."""

    def __init__(self, stress: torch.Tensor) -> None:
        super().__init__()
        self.stress = stress

    def forward(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(forces, stress)`` for *positions*."""
        forces = -0.05 * (positions - 5.0)
        return forces, self.stress.to(positions.device)


def _barostat_batch(device: str):
    from nvalchemi.data import AtomicData, Batch

    gen = torch.Generator().manual_seed(21)
    data = []
    for n in SIZES:
        tilt = torch.tril(
            0.4 * torch.rand(3, 3, generator=gen, dtype=torch.float64), -1
        )
        d = AtomicData(
            atomic_numbers=torch.full((n,), 18, dtype=torch.long),
            positions=10.0 * torch.rand(n, 3, generator=gen, dtype=torch.float64),
            atomic_masses=torch.full((n,), 39.948, dtype=torch.float64),
            cell=(torch.eye(3, dtype=torch.float64) * 11.0 + tilt).unsqueeze(0),
            pbc=torch.ones(1, 3, dtype=torch.bool),
            forces=torch.zeros(n, 3, dtype=torch.float64),
            stress=torch.zeros(1, 3, 3, dtype=torch.float64),
            energy=torch.zeros(1, 1, dtype=torch.float64),
            velocities=0.01 * torch.randn(n, 3, generator=gen, dtype=torch.float64),
        )
        data.append(d)
    return Batch.from_data_list(data, device=device)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("ensemble", ["npt", "nph"])
def test_barostat_integrator_cuda_matches_cpu(mode, ensemble):
    """NPT and NPH on CUDA follow the CPU (Warp) trajectory in every mode.

    20 steps in float64, with harmonic forces and a fixed stress that drives
    the cell. On CUDA the isotropic pieces run CuTe; on CPU every piece runs
    Warp.
    """
    from nvalchemi.dynamics.integrators.nph import NPH
    from nvalchemi.dynamics.integrators.npt import NPT
    from nvalchemi.models.demo import DemoModel, DemoModelWrapper

    pressure = {
        "isotropic": 1.0e-4,
        "anisotropic": torch.tensor([[1.0e-4, 5.0e-5, 2.0e-4]]),
        "triclinic": 1.0e-4
        * torch.tensor([[[1.0, 0.1, 0.0], [0.1, 0.5, 0.2], [0.0, 0.2, 2.0]]]),
    }[mode]
    stress = 1.0e-3 * torch.tensor(
        [[1.0, 0.2, -0.1], [0.2, -0.5, 0.3], [-0.1, 0.3, 0.8]], dtype=torch.float64
    ).expand(len(SIZES), 3, 3)
    model = _HarmonicStressModel(stress.contiguous())
    out = {}
    for device in ("cpu", "cuda"):
        batch = _barostat_batch(device)
        kwargs = dict(
            model=DemoModelWrapper(DemoModel()), dt=0.5, pressure=pressure,
            barostat_time=200.0,
            pressure_coupling=mode, device_type=device,
        )  # fmt: skip
        if ensemble == "npt":
            dyn = NPT(temperature=300.0, thermostat_time=100.0, **kwargs)
        else:
            dyn = NPH(**kwargs)
        dyn._init_state(batch)
        for _ in range(20):
            f, st = model(batch.positions)
            batch.forces.copy_(f)
            batch.stress.copy_(st)
            dyn.pre_update(batch)
            f, st = model(batch.positions)
            batch.forces.copy_(f)
            batch.stress.copy_(st)
            dyn.post_update(batch)
        out[device] = {
            "positions": batch.positions.cpu(),
            "velocities": batch.velocities.cpu(),
            "cell": batch.cell.cpu(),
            "cell_velocity": dyn._state.cell_velocity.cpu(),
        }
    for key, ref in out["cpu"].items():
        torch.testing.assert_close(out["cuda"][key], ref, rtol=1e-8, atol=1e-10)
    assert not torch.equal(out["cpu"]["cell"], _barostat_batch("cpu").cell)
