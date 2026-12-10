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
from __future__ import annotations

import contextlib
import os
import sys
from collections.abc import Callable
from typing import TYPE_CHECKING

import pytest
import torch
import torch.distributed as dist
from torch.overrides import TorchFunctionMode
from torch.utils._device import _device_constructors

from nvalchemi.data import atomic_data

if TYPE_CHECKING:
    from nvalchemi.data.batch import Batch


def _cueq_ops_registered() -> bool:
    """``True`` iff the cuequivariance fused-tensor-product torch ops are
    registered. Importing ``cuequivariance``/``cuequivariance_torch`` is not
    enough — the ``torch.ops.cuequivariance`` namespace is populated only when a
    compatible build registers its custom ops, and version skews (e.g. 0.10 vs
    the 0.8-era op names) leave it empty."""
    try:
        import cuequivariance_torch  # noqa: F401  (side effect: op registration)

        return hasattr(torch.ops.cuequivariance, "fused_tensor_product")
    except Exception:
        return False


def _fairchem_installed() -> bool:
    """``True`` iff ``fairchem.core`` (the UMA backbone) is importable."""
    import importlib.util

    try:
        return importlib.util.find_spec("fairchem.core") is not None
    except ModuleNotFoundError:
        # ``find_spec`` on a dotted name imports the parent package to read its
        # ``__path__``; when ``fairchem`` itself is absent (the cu13/mace env
        # that has no UMA stack) that import raises rather than returning None.
        return False


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    """Skip tests when required hardware or dependencies are unavailable.

    Parameters
    ----------
    config : pytest.Config
        Pytest configuration for this collection run.
    items : list[pytest.Item]
        Collected test items to mark for skipping.

    Notes
    -----
    ``@pytest.mark.multigpu`` accepts integer ``min_gpus`` >= 2 (default 2).
    ``NVALCHEMI_FORCE_MULTIGPU=1`` bypasses the device-count gate.
    ``requires_cueq`` needs registered cuequivariance ops, and ``requires_uma``
    needs ``fairchem-core`` installed. ``cuda_ops`` tests need CUDA, and their
    CPU parameters are skipped (see :func:`_is_cpu_param`). ``cpu_gloo_ops``
    and ``cpu_ops`` tests are skipped.
    """
    import os

    force_multigpu = os.environ.get("NVALCHEMI_FORCE_MULTIGPU") == "1"
    available_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    skip_cueq = (
        None
        if _cueq_ops_registered()
        else pytest.mark.skip(reason="cuequivariance torch ops not registered")
    )
    skip_uma = (
        None
        if _fairchem_installed()
        else pytest.mark.skip(reason="fairchem-core not installed")
    )
    for item in items:
        multigpu_marker = item.get_closest_marker("multigpu")
        if multigpu_marker is not None:
            min_gpus = multigpu_marker.kwargs.get("min_gpus", 2)
            if (
                isinstance(min_gpus, bool)
                or not isinstance(min_gpus, int)
                or min_gpus < 2
            ):
                raise pytest.UsageError(
                    f"{item.nodeid}: multigpu min_gpus must be an integer >= 2; "
                    f"got {min_gpus!r}"
                )
            if not force_multigpu and available_gpus < min_gpus:
                marker_name = (
                    "multigpu" if min_gpus == 2 else f"multigpu(min_gpus={min_gpus})"
                )
                item.add_marker(
                    pytest.mark.skip(
                        reason=f"requires >={min_gpus} CUDA GPUs (mark: {marker_name})"
                    )
                )
        if skip_cueq is not None and "requires_cueq" in item.keywords:
            item.add_marker(skip_cueq)
        if skip_uma is not None and "requires_uma" in item.keywords:
            item.add_marker(skip_uma)
        if item.get_closest_marker("cpu_gloo_ops") is not None:
            item.add_marker(pytest.mark.skip(reason=_CPU_GLOO_OPS_REASON))
        if item.get_closest_marker("cpu_ops") is not None:
            item.add_marker(pytest.mark.skip(reason=_CPU_OPS_REASON))
        if item.get_closest_marker("cuda_ops") is not None:
            if not torch.cuda.is_available():
                item.add_marker(pytest.mark.skip(reason=_CUDA_OPS_REASON))
            elif any(_is_cpu_param(v) for v in _callspec_params(item)):
                item.add_marker(
                    pytest.mark.skip(
                        reason=f"{_CUDA_OPS_REASON}; the CUDA parameter covers it"
                    )
                )


#: Why a ``cuda_ops`` test does not run on CPU (Q-tk-10).
_CUDA_OPS_REASON = (
    "nvalchemiops runs its operations on CUDA only since its Warp backend was "
    "removed (Phase X)"
)


#: Why a ``cpu_gloo_ops`` test is skipped (Q-tk-10).
_CPU_GLOO_OPS_REASON = (
    "its spawned gloo ranks run nvalchemiops operations on CPU, which nvalchemiops "
    "no longer supports (Phase X); the ranks need a CUDA harness"
)


#: Why a ``cpu_ops`` test is skipped (Q-tk-10).
_CPU_OPS_REASON = (
    "it runs nvalchemiops operations on CPU data that it builds itself, or "
    "against a CPU reference, and nvalchemiops runs on CUDA only (Phase X); "
    "the test needs a CUDA rewrite"
)


def _callspec_params(item: pytest.Item) -> list:
    """Return the parameter values of a parametrized test item."""
    callspec = getattr(item, "callspec", None)
    return list(callspec.params.values()) if callspec is not None else []


def _is_cpu_param(value: object) -> bool:
    """Return whether a test parameter names the CPU device."""
    if isinstance(value, torch.device):
        return value.type == "cpu"
    return isinstance(value, str) and value == "cpu"


def _is_device_param(value: object) -> bool:
    """Return whether a test parameter names a device."""
    if isinstance(value, torch.device):
        return True
    return isinstance(value, str) and (value == "cpu" or value.startswith("cuda"))


class _TestTensorsOnCuda(TorchFunctionMode):
    """Place the tensors that test code creates without a device on CUDA.

    Only factory calls made from a file under ``root``, and the parameters
    and buffers that ``torch.nn`` modules create, move; other tensors that the
    toolkit or a library creates keep their default device, as in a user's
    process (the toolkit keeps some bookkeeping on the CPU on purpose). A
    factory call with a CPU generator runs on the CPU and moves its result, so
    it draws the same numbers as before.
    """

    def __init__(self, root: str, device: torch.device) -> None:
        super().__init__()
        self._root = root
        self._device = device

    def _from_test_code(self) -> bool:
        frame = sys._getframe(2)
        for _ in range(4):
            if frame is None:
                return False
            name = frame.f_code.co_filename
            if name.startswith(_TORCH_NN_MODULES):
                return True
            if not name.startswith(_TORCH_ROOT):
                return name.startswith(self._root)
            frame = frame.f_back
        return False

    def __torch_function__(self, func, types, args=(), kwargs=None):
        """Add ``device=`` to factory calls made from test code."""
        kwargs = kwargs or {}
        if (
            not torch.compiler.is_compiling()
            and func in _device_constructors()
            and kwargs.get("device") is None
            and self._from_test_code()
        ):
            generator = kwargs.get("generator")
            if generator is not None and generator.device.type != "cuda":
                return func(*args, **kwargs).to(self._device)
            kwargs = {**kwargs, "device": self._device}
        return func(*args, **kwargs)


_TORCH_ROOT = os.path.dirname(torch.__file__)
_TORCH_NN_MODULES = os.path.join(_TORCH_ROOT, "nn", "modules") + os.sep


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_protocol(item: pytest.Item, nextitem: pytest.Item | None):
    """Run each ``cuda_ops`` test without a device parameter on CUDA.

    nvalchemiops runs its operations on CUDA only (Q-tk-10), so the tensors
    that such a test builds without a device go to CUDA, setup and teardown
    included (see :class:`_TestTensorsOnCuda`), and ``torch.get_default_device``
    names CUDA for the test helpers that follow it. A test with a device
    parameter already runs on CUDA through that parameter and is left alone.

    Parameters
    ----------
    item : pytest.Item
        The test item to run.
    nextitem : pytest.Item or None
        The next test item, unused.
    """
    marked = item.get_closest_marker("cuda_ops") is not None and not any(
        _is_device_param(v) for v in _callspec_params(item)
    )
    if not marked or not torch.cuda.is_available():
        yield
        return
    device = torch.device("cuda", torch.cuda.current_device())
    mode = _TestTensorsOnCuda(str(item.config.rootpath / "test") + os.sep, device)
    get_default_device = torch.get_default_device
    torch.get_default_device = lambda: device
    mode.__enter__()
    try:
        yield
    finally:
        mode.__exit__(None, None, None)
        torch.get_default_device = get_default_device


@pytest.fixture(autouse=True)
def _dist_leak_guard():
    """Tear down a process group that a test leaves initialized.

    A test that calls ``init_process_group`` in the main process and fails
    before its own teardown (or a fixture that leaks one) otherwise poisons
    every later test that checks ``dist.is_initialized()`` — e.g. the
    pipeline-composition guards and rank-resolution helpers. Only groups this
    test newly initialized are destroyed; a group already up at test start
    (an outer-scope fixture) is left for its owner to tear down."""
    was_initialized = dist.is_available() and dist.is_initialized()
    yield
    if dist.is_available() and dist.is_initialized() and not was_initialized:
        with contextlib.suppress(Exception):
            dist.destroy_process_group()


@pytest.fixture(autouse=True)
def _reset_fp_cast_warned() -> None:
    """Clear the process-global fp-cast warning cache before each test.

    ``check_fp_dtype_consistency`` dedups its cast warning per ``(field, dtype)``
    across all constructions, so without this reset warning assertions would
    depend on test order (an earlier test could consume the only warning for a
    given field/dtype)."""
    atomic_data._FP_CAST_WARNED.clear()


@pytest.fixture(params=["cpu", "cuda"])
def device(request) -> str:
    """Return either CPU or GPU device; skips GPU if torch.cuda is unavailable."""
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("No CUDA device available.")
    return request.param


@pytest.fixture(params=["cuda"])
def gpu_device(request) -> str:
    """Used to skip GPU specific tests if device is not available."""
    if not torch.cuda.is_available():
        pytest.skip("No CUDA device available for GPU test.")
    return request.param


@pytest.fixture
def fixed_torch_seed() -> None:
    """Set a fixed PyTorch RNG seed for tests that compare random tensors."""
    torch.manual_seed(0)


@pytest.fixture
def hessian_batch_factory() -> Callable[..., Batch]:
    """Build a Hessian-bearing Batch for lifecycle and Zarr tests."""
    from nvalchemi.data.atomic_data import AtomicData
    from nvalchemi.data.batch import Batch

    def make_batch(*num_nodes: int, offset: float = 0.0) -> Batch:
        data = [
            AtomicData(
                positions=torch.arange(count * 3, dtype=torch.float64).reshape(
                    count, 3
                ),
                atomic_numbers=torch.ones(count, dtype=torch.long),
            )
            for count in num_nodes
        ]
        batch = Batch.from_data_list(data, device="cpu")
        batch.add_product_level("atom_atom", left="atoms", right="atoms")
        blocks = [
            torch.arange(count * count * 9, dtype=torch.float64)
            .reshape(count, count, 3, 3)
            .add(offset + index * 1000.0)
            for index, count in enumerate(num_nodes)
        ]
        batch.add_key("hessian", blocks, level="atom_atom")
        return batch

    return make_batch
