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
"""Tests for the toolkit's own Warp interop helpers (``nvalchemi._warp_interop``).

The helpers are copies of ``nvalchemiops`` helpers that the toolkit's own Warp
kernels use. Where ``nvalchemiops`` still ships the original, a test checks
that both give the same result.
"""

from __future__ import annotations

import importlib.util
from contextlib import nullcontext
from typing import Any

import pytest
import torch
import warp as wp

from nvalchemi._warp_interop import (
    DEFAULT_DTYPE_PAIRS,
    get_wp_dtype,
    get_wp_mat_dtype,
    get_wp_vec_dtype,
    register_noop_fake,
    register_overloads,
    scoped_warp_stream,
    torch_custom_op,
    wpdivmod,
)


@wp.kernel(enable_backward=False)
def _divmod_kernel(
    a: wp.array(dtype=wp.int32),
    b: wp.array(dtype=wp.int32),
    quotient: wp.array(dtype=wp.int32),
    remainder: wp.array(dtype=wp.int32),
):
    i = wp.tid()
    q, r = wpdivmod(a[i], b[i])
    quotient[i] = q
    remainder[i] = r


@wp.kernel(enable_backward=False)
def _scale_kernel(x: wp.array(dtype=Any), s: Any):
    i = wp.tid()
    x[i] = x[i] * s


class TestWpDivmod:
    """``wpdivmod`` matches Python's ``divmod`` for a positive divisor."""

    def test_matches_python_divmod(self):
        """Every pair of a small grid of dividends and positive divisors."""
        pairs = [(a, b) for a in range(-13, 14) for b in (1, 2, 3, 5, 7)]
        a = wp.array([p[0] for p in pairs], dtype=wp.int32, device="cpu")
        b = wp.array([p[1] for p in pairs], dtype=wp.int32, device="cpu")
        q = wp.zeros(len(pairs), dtype=wp.int32, device="cpu")
        r = wp.zeros(len(pairs), dtype=wp.int32, device="cpu")
        wp.launch(_divmod_kernel, dim=len(pairs), inputs=[a, b, q, r], device="cpu")
        got = list(zip(q.numpy().tolist(), r.numpy().tolist()))
        assert got == [divmod(x, y) for x, y in pairs]


class TestRegisterOverloads:
    """``register_overloads`` builds one overload per dtype."""

    def test_pair_mode_keys_are_vec_dtypes(self):
        """Pair mode keys the overloads by the vector dtype."""
        out = register_overloads(_scale_kernel, lambda v, t: [wp.array(dtype=t), t])
        assert set(out) == {pair[0] for pair in DEFAULT_DTYPE_PAIRS}

    def test_flat_mode_launches(self):
        """Flat mode overloads launch with their own dtype."""
        out = register_overloads(
            _scale_kernel,
            lambda t: [wp.array(dtype=t), t],
            dtypes=[wp.float32, wp.float64],
        )
        x = wp.array([1.0, 2.0], dtype=wp.float64, device="cpu")
        wp.launch(out[wp.float64], dim=2, inputs=[x, wp.float64(3.0)], device="cpu")
        assert x.numpy().tolist() == [3.0, 6.0]

    def test_custom_key(self):
        """``key_fn`` names the keys."""
        out = register_overloads(
            _scale_kernel,
            lambda t: [wp.array(dtype=t), t],
            dtypes=[wp.float32],
            key_fn=lambda t: "f32",
        )
        assert list(out) == ["f32"]


class TestDtypeHelpers:
    """The dtype helpers map the three float dtypes and reject others."""

    @pytest.mark.parametrize(
        ("dtype", "scalar", "vec", "mat"),
        [
            (torch.float32, wp.float32, wp.vec3f, wp.mat33f),
            (torch.float64, wp.float64, wp.vec3d, wp.mat33d),
            (torch.float16, wp.float16, wp.vec3h, wp.mat33h),
        ],
    )
    def test_float_dtypes(self, dtype, scalar, vec, mat):
        """Each float dtype maps to its scalar, vector and matrix type."""
        assert get_wp_dtype(dtype) is scalar
        assert get_wp_vec_dtype(dtype) is vec
        assert get_wp_mat_dtype(dtype) is mat

    @pytest.mark.parametrize(
        "helper", [get_wp_dtype, get_wp_vec_dtype, get_wp_mat_dtype]
    )
    def test_rejects_integer_dtype(self, helper):
        """An integer dtype raises ``ValueError``."""
        with pytest.raises(ValueError, match="Unsupported dtype"):
            helper(torch.int32)


class TestStreamAndCustomOp:
    """Stream scoping and the custom-op helpers."""

    def test_cpu_stream_scope_is_noop(self):
        """A CPU device gets a no-op context."""
        assert isinstance(scoped_warp_stream("cpu"), nullcontext)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
    def test_cuda_stream_scope_binds_torch_stream(self):
        """Inside the scope, Warp launches on the current PyTorch stream."""
        device = torch.device("cuda", torch.cuda.current_device())
        stream = torch.cuda.Stream(device=device)
        with torch.cuda.stream(stream), scoped_warp_stream(device):
            assert wp.get_stream(str(device)).cuda_stream == stream.cuda_stream

    def test_custom_op_with_noop_fake(self):
        """The op keeps its docstring, mutates in place, and traces with a fake."""

        @torch_custom_op("nvalchemi_test_warp_interop::add_one", mutates_args=("x",))
        def add_one(x: torch.Tensor) -> None:
            """Add one to ``x`` in place."""
            x.add_(1.0)

        register_noop_fake(add_one)
        x = torch.zeros(3)
        add_one(x)
        assert x.tolist() == [1.0, 1.0, 1.0]
        assert add_one.__doc__ == "Add one to ``x`` in place."
        from torch._subclasses.fake_tensor import FakeTensorMode

        with FakeTensorMode() as mode:
            fake = mode.from_tensor(torch.zeros(2))
            assert add_one(fake) is None


@pytest.mark.skipif(
    importlib.util.find_spec("nvalchemiops") is None,
    reason="nvalchemiops is not installed",
)
class TestMatchesNvalchemiops:
    """While nvalchemiops still ships the originals, the copies agree with them."""

    def test_dtype_helpers_match(self):
        """The dtype helpers give the same Warp types."""
        types = pytest.importorskip("nvalchemiops.torch.types")
        for dtype in (torch.float32, torch.float64, torch.float16):
            assert types.get_wp_dtype(dtype) is get_wp_dtype(dtype)
            assert types.get_wp_vec_dtype(dtype) is get_wp_vec_dtype(dtype)
            assert types.get_wp_mat_dtype(dtype) is get_wp_mat_dtype(dtype)

    def test_default_dtype_pairs_match(self):
        """``DEFAULT_DTYPE_PAIRS`` is the nvalchemiops default."""
        dispatch = pytest.importorskip("nvalchemiops.warp_dispatch")
        assert tuple(dispatch.DEFAULT_DTYPE_PAIRS) == DEFAULT_DTYPE_PAIRS
