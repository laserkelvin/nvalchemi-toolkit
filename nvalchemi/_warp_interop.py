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
"""Warp interop helpers for the toolkit's own Warp kernels.

The toolkit keeps Warp kernels of its own: the crystal-structure packer and
scorer (``nvalchemi.csp``), the NEB and path operations
(``nvalchemi.dynamics.mep``), and the data buffers. Those kernels used helpers
from ``nvalchemiops`` (``warp_dispatch``, ``math`` and
``torch._warp_op_helpers``). ``nvalchemiops`` drops Warp once its kernels run
on CuTe, so the toolkit keeps its own copies here. Each copy behaves like the
``nvalchemiops`` helper of the same name.

Functions
---------
register_overloads
    Register ``wp.overload`` variants of a generic kernel for each dtype.
wpdivmod
    ``wp.func`` floor quotient and remainder for a positive divisor.
scoped_warp_stream
    Bind Warp launches to the current PyTorch CUDA stream.
torch_custom_op
    Register a ``torch.library.custom_op`` and keep the function metadata.
register_noop_fake
    Register a fake kernel for a mutating custom op with no tensor output.
get_wp_dtype, get_wp_vec_dtype, get_wp_mat_dtype
    Warp scalar, 3-vector and 3x3-matrix types of a PyTorch float dtype.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import nullcontext
from functools import update_wrapper
from typing import Any

import torch
import warp as wp

__all__ = [
    "DEFAULT_DTYPE_PAIRS",
    "get_wp_dtype",
    "get_wp_mat_dtype",
    "get_wp_vec_dtype",
    "register_noop_fake",
    "register_overloads",
    "scoped_warp_stream",
    "torch_custom_op",
    "wpdivmod",
]

DEFAULT_DTYPE_PAIRS: tuple[tuple[type, type], ...] = (
    (wp.vec3f, wp.float32),
    (wp.vec3d, wp.float64),
)
"""Default ``(vec_dtype, scalar_dtype)`` pairs of :func:`register_overloads`."""


def register_overloads(
    kernel: Any,
    signature_builder: Callable,
    dtype_pairs: tuple[tuple, ...] = DEFAULT_DTYPE_PAIRS,
    *,
    key_fn: Callable | None = None,
    dtypes: list | tuple | None = None,
) -> dict:
    """Register ``wp.overload`` variants of a kernel for each dtype or dtype pair.

    In pair mode (the default) the function calls
    ``signature_builder(vec_dtype, scalar_dtype)`` for each pair of
    ``dtype_pairs``. In flat mode (``dtypes`` given) it calls
    ``signature_builder(dtype)`` for each entry of ``dtypes`` and ignores
    ``dtype_pairs``.

    Parameters
    ----------
    kernel : warp kernel
        The generic ``@wp.kernel`` function to overload.
    signature_builder : callable
        Pair mode: ``(vec_dtype, scalar_dtype) -> list``. Flat mode:
        ``(dtype,) -> list``.
    dtype_pairs : tuple of (vec_dtype, scalar_dtype) tuples, optional
        Pairs to register in pair mode. Defaults to :data:`DEFAULT_DTYPE_PAIRS`.
    key_fn : callable, optional
        Key of each overload in the returned mapping. Defaults to
        ``vec_dtype`` in pair mode and to ``dtype`` in flat mode.
    dtypes : list or tuple, optional
        Types of flat mode.

    Returns
    -------
    dict
        Mapping from key to the overloaded kernel.
    """
    out: dict = {}
    if dtypes is not None:
        flat_key = key_fn if key_fn is not None else (lambda t: t)
        for dt in dtypes:
            out[flat_key(dt)] = wp.overload(kernel, signature_builder(dt))
        return out
    pair_key = key_fn if key_fn is not None else (lambda v, t: v)
    for vec_dtype, scalar_dtype in dtype_pairs:
        out[pair_key(vec_dtype, scalar_dtype)] = wp.overload(
            kernel, signature_builder(vec_dtype, scalar_dtype)
        )
    return out


@wp.func
def wpdivmod(a: int, b: int):  # type: ignore[no-untyped-def]
    """Return the floor quotient and the remainder of ``a`` by a positive ``b``.

    The quotient truncates toward zero first, and a negative remainder is then
    moved into ``[0, b)``. For ``b > 0`` this matches Python's :func:`divmod`,
    also for a negative dividend: ``wpdivmod(-5, 3)`` gives ``(-2, 1)``.

    Parameters
    ----------
    a : int
        Dividend.
    b : int
        Positive divisor.

    Returns
    -------
    quotient : int
        Floor quotient.
    remainder : int
        Remainder in ``[0, b)``.
    """
    div = int(a / b)
    mod = a % b
    if mod < 0:
        div -= 1
        mod = b + mod
    return div, mod


@torch.compiler.disable
def scoped_warp_stream(
    device: torch.device | str,
    *,
    torch_stream: torch.cuda.Stream | None = None,
):
    """Bind Warp launches to a PyTorch CUDA stream.

    The Warp stream of the device is reused when it already is the PyTorch
    stream, so CUDA graph capture stays valid. Enter the context around the
    conversions and launches together.

    Parameters
    ----------
    device : torch.device or str
        Device of the launches. A CPU device gives a no-op context.
    torch_stream : torch.cuda.Stream, optional
        Stream to bind. Defaults to the current PyTorch stream of ``device``.

    Returns
    -------
    contextlib.AbstractContextManager
        ``wp.ScopedStream`` over the PyTorch stream, or a no-op context.
    """
    torch_device = torch.device(device)
    if torch_device.type != "cuda":
        return nullcontext()
    if torch_stream is None:
        torch_stream = torch.cuda.current_stream(torch_device)
    warp_stream = wp.get_stream(str(torch_device))
    if warp_stream.cuda_stream == torch_stream.cuda_stream:
        return nullcontext()
    return wp.ScopedStream(wp.stream_from_torch(torch_stream), sync_enter=False)


def torch_custom_op(
    name: str,
    *,
    mutates_args: tuple[str, ...],
) -> Callable[[Callable[..., Any]], Any]:
    """Register a ``torch.library.custom_op`` and keep the function metadata.

    Parameters
    ----------
    name : str
        Qualified operator name, ``"namespace::op"``.
    mutates_args : tuple of str
        Names of the arguments that the operator writes in place.

    Returns
    -------
    callable
        Decorator that registers the implementation and returns the operator.
    """

    def decorator(implementation: Callable[..., Any]) -> Any:
        op = torch.library.custom_op(name, mutates_args=mutates_args)(implementation)
        return update_wrapper(op, implementation)

    return decorator


def register_noop_fake(op: Any) -> None:
    """Register a fake kernel that returns ``None`` for a mutating custom op.

    Parameters
    ----------
    op : torch.library.CustomOpDef
        Operator that writes its outputs in place and returns nothing.
    """

    @op.register_fake
    def _(*args: Any, **kwargs: Any) -> None:
        return None


def get_wp_dtype(dtype: torch.dtype) -> type:
    """Return the Warp scalar type of a PyTorch float dtype.

    Parameters
    ----------
    dtype : torch.dtype
        ``torch.float32``, ``torch.float64`` or ``torch.float16``.

    Returns
    -------
    type
        ``wp.float32``, ``wp.float64`` or ``wp.float16``.

    Raises
    ------
    ValueError
        For any other dtype.
    """
    if dtype == torch.float32:
        return wp.float32
    if dtype == torch.float64:
        return wp.float64
    if dtype == torch.float16:
        return wp.float16
    raise ValueError(f"Unsupported dtype: {dtype}")


def get_wp_vec_dtype(dtype: torch.dtype) -> type:
    """Return the Warp 3-vector type of a PyTorch float dtype.

    Parameters
    ----------
    dtype : torch.dtype
        ``torch.float32``, ``torch.float64`` or ``torch.float16``.

    Returns
    -------
    type
        ``wp.vec3f``, ``wp.vec3d`` or ``wp.vec3h``.

    Raises
    ------
    ValueError
        For any other dtype.
    """
    if dtype == torch.float32:
        return wp.vec3f
    if dtype == torch.float64:
        return wp.vec3d
    if dtype == torch.float16:
        return wp.vec3h
    raise ValueError(f"Unsupported dtype: {dtype}")


def get_wp_mat_dtype(dtype: torch.dtype) -> type:
    """Return the Warp 3x3 matrix type of a PyTorch float dtype.

    Parameters
    ----------
    dtype : torch.dtype
        ``torch.float32``, ``torch.float64`` or ``torch.float16``.

    Returns
    -------
    type
        ``wp.mat33f``, ``wp.mat33d`` or ``wp.mat33h``.

    Raises
    ------
    ValueError
        For any other dtype.
    """
    if dtype == torch.float32:
        return wp.mat33f
    if dtype == torch.float64:
        return wp.mat33d
    if dtype == torch.float16:
        return wp.mat33h
    raise ValueError(f"Unsupported dtype: {dtype}")
