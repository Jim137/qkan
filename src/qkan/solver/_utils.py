# Copyright (c) 2026, Jiun-Cheng Jiang. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import sys
from typing import Optional

import torch


def te_recipe():
    """The recipe of the active ``te.autocast``, or None outside one."""
    quantization = sys.modules.get("transformer_engine.pytorch.quantization")
    if quantization is None:  # te.autocast lives there, so nobody entered one
        return None
    state = quantization.FP8GlobalStateManager
    return state.get_fp8_recipe() if state.is_fp8_enabled() else None


def te_recipe_key() -> Optional[str]:
    """``repr`` of the active recipe, as Transformer Engine keys it itself.

    A layer that follows ``te.autocast`` picks its GEMM from that state when it
    is called, so a captured CUDA graph is valid for one value of this key.
    """
    recipe = te_recipe()
    return None if recipe is None else repr(recipe)


def autocast_dtype(dtype: torch.dtype) -> torch.dtype:
    """The dtype ``F.linear`` computes ``dtype`` operands in: the CUDA autocast
    dtype under autocast, which leaves float64 alone, else ``dtype``."""
    if dtype == torch.float64 or not torch.is_autocast_enabled():
        return dtype
    if hasattr(torch, "get_autocast_dtype"):  # torch >= 2.4
        return torch.get_autocast_dtype("cuda")
    return torch.get_autocast_gpu_dtype()


def check_ansatz(solver: str, ansatz, supported, names: str) -> None:
    """Raise ``ValueError`` if ``solver`` has no kernel for ``ansatz``."""
    if not isinstance(ansatz, str) or ansatz not in supported:
        raise ValueError(
            f"solver={solver!r} has no kernel for ansatz {ansatz!r}: it implements "
            f"{names}. Use solver='exact' for this ansatz."
        )


def check_c_dtype(solver: str, c_dtype, supported, names: str) -> None:
    """Raise ``ValueError`` if ``solver``, which computes in float32, has no
    path for ``c_dtype``."""
    if c_dtype not in supported:
        double = c_dtype in (torch.float64, torch.complex128)
        raise ValueError(
            f"solver={solver!r} computes in float32 and does not support "
            f"c_dtype={c_dtype}: it accepts {names}."
            + (" Use solver='exact' for double precision." if double else "")
        )


def _cast_grads_to_dtype(grad_x, grad_theta, grad_pw, grad_pb, dtype):
    """Cast f32 gradients back to parameter dtype (used after bf16 backward)."""
    grad_x = grad_x.to(dtype)
    grad_theta = grad_theta.to(dtype)
    if grad_pw is not None:
        grad_pw = grad_pw.to(dtype)
    if grad_pb is not None:
        grad_pb = grad_pb.to(dtype)
    return grad_x, grad_theta, grad_pw, grad_pb


class _NoSecondDerivatives(torch.autograd.Function):
    """Passes gradients through; differentiating them raises ``message``."""

    @staticmethod
    def forward(ctx, message, n_grads, *tensors):  # type: ignore[override]
        ctx.message = message
        # Copies: an input returned as it is comes back as a view, which torch
        # refuses to modify or detach in place.
        return tuple(t.clone() for t in tensors[:n_grads])

    @staticmethod
    def backward(ctx, *grads):  # type: ignore[override]
        raise RuntimeError(ctx.message)


def _first_order_only(grads: tuple, inputs: tuple, message: str) -> tuple:
    """``grads`` of a backward that has no second derivatives.

    Grad mode is on in a backward only under create_graph=True. The gradients
    are then tied to ``inputs`` (the saved forward inputs and grad_output they
    are functions of) through a node that raises ``message`` if a later
    backward reaches it, instead of coming back as constants whose own
    gradients would silently be zero. Uses that never differentiate them, such
    as a penalty on another layer's gradient, keep working.
    """
    if not torch.is_grad_enabled():
        return grads
    present = [g for g in grads if g is not None]
    linked = [t for t in inputs if t is not None and t.requires_grad]
    if not present or not linked:
        return grads
    out = iter(_NoSecondDerivatives.apply(message, len(present), *present, *linked))
    return tuple(None if g is None else next(out) for g in grads)
