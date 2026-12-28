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

"""
Second derivatives of a fused solver, and of its base activation, from two
kernels each.

With p = (x, theta, pre-activations), J the Jacobian of a solver's outputs in p
and H(G) the Hessian of ``sum(G * outputs)`` in p, the solver's backward kernel
returns ``J^T G`` and its second-order kernel ``(H(G) v, J v)``. Grad mode is
on in a backward only under create_graph=True. The functions of this module
then return those results through a Function whose own backward is the same
two kernels wherever they suffice:

- ``J^T G`` in p and in G,
- ``J v`` in p and in v,
- ``H(G) v`` in v, H(G) being symmetric.

``H(G) v`` has no derivative in p (a third derivative) or in G: a backward
that needs one raises. A base activation, with ``G * act'(x)`` and
``v * G * act''(x)``, has every derivative but the one of ``act''`` in x.
"""

from typing import Callable, NamedTuple

import torch


class _MissingDerivative(torch.autograd.Function):
    """Stand-in input for a derivative in ``tensors`` that no kernel computes:
    a zero that depends on them and raises ``message`` when a gradient
    reaches it.

    A Function whose result depends on ``tensors`` in a way it cannot
    differentiate takes this as one more input. Its backward returns a zero
    for it where that derivative is needed and ``None`` otherwise, so that
    ``message`` is raised only by a backward that goes on to ``tensors``: one
    that stops at the Function's other inputs never gets here.
    """

    @staticmethod
    def forward(ctx, message, *tensors):  # type: ignore[override]
        ctx.message = message
        ctx.set_materialize_grads(False)
        return tensors[0].new_zeros(())

    @staticmethod
    def backward(ctx, grad):  # type: ignore[override]
        if grad is None:
            return (None,) * len(ctx.needs_input_grad)
        raise RuntimeError(ctx.message)


def _where(needed, grads) -> tuple:
    """``grads`` with ``None`` for the inputs that need no gradient."""
    return tuple(g if n else None for n, g in zip(needed, grads))


# ---------------------------------------------------------------------------
# Solvers
# ---------------------------------------------------------------------------


class SolverKernels(NamedTuple):
    """The kernels of the fused solver ``name``.

    ``backward(x, theta, preacts_w, preacts_b, grad_output, options)`` returns
    ``(grad_x, grad_theta, grad_pw, grad_pb)``, and
    ``second_order(x, theta, preacts_w, preacts_b, grad_output, v, options)``,
    for the cotangents ``v`` of those four (``None`` is zero), returns
    ``(c_x, c_theta, c_pw, c_pb, c_grad_output)``. The results are tensors of
    their own, not views: a Function returns them, and torch refuses to
    modify a returned view in place.
    """

    name: str
    backward: Callable
    second_order: Callable


def solver_gradients(
    kernels: SolverKernels, x, theta, preacts_w, preacts_b, grad_output, options
):
    """``J^T G``: the gradients of x, theta and the pre-activations."""
    if torch.is_grad_enabled():
        return _SolverBackward.apply(
            x, theta, preacts_w, preacts_b, grad_output, kernels, options
        )
    return kernels.backward(x, theta, preacts_w, preacts_b, grad_output, options)


def _solver_second_order(
    kernels: SolverKernels, x, theta, preacts_w, preacts_b, grad_output, v, options
):
    """``(H(G) v, J v)``: the cotangents of x, theta, the pre-activations and
    grad_output for the cotangents ``v`` of the four gradients."""
    if not torch.is_grad_enabled():
        return kernels.second_order(
            x, theta, preacts_w, preacts_b, grad_output, v, options
        )
    missing = _MissingDerivative.apply(
        f"the {kernels.name} solver has first and second derivatives only, so "
        "its second derivatives cannot be differentiated; use solver='exact' "
        "for higher-order gradients, or solver='te' for a loss on a second "
        "derivative in the layer input",
        x,
        theta,
        preacts_w,
        preacts_b,
        grad_output,
    )
    return _SolverSecondOrder.apply(
        x, theta, preacts_w, preacts_b, grad_output, *v, missing, kernels, options
    )


class _SolverBackward(torch.autograd.Function):
    """``J^T G`` as a function of x, theta, the pre-activations and G."""

    @staticmethod
    def forward(ctx, x, theta, preacts_w, preacts_b, grad_output, kernels, options):
        ctx.save_for_backward(x, theta, preacts_w, preacts_b, grad_output)
        ctx.kernels = kernels
        ctx.options = options
        # A gradient that nothing differentiates has no cotangent: None, not zeros.
        ctx.set_materialize_grads(False)
        return kernels.backward(x, theta, preacts_w, preacts_b, grad_output, options)

    @staticmethod
    def backward(ctx, *v):
        if all(c is None for c in v):
            return (None,) * 7
        cotangents = _solver_second_order(
            ctx.kernels, *ctx.saved_tensors, v, ctx.options
        )
        return (*_where(ctx.needs_input_grad, cotangents), None, None)


class _SolverSecondOrder(torch.autograd.Function):
    """``(H(G) v, J v)`` as a function of x, theta, the pre-activations, G and
    v. ``missing`` stands for the derivative of ``H(G) v`` in p and in G."""

    @staticmethod
    def forward(ctx, *args):
        *tensors, missing, kernels, options = args
        ctx.save_for_backward(*tensors)
        ctx.kernels = kernels
        ctx.options = options
        ctx.set_materialize_grads(False)
        return kernels.second_order(*tensors[:5], tuple(tensors[5:]), options)

    @staticmethod
    def backward(ctx, *w):
        *w, w_grad_output = w
        *p, grad_output, v_x, v_theta, v_pw, v_pb = ctx.saved_tensors
        v = (v_x, v_theta, v_pw, v_pb)
        kernels, options, needed = ctx.kernels, ctx.options, ctx.needs_input_grad
        need_v = any(needed[5:9])
        to_p = to_v = (None,) * 4
        missing = None
        if w_grad_output is not None:  # of J v
            # H(w) v
            to_p = _solver_second_order(kernels, *p, w_grad_output, v, options)[:4]
            if need_v:
                # J^T w
                to_v = solver_gradients(kernels, *p, w_grad_output, options)
        if any(c is not None for c in w):  # of H(G) v
            if need_v:
                h_w = _solver_second_order(kernels, *p, grad_output, w, options)[:4]
                to_v = tuple(
                    b if a is None else a if b is None else a + b
                    for a, b in zip(to_v, h_w)
                )
            missing = p[0].new_zeros(())
        return (
            *_where(needed[:4], to_p),
            None,  # grad_output: J v does not depend on it
            *_where(needed[5:9], to_v),
            missing,
            None,  # kernels
            None,  # options
        )


# ---------------------------------------------------------------------------
# Base activations
# ---------------------------------------------------------------------------


class ActivationKernels(NamedTuple):
    """The elementwise kernels behind the activation module ``name``, the base
    activation of ``solver``.

    ``backward(grad_output, x, kind)`` returns ``grad_output * act'(x)`` and
    ``backward2(v, grad_output, x, kind)`` returns ``v * grad_output * act''(x)``,
    each a tensor of its own, as for :class:`SolverKernels`. ``backward2`` is
    not called for relu, whose second derivative is zero.
    """

    name: str
    solver: str
    backward: Callable
    backward2: Callable


def activation_gradient(kernels: ActivationKernels, x, grad_output, kind: str):
    """``grad_output * act'(x)``."""
    if torch.is_grad_enabled():
        return _ActivationGrad.apply(x, grad_output, kernels, kind)
    return kernels.backward(grad_output, x, kind)


def _activation_second(kernels: ActivationKernels, x, grad_output, v, kind: str):
    """``v * grad_output * act''(x)``."""
    if kind == "relu":  # act'' is zero
        return torch.zeros_like(x)
    if not torch.is_grad_enabled():
        return kernels.backward2(v, grad_output, x, kind)
    missing = _MissingDerivative.apply(
        f"{kernels.name} (the base activation of solver={kernels.solver!r}) has "
        "first and second derivatives only, so its second derivative cannot be "
        "differentiated; use solver='exact' (or solver='te' for a loss on a "
        "second derivative in the layer input), or a torch.nn activation where "
        "this activation is used on its own",
        x,
    )
    return _ActivationGrad2.apply(x, grad_output, v, missing, kernels, kind)


class _ActivationGrad(torch.autograd.Function):
    """``grad_output * act'(x)`` as a function of x and grad_output."""

    @staticmethod
    def forward(ctx, x, grad_output, kernels, kind):
        ctx.save_for_backward(x, grad_output)
        ctx.kernels = kernels
        ctx.kind = kind
        ctx.set_materialize_grads(False)
        return kernels.backward(grad_output, x, kind)

    @staticmethod
    def backward(ctx, v):
        if v is None:
            return (None,) * 4
        x, grad_output = ctx.saved_tensors
        c_x = _activation_second(ctx.kernels, x, grad_output, v, ctx.kind)
        c_grad_output = None
        if ctx.needs_input_grad[1]:
            c_grad_output = activation_gradient(ctx.kernels, x, v, ctx.kind)
        return c_x, c_grad_output, None, None


class _ActivationGrad2(torch.autograd.Function):
    """``v * grad_output * act''(x)`` as a function of x, grad_output and v.
    ``missing`` stands for its derivative in x."""

    @staticmethod
    def forward(ctx, x, grad_output, v, missing, kernels, kind):
        ctx.save_for_backward(x, grad_output, v)
        ctx.kernels = kernels
        ctx.kind = kind
        ctx.set_materialize_grads(False)
        return kernels.backward2(v, grad_output, x, kind)

    @staticmethod
    def backward(ctx, w):
        if w is None:
            return (None,) * 6
        x, grad_output, v = ctx.saved_tensors
        c_grad_output = c_v = None
        if ctx.needs_input_grad[1]:
            c_grad_output = _activation_second(ctx.kernels, x, w, v, ctx.kind)
        if ctx.needs_input_grad[2]:
            c_v = _activation_second(ctx.kernels, x, grad_output, w, ctx.kind)
        return None, c_grad_output, c_v, x.new_zeros(()), None, None
