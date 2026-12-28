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

"""Second derivatives through the kernel-backed autograd functions (#69).

The backward of the flash, cutile and cute solvers, of their base activations
and of the fused epilogue is a kernel, whose output has no graph. Under
``create_graph=True`` the gradients come from a second autograd function
instead: its forward is the same kernel and its backward a second-order
kernel, so a loss on a derivative of the model trains as it does on ``exact``.
The reference is the exact solver in double precision.

The results of a second-order kernel are differentiated in turn wherever the
same two kernels suffice, which is what the double-backward trick needs:
``torch.autograd.functional.hvp``, a loss on a ``functional.jvp``, a
Hessian-vector product in the parameters. A third derivative of a solver, as
in a loss on a second derivative of the model, and the one of a base
activation in x raise instead of dropping the term. The fused epilogue composes
its own kernels and has every order. A backward without ``create_graph=True``
runs the first-order kernels alone, with no extra node.
"""

import pytest

pytest.importorskip("torch")

import torch  # noqa: E402
from torch.autograd.functional import hvp, jvp, vhp  # noqa: E402

from qkan import QKAN, QKANLayer  # noqa: E402
from qkan.qkan_epilogue import QKANEpilogue  # noqa: E402
from qkan.solver import (  # noqa: E402
    _CUTE_AVAILABLE,
    _CUTILE_AVAILABLE,
    _FLASH_AVAILABLE,
    get_solver,
    make_base_activation,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
needs_triton = pytest.mark.skipif(not _FLASH_AVAILABLE, reason="needs Triton")
needs_cute = pytest.mark.skipif(not _CUTE_AVAILABLE, reason="no CuTe extension")

FUSED = [
    pytest.param("flash", marks=needs_triton),
    pytest.param(
        "cutile", marks=pytest.mark.skipif(not _CUTILE_AVAILABLE, reason="no cuda-tile")
    ),
    pytest.param("cute", marks=needs_cute),
]
# A fused solver, or the fused epilogue behind the exact solver.
ROUTES = [*FUSED, pytest.param("epilogue", marks=needs_triton)]
ANSATZES = ["pz_encoding", "rpz_encoding", "real"]
BATCH, OUT_DIM, IN_DIM, REPS = 8, 2, 3, 2
# Bounds on the error relative to double precision, ten to thirty times the
# largest one reached on the inputs of this file by one kernel (KERNEL) and by
# a model, which chains several with torch's own float32 (MODEL). The kernels
# compute in float32, and cute's fast-math trigonometry costs it a digit.
KERNEL = {"flash": 5e-6, "cutile": 5e-6, "cute": 5e-5, "epilogue": 5e-6}
MODEL = {"flash": 5e-5, "cutile": 5e-5, "cute": 5e-4, "epilogue": 5e-5, "te": 5e-4}
ACTIVATION = dict(KERNEL, cute=3e-4)  # cute's tanh is tanhf under fast-math


def inputs():
    g = torch.Generator().manual_seed(0)
    return (torch.rand(16, 2, generator=g) * 2 - 1).to("cuda")


def build(route, width=(2, 3, 1), **kwargs):
    """The model of the issue on one route. The seed gives every route the
    same weights, so ``build("exact", ...)``, the exact solver with the eager
    epilogue, is the reference in single precision."""
    options = {"fast_measure": False, "seed": 1, "device": "cuda", **kwargs}
    width = list(width)
    model = QKAN(width, solver="exact" if route == "epilogue" else route, **options)
    for layer in model.layers:
        layer.set_fused_epilogue(route == "epilogue")
    return model


def in_double(model, **kwargs):
    """The reference in double precision, with the weights of ``model``, which
    ``kwargs`` built."""
    ref = build("exact", c_dtype=torch.complex128, p_dtype=torch.float64, **kwargs)
    ref.load_state_dict(model.state_dict())
    return ref


def trainable(model):
    return [p for p in model.parameters() if p.requires_grad]


def model_inputs(model):
    return inputs().to(next(model.parameters()).dtype)


def pinn_gradients(model, derivative_term=True):
    """Gradients of the issue's loss, u^2 + (du/dx)^2."""
    x = model_inputs(model).requires_grad_()
    u = model(x)
    loss = u.square().sum()
    if derivative_term:
        (du,) = torch.autograd.grad(u.sum(), x, create_graph=True)
        loss = loss + du.square().sum()
    return torch.autograd.grad(loss, trainable(model))


def assert_close(got, want, rel):
    """Every gradient is within ``rel`` of the largest entry of its tensor."""
    assert len(got) == len(want)
    for g, w in zip(got, want):
        w = w.detach().double()
        error = (g.detach().double() - w).abs().max()
        assert error <= rel * w.abs().max().clamp_min(1e-6)


def assert_term_matters(full, without, by=0.1):
    """The reference gradients with and without a loss term differ."""
    assert any((f - w).abs().max() > by * f.abs().max() for f, w in zip(full, without))


def solver_message(solver):
    """What a backward raises where it needs a derivative no kernel computes."""
    return (
        f"the {solver} solver has first and second derivatives only.*"
        "solver='exact' for higher-order gradients.*solver='te'"
    )


# ---------------------------------------------------------------------------
# A loss on a derivative of the model
# ---------------------------------------------------------------------------

MODELS = {
    "default": {},
    "ba_trainable": dict(ba_trainable=True),
    "preact_trainable": dict(preact_trainable=True),
    # Every parameter, on the |a| - |b| measurement. Its second derivative
    # grows like 1/|a| as a complex amplitude nears zero, where float32 loses
    # its digits: no pz or rpz circuit of these models has one below 0.1.
    "fast_measure": dict(fast_measure=True, ba_trainable=True, preact_trainable=True),
}


@pytest.mark.parametrize("options", MODELS.values(), ids=MODELS.keys())
@pytest.mark.parametrize("ansatz", ANSATZES)
@pytest.mark.parametrize("route", ROUTES)
def test_pinn_loss_trains(route, ansatz, options):
    """The issue: the gradient holds the du/dx term. The model of a fused
    solver has its kernel activation in every layer."""
    options = dict(options, ansatz=ansatz)
    # float32 for every ansatz: real defaults to bfloat16, the next test.
    model = build(route, c_dtype=torch.float32, **options)
    ref = in_double(model, **options)
    want = pinn_gradients(ref)
    assert_term_matters(want, pinn_gradients(ref, derivative_term=False))
    assert_close(pinn_gradients(model), want, MODEL[route])


@pytest.mark.parametrize("solver", FUSED)
def test_default_real_model_trains_the_pinn_loss(solver):
    """The real ansatz defaults to bfloat16: the kernels round the weights and
    the input of every layer to it, and the gradients of both orders are a
    few percent from double precision. The bound tells a missing term."""
    model = build(solver, ansatz="real")
    assert model.layers[0].c_dtype == torch.bfloat16
    ref = in_double(model, ansatz="real")
    want = pinn_gradients(ref)
    assert_term_matters(want, pinn_gradients(ref, derivative_term=False), by=0.9)
    assert_close(pinn_gradients(model), want, 0.3)


@pytest.mark.parametrize("reps", [2, 16], ids=["reps2", "reps16"])
@pytest.mark.parametrize("solver", ["exact", "te"])
def test_exact_and_te_train_the_pinn_loss(solver, reps):
    """Against the exact solver in double precision. At reps=16 te samples its
    Fourier coefficients through the flash kernels, first order."""
    model = build(solver, reps=reps)
    ref = in_double(model, reps=reps)
    want = pinn_gradients(ref)
    assert_term_matters(want, pinn_gradients(ref, derivative_term=False))
    assert_close(pinn_gradients(model), want, 1e-3)


def gradient_penalty_gradients(model):
    """Gradients of u^2 + |d u^2 / d parameters|^2."""
    parameters = trainable(model)
    loss = model(model_inputs(model)).square().sum()
    gradients = torch.autograd.grad(loss, parameters, create_graph=True)
    loss = loss + sum(grad.square().sum() for grad in gradients)
    return torch.autograd.grad(loss, parameters)


@pytest.mark.parametrize("solver", [*FUSED, pytest.param("te", marks=needs_triton)])
def test_parameter_gradient_penalty_trains(solver):
    """On the gradients in every parameter. Past reps=15 te samples its
    Fourier coefficients through the flash kernels, and has their second
    derivatives in its parameters."""
    options = dict(preact_trainable=True, ba_trainable=True)
    if solver == "te":  # te has no trainable pre-activations
        options = dict(reps=16)
    model = build(solver, **options)
    want = gradient_penalty_gradients(in_double(model, **options))
    assert_close(gradient_penalty_gradients(model), want, MODEL[solver])


@needs_triton
def test_te_coefficient_kernel_refuses_a_parameter_gradient_penalty():
    """Up to reps=15 te's own kernel computes the coefficients, first order."""
    with pytest.raises(RuntimeError, match="no second derivatives"):
        gradient_penalty_gradients(build("te", reps=2))


def second_input_derivative(model, create_graph=False):
    """d/dx of the sum of du/dx: the rows of the Hessian of u in x, summed."""
    x = model_inputs(model).requires_grad_()
    (du,) = torch.autograd.grad(model(x).sum(), x, create_graph=True)
    return torch.autograd.grad(du.sum(), x, create_graph=create_graph)


@pytest.mark.parametrize("solver", FUSED)
def test_second_input_derivative_matches_exact(solver):
    model = build(solver)
    want = second_input_derivative(in_double(model))
    assert_close(second_input_derivative(model), want, MODEL[solver])


def direction(tensor):
    """A fixed direction of the shape and dtype of ``tensor``."""
    g = torch.Generator().manual_seed(2)
    return torch.randn(tensor.shape, generator=g).to(tensor)


def input_hessian_products(model, create_graph=False):
    """The Hessian of sum(u^2) in x times a direction: from the right, which
    torch.autograd.functional.hvp takes with the double-backward trick (the
    gradient differentiated under a dummy cotangent, and the result in that
    cotangent), and from the left."""
    x = model_inputs(model)
    args = (lambda x: model(x).square().sum(), x, direction(x))
    return hvp(*args, create_graph=create_graph)[1], vhp(*args)[1]


def jvp_loss_gradients(model):
    """Gradients of the squared directional derivative of u in x, which
    torch.autograd.functional.jvp takes with the same trick."""
    x = model_inputs(model)
    _, du = jvp(model, x, direction(x), create_graph=True)
    return torch.autograd.grad(du.square().sum(), trainable(model))


def parameter_hessian_product(model):
    """The Hessian of sum(u^2) in the parameters times a direction, with the
    trick written out."""
    parameters = trainable(model)
    loss = model(model_inputs(model)).square().sum()
    gradients = torch.autograd.grad(loss, parameters, create_graph=True)
    dummy = [torch.zeros_like(grad, requires_grad=True) for grad in gradients]
    products = torch.autograd.grad(gradients, parameters, dummy, create_graph=True)
    return torch.autograd.grad(products, dummy, [direction(d) for d in dummy])


PRODUCTS = [input_hessian_products, jvp_loss_gradients, parameter_hessian_product]


@pytest.mark.parametrize("options", ["default", "fast_measure"])
@pytest.mark.parametrize("product", PRODUCTS)
@pytest.mark.parametrize("solver", FUSED)
def test_double_backward_products_match_exact(solver, product, options):
    """Each differentiates what the second-order kernels return, the solver's
    and its kernel activation's, and needs second derivatives only. Their
    errors are half those of the gradients of a loss, and so is the bound."""
    model = build(solver, **MODELS[options])
    want = product(in_double(model, **MODELS[options]))
    assert_close(product(model), want, MODEL[solver] / 2)


@pytest.mark.parametrize("second", [second_input_derivative, input_hessian_products])
@pytest.mark.parametrize("base_activation", [torch.nn.SiLU(), "silu"], ids=str)
@pytest.mark.parametrize("solver", FUSED)
def test_loss_on_a_second_input_derivative_raises(solver, base_activation, second):
    """Its gradient needs third derivatives. With a torch.nn activation the
    solver's kernel is the only one that has none, and with its kernel
    activation the one a backward to the parameters meets first: it names
    what has. In one layer the cotangent of the solver's gradient is constant."""
    for width in ((2, 3, 1), (2, 1)):
        model = build(solver, width, base_activation=base_activation)
        d2u, *_ = second(model, create_graph=True)
        assert d2u.requires_grad
        with pytest.raises(RuntimeError, match=solver_message(solver)):
            torch.autograd.grad(d2u.square().sum(), trainable(model))


# ---------------------------------------------------------------------------
# The solvers
# ---------------------------------------------------------------------------

SOLVER_TENSORS = ("x", "theta", "preacts_weight", "preacts_bias")
SOLVER_LEAVES = (*SOLVER_TENSORS, "factor")


def solver_tensors(ansatz="pz_encoding", rounded_to=torch.float32, batch=BATCH, pad=0):
    """x, theta, preacts_weight and preacts_bias as the layer hands them over,
    and a factor on the output: what the gradient handed to the backward,
    grad_output, depends on. In float32, with values of ``rounded_to``.
    ``pad`` adds what no circuit reads: entries to every layer of theta, and
    layers to the pre-activations."""
    torch.manual_seed(0)
    last = (2 if ansatz == "pz_encoding" else 1) + pad
    axis = REPS if ansatz == "real" else REPS + 1
    tensors = dict(
        x=torch.rand(batch, IN_DIM, device="cuda"),
        theta=torch.rand(OUT_DIM, IN_DIM, axis, last, device="cuda"),
        preacts_weight=torch.rand(OUT_DIM, IN_DIM, REPS + pad, device="cuda") + 0.5,
        preacts_bias=torch.rand(OUT_DIM, IN_DIM, REPS + pad, device="cuda"),
        factor=torch.rand(IN_DIM, device="cuda") + 0.5,
    )
    return {name: t.to(rounded_to).float() for name, t in tensors.items()}


def solve(solver, tensors, ansatz="pz_encoding", **kwargs):
    options = {"preacts_trainable": True, "fast_measure": False, **kwargs}
    args = [tensors[name] for name in SOLVER_TENSORS]
    options["out_dim"] = tensors["theta"].shape[0]
    return get_solver(solver)(*args, REPS, ansatz=ansatz, **options)


def weighted_sum(tensors):
    """Their sum under random weights, which the seed set before it fixes."""
    return sum((t * torch.rand(t.shape, device="cuda")).sum() for t in tensors)


def second_derivatives(solver, tensors, wrt, leaves, ansatz="pz_encoding", **kwargs):
    """Gradients in ``leaves`` of <d sum(out) / d ``wrt``, weights>, where out
    is the solver's output times the factor. The weights are fixed: the result
    is second derivatives alone, without the error of the first-order kernel.
    Only the tensors named need a gradient."""
    tensors = {
        name: tensor.clone().requires_grad_(name in (*wrt, *leaves))
        for name, tensor in tensors.items()
    }
    wrt, leaves = ([tensors[name] for name in names] for names in (wrt, leaves))
    out = tensors["factor"] * solve(solver, tensors, ansatz, **kwargs)
    gradients = torch.autograd.grad(out.sum(), wrt, create_graph=True)
    torch.manual_seed(1)
    return torch.autograd.grad(weighted_sum(gradients), leaves)


def from_exact(function, tensors, *args, **kwargs):
    """``function`` of the exact solver in double precision."""
    tensors = {name: tensor.double() for name, tensor in tensors.items()}
    return function("exact", tensors, *args, dtype=torch.complex128, **kwargs)


def exact_second_derivatives(*args, **kwargs):
    return from_exact(second_derivatives, *args, **kwargs)


@pytest.mark.parametrize("only", [*SOLVER_TENSORS, "grad_output"])
@pytest.mark.parametrize("solver", FUSED)
def test_solver_second_derivative_reaches_each_tensor(solver, only):
    """One tensor at a time is the only one that needs a gradient, as theta is
    in a first layer and x behind a frozen one."""
    tensors = solver_tensors()
    # The solver has a backward only if one of its tensors needs a gradient:
    # for grad_output that is x, which is not asked for afterwards.
    wrt, leaf = ("x", "factor") if only == "grad_output" else (only, only)
    got = second_derivatives(solver, tensors, [wrt], [leaf])
    want = exact_second_derivatives(tensors, [wrt], [leaf])
    assert_close(got, want, KERNEL[solver])


@pytest.mark.parametrize("fast_measure", [False, True], ids=["z", "fast_measure"])
@pytest.mark.parametrize("ansatz", ANSATZES)
@pytest.mark.parametrize("solver", FUSED)
def test_solver_second_derivatives_match_exact(solver, ansatz, fast_measure):
    """The gradient in each tensor alone, then all four, differentiated in the
    four tensors and in grad_output: every block of the second derivative."""
    tensors = solver_tensors(ansatz)
    options = dict(ansatz=ansatz, fast_measure=fast_measure)
    for wrt in [*([name] for name in SOLVER_TENSORS), SOLVER_TENSORS]:
        got = second_derivatives(solver, tensors, wrt, SOLVER_LEAVES, **options)
        want = exact_second_derivatives(tensors, wrt, SOLVER_LEAVES, **options)
        assert_close(got, want, KERNEL[solver])


@pytest.mark.parametrize("solver", FUSED)
def test_solver_second_derivatives_match_exact_over_several_batch_blocks(solver):
    """A kernel program takes 32 rows of the batch at these sizes, and cute's
    64 from 64 rows on: over 72 rows several programs add to every sum over
    the batch, and the last one is masked in part."""
    args = (solver_tensors(batch=72), SOLVER_TENSORS, SOLVER_LEAVES)
    got = second_derivatives(solver, *args)
    assert_close(got, exact_second_derivatives(*args), KERNEL[solver])


@pytest.mark.parametrize("ansatz", ANSATZES)
@pytest.mark.parametrize("solver", FUSED)
def test_solver_second_derivatives_with_frozen_preacts_match_exact(solver, ansatz):
    """Without trainable pre-activations pz and real encode x alone, whatever
    the pre-activation tensors hold, and rpz still encodes w * x + b."""
    tensors = solver_tensors(ansatz)
    args = (tensors, ["x", "theta"], ["x", "theta", "factor"], ansatz)
    got = second_derivatives(solver, *args, preacts_trainable=False)
    want = exact_second_derivatives(*args, preacts_trainable=False)
    assert_close(got, want, KERNEL[solver])


@pytest.mark.parametrize(
    "c_dtype", [torch.bfloat16, torch.float8_e4m3fn], ids=["bfloat16", "fp8"]
)
@pytest.mark.parametrize("ansatz", ANSATZES)
@pytest.mark.parametrize("solver", FUSED)
def test_reduced_precision_solver_second_derivatives_match_exact(
    solver, ansatz, c_dtype
):
    """Both modes round the solver's inputs to bfloat16 and return bfloat16.
    The second-order kernel computes in float32 on the rounded inputs, as the
    first-order kernels do, and stores no states: its results in the four
    tensors are those of the exact solver on the rounded tensors, as accurate
    as in float32, and the one in grad_output is rounded to the dtype of the
    output, which keeps eight bits."""
    tensors = solver_tensors(ansatz)
    rounded = solver_tensors(ansatz, rounded_to=torch.bfloat16)
    # grad_output has the dtype of the output: a factor that bfloat16 holds.
    tensors["factor"] = rounded["factor"]
    args = (SOLVER_TENSORS, SOLVER_LEAVES, ansatz)
    *got, got_factor = second_derivatives(solver, tensors, *args, dtype=c_dtype)
    *want, want_factor = exact_second_derivatives(rounded, *args)
    assert_close(got, want, KERNEL[solver])
    assert_close([got_factor], [want_factor], 1e-2)


@pytest.mark.parametrize("ansatz", ANSATZES)
@pytest.mark.parametrize("solver", FUSED[:2])
def test_solver_second_derivatives_match_exact_on_padded_tensors(solver, ansatz):
    """The Triton and cuTile kernels address theta and the pre-activations by
    stride, as the exact solver indexes them: what no circuit reads changes
    nothing, and its own second derivatives are zero."""
    args = (solver_tensors(ansatz, pad=1), SOLVER_TENSORS, SOLVER_LEAVES, ansatz)
    got = second_derivatives(solver, *args)
    assert_close(got, exact_second_derivatives(*args), KERNEL[solver])


@pytest.mark.parametrize("solver", FUSED)
def test_fast_measure_second_derivative_next_to_a_real_zero_amplitude(solver):
    """rpz circuits with x = 0 and no bias have real amplitudes, and their Ry
    angles add up: pi/6 and pi/3, with four float32 neighbours of each on
    either side, leave one amplitude within 1e-6 of zero. There |a| has a kink
    and, on either side, the second derivative of plus or minus a. The kernels
    take the tangent of a / |a| across a, which is exactly zero for a real
    one: no rounding is left for 1 / |a| to amplify."""
    steps = torch.arange(-4, 5, dtype=torch.float64) * 2.0**-24
    theta = torch.zeros(9, 9, REPS + 1, 1)
    theta[:, :, 0, 0] = (torch.pi / 6 + steps)[:, None]
    theta[:, :, 1, 0] = (torch.pi / 3 + 2 * steps)[None, :]
    tensors = dict(x=torch.zeros(1, 9), theta=theta, factor=torch.ones(9))
    tensors["preacts_weight"] = torch.ones(9, 9, REPS)
    tensors["preacts_bias"] = torch.zeros(9, 9, REPS)
    tensors = {name: tensor.to("cuda") for name, tensor in tensors.items()}
    args = (tensors, ["theta"], ["theta"], "rpz_encoding")
    got = second_derivatives(solver, *args, fast_measure=True)
    want = exact_second_derivatives(*args, fast_measure=True)
    assert_close(got, want, KERNEL[solver])


def differentiated_second_order(solver, tensors, ansatz, needed, **kwargs):
    """Under create_graph=True and for cotangents v that need a gradient, the
    second-order kernel returns H(G) v in the four tensors and, in grad_output
    (here in the factor), J v. The two, J v differentiated in the tensors, then
    J v, H(G) v and both at once in v; with H(G) v and what else it depends on.
    Of the tensors, those ``needed`` need a gradient: no J v without the factor."""
    leaves = [t.clone().requires_grad_(name in needed) for name, t in tensors.items()]
    out = leaves[-1] * solve(solver, dict(zip(tensors, leaves)), ansatz, **kwargs)
    leaves = [leaf for leaf in leaves if leaf.requires_grad]
    p = leaves[: len(leaves) - ("factor" in needed)]
    gradients = torch.autograd.grad(out.sum(), p, create_graph=True)
    torch.manual_seed(1)
    v = [torch.rand(g.shape, device="cuda").to(g).requires_grad_() for g in gradients]
    product = sum((g * c).sum() for g, c in zip(gradients, v))
    got = torch.autograd.grad(product, leaves, create_graph=True)
    h_v, j_v = got[: len(p)], got[len(p) :]
    for results, inputs in ((j_v, p), (j_v, v), (h_v, v), ([*j_v, *h_v], v)):
        if results:
            got += torch.autograd.grad(weighted_sum(results), inputs, retain_graph=True)
    return got, h_v, leaves


@pytest.mark.parametrize("ansatz", ANSATZES)
@pytest.mark.parametrize("solver", FUSED)
def test_solver_second_derivatives_differentiate_where_kernels_suffice(solver, ansatz):
    """J v is a first derivative: the second-order kernel differentiates it in
    the tensors and the backward kernel in v. H(G) v is linear in v, with a
    symmetric H(G). Its derivative in the tensors is a third one and no kernel
    has the one in grad_output: both raise, neither is silently zero."""
    tensors, variants = solver_tensors(ansatz), [SOLVER_LEAVES]
    if ansatz == "rpz_encoding":  # one tensor alone, with the factor and without
        variants += [[t, *rest] for t in SOLVER_TENSORS for rest in (["factor"], [])]
    for needed in variants:
        got, h_v, leaves = differentiated_second_order(solver, tensors, ansatz, needed)
        want, _, _ = from_exact(differentiated_second_order, tensors, ansatz, needed)
        assert_close(got, want, KERNEL[solver])
        for result in h_v:
            assert result.requires_grad
            for leaf in leaves:
                with pytest.raises(RuntimeError, match=solver_message(solver)):
                    torch.autograd.grad(result.sum(), leaf, retain_graph=True)
    # In bfloat16 the backward kernel behind J^T w rounds its inputs, as the
    # forward does, and keeps three digits. From 64 to 128 bfloat16 holds
    # halves: a quarter of a radian from an x in between.
    far = dict(tensors, x=64 + 64 * tensors["x"])
    rounded = {name: tensor.bfloat16().float() for name, tensor in far.items()}
    far["factor"], args = rounded["factor"], (ansatz, SOLVER_LEAVES)
    got, _, _ = differentiated_second_order(solver, far, *args, dtype=torch.bfloat16)
    want, _, _ = from_exact(differentiated_second_order, rounded, *args)
    assert_close(got, want, 5e-2)


def stack(first, second, **kwargs):
    """Two layers on their own solvers. torch.nn activations, so that the
    solver's kernel is the only one."""
    options = dict(reps=REPS, fast_measure=False, seed=1, device="cuda", **kwargs)
    options["base_activation"] = torch.nn.SiLU()
    return torch.nn.Sequential(
        QKANLayer(2, 3, solver=first, **options),
        QKANLayer(3, 1, solver=second, **options),
    )


@pytest.mark.parametrize("position", [1, 0], ids=["behind", "in_front"])
@pytest.mark.parametrize("solver", FUSED)
def test_frozen_fused_layer_next_to_an_exact_layer_trains(solver, position):
    """The fused layer's gradient depends on the parameters of the exact layer
    through its input alone when it is behind that layer, and through the
    gradient it is handed alone when it is in front."""
    solvers = ["exact", "exact"]
    solvers[position] = solver
    pair = stack(*solvers)
    ref = stack("exact", "exact", c_dtype=torch.complex128, p_dtype=torch.float64)
    ref.load_state_dict(pair.state_dict())
    for layers in (pair, ref):
        layers[position].requires_grad_(False)
    want = pinn_gradients(ref)
    assert_term_matters(want, pinn_gradients(ref, derivative_term=False))
    assert_close(pinn_gradients(pair), want, KERNEL[solver])


# ---------------------------------------------------------------------------
# The base activations
# ---------------------------------------------------------------------------

TORCH_ACTIVATIONS = {
    "silu": torch.nn.SiLU(),
    "gelu_exact": torch.nn.GELU(),
    "gelu_tanh": torch.nn.GELU(approximate="tanh"),
    "tanh": torch.nn.Tanh(),
    "sigmoid": torch.nn.Sigmoid(),
    "relu": torch.nn.ReLU(),
}


def activation_leaves(dtype=torch.float32):
    """x, and a scale on the output: what the gradient handed to the backward
    depends on. x fills two programs of the Triton and cuTile kernels, which
    take 1024 elements each."""
    g = torch.Generator().manual_seed(0)
    x = torch.randn(350, 3, generator=g).to("cuda", dtype).requires_grad_()
    scale = (torch.rand(3, generator=g) + 0.5).to("cuda", dtype).requires_grad_()
    return x, scale


def activation_penalty(activation, dtype=torch.float32):
    """Gradients in x and scale of y^2 + (dy/dx)^2 for y = act(x) * scale, and
    the derivative in scale of the second."""
    x, scale = activation_leaves(dtype)
    y = activation(x) * scale
    (grad,) = torch.autograd.grad(y.sum(), x, create_graph=True)
    loss = y.square().sum() + grad.square().sum()
    in_x, in_scale = torch.autograd.grad(loss, [x, scale], create_graph=True)
    return in_x, in_scale, *torch.autograd.grad(in_scale.sum(), scale)


@pytest.mark.parametrize("kind", TORCH_ACTIVATIONS)
@pytest.mark.parametrize("solver", FUSED)
def test_base_activation_second_derivatives_match_torch(solver, kind):
    """In x from the second-order kernel. In scale from the gradient kernel on
    another gradient: the gradient is linear in the one it is handed, so that
    direction has every order, which is all there is for relu."""
    got = activation_penalty(make_base_activation(kind, solver))
    want = activation_penalty(TORCH_ACTIVATIONS[kind], torch.float64)
    assert_close(got, want, ACTIVATION[solver])


@pytest.mark.parametrize("solver", FUSED)
def test_base_activation_third_derivative_in_x_raises(solver):
    """The message names the solver to switch to before the torch.nn
    activation."""
    x, _ = activation_leaves()
    activation = make_base_activation("silu", solver)
    (first,) = torch.autograd.grad(activation(x).sum(), x, create_graph=True)
    (second,) = torch.autograd.grad(first.sum(), x, create_graph=True)
    assert second.requires_grad
    message = (
        rf"{type(activation).__name__} \(the base activation of solver='{solver}'\) "
        "has first and second derivatives only.*; use solver='exact'.*torch.nn activation"
    )
    with pytest.raises(RuntimeError, match=message):
        torch.autograd.grad(second.sum(), x)


def activation_second_derivative_gradients(activation, needed, dtype=torch.float32):
    """Of the square of v * G * act''(x), the second derivative under
    create_graph=True, in what it is handed: in scale, for the gradient G of
    the backward, and in a cotangent v. Those ``needed`` need a gradient."""
    x, scale = activation_leaves(dtype)
    g = torch.Generator().manual_seed(1)
    leaves = dict(scale=scale.detach(), v=torch.rand(x.shape, generator=g).to(x))
    inputs = [leaves[name].requires_grad_() for name in needed]
    y = activation(x) * leaves["scale"]
    (first,) = torch.autograd.grad(y.sum(), x, create_graph=True)
    (second,) = torch.autograd.grad((first * leaves["v"]).sum(), x, create_graph=True)
    return torch.autograd.grad(second.square().sum(), inputs)


@pytest.mark.parametrize("kind", [kind for kind in TORCH_ACTIVATIONS if kind != "relu"])
@pytest.mark.parametrize("solver", FUSED)
def test_base_activation_second_derivative_has_derivatives_but_in_x(solver, kind):
    """It is linear in G and in v: its derivative in each is the second-order
    kernel on another G or v. A backward that stops at them does not meet
    what raises for x. Both need a gradient, then one alone."""
    activation, reference = make_base_activation(kind, solver), TORCH_ACTIVATIONS[kind]
    for needed in (["scale", "v"], ["scale"], ["v"]):
        got = activation_second_derivative_gradients(activation, needed)
        want = activation_second_derivative_gradients(reference, needed, torch.float64)
        assert_close(got, want, ACTIVATION[solver])


@pytest.mark.parametrize("solver", FUSED)
def test_relu_base_activation_second_derivative_in_x_is_zero(solver):
    """As torch.nn.ReLU's."""
    x, _ = activation_leaves()
    y = make_base_activation("relu", solver)(x)
    (first,) = torch.autograd.grad(y.sum(), x, create_graph=True)
    (second,) = torch.autograd.grad(first.sum(), x)
    assert second.shape == x.shape and not second.any()


@pytest.mark.parametrize("solver", FUSED)
def test_relu_base_activation_has_higher_derivatives(solver):
    """relu's gradient does not depend on x, and has every order in the
    gradient it is handed: a third derivative in it."""

    def third_derivative(activation, dtype=torch.float32):
        x, scale = activation_leaves(dtype)
        y = activation(x * scale) * scale
        (first,) = torch.autograd.grad(y.sum(), x, create_graph=True)
        penalty = first.square().sum()
        (second,) = torch.autograd.grad(penalty, scale, create_graph=True)
        return torch.autograd.grad(second.square().sum(), scale)

    got = third_derivative(make_base_activation("relu", solver))
    want = third_derivative(TORCH_ACTIVATIONS["relu"], torch.float64)
    assert_close(got, want, ACTIVATION[solver])


# ---------------------------------------------------------------------------
# The fused epilogue
# ---------------------------------------------------------------------------

EPILOGUE_INPUTS = ("postacts", "eff_pw", "pb", "base_input", "base_w")


def epilogue_output(epilogue, strided, dtype=torch.float32, needed=None):
    """sum(out * grad_out) and its leaves, of which those named in ``needed``
    need a gradient: all of them by default. The gradient handed to the
    backward is grad_out."""
    g = torch.Generator().manual_seed(0)
    shapes = dict(
        postacts=(IN_DIM, OUT_DIM, BATCH) if strided else (BATCH, OUT_DIM, IN_DIM),
        eff_pw=(OUT_DIM, IN_DIM),
        pb=(OUT_DIM, IN_DIM),
        base_input=(BATCH, IN_DIM),
        base_w=(OUT_DIM, IN_DIM),
        grad_out=(OUT_DIM,),
    )
    leaves = {
        name: torch.randn(*shape, generator=g)
        .to("cuda", dtype)
        .requires_grad_(needed is None or name in needed)
        for name, shape in shapes.items()
    }
    args = [leaves[name] for name in EPILOGUE_INPUTS]
    if strided:  # batch innermost, as the exact solver returns postacts
        args[0] = args[0].permute(2, 1, 0)
    return (epilogue(*args) * leaves["grad_out"]).sum(), leaves


def eager_epilogue(postacts, eff_pw, pb, base_input, base_w):
    return ((postacts + pb) * eff_pw).sum(dim=2) + base_input @ base_w.T


def epilogue_penalty(epilogue, strided, wrt, through, dtype=torch.float32):
    """Gradients in the tensors ``through`` of sum(out) plus the squared
    gradients of sum(out) in the tensors ``wrt``. Only the tensors named need
    a gradient."""
    out, leaves = epilogue_output(epilogue, strided, dtype, (*wrt, *through))
    wrt, through = ([leaves[name] for name in names] for names in (wrt, through))
    gradients = torch.autograd.grad(out, wrt, create_graph=True)
    penalty = sum(grad.square().sum() for grad in gradients)
    return torch.autograd.grad(out + penalty, through)


@needs_triton
@pytest.mark.parametrize("through", [*EPILOGUE_INPUTS, "grad_out"])
@pytest.mark.parametrize("wrt", EPILOGUE_INPUTS)
@pytest.mark.parametrize("strided", [False, True], ids=["contiguous", "strided"])
def test_fused_epilogue_second_derivatives_match_eager(strided, wrt, through):
    """Every gradient differentiated in every tensor: the three of the kernel,
    whose derivatives are the epilogue's kernels on other inputs, and the two
    matmuls, which torch differentiates. The two tensors of a case are the
    only ones that need a gradient, as postacts do not behind a frozen layer."""
    got = epilogue_penalty(QKANEpilogue.apply, strided, [wrt], [through])
    want = epilogue_penalty(eager_epilogue, strided, [wrt], [through], torch.float64)
    assert_close(got, want, KERNEL["epilogue"])


@needs_triton
@pytest.mark.parametrize("strided", [False, True], ids=["contiguous", "strided"])
def test_fused_epilogue_second_derivatives_of_all_gradients_match_eager(strided):
    """The five gradients differentiated together, where every tensor needs a
    gradient: the kernel's three each have a cotangent then, and what they
    give grad_out adds up."""
    args = (strided, EPILOGUE_INPUTS, [*EPILOGUE_INPUTS, "grad_out"])
    got = epilogue_penalty(QKANEpilogue.apply, *args)
    want = epilogue_penalty(eager_epilogue, *args, torch.float64)
    assert_close(got, want, KERNEL["epilogue"])


def epilogue_third_derivatives(epilogue, strided, dtype=torch.float32):
    """out is linear in each of postacts, eff_pw and grad_out: its gradient in
    the first, differentiated in the second, and that in the last two."""
    out, leaves = epilogue_output(epilogue, strided, dtype)
    eff_pw, grad_out = leaves["eff_pw"], leaves["grad_out"]
    (first,) = torch.autograd.grad(out, leaves["postacts"], create_graph=True)
    (second,) = torch.autograd.grad(first.square().sum(), eff_pw, create_graph=True)
    return torch.autograd.grad(second.square().sum(), [eff_pw, grad_out])


@needs_triton
@pytest.mark.parametrize("strided", [False, True], ids=["contiguous", "strided"])
def test_fused_epilogue_third_derivatives_match_eager(strided):
    got = epilogue_third_derivatives(QKANEpilogue.apply, strided)
    want = epilogue_third_derivatives(eager_epilogue, strided, torch.float64)
    assert_close(got, want, KERNEL["epilogue"])


# The exact solver returns strided postacts for pz and, with one output as
# here, contiguous ones for real.
@needs_triton
@pytest.mark.parametrize("ansatz", ["pz_encoding", "real"])
def test_fused_epilogue_behind_exact_trains_a_postact_weight_penalty(ansatz):
    """The gradient in the postact weights is a sum over postacts: a penalty
    on it depends on theta through postacts alone."""
    options = dict(width=(2, 1), ansatz=ansatz, postact_weight_trainable=True)

    def gradients(model):
        layer = model.layers[0]
        u = model(model_inputs(model))
        (grad,) = torch.autograd.grad(u.sum(), layer.postact_weights, create_graph=True)
        return torch.autograd.grad(grad.square().sum(), layer.theta)

    model = build("epilogue", c_dtype=torch.float32, **options)
    want = gradients(in_double(model, **options))
    assert_close(gradients(model), want, KERNEL["epilogue"])


# ---------------------------------------------------------------------------
# First-order training, and create_graph=True without a second derivative
# ---------------------------------------------------------------------------


def first_order_gradients(model, create_graph=False):
    x = model_inputs(model).requires_grad_()
    loss = model(x).square().sum()
    return torch.autograd.grad(loss, [x, *trainable(model)], create_graph=create_graph)


@pytest.mark.parametrize("route", ROUTES)
def test_first_order_gradients_are_unchanged(route):
    """create_graph=True alone neither refuses nor changes the gradients."""
    model, ref = build(route, ba_trainable=True), build("exact", ba_trainable=True)
    got = first_order_gradients(model)
    assert_close(got, first_order_gradients(ref), 1e-4)
    # Not bit for bit: some kernels sum grad_x with atomics, and torch orders
    # its own backward differently under create_graph=True.
    assert_close(first_order_gradients(model, create_graph=True), got, 1e-5)


@pytest.mark.parametrize("route", ROUTES)
def test_penalty_on_another_layers_gradient_trains(route):
    """A penalty on the gradient of an exact layer behind a fused one needs
    the fused layer's first derivatives only, also under create_graph=True."""

    def layers(first):
        fused = first == "epilogue"
        pair = stack("exact" if fused else first, "exact")
        pair[0].set_fused_epilogue(fused)
        return pair

    def gradients(pair, penalty=True):
        loss = pair(inputs()).square().sum()
        thetas = [layer.theta for layer in pair]
        if penalty:
            # create_graph=True runs the first layer's backward in grad mode.
            _, grad = torch.autograd.grad(loss, thetas, create_graph=True)
            loss = loss + grad.square().sum()
        return torch.autograd.grad(loss, thetas)

    pair, ref = layers(route), layers("exact")
    want = gradients(ref)
    assert_term_matters(want, gradients(ref, penalty=False))
    assert_close(gradients(pair), want, 1e-4)


def kernel_gradient_model(route):
    """A model whose trainable parameters get their gradients from the kernels
    of ``route``: the solver's in theta and the pre-activations (several
    gradients of one node), and the epilogue's in the postact weights and bias."""
    options = {}
    if route == "epilogue":
        options = dict(postact_weight_trainable=True, postact_bias_trainable=True)
    elif route != "te":  # te has no trainable pre-activations
        options = dict(preact_trainable=True)
    return build(route, **options)


def scale_in_place(gradients, parameters):
    for grad in gradients:
        grad.mul_(0.5)


def detach_in_place(gradients, parameters):
    for grad in gradients:
        grad.detach_()


def step_and_zero(gradients, parameters):
    for parameter, grad in zip(parameters, gradients):
        parameter.grad = grad
    optimizer = torch.optim.SGD(parameters, lr=1e-3)
    optimizer.step()
    optimizer.zero_grad(set_to_none=False)


IN_PLACE = [scale_in_place, detach_in_place, step_and_zero]


@pytest.mark.parametrize("use", IN_PLACE)
@pytest.mark.parametrize("route", [*ROUTES, pytest.param("te", marks=needs_triton)])
def test_create_graph_gradients_can_be_used_in_place(route, use):
    """The gradients a kernel computed are tensors of their own, as the exact
    solver's are: not views, which torch refuses to modify or detach in place.
    te's coefficient kernel hands its gradient in theta over the same way."""
    model = kernel_gradient_model(route)
    parameters = trainable(model)
    loss = model(inputs()).square().sum()
    use(torch.autograd.grad(loss, parameters, create_graph=True), parameters)


@pytest.mark.parametrize("use", IN_PLACE)
@pytest.mark.parametrize("solver", FUSED)
def test_base_activation_create_graph_gradient_can_be_used_in_place(solver, use):
    """No parameter of a model gets its gradient straight from the activation
    kernel: the input of the activation does, and from the second-order
    kernel the gradient of that."""
    x, _ = activation_leaves()
    y = make_base_activation("silu", solver)(x)
    (first,) = torch.autograd.grad(y.sum(), x, create_graph=True)
    use(torch.autograd.grad(first.sum(), x, create_graph=True), [x])
    use([first], [x])


def qkan_functions(base=torch.autograd.Function):
    """Every autograd Function of qkan."""
    for cls in base.__subclasses__():
        if cls.__module__.startswith("qkan."):
            yield cls
        yield from qkan_functions(cls)


@pytest.mark.parametrize("route", ROUTES)
def test_second_order_kernels_run_for_second_derivatives_only(route, monkeypatch):
    """A plain backward is the first-order kernels and nothing else: it applies
    no Function and launches no second-order kernel. create_graph=True alone
    applies the Functions the gradients come from. A second derivative
    launches the second-order kernels of the solver and of its activation,
    which the fused epilogue has none of, without the Functions that make
    their results differentiable."""
    from qkan.qkan_epilogue import _QKANEpilogueGrad
    from qkan.solver import _double_backward as wiring

    calls = []

    def counted(original, label):
        def call(*args, **kwargs):
            calls.append(label)
            return original(*args, **kwargs)

        return call

    model = kernel_gradient_model(route)  # first: it imports its activation
    for cls in qkan_functions():
        monkeypatch.setattr(cls, "forward", staticmethod(counted(cls.forward, cls)))
    # The second-order kernel of every solver and activation, as read from the
    # kernels a backward is handed.
    for cls, kernel in (
        (wiring.SolverKernels, "second_order"),
        (wiring.ActivationKernels, "backward2"),
    ):
        read = getattr(cls, kernel).__get__
        count = property(lambda k, read=read, kernel=kernel: counted(read(k), kernel))
        monkeypatch.setattr(cls, kernel, count)

    def backward_calls(create_graph):
        loss = model(inputs().requires_grad_()).square().sum()
        calls.clear()
        torch.autograd.grad(loss, trainable(model), create_graph=create_graph)
        return set(calls)

    assert not backward_calls(create_graph=False)
    functions = backward_calls(create_graph=True)
    first_order = {wiring._SolverBackward, wiring._ActivationGrad, _QKANEpilogueGrad}
    assert functions and functions <= first_order
    calls.clear()
    pinn_gradients(model)
    kernels = {"second_order", "backward2"} if route != "epilogue" else set()
    assert {label for label in calls if isinstance(label, str)} == kernels
    differentiable = {wiring._SolverSecondOrder, wiring._ActivationGrad2}
    assert not {*differentiable, wiring._MissingDerivative} & set(calls)


@needs_cute
@pytest.mark.parametrize(
    "base_activation", [torch.nn.SiLU(), "silu"], ids=["solver", "activation"]
)
def test_older_cute_extension_asks_for_a_rebuild(base_activation, monkeypatch):
    """A qkan._C without the second-order kernels: first-order training works,
    and the second backward names the rebuild, whether the solver or, as in a
    default model, its kernel activation is the first to need one."""
    from qkan.solver.cute.cute_ops import _get_ext

    for name in dir(_get_ext()):
        if name.endswith(("_second_order", "_backward2")):
            monkeypatch.delattr(_get_ext(), name)
    model = build("cute", base_activation=base_activation)
    want = first_order_gradients(build("exact", base_activation=base_activation))
    assert_close(first_order_gradients(model), want, 1e-4)
    assert_close(first_order_gradients(model, create_graph=True), want, 1e-4)
    text = r"qkan\._C\) has no second-order kernels.*rebuild it .*QKAN_FORCE_BUILD=TRUE"
    with pytest.raises(RuntimeError, match=text):
        pinn_gradients(model)
