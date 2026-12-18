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
``create_graph=True`` a loss on a derivative of the model trained without that
term. Differentiating those gradients raises instead; first-order training and
``create_graph=True`` backwards that never differentiate them are unchanged,
and ``exact`` and ``te`` differentiate twice.

Each gradient is tied to the tensors it is a function of and to no other: a
missing tie drops a term silently, one too many refuses a correct result.
"""

import pytest

pytest.importorskip("torch")

import torch  # noqa: E402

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

FUSED = [
    pytest.param("flash", marks=needs_triton),
    pytest.param(
        "cutile", marks=pytest.mark.skipif(not _CUTILE_AVAILABLE, reason="no cuda-tile")
    ),
    pytest.param(
        "cute",
        marks=pytest.mark.skipif(not _CUTE_AVAILABLE, reason="no CuTe extension"),
    ),
]
# A fused solver, or the fused epilogue behind the exact solver.
ROUTES = [*FUSED, pytest.param("epilogue", marks=needs_triton)]
ACTIVATIONS = {
    "flash": "TritonActivation",
    "cutile": "CuTileActivation",
    "cute": "CuTeActivation",
}
BATCH, OUT_DIM, IN_DIM, REPS = 8, 2, 3, 2


def inputs():
    g = torch.Generator().manual_seed(0)
    return (torch.rand(16, 2, generator=g) * 2 - 1).to("cuda")


def build(route, width=(2, 3, 1), **kwargs):
    """The model of the issue on one route. The seed gives every route the
    same weights, so ``build("exact", ...)``, the exact solver with the eager
    epilogue, is the reference."""
    options = dict(fast_measure=False, seed=1, device="cuda", **kwargs)
    width = list(width)
    model = QKAN(width, solver="exact" if route == "epilogue" else route, **options)
    for layer in model.layers:
        layer.set_fused_epilogue(route == "epilogue")
    return model


def trainable(model):
    return [p for p in model.parameters() if p.requires_grad]


def pinn_gradients(model, derivative_term=True):
    """Gradients of the issue's loss, u^2 + (du/dx)^2."""
    x = inputs().to(model.layers[0].p_dtype).requires_grad_()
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


def assert_term_matters(full, without):
    """The reference gradients with and without a loss term differ."""
    assert any((f - w).abs().max() > 0.1 * f.abs().max() for f, w in zip(full, without))


# ---------------------------------------------------------------------------
# Differentiating a kernel's gradients raises
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ba_trainable", [False, True])
@pytest.mark.parametrize("solver", FUSED)
def test_pinn_loss_raises(solver, ba_trainable):
    """The issue: the du/dx term used to be dropped from the gradient. The
    first error of a default model is its base activation's, and names the
    solver to switch to."""
    model = build(solver, ba_trainable=ba_trainable)
    message = "no second derivatives.*; use solver='exact'"
    with pytest.raises(RuntimeError, match=message):
        pinn_gradients(model)


def solver_tensors(ansatz="pz_encoding"):
    """x, theta, preacts_weight and preacts_bias as the layer hands them over."""
    torch.manual_seed(0)
    last = 2 if ansatz == "pz_encoding" else 1
    axis = REPS if ansatz == "real" else REPS + 1
    return dict(
        x=torch.rand(BATCH, IN_DIM, device="cuda"),
        theta=torch.rand(OUT_DIM, IN_DIM, axis, last, device="cuda"),
        preacts_weight=torch.rand(OUT_DIM, IN_DIM, REPS, device="cuda") + 0.5,
        preacts_bias=torch.rand(OUT_DIM, IN_DIM, REPS, device="cuda"),
    )


def solve(solver, tensors, ansatz="pz_encoding"):
    return get_solver(solver)(
        *tensors.values(),
        REPS,
        ansatz=ansatz,
        out_dim=OUT_DIM,
        preacts_trainable=True,
        fast_measure=False,
    )


@pytest.mark.parametrize("ansatz", ["pz_encoding", "rpz_encoding", "real"])
@pytest.mark.parametrize("solver", FUSED)
def test_solver_gradients_cannot_be_differentiated(solver, ansatz):
    tensors = solver_tensors(ansatz)
    for tensor in tensors.values():
        tensor.requires_grad_()
    message = (
        f"the {solver} solver has no second derivatives.*"
        "solver='exact' for higher-order gradients.*solver='te'"
    )
    for tensor in tensors.values():
        out = solve(solver, tensors, ansatz)
        (grad,) = torch.autograd.grad(out.sum(), tensor, create_graph=True)
        loss = out.square().sum() + grad.square().sum()
        with pytest.raises(RuntimeError, match=message):
            torch.autograd.grad(loss, tensors["theta"])


@pytest.mark.parametrize(
    "only", ["x", "theta", "preacts_weight", "preacts_bias", "grad_output"]
)
@pytest.mark.parametrize("solver", FUSED)
def test_solver_gradients_are_tied_to_each_tensor(solver, only):
    """One tensor at a time is the only route from a gradient to the tensor
    asked for, as theta is in a first layer and x behind a frozen one."""
    tensors = solver_tensors()
    # A factor on the output is what the gradient handed to the backward,
    # grad_output, depends on.
    factor = torch.rand(IN_DIM, device="cuda")
    target = factor if only == "grad_output" else tensors[only]
    target.requires_grad_()
    # The solver has a backward only if one of its tensors needs a gradient:
    # for grad_output that is x, which is not asked for afterwards.
    wrt = tensors["x"].requires_grad_() if only == "grad_output" else target
    out = factor * solve(solver, tensors)
    (grad,) = torch.autograd.grad(out.sum(), wrt, create_graph=True)
    loss = out.square().sum() + grad.square().sum()
    message = f"the {solver} solver has no second derivatives"
    with pytest.raises(RuntimeError, match=message):
        torch.autograd.grad(loss, target)


def stack(first, second):
    """Two layers on their own solvers. torch.nn activations, so that the
    solver's kernel is the only one without second derivatives."""
    options = dict(
        reps=REPS,
        fast_measure=False,
        seed=1,
        device="cuda",
        base_activation=torch.nn.SiLU(),
    )
    return (
        QKANLayer(2, 3, solver=first, **options),
        QKANLayer(3, 1, solver=second, **options),
    )


@pytest.mark.parametrize("solver", FUSED)
def test_frozen_fused_layer_behind_an_exact_layer_raises(solver):
    """The fused layer's gradient depends on the exact layer's theta through
    its input alone."""
    exact, fused = stack("exact", solver)
    fused.requires_grad_(False)
    x = inputs().requires_grad_()
    u = fused(exact(x))
    (du,) = torch.autograd.grad(u.sum(), x, create_graph=True)
    message = f"the {solver} solver has no second derivatives"
    with pytest.raises(RuntimeError, match=message):
        torch.autograd.grad(u.square().sum() + du.square().sum(), exact.theta)


@pytest.mark.parametrize("solver", FUSED)
def test_fused_layer_in_front_of_an_exact_layer_raises(solver):
    """The fused layer's gradient depends on the exact layer's theta through
    the gradient it is handed alone."""
    fused, exact = stack(solver, "exact")
    x = inputs().requires_grad_()
    u = exact(fused(x))
    (du,) = torch.autograd.grad(u.sum(), x, create_graph=True)
    message = f"the {solver} solver has no second derivatives"
    with pytest.raises(RuntimeError, match=message):
        torch.autograd.grad(u.square().sum() + du.square().sum(), exact.theta)


@pytest.mark.parametrize("kind", ["silu", "relu"])
@pytest.mark.parametrize("solver", FUSED)
def test_base_activation_gradients_cannot_be_differentiated(solver, kind):
    """relu's gradient is constant in x, and still linear in the gradient it
    is handed, which here depends on ``scale``. The message names the solver
    to switch to before the torch.nn activation."""
    torch.manual_seed(0)
    x = torch.randn(4, 3, device="cuda", requires_grad=True)
    scale = torch.rand(3, device="cuda", requires_grad=True)
    y = make_base_activation(kind, solver)(x) * scale
    (grad,) = torch.autograd.grad(y.sum(), x, create_graph=True)
    message = (
        f"{ACTIVATIONS[solver]} .*has no second derivatives.*"
        "; use solver='exact'.*torch.nn activation"
    )
    with pytest.raises(RuntimeError, match=message):
        torch.autograd.grad(y.square().sum() + grad.square().sum(), scale)


def activation_penalty(activation, x):
    """d/dx of act(x)^2 + (d act / dx)^2: the gradient handed to the backward
    is a constant, so x is the only tensor the gradient depends on."""
    y = activation(x)
    (grad,) = torch.autograd.grad(y.sum(), x, create_graph=True)
    return torch.autograd.grad(y.square().sum() + grad.square().sum(), x)


@pytest.mark.parametrize("kind", ["silu", "gelu_exact", "gelu_tanh", "tanh", "sigmoid"])
@pytest.mark.parametrize("solver", FUSED)
def test_base_activation_second_derivative_in_x_raises(solver, kind):
    torch.manual_seed(0)
    x = torch.randn(4, 3, device="cuda", requires_grad=True)
    message = f"{ACTIVATIONS[solver]} .*has no second derivatives"
    with pytest.raises(RuntimeError, match=message):
        activation_penalty(make_base_activation(kind, solver), x)


@pytest.mark.parametrize("solver", FUSED)
def test_relu_second_derivative_in_x_is_zero(solver):
    """relu's gradient does not depend on x, so there is nothing to refuse:
    the result is that of torch.nn.ReLU."""
    torch.manual_seed(0)
    x = torch.randn(4, 3, device="cuda", requires_grad=True)
    got = activation_penalty(make_base_activation("relu", solver), x)
    assert_close(got, activation_penalty(torch.nn.ReLU(), x), 1e-6)


@needs_triton
def test_fused_epilogue_gradients_cannot_be_differentiated():
    """The epilogue is one kernel behind any solver, the exact one included."""
    model = build("epilogue")
    message = (
        r"the fused epilogue has no second derivatives.*"
        r"set_fused_epilogue\(False\).*solver='exact'"
    )
    with pytest.raises(RuntimeError, match=message):
        pinn_gradients(model)


EPILOGUE_MESSAGE = "the fused epilogue has no second derivatives"
EPILOGUE_INPUTS = ("postacts", "eff_pw", "pb", "base_input", "base_w")
# The inputs each of the kernel's three gradients is a function of, beside
# grad_out. The gradients in base_input and base_w are matmuls, which torch
# differentiates.
EPILOGUE_KERNEL_GRADIENTS = {
    "postacts": {"eff_pw"},  # grad_out * eff_pw
    "eff_pw": {"postacts", "pb"},  # sum_b grad_out * (postacts + pb)
    "pb": {"eff_pw"},  # eff_pw * sum_b grad_out
}


def epilogue_penalty(epilogue, strided, wrt, through):
    """d/d ``through`` of sum(out) + |d sum(out) / d ``wrt``|^2.

    Every tensor needs a gradient, so the gradient in ``wrt`` is tied to all it
    depends on, and ``through`` alone is asked for. grad_out depends on a
    factor on the output.
    """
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
        name: torch.randn(*shape, generator=g).to("cuda").requires_grad_()
        for name, shape in shapes.items()
    }
    args = [leaves[name] for name in EPILOGUE_INPUTS]
    if strided:  # batch innermost, as the exact solver returns postacts
        args[0] = args[0].permute(2, 1, 0)
    out = (epilogue(*args) * leaves["grad_out"]).sum()
    (grad,) = torch.autograd.grad(out, leaves[wrt], create_graph=True)
    return torch.autograd.grad(out + grad.square().sum(), leaves[through])


def eager_epilogue(postacts, eff_pw, pb, base_input, base_w):
    return ((postacts + pb) * eff_pw).sum(dim=2) + base_input @ base_w.T


@needs_triton
@pytest.mark.parametrize("through", [*EPILOGUE_INPUTS, "grad_out"])
@pytest.mark.parametrize("wrt", EPILOGUE_INPUTS)
@pytest.mark.parametrize("strided", [False, True], ids=["contiguous", "strided"])
def test_fused_epilogue_gradients_are_tied_to_what_they_depend_on(
    strided, wrt, through
):
    """Differentiating a kernel gradient in a tensor it is a function of
    raises; in any other tensor, and for the matmul gradients in every tensor,
    the result is that of the eager epilogue."""
    depends_on = EPILOGUE_KERNEL_GRADIENTS.get(wrt)
    if depends_on is not None and through in depends_on | {"grad_out"}:
        with pytest.raises(RuntimeError, match=EPILOGUE_MESSAGE):
            epilogue_penalty(QKANEpilogue.apply, strided, wrt, through)
    else:
        got = epilogue_penalty(QKANEpilogue.apply, strided, wrt, through)
        assert_close(got, epilogue_penalty(eager_epilogue, strided, wrt, through), 1e-5)


# The exact solver returns strided postacts for pz and, with one output as
# here, contiguous ones for real.
@needs_triton
@pytest.mark.parametrize("ansatz", ["pz_encoding", "real"])
def test_fused_epilogue_behind_exact_refuses_a_postact_weight_penalty(ansatz):
    """The gradient in the postact weights is a sum over postacts: a penalty
    on it depends on theta through postacts alone."""
    model = build(
        "epilogue", width=(2, 1), ansatz=ansatz, postact_weight_trainable=True
    )
    layer = model.layers[0]
    u = model(inputs())
    (grad,) = torch.autograd.grad(u.sum(), layer.postact_weights, create_graph=True)
    with pytest.raises(RuntimeError, match=EPILOGUE_MESSAGE):
        torch.autograd.grad(u.sum() + grad.square().sum(), layer.theta)


@needs_triton
@pytest.mark.parametrize("ansatz", ["pz_encoding", "real"])
def test_fused_epilogue_behind_exact_trains_a_single_layer_pinn_loss(ansatz):
    """With frozen postact weights the kernel's gradient in postacts is a
    constant, and the gradients in the base term are matmuls: nothing needs
    a second derivative of the kernel."""
    options = dict(width=(2, 1), ansatz=ansatz, ba_trainable=True)
    model, ref = build("epilogue", **options), build("exact", **options)
    want = pinn_gradients(ref)
    assert_term_matters(want, pinn_gradients(ref, derivative_term=False))
    assert_close(pinn_gradients(model), want, 1e-4)


@needs_triton
def test_te_past_its_coefficient_kernel_refuses_a_parameter_gradient_penalty():
    """Past reps=15 te samples its Fourier coefficients through the flash
    kernels, so a second derivative in the parameters raises there."""
    model = build("te", reps=16)
    parameters = trainable(model)
    loss = model(inputs()).square().sum()
    gradients = torch.autograd.grad(loss, parameters, create_graph=True)
    loss = loss + sum(grad.square().sum() for grad in gradients)
    with pytest.raises(RuntimeError, match="no second derivatives"):
        torch.autograd.grad(loss, parameters)


# ---------------------------------------------------------------------------
# First-order training, and create_graph=True without a second derivative
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("route", ROUTES)
def test_first_order_gradients_are_unchanged(route):
    """create_graph=True alone neither refuses nor changes the gradients."""
    model, ref = build(route, ba_trainable=True), build("exact", ba_trainable=True)

    def gradients(model, create_graph=False):
        x = inputs().requires_grad_()
        loss = model(x).square().sum()
        return torch.autograd.grad(
            loss, [x, *trainable(model)], create_graph=create_graph
        )

    got = gradients(model)
    assert_close(got, gradients(ref), 1e-4)
    # Not bit for bit: some kernels sum grad_x with atomics, and torch orders
    # its own backward differently under create_graph=True.
    assert_close(gradients(model, create_graph=True), got, 1e-5)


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
        loss = pair[1](pair[0](inputs())).square().sum()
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


@pytest.mark.parametrize("use", [scale_in_place, detach_in_place, step_and_zero])
@pytest.mark.parametrize("route", [*ROUTES, pytest.param("te", marks=needs_triton)])
def test_create_graph_gradients_can_be_used_in_place(route, use):
    """The gradients a kernel computed are tensors of their own, as the exact
    solver's are: not views, which torch refuses to modify or detach in place.
    te's coefficient kernel hands its gradient in theta over the same way."""
    model = kernel_gradient_model(route)
    parameters = trainable(model)
    loss = model(inputs()).square().sum()
    use(torch.autograd.grad(loss, parameters, create_graph=True), parameters)


@pytest.mark.parametrize("route", ROUTES)
def test_first_order_backward_builds_no_guard(route, monkeypatch):
    """The node that raises, and the copies it returns, exist under
    create_graph=True only."""
    from qkan.solver._utils import _NoSecondDerivatives

    calls = []
    forward = _NoSecondDerivatives.forward

    def counted(ctx, *args):
        calls.append(args[0])
        return forward(ctx, *args)

    monkeypatch.setattr(_NoSecondDerivatives, "forward", staticmethod(counted))
    model = kernel_gradient_model(route)
    for create_graph in (False, True):
        loss = model(inputs()).square().sum()
        torch.autograd.grad(loss, trainable(model), create_graph=create_graph)
        assert bool(calls) == create_graph


# ---------------------------------------------------------------------------
# exact and te differentiate twice
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("reps", [2, 16], ids=["reps2", "reps16"])
@pytest.mark.parametrize("solver", ["exact", "te"])
def test_exact_and_te_train_the_pinn_loss(solver, reps):
    """Against the exact solver in double precision. At reps=16 te samples its
    Fourier coefficients through the flash kernels, first order."""
    model = build(solver, reps=reps)
    double = build("exact", reps=reps, c_dtype=torch.complex128, p_dtype=torch.float64)
    double.load_state_dict(model.state_dict())
    want = pinn_gradients(double)
    assert_term_matters(want, pinn_gradients(double, derivative_term=False))
    assert_close(pinn_gradients(model), want, 1e-3)
