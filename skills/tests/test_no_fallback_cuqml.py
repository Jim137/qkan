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

"""solver="cuqml" and the multi-qubit ansatzes refuse what cannot run as asked.

A multi-qubit ansatz runs on solver="cuqml" only, on CUDA, with the exact
measurement and in single or double precision; ``n_qubits`` belongs to those
ansatzes only. Whatever else is asked for raises with the remedy, before
anything is seeded or built, and nothing is handed to another solver, ansatz,
precision or device. The checks are host-side Python: nothing here needs
cuqml, CUDA-Q or a GPU. Where a test has to get past the check for the
package, cuqml is only reported as installed, and nothing gets as far as
importing it. The values the solver computes are in test_cuqml_solver.py.
"""

import importlib
import importlib.util
import inspect
import re

import pytest

pytest.importorskip("torch")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

from qkan import QKAN, QKANLayer  # noqa: E402
from qkan.solver import get_solver  # noqa: E402

MULTI = ("hea", "hea_exp", "strongly_entangling", "real_amplitudes", "ising")
# The four whose entangler is a CNOT layer; ising couples with RZZ(theta).
CNOT_ANSATZES = ("hea", "hea_exp", "strongly_entangling", "real_amplitudes")
SINGLE = ("pz_encoding", "pz", "rpz_encoding", "rpz", "real")
# Every solver name but cuqml: the registry, and qml, which the layer runs itself.
OTHER_SOLVERS = (
    "exact",
    "flash",
    "cute",
    "cutile",
    "flydsl",
    "mlx",
    "cutn",
    "tn",
    "te",
    "qiskit",
    "cudaq",
    "qml",
)
# Those with kernels for a fixed list of ansatzes, checked by check_ansatz.
KERNEL_SOLVERS = ("flash", "cute", "cutile", "flydsl", "mlx", "cutn", "tn", "te")
REFUSED_DTYPES = (torch.bfloat16, torch.float16, torch.float8_e4m3fn)
ACCEPTED_DTYPES = (torch.complex64, torch.float32, torch.complex128, torch.float64)

IN_DIM, OUT_DIM, REPS = 3, 2, 2
FAST_MEASURE = (
    "solver='cuqml' measures <Z> on the circuit, which is what "
    "fast_measure=False computes: build the model with fast_measure=False"
)


def per_block(ansatz, n):
    """Parameters per block: hea and hea_exp RZ, RY on every qubit;
    strongly_entangling a Rot; real_amplitudes RY; ising one RZZ per bond of
    the ring (none, one, n for n = 1, 2, >= 3) and RY on every qubit."""
    bonds = 0 if n == 1 else 1 if n == 2 else n
    return {
        "hea": 2 * n,
        "hea_exp": 2 * n,
        "strongly_entangling": 3 * n,
        "real_amplitudes": n,
        "ising": bonds + n,
    }[ansatz]


def multi_qubit_only(ansatz):
    return re.escape(
        f"ansatz {ansatz!r} is a multi-qubit circuit, which only solver='cuqml' "
        "simulates"
    )


def backend():
    """qkan.solver.cuqml, imported when a test asks for it."""
    return importlib.import_module("qkan.solver.cuqml")


@pytest.fixture
def installed(monkeypatch):
    """Report cuqml and CUDA-Q as installed: what is refused is then refused
    for the configuration, wherever the tests run."""
    monkeypatch.setattr(backend(), "_CUQML_AVAILABLE", True)


@pytest.fixture
def missing(monkeypatch):
    monkeypatch.setattr(backend(), "_CUQML_AVAILABLE", False)


def custom_ansatz(*args, **kwargs):
    return None


def custom_solver(x, theta, preacts_weight, preacts_bias, reps, **kwargs):
    return torch.zeros(x.shape[0], OUT_DIM, x.shape[1])


def build(**kwargs):
    """A cuqml layer on the CPU with the exact measurement; nothing is run."""
    kwargs.setdefault("reps", REPS)
    kwargs.setdefault("solver", "cuqml")
    kwargs.setdefault("fast_measure", False)
    return QKANLayer(IN_DIM, OUT_DIM, **kwargs)


def build_model(widths=(IN_DIM, 4, OUT_DIM), **kwargs):
    kwargs.setdefault("reps", REPS)
    kwargs.setdefault("solver", "cuqml")
    kwargs.setdefault("fast_measure", False)
    return QKAN(list(widths), **kwargs)


BUILDERS = [
    pytest.param(build, id="layer"),
    pytest.param(build_model, id="model"),
]


def trained(model, seed=0):
    """Stand-in for training: no parameter keeps its initial value."""
    gen = torch.Generator().manual_seed(seed)
    state = model.state_dict()
    for key, value in state.items():
        if key.rsplit(".", 1)[-1] != "mask":
            state[key] = (torch.rand(value.shape, generator=gen) + 0.25).to(value)
    model.load_state_dict(state)
    return model


def snapshot(model):
    """Everything set_solver may touch, on the model and on each layer."""
    layers = list(model.layers)
    return [
        (m.solver, m.c_dtype, m.base_activation, m.solver_kwargs, m.n_qubits)
        for m in (model, *layers)
    ] + [(m._solver_fn, m._c_dtype_request, m._use_fused_epilogue) for m in layers]


def saved(model):
    """A copy of the state dict, which shares the memory of the parameters: a
    model compared with its own state_dict() could never differ."""
    return {key: value.clone() for key, value in model.state_dict().items()}


def same_state(model, state):
    return all(
        torch.equal(value, state[key]) for key, value in model.state_dict().items()
    )


# ---------------------------------------------------------------------------
# The contract of the module and of the two constructors
# ---------------------------------------------------------------------------


def test_module_contract():
    module = backend()
    assert module.MULTI_QUBIT_ANSATZES == MULTI
    solver = get_solver("cuqml")
    assert isinstance(solver, module.CuqmlSolver) and solver.name == "cuqml"
    assert callable(module.cuqml_solver)
    # find_spec, so that nothing is imported to find out.
    found = all(importlib.util.find_spec(name) for name in ("cuqml", "cudaq"))
    assert module._CUQML_AVAILABLE is found
    # The names the API reference documents under qkan.solver.
    import qkan.solver as package

    assert package.cuqml_solver is module.cuqml_solver
    assert package._CUQML_AVAILABLE is module._CUQML_AVAILABLE
    assert {"cuqml_solver", "_CUQML_AVAILABLE"} <= set(package.__all__)


@pytest.mark.parametrize("n", [1, 2, 3, 4, 8])
@pytest.mark.parametrize("ansatz", MULTI)
def test_theta_width(ansatz, n):
    assert backend().theta_width(ansatz, n) == per_block(ansatz, n)


@pytest.mark.parametrize("cls", [QKANLayer, QKAN])
def test_n_qubits_is_the_last_parameter(cls):
    """No positional call changes."""
    *_, last = inspect.signature(cls.__init__).parameters.values()
    assert (last.name, last.default) == ("n_qubits", 1)


@pytest.mark.parametrize("n", [1, 2, 3, 5])
@pytest.mark.parametrize("ansatz", MULTI)
def test_theta_shape_follows_n_qubits(installed, ansatz, n):
    """(*group, reps + 1, parameters per block), also in p_dim=2 storage."""
    p = per_block(ansatz, n)
    layer = build(ansatz=ansatz, n_qubits=n)
    assert layer.n_qubits == n
    assert layer.theta.shape == (OUT_DIM, IN_DIM, REPS + 1, p)
    assert layer.preacts_weight.shape == (OUT_DIM, IN_DIM, REPS)
    flat = build(ansatz=ansatz, n_qubits=n, p_dim=2)
    assert flat.theta.shape == (OUT_DIM * IN_DIM, (REPS + 1) * p)
    assert flat._theta_natural().shape == layer.theta.shape
    assert build(ansatz=ansatz, n_qubits=n, group=2).theta.shape == (2, REPS + 1, p)

    model = build_model(ansatz=ansatz, n_qubits=n)
    assert model.n_qubits == n
    assert [layer.n_qubits for layer in model.layers] == [n, n]
    assert model.layers[1].theta.shape == (OUT_DIM, 4, REPS + 1, p)


@pytest.mark.parametrize("ansatz", ["hea", *SINGLE])
def test_one_qubit_is_the_default(installed, ansatz):
    assert build(ansatz=ansatz).n_qubits == 1
    assert build_model(ansatz=ansatz).n_qubits == 1


def test_layers_of_other_solvers_have_one_qubit():
    assert QKANLayer(IN_DIM, OUT_DIM).n_qubits == 1
    assert QKAN([IN_DIM, OUT_DIM]).n_qubits == 1


def test_a_model_saved_whole_before_n_qubits_has_one_qubit():
    """As unpickled: neither the model nor its layers has an n_qubits of
    its own."""
    model = QKAN([IN_DIM, 4, OUT_DIM], reps=REPS, seed=0)
    x = torch.rand(4, IN_DIM)
    out = model(x)
    for module in (model, *model.layers):
        del module.n_qubits
    assert model.n_qubits == 1
    assert [layer.n_qubits for layer in model.layers] == [1, 1]
    assert torch.equal(model(x), out)
    assert model.layers[0].get_subset([0, 1], [0]).n_qubits == 1
    assert model.refine(REPS + 1).n_qubits == 1


@pytest.mark.parametrize("ansatz", MULTI)
def test_frozen_preacts_keep_weight_one_and_bias_zero(installed, ansatz):
    """They are applied all the same: a multi-qubit circuit always encodes
    w * x + b, and none needs a trainable bias."""
    layer = build(ansatz=ansatz, n_qubits=2)
    assert not layer.preacts_weight.requires_grad
    assert not layer.preacts_bias.requires_grad
    assert (layer.preacts_weight == 1).all() and not layer.preacts_bias.any()
    layer = build(ansatz=ansatz, n_qubits=2, preact_trainable=True)
    assert layer.preacts_weight.requires_grad and layer.preacts_bias.requires_grad


@pytest.mark.parametrize("builder", BUILDERS)
@pytest.mark.parametrize("ansatz", ["real", "pz_encoding", "hea", "ising"])
def test_default_c_dtype_is_complex64(installed, builder, ansatz):
    """None is bfloat16 for real under the other solvers, which cuqml would
    have to refuse although nobody asked for it."""
    built = builder(ansatz=ansatz)
    layers = [built] if isinstance(built, QKANLayer) else list(built.layers)
    assert [layer.c_dtype for layer in layers] == [torch.complex64] * len(layers)


@pytest.mark.parametrize("c_dtype", ACCEPTED_DTYPES)
@pytest.mark.parametrize("ansatz", ["real", "rpz", "hea_exp"])
def test_single_and_double_precision_are_accepted(installed, ansatz, c_dtype):
    get_solver("cuqml").check(ansatz, c_dtype, REPS)
    assert build(ansatz=ansatz, c_dtype=c_dtype).solver == "cuqml"


@pytest.mark.parametrize("name", ["silu", "gelu", "relu"])
def test_a_named_base_activation_is_the_torch_module(installed, name):
    """cuqml has no activation kernel of its own: as for the exact solver."""
    layer = build(ansatz="hea", n_qubits=2, base_activation=name)
    exact = QKANLayer(IN_DIM, OUT_DIM, base_activation=name)
    assert type(layer.base_activation) is type(exact.base_activation)
    assert isinstance(layer.base_activation, nn.Module)


def test_a_callable_solver_is_not_checked():
    """As before: it reads theta in the layout of theta_size."""
    layer = QKANLayer(
        IN_DIM, OUT_DIM, solver=custom_solver, ansatz="hea", theta_size=[4]
    )
    assert layer.theta.shape == (4,) and layer.n_qubits == 1
    # Nor when it is refined: the name says nothing about what a custom solver
    # does with theta, so frozen preacts are not refused and theta is copied.
    options = dict(solver=custom_solver, ansatz="hea", theta_size=[4])
    model = trained(QKAN([IN_DIM, OUT_DIM], reps=REPS, **options))
    refined = model.refine(REPS + 1)
    assert torch.equal(refined.layers[0].theta, model.layers[0].theta)


# ---------------------------------------------------------------------------
# Refused when the layer or the model is built
# ---------------------------------------------------------------------------

# (exception, message, constructor arguments); fast_measure defaults to True.
REFUSED = {
    "mix": (
        ValueError,
        "solver='cuqml'",
        dict(solver="cuqml", ansatz="mix", fast_measure=False),
    ),
    "px": (
        ValueError,
        "solver='cuqml'",
        dict(
            solver="cuqml",
            ansatz="px_encoding",
            preact_trainable=True,
            fast_measure=False,
        ),
    ),
    "a custom ansatz": (
        ValueError,
        "solver='cuqml'",
        dict(
            solver="cuqml",
            ansatz=custom_ansatz,
            theta_size=[OUT_DIM, IN_DIM, REPS + 1, 2],
            fast_measure=False,
        ),
    ),
    "hea on exact": (
        ValueError,
        multi_qubit_only("hea"),
        dict(solver="exact", ansatz="hea", n_qubits=3),
    ),
    "ising on flash": (
        ValueError,
        multi_qubit_only("ising"),
        dict(solver="flash", ansatz="ising", n_qubits=2, fast_measure=False),
    ),
    "no qubit": (
        ValueError,
        "n_qubits",
        dict(solver="cuqml", ansatz="hea", n_qubits=0, fast_measure=False),
    ),
    "half a qubit": (
        ValueError,
        "n_qubits",
        dict(solver="cuqml", ansatz="hea", n_qubits=2.5, fast_measure=False),
    ),
    "qubits for pz": (
        ValueError,
        re.escape(
            "ansatz 'pz_encoding' is a single-qubit circuit: n_qubits must be 1, got 3"
        ),
        dict(solver="exact", n_qubits=3),
    ),
    "qubits for real on cuqml": (
        ValueError,
        re.escape("ansatz 'real' is a single-qubit circuit: n_qubits must be 1, got 2"),
        dict(solver="cuqml", ansatz="real", n_qubits=2, fast_measure=False),
    ),
    "qubits for a callable solver": (
        ValueError,
        "n_qubits",
        dict(solver=custom_solver, theta_size=[1], n_qubits=2),
    ),
    "qubits for a callable solver with the name of hea": (
        ValueError,
        "n_qubits",
        dict(solver=custom_solver, ansatz="hea", theta_size=[1], n_qubits=2),
    ),
    "qubits for a callable ansatz": (
        ValueError,
        "n_qubits",
        dict(solver="exact", ansatz=custom_ansatz, theta_size=[1], n_qubits=2),
    ),
    "bfloat16": (
        ValueError,
        "c_dtype",
        dict(
            solver="cuqml",
            ansatz="hea",
            n_qubits=2,
            c_dtype=torch.bfloat16,
            fast_measure=False,
        ),
    ),
    "the fast measurement": (
        ValueError,
        re.escape(FAST_MEASURE),
        dict(solver="cuqml", ansatz="hea", n_qubits=2),
    ),
    "the fast measurement of pz": (
        ValueError,
        re.escape(FAST_MEASURE),
        dict(solver="cuqml", fast_measure=True),
    ),
}


@pytest.mark.parametrize("cls", [QKANLayer, QKAN])
@pytest.mark.parametrize("case", REFUSED)
def test_refused_when_built(installed, monkeypatch, case, cls):
    """Before anything is seeded or built: neither a reseeded global RNG nor
    a missing-backend ImportError first."""
    import qkan.qkan as qkan_module

    def no_activation(*args, **kwargs):
        raise ImportError("backend not installed")

    monkeypatch.setattr(qkan_module, "make_base_activation", no_activation)
    error, match, kwargs = REFUSED[case]
    torch.manual_seed(1)
    state = torch.get_rng_state()
    with pytest.raises(error, match=match):
        if cls is QKANLayer:
            QKANLayer(IN_DIM, OUT_DIM, seed=0, **kwargs)
        else:
            QKAN([IN_DIM, 4, OUT_DIM], seed=0, **kwargs)
    assert torch.equal(torch.get_rng_state(), state)


@pytest.mark.parametrize("builder", BUILDERS)
@pytest.mark.parametrize("ansatz", ["mix", "px", "px_encoding"])
def test_an_ansatz_without_kernel_names_the_ones_with(installed, builder, ansatz):
    with pytest.raises(ValueError, match="solver='cuqml'") as refusal:
        builder(ansatz=ansatz, preact_trainable=True)
    message = str(refusal.value)
    assert repr(ansatz) in message
    for name in MULTI + ("pz", "rpz", "real"):
        assert name in message
    assert "exact" in message  # where px and mix run


@pytest.mark.parametrize("builder", BUILDERS)
@pytest.mark.parametrize("solver", OTHER_SOLVERS)
def test_other_solvers_refuse_a_multi_qubit_ansatz(solver, builder):
    """Not as 'no kernel, use exact': the exact solver has none either."""
    with pytest.raises(ValueError, match=multi_qubit_only("hea")) as refusal:
        builder(solver=solver, ansatz="hea", n_qubits=3, base_activation=nn.SiLU())
    assert "Use solver='exact'" not in str(refusal.value)


@pytest.mark.parametrize("ansatz", MULTI)
def test_exact_refuses_every_multi_qubit_ansatz(ansatz):
    """It used to be a bare NotImplementedError when theta was shaped."""
    for builder in (build, build_model):
        with pytest.raises(ValueError, match=multi_qubit_only(ansatz)):
            builder(solver="exact", ansatz=ansatz, fast_measure=True)


@pytest.mark.parametrize("ansatz", ["hea", "ising"])
@pytest.mark.parametrize("solver", KERNEL_SOLVERS)
def test_solver_checks_name_cuqml_for_a_multi_qubit_ansatz(solver, ansatz):
    """A solver called directly: its own check does not send a multi-qubit
    ansatz to the exact solver."""
    with pytest.raises(ValueError, match=repr(ansatz)) as refusal:
        get_solver(solver).check(ansatz, torch.complex64, REPS)
    message = str(refusal.value)
    assert "solver='cuqml'" in message
    assert "Use solver='exact' for this ansatz" not in message


@pytest.mark.parametrize("builder", BUILDERS)
@pytest.mark.parametrize("n_qubits", [0, -1, 2.5, "2", None, True])
def test_n_qubits_is_a_positive_integer(missing, n_qubits, builder):
    """The first check of both constructors, ahead of the one for the package.
    True is refused although it equals 1: it would be written into the kernel."""
    with pytest.raises(ValueError, match="n_qubits"):
        builder(ansatz="hea", n_qubits=n_qubits)
    with pytest.raises(ValueError, match="n_qubits"):
        builder(solver="exact", ansatz="pz_encoding", n_qubits=n_qubits)


@pytest.mark.parametrize("builder", BUILDERS)
def test_n_qubits_takes_a_numpy_integer(installed, builder):
    """As reps does: what a loop over np.arange hands over."""
    module = builder(ansatz="ising", n_qubits=np.int64(3))
    layer = module.layers[0] if isinstance(module, QKAN) else module
    assert layer.theta.shape[-2:] == (REPS + 1, per_block("ising", 3))
    assert type(module.n_qubits) is int and type(layer.n_qubits) is int
    builder(solver="exact", ansatz="pz_encoding", n_qubits=np.int64(1))


@pytest.mark.parametrize("builder", BUILDERS)
@pytest.mark.parametrize(
    "solver, ansatz",
    [("cuqml", ansatz) for ansatz in SINGLE]
    # px and mix: a solver has a complaint of its own, which comes second.
    + [
        (solver, ansatz)
        for solver in ("exact", "flash", "cuqml")
        for ansatz in ("px_encoding", "mix")
    ],
)
def test_single_qubit_ansatzes_take_one_qubit(installed, solver, ansatz, builder):
    match = re.escape(
        f"ansatz {ansatz!r} is a single-qubit circuit: n_qubits must be 1, got 4"
    )
    with pytest.raises(ValueError, match=match) as refusal:
        builder(solver=solver, ansatz=ansatz, n_qubits=4, base_activation=nn.SiLU())
    # Where more qubits are to be had.
    message = str(refusal.value)
    assert all(repr(name) in message for name in MULTI)
    assert "solver='cuqml'" in message


@pytest.mark.parametrize("builder", BUILDERS)
@pytest.mark.parametrize("c_dtype", REFUSED_DTYPES)
@pytest.mark.parametrize("ansatz", ["hea", "pz_encoding", "real"])
def test_other_precisions_are_refused(installed, ansatz, c_dtype, builder):
    with pytest.raises(ValueError, match="c_dtype") as refusal:
        builder(ansatz=ansatz, c_dtype=c_dtype)
    assert "cuqml" in str(refusal.value)
    with pytest.raises(ValueError, match="c_dtype"):
        get_solver("cuqml").check(ansatz, c_dtype, REPS)


@pytest.mark.parametrize("builder", BUILDERS)
@pytest.mark.parametrize("ansatz", ["hea", "real", "pz_encoding"])
def test_the_fast_measurement_is_refused(installed, ansatz, builder):
    """Also when it is only the default of the constructor."""
    with pytest.raises(ValueError, match=re.escape(FAST_MEASURE)):
        builder(ansatz=ansatz, fast_measure=True)
    with pytest.raises(ValueError, match=re.escape(FAST_MEASURE)):
        if builder is build:
            QKANLayer(IN_DIM, OUT_DIM, solver="cuqml", ansatz=ansatz)
        else:
            QKAN([IN_DIM, OUT_DIM], solver="cuqml", ansatz=ansatz)


def test_a_model_without_qkan_layers_is_checked_too(installed):
    """The model's own options are checked, not only those of its layers."""
    with pytest.raises(ValueError, match=multi_qubit_only("hea")):
        QKAN([IN_DIM], solver="exact", ansatz="hea")
    with pytest.raises(ValueError, match=re.escape(FAST_MEASURE)):
        QKAN([IN_DIM], solver="cuqml", ansatz="hea", n_qubits=2)
    with pytest.raises(ValueError, match="n_qubits"):
        QKAN([IN_DIM], n_qubits=2)
    with pytest.raises(ValueError, match="c_dtype"):
        QKAN([IN_DIM], solver="cuqml", fast_measure=False, c_dtype=torch.bfloat16)

    model = QKAN([IN_DIM])  # exact, with the fast measurement
    with pytest.raises(ValueError, match=re.escape(FAST_MEASURE)):
        model.set_solver("cuqml")
    assert model.solver == "exact"
    model = QKAN(
        [IN_DIM], solver="cuqml", ansatz="ising", n_qubits=3, fast_measure=False
    )
    with pytest.raises(ValueError, match=multi_qubit_only("ising")):
        model.set_solver("exact")
    assert model.solver == "cuqml" and model.n_qubits == 3


# ---------------------------------------------------------------------------
# cuqml or CUDA-Q not installed
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("builder", BUILDERS)
@pytest.mark.parametrize("ansatz", ["hea", "pz_encoding"])
def test_a_missing_package_is_an_import_error(missing, builder, ansatz):
    """With the line that installs it; the model is not built on another solver."""
    torch.manual_seed(1)
    state = torch.get_rng_state()
    with pytest.raises(ImportError, match="cuqml") as refusal:
        builder(ansatz=ansatz, seed=0)
    assert "pip install" in str(refusal.value)
    assert torch.equal(torch.get_rng_state(), state)
    with pytest.raises(ImportError, match="cuqml"):
        get_solver("cuqml").check(ansatz, torch.complex64, REPS)


@pytest.mark.parametrize("hidden", ["cuqml", "cudaq"])
def test_either_package_missing_is_cuqml_missing(run_snippet, hidden):
    """The cuqml extra does not pull CUDA-Q in: with one of the two installed
    the model is refused when it is built, not at its first call."""
    result = run_snippet(
        f"""
        import sys

        sys.modules[{hidden!r}] = None  # find_spec then reports it as absent

        import qkan.solver.cuqml as backend
        from qkan import QKANLayer

        assert backend._CUQML_AVAILABLE is False, backend._CUQML_AVAILABLE
        options = dict(solver="cuqml", ansatz="hea", n_qubits=2, fast_measure=False)
        try:
            QKANLayer(2, 2, **options)
        except ImportError as error:
            assert "pip install" in str(error), error
        else:
            raise AssertionError("built without " + {hidden!r})
        print("OK")
        """,
        preamble="",
    )
    assert result.returncode == 0, (
        f"stdout={result.stdout[-500:]}\nstderr={result.stderr[-3000:]}"
    )
    assert result.stdout.strip().splitlines()[-1] == "OK"


def test_the_configuration_is_checked_before_the_package(missing):
    """What cuqml could not run once installed is said first."""
    solver = get_solver("cuqml")
    with pytest.raises(ValueError, match="solver='cuqml'"):
        solver.check("mix", torch.complex64, REPS)
    with pytest.raises(ValueError, match="c_dtype"):
        solver.check("hea", torch.bfloat16, REPS)
    with pytest.raises(ValueError, match="solver='cuqml'"):
        build(ansatz="mix")
    with pytest.raises(ValueError, match="c_dtype"):
        build(ansatz="hea", n_qubits=2, c_dtype=torch.float16)


def test_set_solver_to_a_missing_cuqml_changes_nothing(missing):
    model = build_model(solver="exact")
    state = snapshot(model)
    for module in (model, model.layers[0]):
        with pytest.raises(ImportError, match="cuqml"):
            module.set_solver("cuqml")
    assert snapshot(model) == state


# ---------------------------------------------------------------------------
# set_solver
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("solver", OTHER_SOLVERS)
def test_a_multi_qubit_model_cannot_leave_cuqml(installed, solver):
    model = trained(build_model(ansatz="hea", n_qubits=3, solver_kwargs={}))
    state, parameters = snapshot(model), saved(model)
    for module in (model, model.layers[1]):
        with pytest.raises(ValueError, match=multi_qubit_only("hea")):
            module.set_solver(solver)
    assert snapshot(model) == state and same_state(model, parameters)
    # Nor to a callable, which reads another theta.
    with pytest.raises(ValueError, match="between a named solver and a callable"):
        model.set_solver(custom_solver)
    assert snapshot(model) == state


@pytest.mark.parametrize("ansatz", ["hea", "pz_encoding"])
def test_set_solver_to_cuqml_keeps_the_circuit(installed, ansatz):
    """On cuqml already, or coming from exact with one qubit."""
    solver = "cuqml" if ansatz == "hea" else "exact"
    n = 3 if ansatz == "hea" else 1
    model = trained(build_model(solver=solver, ansatz=ansatz, n_qubits=n))
    parameters = saved(model)
    model.set_solver("cuqml", c_dtype=torch.complex128)
    assert model.solver == "cuqml" and model.n_qubits == n
    for layer in model.layers:
        assert layer.solver == "cuqml" and layer.n_qubits == n
        assert layer.ansatz == ansatz and layer.c_dtype == torch.complex128
        assert layer._solver_fn is get_solver("cuqml")
    assert same_state(model, parameters)


@pytest.mark.parametrize("start, target", [("exact", "cuqml"), ("cuqml", "exact")])
def test_set_solver_refuses_a_default_real_model_across_cuqml(installed, start, target):
    """real without c_dtype is complex64 on cuqml and bfloat16 elsewhere:
    neither direction changes the precision of a built model unasked."""
    model = trained(build_model(solver=start, ansatz="real"))
    state, parameters = snapshot(model), saved(model)
    for module in (model, model.layers[0]):
        with pytest.raises(ValueError, match=r"set_solver\(solver, c_dtype=\.\.\.\)"):
            module.set_solver(target)
    assert snapshot(model) == state and same_state(model, parameters)
    model.set_solver(target, c_dtype=torch.complex64)
    assert [layer.solver for layer in model.layers] == [target] * 2
    model.set_solver(start)  # the request is now complex64, and is kept
    assert [layer.c_dtype for layer in model.layers] == [torch.complex64] * 2


def test_set_solver_keeps_a_c_dtype_that_was_asked_for(installed):
    """And the refusal names the way out."""
    options = dict(ansatz="real", c_dtype=torch.bfloat16, fast_measure=False)
    model = QKAN([IN_DIM, 4, OUT_DIM], reps=REPS, solver="exact", **options)
    state = snapshot(model)
    for module in (model, model.layers[0]):
        with pytest.raises(ValueError, match=r"set_solver\(solver, c_dtype=\.\.\.\)"):
            module.set_solver("cuqml")
        with pytest.raises(ValueError, match="c_dtype") as refusal:
            module.set_solver("cuqml", c_dtype=torch.float16)
        assert "set_solver(solver, c_dtype=...)" not in str(refusal.value)
    assert snapshot(model) == state
    model.set_solver("cuqml", c_dtype=torch.complex64)
    assert [layer.c_dtype for layer in model.layers] == [torch.complex64] * 2


@pytest.mark.parametrize("ansatz", ["pz_encoding", "rpz_encoding", "real"])
def test_set_solver_refuses_the_fast_measurement(installed, ansatz):
    model = build_model(solver="exact", ansatz=ansatz, fast_measure=True)
    state = snapshot(model)
    for module in (model, model.layers[0]):
        with pytest.raises(ValueError, match=re.escape(FAST_MEASURE)):
            module.set_solver("cuqml")
    assert snapshot(model) == state


def test_set_solver_refuses_an_ansatz_without_kernel(installed):
    model = build_model(solver="exact", ansatz="mix")
    state = snapshot(model)
    with pytest.raises(ValueError, match="solver='cuqml'"):
        model.set_solver("cuqml")
    assert snapshot(model) == state


def test_real_without_repetitions_is_refused(installed):
    """Only Hadamards are left, a circuit without an angle, which CuQML does
    not differentiate. The exact solver returns its constant 0."""
    options = dict(ansatz="real", reps=0, c_dtype=torch.complex64)
    for builder in (build, build_model):
        with pytest.raises(ValueError, match="reps=0"):
            builder(**options)
    model = build_model(solver="exact", **options)
    state = snapshot(model)
    for module in (model, model.layers[0]):
        with pytest.raises(ValueError, match="reps=0"):
            module.set_solver("cuqml")
    assert snapshot(model) == state
    with pytest.raises(ValueError, match="reps=0"):
        call(ansatz="real", n_qubits=1, reps=0)


# ---------------------------------------------------------------------------
# Refused when the solver is called
# ---------------------------------------------------------------------------


def theta_blocks(ansatz, n_qubits, reps):
    """(blocks, parameters per block) of the layer's theta."""
    if ansatz in MULTI:
        return reps + 1, per_block(ansatz, n_qubits)
    if ansatz == "real":
        return reps, 1
    if ansatz in ("rpz_encoding", "rpz"):
        return reps + 1, 1
    return reps + 1, 2  # pz, and what is refused before theta is read


def call(ansatz="hea", n_qubits=2, reps=1, **kwargs):
    """The registered solver on CPU tensors, with the keywords of QKANLayer."""
    gen = torch.Generator().manual_seed(0)
    edge = (OUT_DIM, IN_DIM)
    x = torch.rand(4, IN_DIM, generator=gen)
    theta = torch.randn(*edge, *theta_blocks(ansatz, n_qubits, reps), generator=gen)
    weight = torch.rand(*edge, reps, generator=gen)
    bias = torch.rand(*edge, reps, generator=gen)
    options = dict(
        device="cpu",
        ansatz=ansatz,
        group=edge,
        preacts_trainable=True,
        fast_measure=False,
        out_dim=OUT_DIM,
        dtype=torch.complex64,
        checkpoint_reps=False,
        n_qubits=n_qubits,
    )
    options.update(kwargs)
    return get_solver("cuqml")(x, theta, weight, bias, reps, **options)


def test_cpu_tensors_are_refused_not_moved(installed):
    """Nothing else is wrong with the call: the device is named, with the
    way out, which is not the exact solver for a multi-qubit ansatz."""
    with pytest.raises(ValueError, match="cpu") as refusal:
        call()
    assert "cuda" in str(refusal.value) and "exact" not in str(refusal.value)


@pytest.mark.parametrize("ansatz", SINGLE)
def test_a_single_qubit_ansatz_on_the_cpu_is_sent_to_exact(installed, ansatz):
    """The second way out, for the circuits the exact solver runs."""
    with pytest.raises(ValueError, match="cpu") as refusal:
        call(ansatz=ansatz, n_qubits=1)
    assert "cuda" in str(refusal.value) and "exact" in str(refusal.value)


@pytest.mark.parametrize("ansatz, n", [("hea", 2), ("ising", 1), ("rpz", 1)])
def test_a_cpu_layer_is_refused_when_called(installed, ansatz, n):
    """The layer builds: its device attribute is only what was passed."""
    layer = build(ansatz=ansatz, n_qubits=n)
    theta = layer.theta.detach().clone()
    with pytest.raises(ValueError, match="cpu"):
        layer(torch.rand(4, IN_DIM))
    with pytest.raises(ValueError, match="cpu"):
        layer.forward_no_sum(torch.rand(4, IN_DIM))
    assert layer.theta.device.type == "cpu" and torch.equal(layer.theta, theta)


@pytest.mark.parametrize("key", ["shots", "target", "diff_method", "observable"])
def test_unknown_solver_options_are_refused(installed, key):
    """The solver has no options: a key is named, not ignored."""
    with pytest.raises(TypeError, match=key):
        call(**{key: 1})
    with pytest.raises(TypeError, match=key):  # when built or first called
        build(ansatz="hea", n_qubits=2, solver_kwargs={key: 1})(torch.rand(4, IN_DIM))


def test_n_qubits_is_not_a_solver_option(installed):
    """It is an argument of the constructors, which hand it to the solver:
    as a solver option it is neither used nor ignored. Python refuses it by
    name, like every keyword the layer passes itself."""
    layer = build(ansatz="hea", solver_kwargs={"n_qubits": 3})
    assert layer.n_qubits == 1 and layer.theta.shape[-1] == per_block("hea", 1)
    with pytest.raises(TypeError, match="n_qubits"):
        layer(torch.rand(4, IN_DIM))


def test_a_direct_call_is_checked_like_a_layer(installed):
    with pytest.raises(ValueError, match="fast_measure=False"):
        call(fast_measure=True)
    for ansatz in SINGLE:  # where the fast measurement is another function
        with pytest.raises(ValueError, match="fast_measure=False"):
            call(ansatz=ansatz, n_qubits=1, fast_measure=True)
    for ansatz in ("mix", "px_encoding", "nope"):
        with pytest.raises(ValueError, match=repr(ansatz)):
            call(ansatz=ansatz, n_qubits=1)
    for dtype in (*REFUSED_DTYPES, torch.int64):
        with pytest.raises(ValueError, match="c_dtype"):
            call(dtype=dtype)
    with pytest.raises(ValueError, match="n_qubits"):
        call(n_qubits=0)
    with pytest.raises(ValueError, match="n_qubits must be 1, got 2"):
        call(ansatz="pz_encoding", n_qubits=2)


# ---------------------------------------------------------------------------
# refine, initialize_from_another_model, get_subset
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ansatz", CNOT_ANSATZES)
def test_refine_with_frozen_preacts_is_refused(installed, ansatz):
    """An added repetition would encode x with the frozen weight 1, which
    changes the function, and no initialisation undoes it."""
    for seed in (None, 0):  # refused before the new model is built or seeded
        model = trained(build_model(ansatz=ansatz, n_qubits=3, seed=seed))
        parameters = saved(model)
        torch.manual_seed(1)
        rng = torch.get_rng_state()
        with pytest.raises(ValueError, match="preact_trainable=True"):
            model.refine(REPS + 1)
        assert torch.equal(torch.get_rng_state(), rng)
    larger = build_model(ansatz=ansatz, n_qubits=3, reps=REPS + 1, seed=0)
    before = saved(larger)
    with pytest.raises(ValueError, match="preact_trainable=True"):
        larger.initialize_from_another_model(model)
    assert same_state(model, parameters) and same_state(larger, before)
    # Between models of one depth nothing is added: a copy.
    twin = build_model(ansatz=ansatz, n_qubits=3, seed=0)
    twin.initialize_from_another_model(model)
    assert same_state(twin, parameters)


@pytest.mark.parametrize(
    "ansatz, preact_trainable",
    [(ansatz, True) for ansatz in MULTI] + [("ising", False)],
)
def test_refine_keeps_n_qubits(installed, ansatz, preact_trainable):
    """The source repetitions become the last ones and the added block is
    theta 0: only CNOTs, or RZZ(0), on the all-plus state. The CNOT ansatzes
    need a zero encoding weight on it as well; ising keeps its weight, since
    RX leaves that state alone."""
    options = dict(ansatz=ansatz, n_qubits=3, preact_trainable=preact_trainable)
    model = trained(build_model(**options))
    refined = model.refine(REPS + 1)
    assert refined.n_qubits == 3 and refined.solver == "cuqml"
    p = per_block(ansatz, 3)
    for source, target in zip(model.layers, refined.layers):
        assert target.n_qubits == 3 and target.ansatz == ansatz
        assert target.theta.shape == (*source.theta.shape[:2], REPS + 2, p)
        assert torch.equal(target.theta[..., 1:, :], source.theta)
        assert not target.theta[..., 0, :].any()
        assert torch.equal(target.preacts_weight[..., 1:], source.preacts_weight)
        assert torch.equal(target.preacts_bias[..., 1:], source.preacts_bias)
        added = 1.0 if ansatz == "ising" else 0.0
        assert (target.preacts_weight[..., 0] == added).all()
        assert not target.preacts_bias[..., 0].any()


@pytest.mark.parametrize("qubits", [(1, 3), (3, 1)], ids=["fewer", "more"])
@pytest.mark.parametrize("ansatz", ["real_amplitudes", "hea"])
def test_initialize_from_a_model_with_other_qubits_is_refused(
    installed, ansatz, qubits
):
    """One parameter per block would broadcast over three without a word,
    and three do not fit one: torch would say so with the target half
    written."""
    options = dict(ansatz=ansatz, preact_trainable=True)
    source = trained(build_model(n_qubits=qubits[0], **options))
    target = build_model(n_qubits=qubits[1], reps=REPS + 1, seed=0, **options)
    before = saved(target)
    with pytest.raises(ValueError, match="the same n_qubits"):
        target.initialize_from_another_model(source)
    assert same_state(target, before)


@pytest.mark.parametrize(
    "target, source, n",
    [
        ("hea_exp", "hea", 3),  # same shapes, another circuit
        ("ising", "hea", 3),
        ("hea", "real_amplitudes", 1),  # one parameter broadcast over two
        ("pz_encoding", "real_amplitudes", 1),
        ("strongly_entangling", "hea", 2),  # does not fit
        ("hea", "pz_encoding", 1),  # the same circuit under another name
    ],
)
def test_initialize_from_a_model_with_another_ansatz_is_refused(
    installed, target, source, n
):
    """Where the shapes allow it the parameters of one circuit would be
    copied into another without a word, and where they do not torch would
    say so with the target half written."""
    options = dict(n_qubits=n, preact_trainable=True)
    smaller = trained(build_model(ansatz=source, **options))
    larger = build_model(ansatz=target, reps=REPS + 1, seed=0, **options)
    before = saved(larger)
    with pytest.raises(ValueError, match="the same ansatz"):
        larger.initialize_from_another_model(smaller)
    assert same_state(larger, before)


@pytest.mark.parametrize("ansatz, n", [("hea_exp", 2), ("ising", 4)])
def test_get_subset_keeps_n_qubits(installed, ansatz, n):
    layer = trained(build(ansatz=ansatz, n_qubits=n, preact_trainable=True))
    subset = layer.get_subset([0, 2], [1])
    assert subset.n_qubits == n and subset.ansatz == ansatz
    assert subset.solver == "cuqml"
    assert torch.equal(subset.theta, layer.theta[[1]][:, [0, 2]])
    assert torch.equal(subset.preacts_weight, layer.preacts_weight[[1]][:, [0, 2]])
