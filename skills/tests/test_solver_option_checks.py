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

"""Solvers refuse the options they do not honour, when the model is built and
in set_solver (#67, #68).

qiskit and cudaq built a model for an ansatz they have no circuit for and
raised NotImplementedError at the first forward. qml, qiskit and cudaq
measure <Z> and accepted fast_measure=True, which asks for another
measurement. solver="te" computes in p_dtype and accepted every c_dtype. The
checks are host-side Python: only the tests that run a circuit need qiskit,
cudaq or pennylane.
"""

import re

import pytest

pytest.importorskip("torch")

import torch  # noqa: E402
from test_set_solver import _snapshot  # noqa: E402

from qkan import QKAN, QKANLayer  # noqa: E402

DEVICE = ["qiskit", "cudaq"]
MEASURES_Z = ["qml", *DEVICE]
PACKAGE = {"qml": "pennylane", "qiskit": "qiskit", "cudaq": "cudaq"}
# cudaq.set_target is process-global: stay on its CPU simulator.
SOLVER_KWARGS = {"qml": {}, "qiskit": {}, "cudaq": {"target": "qpp-cpu"}}
# What set_solver adds to the refusal of a c_dtype that was kept.
HINT = "set_solver keeps the c_dtype unless one is passed"


@pytest.fixture
def untouched(monkeypatch):
    """Whether nothing was reseeded so far; building anything raises."""
    import qkan.qkan as qkan_module

    def no_activation(*args, **kwargs):
        raise ImportError("built before the refusal")

    monkeypatch.setattr(qkan_module, "make_base_activation", no_activation)
    torch.manual_seed(1)
    state = torch.get_rng_state()
    return lambda: torch.equal(torch.get_rng_state(), state)


# ---------------------------------------------------------------------------
# qiskit and cudaq: the ansatzes they have a circuit for
# ---------------------------------------------------------------------------


def custom_ansatz(*args, **kwargs):
    return None


NO_CIRCUIT = {
    "mix": dict(ansatz="mix"),
    "px": dict(ansatz="px", preact_trainable=True),
    "px_encoding": dict(ansatz="px_encoding", preact_trainable=True),
    "callable": dict(ansatz=custom_ansatz, theta_size=[2, 3, 3, 2]),
}


def no_kernel_for(solver, ansatz):
    return re.escape(f"solver='{solver}' has no kernel for ansatz {ansatz!r}:")


@pytest.mark.parametrize("case", NO_CIRCUIT)
@pytest.mark.parametrize("solver", DEVICE)
def test_device_solver_refuses_an_ansatz_without_circuit(solver, case, untouched):
    """It used to build, and raise NotImplementedError at the first forward."""
    options = dict(solver=solver, fast_measure=False, seed=0, **NO_CIRCUIT[case])
    for build in (lambda: QKANLayer(3, 2, **options), lambda: QKAN([3, 2], **options)):
        with pytest.raises(ValueError, match=no_kernel_for(solver, options["ansatz"])):
            build()
        assert untouched()


@pytest.mark.parametrize("ansatz", ["pz_encoding", "pz", "rpz_encoding", "rpz", "real"])
@pytest.mark.parametrize("solver", DEVICE)
def test_device_solver_takes_its_ansatzes(solver, ansatz):
    options = dict(ansatz=ansatz, fast_measure=False)
    assert QKANLayer(3, 2, solver=solver, **options).solver == solver
    assert QKAN([3, 2], solver=solver, **options).layers[0].solver == solver
    model = QKAN([3, 2], **options)
    model.set_solver(solver)
    assert model.solver == model.layers[0].solver == solver


# ---------------------------------------------------------------------------
# qml, qiskit and cudaq measure <Z>, which is fast_measure=False
# ---------------------------------------------------------------------------


def measures_z(solver):
    return rf"solver='{solver}' measures <Z>.*build the model with fast_measure=False"


@pytest.mark.parametrize(
    "options", [{}, dict(fast_measure=True)], ids=["default", "passed"]
)
@pytest.mark.parametrize("solver", MEASURES_Z)
def test_z_measuring_solver_refuses_fast_measure(solver, options, untouched):
    """It used to build, and return <Z> where the model asks for |a| - |b|."""
    options = dict(solver=solver, seed=0, **options)
    for build in (lambda: QKANLayer(3, 2, **options), lambda: QKAN([3, 2], **options)):
        with pytest.raises(ValueError, match=measures_z(solver)):
            build()
        assert untouched()


@pytest.mark.parametrize("solver", MEASURES_Z)
def test_z_measuring_solver_takes_fast_measure_false(solver):
    """Building and switching need neither pennylane, qiskit nor cudaq."""
    assert QKANLayer(3, 2, solver=solver, fast_measure=False).solver == solver
    model = QKAN([3, 4, 2], reps=2, fast_measure=False)
    model.layers[1].set_solver(solver)
    assert [layer.solver for layer in model.layers] == ["exact", solver]
    model.set_solver(solver)
    assert [m.solver for m in (model, *model.layers)] == [solver] * 3


@pytest.mark.parametrize("solver", MEASURES_Z)
def test_z_measuring_solver_computes_fast_measure_false(solver):
    """What it is built for, and switched to, is what the exact solver gives."""
    pytest.importorskip(PACKAGE[solver])
    options = dict(reps=2, fast_measure=False)
    exact = QKAN([1, 1], seed=1, **options)
    model = QKAN([1, 1], solver=solver, solver_kwargs=SOLVER_KWARGS[solver], **options)
    model.load_state_dict(exact.state_dict())
    x = torch.rand(4, 1) * 2 - 1
    want = exact(x)
    torch.testing.assert_close(model(x), want, rtol=0, atol=1e-5)
    exact.set_solver(solver, solver_kwargs=SOLVER_KWARGS[solver])
    torch.testing.assert_close(exact(x), want, rtol=0, atol=1e-5)


# ---------------------------------------------------------------------------
# solver="te" computes in p_dtype
# ---------------------------------------------------------------------------

# The c_dtypes that name each p_dtype. Not passed (None) is always accepted.
NAMES = {
    torch.float32: (torch.complex64, torch.float32),
    torch.float64: (torch.complex128, torch.float64),
    torch.bfloat16: (torch.bfloat16,),
}
C_DTYPES = [
    None,
    torch.complex64,
    torch.float32,
    torch.complex128,
    torch.float64,
    torch.bfloat16,
]
PAIRS = [(c_dtype, p_dtype) for p_dtype in NAMES for c_dtype in C_DTYPES]
ACCEPTED = [(c, p) for c, p in PAIRS if c is None or c in NAMES[p]]
REFUSED = [pair for pair in PAIRS if pair not in ACCEPTED]


def dtype_id(dtype):
    return str(dtype).removeprefix("torch.")


accepted = pytest.mark.parametrize("c_dtype, p_dtype", ACCEPTED, ids=dtype_id)
refused = pytest.mark.parametrize("c_dtype, p_dtype", REFUSED, ids=dtype_id)


def assert_te_refuses(refusal, c_dtype, p_dtype, hinted):
    message = str(refusal.value)
    assert f"solver='te' computes in p_dtype={p_dtype}" in message
    assert f"does not use c_dtype: c_dtype={c_dtype} names another" in message
    assert "Build the model without c_dtype or choose the precision with" in message
    # For a model that is already built: the call, and the dtype to pass.
    assert f"call model.set_solver('te', c_dtype={p_dtype})" in message
    assert "(layer.set_solver for a single layer)" in message
    assert (HINT in message) == hinted


@refused
def test_te_refuses_a_c_dtype_of_another_precision(c_dtype, p_dtype, untouched):
    """It used to build, and compute a double-precision request in float32."""
    options = dict(solver="te", fast_measure=False, seed=0)
    options.update(c_dtype=c_dtype, p_dtype=p_dtype)
    for build in (lambda: QKANLayer(3, 2, **options), lambda: QKAN([3, 2], **options)):
        with pytest.raises(ValueError) as refusal:
            build()
        assert_te_refuses(refusal, c_dtype, p_dtype, hinted=False)
        assert untouched()


@accepted
def test_te_takes_a_c_dtype_that_names_p_dtype(c_dtype, p_dtype):
    options = dict(solver="te", fast_measure=False, c_dtype=c_dtype, p_dtype=p_dtype)
    x = torch.rand(4, 3, dtype=p_dtype)
    for module in (QKANLayer(3, 2, **options), QKAN([3, 2], **options)):
        assert module.p_dtype == p_dtype
        assert module(x).dtype == p_dtype


@refused
def test_set_solver_te_refuses_a_kept_c_dtype(c_dtype, p_dtype):
    # "real" on the exact solver builds with every c_dtype.
    model = QKAN(
        [3, 4, 2],
        reps=2,
        ansatz="real",
        fast_measure=False,
        c_dtype=c_dtype,
        p_dtype=p_dtype,
    )
    state = _snapshot(model)
    for module in (model, model.layers[0]):
        with pytest.raises(ValueError) as refusal:
            module.set_solver("te")
        assert_te_refuses(refusal, c_dtype, p_dtype, hinted=True)
        # One that is passed and refused is not one that was kept.
        with pytest.raises(ValueError) as refusal:
            module.set_solver("te", c_dtype=c_dtype)
        assert_te_refuses(refusal, c_dtype, p_dtype, hinted=False)
        assert _snapshot(model) == state
    model.set_solver("te", c_dtype=p_dtype)  # the way out the hint names
    for module in (model, *model.layers):
        assert module.solver == "te" and module.c_dtype == p_dtype


@accepted
def test_set_solver_te_takes_a_kept_c_dtype_that_names_p_dtype(c_dtype, p_dtype):
    options = dict(ansatz="real", fast_measure=False, c_dtype=c_dtype, p_dtype=p_dtype)
    layer = QKANLayer(3, 2, **options)
    layer.set_solver("te")
    assert layer.solver == "te" and layer._c_dtype_request == c_dtype
    model = QKAN([3, 4, 2], reps=2, **options)
    model.set_solver("te")
    assert model.solver == "te" and model.c_dtype == c_dtype
    assert model(torch.rand(4, 3, dtype=p_dtype)).dtype == p_dtype


def test_te_runs_the_real_ansatz_with_its_default_c_dtype():
    """The default is bfloat16, and nobody asked te for it."""
    options = dict(reps=2, ansatz="real", fast_measure=False)
    model = QKAN([3, 4, 2], solver="te", seed=0, **options)
    assert model.c_dtype is None
    assert [layer.c_dtype for layer in model.layers] == [torch.bfloat16] * 2
    ref = QKAN([3, 4, 2], c_dtype=torch.complex64, **options)
    ref.load_state_dict(model.state_dict())
    x = torch.rand(8, 3) * 2 - 1
    torch.testing.assert_close(model(x), ref(x), rtol=0, atol=1e-5)
    ref.set_solver("te")  # float32 parameters, and complex64 names them
    torch.testing.assert_close(ref(x), model(x), rtol=0, atol=1e-6)


# Everything that builds a model or a layer from an existing one.
REBUILDS = {
    "refine": lambda m: m.refine(3),
    "prune_node": lambda m: m.prune_node(
        mode="manual", active_neurons_id=[[], [0, 2, 5]]
    ),
    "prune_input": lambda m: m.prune_input(active_inputs=[0, 1, 3]),
    "prune": lambda m: m.prune(0.0, 0.0),
    "get_subset": lambda m: m.layers[0].get_subset([0, 1, 2, 3], [0, 2, 5]),
}


@pytest.mark.parametrize("rebuild", REBUILDS)
def test_a_float64_te_model_is_rebuilt_in_float64(rebuild):
    """Pruning rebuilt in float32, where te refuses c_dtype=complex128."""
    derive = REBUILDS[rebuild]
    options = dict(reps=2, fast_measure=False, save_act=True)
    options.update(c_dtype=torch.complex128, p_dtype=torch.float64)
    model = QKAN([4, 6, 2], solver="te", seed=0, **options)
    twin = QKAN([4, 6, 2], solver="exact", **options)
    twin.load_state_dict(model.state_dict())
    x = torch.rand(32, 4, dtype=torch.float64) * 2 - 1
    outputs = []
    for source in (model, twin):
        source(x)  # the activations that pruning reads
        derived = derive(source)
        assert derived.solver == source.solver
        assert all(p.dtype == torch.float64 for p in derived.parameters())
        layers = derived.layers if isinstance(derived, QKAN) else [derived]
        for layer in layers:
            assert layer.p_dtype == torch.float64
            assert layer.c_dtype == torch.complex128
        outputs.append(derived(x))
    assert outputs[0].dtype == torch.float64
    torch.testing.assert_close(outputs[0], outputs[1], rtol=0, atol=1e-11)


# A cast is not checked again: the c_dtype the model was built with stays its
# request, and no longer names the precision of the parameters.
CASTS = {
    "float64": (lambda module: module.double(), torch.float64),
    "bfloat16": (lambda module: module.to(torch.bfloat16), torch.bfloat16),
}


@pytest.mark.parametrize("rebuild", REBUILDS)
@pytest.mark.parametrize("cast", CASTS)
def test_a_cast_te_model_is_rebuilt_after_set_solver(cast, rebuild):
    """What rebuilds the model refuses the stale request and names the way out."""
    derive = REBUILDS[rebuild]
    to_dtype, p_dtype = CASTS[cast]
    options = dict(reps=2, solver="te", fast_measure=False, save_act=True, seed=0)
    model = to_dtype(QKAN([4, 6, 2], c_dtype=torch.complex64, **options))
    twin = QKAN([4, 6, 2], p_dtype=p_dtype, **options)  # built in that precision
    twin.load_state_dict(model.state_dict())
    x = (torch.rand(32, 4) * 2 - 1).to(p_dtype)
    assert model(x).dtype == p_dtype  # it runs, and pruning reads the activations
    with pytest.raises(ValueError) as refusal:
        derive(model)
    assert_te_refuses(refusal, torch.complex64, p_dtype, hinted=False)
    assert not hasattr(model, "mask")  # refused before prune_node marks its nodes
    with pytest.raises(ValueError) as refusal:
        model.set_solver("te")
    assert_te_refuses(refusal, torch.complex64, p_dtype, hinted=True)
    model.set_solver("te", c_dtype=p_dtype)  # the call both refusals name
    outputs = []
    for source in (model, twin):
        source(x)
        derived = derive(source)
        assert all(p.dtype == p_dtype for p in derived.parameters())
        layers = derived.layers if isinstance(derived, QKAN) else [derived]
        assert all(layer.p_dtype == p_dtype for layer in layers)
        outputs.append(derived(x))
    assert outputs[0].dtype == p_dtype
    assert torch.equal(outputs[0], outputs[1])


@pytest.mark.parametrize("cast", CASTS)
def test_a_cast_te_layer_gives_its_subset_after_set_solver(cast):
    """A layer of its own takes the same way out through layer.set_solver."""
    to_dtype, p_dtype = CASTS[cast]
    options = dict(reps=2, solver="te", fast_measure=False)
    layer = to_dtype(QKANLayer(4, 6, c_dtype=torch.complex64, **options))
    twin = QKANLayer(4, 6, p_dtype=p_dtype, **options)
    twin.load_state_dict(layer.state_dict())
    with pytest.raises(ValueError) as refusal:
        layer.get_subset([0, 1, 3], [0, 2, 5])
    assert_te_refuses(refusal, torch.complex64, p_dtype, hinted=False)
    layer.set_solver("te", c_dtype=p_dtype)
    x = (torch.rand(8, 3) * 2 - 1).to(p_dtype)
    subset, want = (m.get_subset([0, 1, 3], [0, 2, 5]) for m in (layer, twin))
    assert subset.p_dtype == p_dtype
    assert all(p.dtype == p_dtype for p in subset.parameters())
    assert subset(x).dtype == p_dtype
    assert torch.equal(subset(x), want(x))
