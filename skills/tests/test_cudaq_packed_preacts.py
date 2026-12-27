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

"""The packed CUDA-Q path with trainable pre-activations (#65).

With ``parallel_qubits >= 2`` and trainable pre-activations every ansatz ran
the rpz kernel: pz and real returned wrong values, and an ansatz the solver
has no kernel for ran as rpz instead of raising.
"""

import pytest
import torch

cudaq = pytest.importorskip("cudaq")

from qkan import QKAN  # noqa: E402
from qkan.solver.cudaq import _cudaq_evaluate, cudaq_solver  # noqa: E402
from qkan.solver.exact import torch_exact_solver  # noqa: E402

# ansatz, preacts_trainable: every circuit the solver packs. rpz reads
# w * x + b whether or not the pre-activations are trainable.
CIRCUITS = [
    ("pz_encoding", False),
    ("pz_encoding", True),
    ("pz", True),
    ("rpz_encoding", False),
    ("rpz_encoding", True),
    ("real", False),
    ("real", True),
]
BATCH, OUT_DIM, IN_DIM, REPS = 2, 2, 3, 2  # 12 circuits
PACKINGS = {
    # three full jobs
    "divides": {"parallel_qubits": 4},
    # the last job carries two circuits and three padding slots
    "pads": {"parallel_qubits": 5},
    # register qubits 2 and 5 are padding slots in every job
    "layout": {"parallel_qubits": 5, "initial_layout": [6, 1, 4, 0, 3]},
    # the folded kernels: U (U^dag U)^n has the expectation of U
    "zne": {"parallel_qubits": 5, "mitigation": {"zne": {"scale_factors": [1, 3, 5]}}},
}


@pytest.fixture(autouse=True)
def _local_simulator():
    # Noiseless, and never a leaked remote target.
    cudaq.set_target("qpp-cpu")
    assert not cudaq.get_target().is_remote()


def circuits(ansatz):
    """x, theta, preacts_weight and preacts_bias of one layer, in double."""
    generator = torch.Generator().manual_seed(0)
    last = 2 if ansatz in ("pz_encoding", "pz", "mix") else 1
    axis = REPS if ansatz == "real" else REPS + 1
    group = (OUT_DIM, IN_DIM)
    shapes = ((BATCH, IN_DIM), (*group, axis, last), (*group, REPS), (*group, REPS))
    return [
        torch.empty(shape, dtype=torch.float64).uniform_(-1.5, 1.5, generator=generator)
        for shape in shapes
    ]


def exact(inputs, ansatz, preacts_trainable):
    """<Z> of every circuit from the exact solver, in double precision."""
    return torch_exact_solver(
        *inputs,
        REPS,
        ansatz=ansatz,
        preacts_trainable=preacts_trainable,
        out_dim=OUT_DIM,
        fast_measure=False,
        dtype=torch.float64,
    )


def packed(inputs, ansatz, preacts_trainable, **options):
    """<Z> of every circuit from the CUDA-Q evaluation the solver runs."""
    config = {
        "ansatz": ansatz,
        "preacts_trainable": preacts_trainable,
        "out_dim": OUT_DIM,
        "shots": None,
        **options,
    }
    return _cudaq_evaluate(*inputs, REPS, config)


@pytest.mark.parametrize("options", PACKINGS.values(), ids=PACKINGS.keys())
@pytest.mark.parametrize("ansatz, preacts_trainable", CIRCUITS)
def test_packed_matches_exact(ansatz, preacts_trainable, options):
    inputs = circuits(ansatz)
    want = exact(inputs, ansatz, preacts_trainable)
    assert want.abs().max() > 1e-2
    got = packed(inputs, ansatz, preacts_trainable, **options)
    torch.testing.assert_close(got, want, atol=1e-9, rtol=0)


# The packings with padding slots: the width of the register, and the runs
# (one per scale factor). Every run packs the 12 circuits in jobs of 5, 5 and 2.
PADDED = {"pads": (5, 1), "layout": (7, 1), "zne": (5, 3)}


@pytest.mark.parametrize("packing", PADDED)
@pytest.mark.parametrize("ansatz, preacts_trainable", CIRCUITS)
def test_packed_job_arguments_fill_every_slot(
    ansatz, preacts_trainable, packing, monkeypatch
):
    """Every slot of the register gets the angles of one circuit, and a
    padding slot gets zeros. Padding qubits are never measured, so the
    expectations cannot tell: a kernel given too few angles reads past the end
    of the list."""
    jobs = []
    observe = cudaq.observe

    def recorded(kernel, spin, *args, **kwargs):
        jobs.append(args)
        return observe(kernel, spin, *args, **kwargs)

    monkeypatch.setattr(cudaq, "observe", recorded)
    inputs = circuits(ansatz)
    packed(inputs, ansatz, preacts_trainable, **PACKINGS[packing])
    slots, runs = PADDED[packing]
    # One circuit: w * x + b of every rep or x itself, and its thetas.
    angles = REPS if preacts_trainable or ansatz == "rpz_encoding" else 1
    thetas = inputs[1][0, 0].numel()
    sizes = [5, 5, 2] * runs
    assert len(jobs) == len(sizes)
    for (x_vals, all_thetas), used in zip(jobs, sizes):
        for values, per_circuit in ((x_vals, angles), (all_thetas, thetas)):
            assert len(values) == slots * per_circuit
            assert all(values[: used * per_circuit])  # the circuits come first
            assert not any(values[used * per_circuit :])


@pytest.mark.parametrize("ansatz, preacts_trainable", CIRCUITS)
def test_folded_packed_kernel_repeats_the_circuit(
    ansatz, preacts_trainable, monkeypatch
):
    """Folding with scale factor s runs every gate s times: equal expectations
    alone would also pass for a kernel that folds nothing."""
    if not hasattr(cudaq, "estimate_resources"):
        pytest.skip("this CUDA-Q cannot count the gates of a kernel")
    gates = []
    observe = cudaq.observe

    def counted(kernel, spin, *args, **kwargs):
        gates.append(cudaq.estimate_resources(kernel, *args).count())
        return observe(kernel, spin, *args, **kwargs)

    monkeypatch.setattr(cudaq, "observe", counted)
    scale_factors = [1, 3, 5]
    packed(
        circuits(ansatz),
        ansatz,
        preacts_trainable,
        parallel_qubits=4,
        mitigation={"zne": {"scale_factors": scale_factors}},
    )
    jobs = BATCH * OUT_DIM * IN_DIM // 4
    assert len(gates) == jobs * len(scale_factors)
    plain = gates[0]
    assert plain > 0
    assert gates == [s * plain for s in scale_factors for _ in range(jobs)]


@pytest.mark.parametrize("ansatz", ["px_encoding", "px", "mix"])
def test_packed_ansatz_without_a_kernel_raises(ansatz):
    """It ran as rpz once the pre-activations were trainable."""
    with pytest.raises(NotImplementedError, match=f"ansatz '{ansatz}'"):
        cudaq_solver(
            *circuits(ansatz),
            REPS,
            ansatz=ansatz,
            preacts_trainable=True,
            out_dim=OUT_DIM,
            parallel_qubits=4,
        )


def models(ansatz, **solver_kwargs):
    """An exact model whose trainable pre-activations left w = 1, b = 0, and
    the same model on the CUDA-Q solver."""
    kwargs = dict(
        reps=REPS,
        ansatz=ansatz,
        preact_trainable=True,
        fast_measure=False,  # a device measures <Z>
        c_dtype=torch.float32 if ansatz == "real" else torch.complex64,
        seed=0,
    )
    reference = QKAN([2, 2, 1], solver="exact", **kwargs)
    with torch.no_grad():
        for layer in reference.layers:
            layer.preacts_weight.add_(0.3 * torch.randn_like(layer.preacts_weight))
            layer.preacts_bias.add_(0.3 * torch.randn_like(layer.preacts_bias))
    model = QKAN([2, 2, 1], solver="cudaq", solver_kwargs=solver_kwargs, **kwargs)
    model.load_state_dict(reference.state_dict())
    return reference, model


def output_and_gradients(model):
    """The output, and the gradient of every trainable parameter and of the
    input."""
    x = torch.tensor([[-0.9, 0.3], [0.4, -0.6]], requires_grad=True)
    out = model(x)
    out.pow(2).sum().backward()
    grads = {name: p.grad for name, p in model.named_parameters() if p.requires_grad}
    return out.detach(), {"x": x.grad, **grads}


@pytest.mark.parametrize("ansatz", ["pz_encoding", "rpz_encoding", "real"])
def test_model_and_gradients_match_exact(ansatz):
    """The script of the issue, and the parameter-shift gradients, which run
    the same packed circuits. The first layer has 8 circuits (jobs of 3, 3 and
    2), the second 4 (a job of 3 and a job of 1 with two padding slots)."""
    reference, model = models(ansatz, parallel_qubits=3)
    want, want_grads = output_and_gradients(reference)
    got, got_grads = output_and_gradients(model)
    torch.testing.assert_close(got, want, atol=1e-5, rtol=0)
    assert want_grads.keys() == got_grads.keys()
    for name in ("layers.0.preacts_weight", "layers.1.preacts_bias", "x"):
        assert name in want_grads
    for name, grad in want_grads.items():
        assert grad.abs().max() > 1e-3, name  # nothing is compared with zero
        torch.testing.assert_close(
            got_grads[name],
            grad,
            atol=1e-5,
            rtol=0,
            msg=lambda report: f"{name}: {report}",
        )
