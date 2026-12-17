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

"""solver="qml" runs every edge with that edge's parameters (#66).

theta is stored (out_dim, in_dim, reps + 1, 2), and the qml loop read
theta[i, j] for the edge from input i to output j, both in
QKANLayer._run_solver and in the copy that QKANLayer.forward_no_sum had (it
now calls _run_solver). Only a 1x1 layer was right: a square layer ran every
edge with the parameters of the transposed edge, and any other shape raised
IndexError. The reference throughout is solver="exact" with the same state
dict. Every model has fast_measure=False, since the qml circuit returns <Z>,
and is on the CPU.
"""

import pytest

pytest.importorskip("torch")
pytest.importorskip("pennylane")

import torch  # noqa: E402

from qkan import QKAN, QKANLayer  # noqa: E402

BATCH, REPS = 4, 2
# Both solvers compute in single precision: they differ by rounding only.
CLOSE = dict(atol=1e-5, rtol=0)
SQUARE = [[2, 2], [3, 3]]
NON_SQUARE = [[2, 3], [3, 2], [1, 3], [3, 1]]
MULTI_LAYER = [[2, 3, 2], [3, 2, 4, 1]]
# Trainable weights on every edge, so that their gradients are compared too.
EDGE_WEIGHTS = dict(
    postact_weight_trainable=True, postact_bias_trainable=True, ba_trainable=True
)
OPTIONS = {
    "p_dim=2": dict(p_dim=2),
    "pz alias": dict(ansatz="pz"),
    "is_map": dict(is_map=True, hidden=3),
    "norm_out": dict(norm_out=2),
    "is_batchnorm": dict(is_batchnorm=True),
    "preact_init": dict(preact_init=True),
    "edge weights": EDGE_WEIGHTS,
}


def inputs(in_dim):
    generator = torch.Generator().manual_seed(in_dim)
    return torch.rand(BATCH, in_dim, generator=generator) * 2 - 1


def randomize(module):
    """Give every trainable parameter of ``module`` its own random values."""
    generator = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for param in module.parameters():
            if param.requires_grad:
                param.uniform_(-1, 1, generator=generator)


def pair(cls, *args, **kwargs):
    """``cls(*args)`` with solver="qml" and with solver="exact", on the same
    parameters."""
    kwargs = dict(reps=REPS, fast_measure=False, device="cpu", **kwargs)
    exact = cls(*args, solver="exact", seed=0, **kwargs)
    randomize(exact)
    model = cls(*args, solver="qml", seed=1, **kwargs)
    model.load_state_dict(exact.state_dict())
    return model, exact


def gradients(model, x):
    """Gradients of a loss that weights every output differently, with respect
    to the input and to every trainable parameter, by name."""
    x = x.clone().requires_grad_()
    out = model(x)
    weights = torch.linspace(0.5, 2.0, out.numel()).reshape(out.shape)
    named = {"x": x, **{n: p for n, p in model.named_parameters() if p.requires_grad}}
    grads = torch.autograd.grad((out * weights).sum(), list(named.values()))
    return dict(zip(named, grads))


@pytest.mark.parametrize("width", SQUARE + NON_SQUARE + MULTI_LAYER, ids=str)
def test_forward_matches_exact(width):
    model, exact = pair(QKAN, width)
    x = inputs(width[0])
    torch.testing.assert_close(model(x), exact(x), **CLOSE)


@pytest.mark.parametrize("width", SQUARE + NON_SQUARE + MULTI_LAYER, ids=str)
def test_gradients_match_exact(width):
    model, exact = pair(QKAN, width, **EDGE_WEIGHTS)
    x = inputs(width[0])
    got, want = gradients(model, x), gradients(exact, x)
    assert got.keys() == want.keys()
    for name in want:
        torch.testing.assert_close(
            got[name], want[name], **CLOSE, msg=lambda report: f"{name}: {report}"
        )


@pytest.mark.parametrize("out_dim, in_dim", [(2, 2), (3, 2), (2, 3), (1, 3), (3, 1)])
@pytest.mark.parametrize("p_dim", [4, 2])
def test_forward_no_sum_matches_exact(out_dim, in_dim, p_dim):
    """The (batch, out_dim, in_dim) values of the edges, one by one."""
    layer, exact = pair(QKANLayer, in_dim, out_dim, p_dim=p_dim, **EDGE_WEIGHTS)
    x = inputs(in_dim)
    edges = layer.forward_no_sum(x)
    assert edges.shape == (BATCH, out_dim, in_dim)
    torch.testing.assert_close(edges, exact.forward_no_sum(x), **CLOSE)
    # ... and they sum to what forward returns.
    torch.testing.assert_close(edges.sum(dim=2), layer(x), **CLOSE)


@pytest.mark.parametrize("options", OPTIONS.values(), ids=OPTIONS.keys())
@pytest.mark.parametrize("training", [True, False], ids=["train", "eval"])
def test_options_match_exact(options, training):
    """The options a qml layer accepts next to the layer shape, on a model
    whose layers are not square."""
    width = [2, 3, 2]
    model, exact = pair(QKAN, width, **options)
    model.train(training)
    exact.train(training)
    x = inputs(width[0])
    torch.testing.assert_close(model(x), exact(x), **CLOSE)


def test_saved_edge_activations_match_exact():
    """save_act=True records forward_no_sum of every layer."""
    width = [2, 3, 2]
    model, exact = pair(QKAN, width, save_act=True)
    x = inputs(width[0])
    torch.testing.assert_close(model(x), exact(x), **CLOSE)
    assert len(model.dr_postacts) == len(exact.dr_postacts) == 2
    for got, want in zip(model.dr_postacts, exact.dr_postacts):
        torch.testing.assert_close(got, want, **CLOSE)
