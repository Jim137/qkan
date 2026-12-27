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

"""remove_edge, remove_node and prune_edge zero layer masks, and the next
forward applies them, a captured CUDA graph included (#70).

The reference throughout is a twin with the same parameters and an all-ones
mask, whose removed edges have zero postact and base weights instead: the same
function, computed without the mask.
"""

import pytest

pytest.importorskip("torch")

import torch  # noqa: E402

from qkan import (  # noqa: E402
    QKAN,
    QKANLayer,
    compile_inference,
    make_graphed_inference,
    make_graphed_train_step,
)
from qkan.solver import _CUTILE_AVAILABLE, _FLASH_AVAILABLE  # noqa: E402

CUDA = torch.cuda.is_available()
TRITON = CUDA and _FLASH_AVAILABLE


def _config(solver, device, fused, runs_here):
    name = f"{solver}-{device}" + ("-fused" if fused else "")
    skip = pytest.mark.skipif(not runs_here, reason=f"{name} does not run here")
    return pytest.param(solver, device, fused, id=name, marks=skip)


# (solver, device, fused epilogue). On the CPU the fused epilogue is the eager
# chain, and solver="te" has none: its layer is one GEMM.
CONFIGS = [
    _config("exact", "cpu", False, True),
    _config("te", "cpu", False, True),
    _config("exact", "cuda", False, CUDA),
    _config("exact", "cuda", True, TRITON),
    _config("flash", "cuda", False, TRITON),
    _config("flash", "cuda", True, TRITON),
    _config("cutile", "cuda", False, CUDA and _CUTILE_AVAILABLE),
    _config("cutile", "cuda", True, TRITON and _CUTILE_AVAILABLE),
    _config("te", "cuda", False, TRITON),
]
WIDTH = [3, 4, 2]


def make_model(solver="exact", device="cpu", fused=False, p_dim=4, width=WIDTH, **kw):
    torch.manual_seed(0)
    model = QKAN(
        list(width),
        reps=2,
        solver=solver,
        device=device,
        p_dim=p_dim,
        fast_measure=False,  # what solver="te" runs
        postact_weight_trainable=True,
        postact_bias_trainable=True,
        ba_trainable=True,
        **kw,
    )
    # Stand-in for training: every term of an edge counts.
    with torch.no_grad():
        for layer in model.layers:
            if isinstance(layer, QKANLayer):
                layer.postact_weights.uniform_(0.5, 1.5)
                layer.postact_bias.normal_()
                layer.base_weight.uniform_(0.5, 1.5)
                layer.set_fused_epilogue(fused)
    return model


def twin_of(model, removed, **kwargs):
    """``removed``: for a layer index, the (O, I) indices of its removed edges."""
    twin = make_model(**kwargs)
    state = model.state_dict()
    twin.load_state_dict(
        {k: v for k, v in state.items() if not k.endswith(".mask")}, strict=False
    )
    for l, indices in removed.items():
        layer = twin.layers[l]
        for index in indices:
            for name in ("postact_weights", "base_weight"):
                layer._as_oi(getattr(layer, name)).data[index] = 0
    return twin.train(model.training)


def masks_of(model):
    return [
        layer._as_oi(layer.mask).detach().cpu()
        for layer in model.layers
        if isinstance(layer, QKANLayer)
    ]


def assert_masks(model, removed):
    """Each mask is all ones but for the ``removed`` edges."""
    for l, mask in enumerate(masks_of(model)):
        expected = torch.ones_like(mask)
        for index in removed.get(l, ()):
            expected[index] = 0
        assert torch.equal(mask, expected), f"layer {l}: {mask}"


def inputs(device="cpu"):
    x = torch.rand(32, WIDTH[0], generator=torch.Generator().manual_seed(1))
    return (x * 2 - 1).to(device)


def close(out, expected):
    torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-5)


def assert_removed(model, twin, removed, x, before):
    """The masks are written and the forward applies them, in the mode the
    model is in and after a switch to the other one."""
    assert_masks(model, removed)
    out = model(x)
    close(out, twin(x))
    assert not torch.allclose(out, before, atol=1e-3)
    training = model.training
    close(model.train(not training)(x), twin.train(not training)(x))
    close(model.train(training)(x), twin.train(training)(x))


@pytest.mark.parametrize("training", [True, False], ids=["train", "eval"])
@pytest.mark.parametrize("p_dim", [2, 4])
@pytest.mark.parametrize("solver, device, fused", CONFIGS)
def test_remove_edge(solver, device, fused, p_dim, training):
    kwargs = dict(solver=solver, device=device, fused=fused, p_dim=p_dim)
    model = make_model(**kwargs).train(training)
    # the edge from input 2 to output 1 of layer 0, stored at mask[1, 2]
    removed = {0: [(1, 2)]}
    twin = twin_of(model, removed, **kwargs)
    x = inputs(device)
    before = model(x).detach().clone()
    model.remove_edge(0, 2, 1)
    assert_removed(model, twin, removed, x, before)


NODE_EDGES = {
    # node 2 of layer 1: outputs of layer 0 come in, inputs of layer 1 go out
    "down": {0: [2]},
    "up": {1: [(slice(None), 2)]},
    "all": {0: [2], 1: [(slice(None), 2)]},
}


@pytest.mark.parametrize("mode", list(NODE_EDGES))
@pytest.mark.parametrize("training", [True, False], ids=["train", "eval"])
@pytest.mark.parametrize("p_dim", [2, 4])
@pytest.mark.parametrize("solver, device, fused", CONFIGS)
def test_remove_node(solver, device, fused, p_dim, training, mode):
    kwargs = dict(solver=solver, device=device, fused=fused, p_dim=p_dim)
    model = make_model(**kwargs).train(training)
    twin = twin_of(model, NODE_EDGES[mode], **kwargs)
    x = inputs(device)
    before = model(x).detach().clone()
    model.remove_node(1, 2, mode=mode)
    assert_removed(model, twin, NODE_EDGES[mode], x, before)


def test_remove_node_defaults_to_both_directions():
    model = make_model()
    model.remove_node(1, 2)
    assert_masks(model, NODE_EDGES["all"])


@pytest.mark.parametrize("is_batchnorm", [False, True], ids=["plain", "batchnorm"])
@pytest.mark.parametrize("p_dim", [2, 4])
def test_a_removal_in_train_mode_leaves_the_layers_training(p_dim, is_batchnorm):
    """Only an eval layer is folded again: a training layer stays one."""
    model = make_model(p_dim=p_dim, is_batchnorm=is_batchnorm).train()
    model.remove_edge(0, 2, 1)
    model.remove_node(1, 2)
    for layer in model.layers:
        assert all(module.training for module in layer.modules())
        assert layer._eff_pw is None and layer._eff_base_w is None
        assert layer._bias_sum is None
    weights = [
        weight
        for layer in model.layers
        for weight in (layer.postact_weights, layer.base_weight)
    ]
    grads = torch.autograd.grad(model(inputs()).sum(), weights)
    assert all(grad.abs().sum() > 0 for grad in grads)


@pytest.mark.parametrize("p_dim", [2, 4])
def test_input_nodes_have_no_incoming_and_output_nodes_no_outgoing_edges(p_dim):
    """Those halves do nothing: they used to index layers[-1] and layers[2]."""
    model = make_model(p_dim=p_dim)
    x = inputs()
    before = model(x).detach().clone()
    model.remove_node(0, 1, mode="down")
    model.remove_node(2, 1, mode="up")
    assert_masks(model, {})
    assert torch.equal(model(x), before)

    removed = {0: [(slice(None), 1)]}  # input 1: its outgoing edges
    model.remove_node(0, 1)
    assert_masks(model, removed)
    close(model(x), twin_of(model, removed, p_dim=p_dim)(x))

    removed[1] = [1]  # output 1: its incoming edges
    model.remove_node(2, 1)
    assert_masks(model, removed)
    close(model(x), twin_of(model, removed, p_dim=p_dim)(x))


def test_negative_indices_count_from_the_end():
    """As indexing does; node layer -1 is the output layer."""
    model = make_model()
    model.remove_edge(-1, -1, -2)  # layer 1: input 3 to output 0
    assert_masks(model, {1: [(0, 3)]})

    model = make_model()
    model.remove_node(-1, -1)  # output 1
    assert_masks(model, {1: [1]})
    model.remove_node(-2, 0)  # node 0 of layer 1
    assert_masks(model, {0: [0], 1: [1, (slice(None), 0)]})


OUT_OF_RANGE = {
    "edge-layer": lambda m: m.remove_edge(2, 0, 0),  # layers 0 and 1
    "edge-input": lambda m: m.remove_edge(0, 3, 0),  # inputs 0 to 2
    "edge-output": lambda m: m.remove_edge(0, 0, 4),  # outputs 0 to 3
    "edge-negative": lambda m: m.remove_edge(-3, 0, 0),
    "node-layer": lambda m: m.remove_node(3, 0),  # node layers 0 to 2
    "node-layer-up": lambda m: m.remove_node(3, 0, mode="up"),
    "node-layer-down": lambda m: m.remove_node(3, 0, mode="down"),
    "node-negative": lambda m: m.remove_node(-4, 0),
    "node": lambda m: m.remove_node(1, 4),  # nodes 0 to 3
    "node-up": lambda m: m.remove_node(1, 4, mode="up"),
    "node-down": lambda m: m.remove_node(1, 4, mode="down"),
    # the halves without edges: inputs 0 to 2, outputs 0 to 1
    "node-input-down": lambda m: m.remove_node(0, 3, mode="down"),
    "node-input-negative-down": lambda m: m.remove_node(0, -4, mode="down"),
    "node-output-up": lambda m: m.remove_node(2, 2, mode="up"),
    "node-output-negative-up": lambda m: m.remove_node(-1, -3, mode="up"),
}


@pytest.mark.parametrize("p_dim", [2, 4])
@pytest.mark.parametrize("call", OUT_OF_RANGE)
def test_an_index_out_of_range_raises(call, p_dim):
    model = make_model(p_dim=p_dim)
    x = inputs()
    before = model(x).detach().clone()
    with pytest.raises(IndexError):
        OUT_OF_RANGE[call](model)
    assert_masks(model, {})
    assert torch.equal(model(x), before)


@pytest.mark.parametrize("mode", list(NODE_EDGES))
def test_a_node_out_of_range_raises_in_a_model_without_layers(mode):
    model = make_model(width=[3])
    with pytest.raises(IndexError):
        model.remove_node(0, 3, mode=mode)
    model.remove_node(0, 2, mode=mode)  # this one exists, and has no edges


def test_an_unknown_mode_raises():
    model = make_model()
    with pytest.raises(ValueError, match='"all", "up" or "down", got \'both\''):
        model.remove_node(1, 2, mode="both")
    assert_masks(model, {})


def test_the_layers_of_the_map_have_no_edges():
    """is_map appends nn.Linear layers: only the QKAN layers have masks."""
    kwargs = dict(width=[3, 4, 2, 2], is_map=True, hidden=4)
    model = make_model(**kwargs)
    x = inputs()
    with pytest.raises(IndexError):
        model.remove_edge(2, 0, 0)  # layers[2] is the first nn.Linear
    with pytest.raises(IndexError):
        model.remove_node(3, 0)  # an output of the map
    model.remove_node(2, 1)  # output 1 of the last QKAN layer feeds the map
    assert_masks(model, {1: [1]})
    close(model(x), twin_of(model, {1: [1]}, **kwargs)(x))


@pytest.mark.parametrize("training", [True, False], ids=["train", "eval"])
@pytest.mark.parametrize("p_dim", [2, 4])
def test_prune_edge_is_applied(p_dim, training):
    """In eval mode the pruned edges stayed in the folded weights."""
    kwargs = dict(p_dim=p_dim, save_act=True)
    model = make_model(**kwargs).train(training)
    x = inputs()
    before = model(x).detach().clone()
    model.attribute()
    scores = model.edge_scores
    threshold = scores[0].median().item()
    removed = {l: [~(score > threshold)] for l, score in enumerate(scores)}
    assert 0 < removed[0][0].sum() < removed[0][0].numel()
    twin = twin_of(model, removed, **kwargs)
    model.prune_edge(threshold)
    assert_removed(model, twin, removed, x, before)
    # a pruned edge stays pruned
    model.prune_edge(-1.0)
    assert_masks(model, removed)
    close(model(x), twin(x))


def state_of(model, x):
    """What a call could change: the mode, the mask flags, the parameters and
    the outputs in both modes. The last forward, whose activations pruning
    reads, is in the mode of the model."""
    training = model.training
    other = model.train(not training)(x).detach().clone()
    own = model.train(training)(x).detach().clone()
    tensors = {name: value.clone() for name, value in model.state_dict().items()}
    tensors.update(own=own, other=other)
    return training, [layer._mask_is_identity for layer in model.layers], tensors


def assert_same_state(state, expected):
    assert state[:2] == expected[:2]
    assert state[2].keys() == expected[2].keys()
    for name, value in state[2].items():
        assert torch.equal(value, expected[2][name]), name


def kept_nodes(model, hidden, **kwargs):
    """The network of the hidden nodes ``hidden`` of ``model``, from slices of
    its parameters."""
    nodes = [list(range(WIDTH[0])), hidden, list(range(WIDTH[-1]))]
    kept = make_model(width=[len(n) for n in nodes], **kwargs)
    state = kept.state_dict()
    for l, layer in enumerate(model.layers):
        for name, value in layer.state_dict().items():
            # one entry or row per edge, in (output, input) order
            edges = value.reshape(layer.out_dim, layer.in_dim, -1)
            edges = edges[nodes[l + 1]][:, nodes[l]]
            key = f"layers.{l}.{name}"
            state[key] = edges.reshape(state[key].shape)
    kept.load_state_dict(state)
    return kept


PRUNINGS = {
    # hidden nodes 1 and 3 go
    "prune_node": lambda m: m.prune_node(
        mode="manual", active_neurons_id=[[0, 1, 2], [0, 2], [0, 1]]
    ),
    "prune_node-auto": lambda m: m.prune_node(),
    "prune": lambda m: m.prune(),
}


@pytest.mark.parametrize("pruning", PRUNINGS)
@pytest.mark.parametrize("training", [True, False], ids=["train", "eval"])
@pytest.mark.parametrize("p_dim", [2, 4])
def test_pruning_returns_a_new_model_and_leaves_its_own(p_dim, training, pruning):
    """prune_node and prune return the network of the nodes they keep, as
    before #70. The model they are called on stays as it is, the nodes that
    are dropped included: masking them would change what it computes."""
    kwargs = dict(p_dim=p_dim, save_act=True)
    model = make_model(**kwargs)
    layer = model.layers[0]
    with torch.no_grad():  # dead for the automatic modes too
        for name in ("postact_weights", "base_weight"):
            layer._as_oi(getattr(layer, name))[[1, 3]] = 0
    x = inputs()
    expected = kept_nodes(model, [0, 2], **kwargs)
    before = state_of(model.train(training), x)

    pruned = PRUNINGS[pruning](model)

    assert_same_state(state_of(model, x), before)

    assert pruned.width == [3, 2, 2]
    if pruning == "prune":  # prune_node, then prune_edge on what it returned
        expected(x)
        expected.attribute()
        expected.prune_edge()
    assert_same_state(state_of(pruned, x), state_of(expected, x))


@pytest.mark.parametrize("p_dim", [2, 4])
def test_a_model_with_removed_edges_is_refined_and_pruned(p_dim):
    """refine(), attribute(), prune_input() and prune_node() read the masks."""
    model = make_model(p_dim=p_dim, save_act=True)
    x = inputs()
    model.remove_edge(0, 2, 1)
    model.remove_node(1, 3)
    out = model(x).detach().clone()

    close(model.refine(3)(x), out)
    model.attribute()
    first, second = model.edge_scores
    assert first[1, 2] == 0 and (first[3] == 0).all() and (second[:, 3] == 0).all()
    assert (first[:3, :2] > 0).all() and (second[:, :3] > 0).all()
    close(model.prune_input(active_inputs=[0, 1, 2])(x), out)
    pruned = model.prune_node()  # node 3 has no activation left
    assert pruned.width == [3, 3, 2]
    close(pruned(x), out)
    assert not masks_of(pruned)[0][1, 2]


# ------------------------------------------------------------ captured graphs

REMOVALS = {
    "remove_edge": lambda m: m.remove_edge(0, 2, 1),
    "remove_node": lambda m: m.remove_node(1, 2),
    "prune_edge": lambda m: m.prune_edge(m.edge_scores[0].median().item()),
}
GRAPH_CONFIGS = [c for c in CONFIGS if c.id in ("exact-cuda", "flash-cuda-fused")]


def graph_model(solver, fused, masked):
    """An eval model on CUDA with the edge scores that prune_edge reads.
    ``masked``: its mask is no longer all ones, so that its eval weights are
    folded copies, which a removal replaces."""
    model = make_model(solver=solver, device="cuda", fused=fused, save_act=True)
    x = inputs("cuda")
    model(x)
    model.attribute()
    model.save_act = False  # the graphs are of the plain forward
    if masked:
        model.remove_edge(0, 0, 0)  # the layer that remove_edge(0, 2, 1) hits
    return model.eval(), x


@pytest.mark.parametrize("masked", [False, True], ids=["all-ones", "masked"])
@pytest.mark.parametrize("removal", REMOVALS)
@pytest.mark.parametrize("solver, device, fused", GRAPH_CONFIGS)
def test_compiled_inference_captures_again_after_a_removal(
    solver, device, fused, removal, masked
):
    """Without clear_cache(): its graph replayed the output from before the
    removal or, for a model that was masked already, freed eval weights."""
    model, x = graph_model(solver, fused, masked)
    compiled = compile_inference(model).eval()
    captures = []
    capture = compiled._capture
    compiled._capture = lambda x: captures.append(x.shape) or capture(x)
    with torch.no_grad():
        old = compiled(x).clone()
        REMOVALS[removal](model)
        want = model(x)
        assert not torch.equal(old, want)
        assert torch.equal(compiled(x), want)
        assert torch.equal(compiled(x), want)  # the replay of the new graph
    assert len(captures) == 2


STALE = "edges were removed.*capture again"


@pytest.mark.parametrize("masked", [False, True], ids=["all-ones", "masked"])
@pytest.mark.parametrize("removal", REMOVALS)
@pytest.mark.parametrize("solver, device, fused", GRAPH_CONFIGS)
def test_a_graphed_inference_refuses_to_replay_after_a_removal(
    solver, device, fused, removal, masked
):
    """It cannot capture again by itself."""
    model, x = graph_model(solver, fused, masked)
    replay = make_graphed_inference(model, x)
    replay(x)
    REMOVALS[removal](model)
    with pytest.raises(RuntimeError, match=STALE):
        replay(x)
    with torch.no_grad():
        assert torch.equal(make_graphed_inference(model, x)(x), model(x))


@pytest.mark.parametrize("removal", REMOVALS)
@pytest.mark.parametrize("solver, device, fused", GRAPH_CONFIGS)
def test_a_graphed_train_step_refuses_to_replay_after_a_removal(
    solver, device, fused, removal
):
    """Captured on an all-ones mask, it does not multiply by the mask."""
    model, x = graph_model(solver, fused, masked=False)
    y = torch.rand(len(x), WIDTH[-1], device="cuda")
    loss_fn = torch.nn.MSELoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    train_step = make_graphed_train_step(model, x, y, loss_fn, optimizer)
    before = train_step(x, y).clone()
    assert model.training
    REMOVALS[removal](model)
    with pytest.raises(RuntimeError, match=STALE):
        train_step(x, y)
    loss = make_graphed_train_step(model, x, y, loss_fn, optimizer)(x, y)
    close(loss, loss_fn(model(x), y))
    assert not torch.allclose(loss, before, atol=1e-3)
