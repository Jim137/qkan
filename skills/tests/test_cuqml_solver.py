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

"""solver="cuqml": every edge activation as one row of cuqml.observe_batch.

The solver runs the single-qubit ansatzes pz, rpz and real, and five
multi-qubit ones on ``n_qubits`` qubits: hea, hea_exp, strongly_entangling,
real_amplitudes and ising, measured as the mean of Z over the qubits. Three
references, none of which shares code with the solver:

- a dense complex128 state-vector simulator, written below from the gate
  sequences of the solver guide and differentiated by autograd;
- the same circuits assembled by hand from PennyLane's gates, on
  default.qubit with backprop (lightning.qubit with the torch interface is
  only good to 1e-8);
- qkan's exact solver, for the single-qubit ansatzes and for hea at one qubit.

The solver never selects the CUDA-Q target: every test selects it through a
fixture, which puts the previous one back, because the target is process-wide.
Needs cuqml, CUDA-Q and CUDA; the refusals that need none of them are in
test_no_fallback_cuqml.py.
"""

import copy
import gc
import io
import math
import re
import weakref
import zlib
from typing import NamedTuple

import pytest

pytest.importorskip("torch")

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from qkan import (  # noqa: E402
    QKAN,
    QKANLayer,
    make_graphed_inference,
    make_graphed_train_step,
)
from qkan.qkan_epilogue import _TRITON_AVAILABLE  # noqa: E402
from qkan.solver import _CUQML_AVAILABLE, _FLASH_AVAILABLE, get_solver  # noqa: E402

# The flag imports nothing of cuqml to find out: a cuqml that is installed and
# fails to import (stale targets) has to fail the tests, not skip them.
pytestmark = pytest.mark.skipif(
    not (_CUQML_AVAILABLE and torch.cuda.is_available()),
    reason="needs cuqml, CUDA-Q and CUDA",
)

MULTI = ("hea", "hea_exp", "strongly_entangling", "real_amplitudes", "ising")
# The four whose entangler is a CNOT layer; ising couples with RZZ(theta).
CNOT_ANSATZES = ("hea", "hea_exp", "strongly_entangling", "real_amplitudes")
PORTS = ("pz_encoding", "pz", "rpz_encoding", "rpz", "real")

FP32_LINE = 'cudaq.set_target("cuqml")'
FP64_LINE = 'cudaq.set_target("cuqml", option="fp64")'


class Precision(NamedTuple):
    name: str
    c_dtype: torch.dtype
    real: torch.dtype
    atol: float  # values
    gtol: float  # gradients
    line: str  # what selects the target for it


# Measured on the grid of test_values_and_gradients_match_the_dense_simulator:
# fp64 1.2e-15 and 7.1e-14; fp32 4.0e-07 and 1.2e-06, and for hea_exp 3.6e-07
# and 1.9e-05.
FP32 = Precision("fp32", torch.complex64, torch.float32, 1e-5, 1e-4, FP32_LINE)
FP64 = Precision("fp64", torch.complex128, torch.float64, 1e-10, 1e-9, FP64_LINE)
PRECISIONS = {"fp32": FP32, "fp64": FP64}


# ---------------------------------------------------------------------------
# The CUDA-Q target
# ---------------------------------------------------------------------------


def target_state():
    import cudaq

    target = cudaq.get_target()
    return (target.name, target.simulator, target.platform, target.get_precision())


@pytest.fixture
def select_target():
    """``select_target(name, option=None)`` selects a CUDA-Q target; the one
    that was active before the test is selected again after it."""
    import cudaq

    previous = cudaq.get_target()

    def select(name, option=None):
        if option is None:
            cudaq.set_target(name)
        else:
            cudaq.set_target(name, option=option)

    yield select
    # Name and precision bring a local simulator back as it was; no other
    # option string is passed, since an undefined one ends the process.
    double = "fp64" in str(previous.get_precision())
    cudaq.set_target(previous.name, option="fp64" if double else "fp32")


def select_cuqml(select_target, precision):
    select_target("cuqml", "fp64" if precision is FP64 else None)


@pytest.fixture
def fp32(select_target):
    select_cuqml(select_target, FP32)
    return FP32


@pytest.fixture
def fp64(select_target):
    select_cuqml(select_target, FP64)
    return FP64


@pytest.fixture(params=["fp32", "fp64"])
def precision(request, select_target):
    select_cuqml(select_target, PRECISIONS[request.param])
    return PRECISIONS[request.param]


# ---------------------------------------------------------------------------
# Reference: a dense state-vector simulator, from the text of the solver guide
#
#   H on every qubit; for l = 0 .. reps: V_l, and E_l if l < reps;
#   measure (1/n) sum_q Z_q.            a_l = w_l * x + b_l
#
# The state is (rows, 2**n), one circuit per row; qubit q is bit q of the
# basis index. RX/RY/RZ(t) = exp(-i t P / 2), RZZ(t) = exp(-i t ZZ / 2).
# ---------------------------------------------------------------------------


def ring(n):
    if n == 1:
        return []
    if n == 2:
        return [(0, 1)]
    return [(q, (q + 1) % n) for q in range(n)]


def width(ansatz, n):
    """Parameters per block."""
    if ansatz in ("hea", "hea_exp"):
        return 2 * n
    if ansatz == "strongly_entangling":
        return 3 * n
    if ansatz == "real_amplitudes":
        return n
    assert ansatz == "ising"
    return len(ring(n)) + n


def _gate(psi, q, u00, u01, u10, u11):
    """A 2x2 gate on qubit q; each entry is a number or one value per row."""
    rows, dim = psi.shape
    low = 1 << q
    pairs = psi.reshape(rows, dim // (2 * low), 2, low)
    zero, one = pairs[:, :, 0], pairs[:, :, 1]

    def per_row(entry):
        return entry.reshape(rows, 1, 1) if torch.is_tensor(entry) else entry

    new_zero = per_row(u00) * zero + per_row(u01) * one
    new_one = per_row(u10) * zero + per_row(u11) * one
    return torch.stack((new_zero, new_one), dim=2).reshape(rows, dim)


def _h(psi, q):
    s = math.sqrt(0.5)
    return _gate(psi, q, s, s, s, -s)


def _rx(psi, q, t):
    c, s = torch.cos(t / 2), torch.sin(t / 2)
    return _gate(psi, q, c, -1j * s, -1j * s, c)


def _ry(psi, q, t):
    c, s = torch.cos(t / 2), torch.sin(t / 2)
    return _gate(psi, q, c, -s, s, c)


def _rz(psi, q, t):
    return _gate(psi, q, torch.exp(-0.5j * t), 0.0, 0.0, torch.exp(0.5j * t))


def _cnot(psi, control, target):
    index = torch.arange(psi.shape[1], device=psi.device)
    partner = torch.where(((index >> control) & 1) == 1, index ^ (1 << target), index)
    return psi[:, partner]


def _rzz(psi, a, b, t):
    index = torch.arange(psi.shape[1], device=psi.device)
    zz = 1 - 2 * (((index >> a) ^ (index >> b)) & 1)  # +1 equal bits, -1 different
    return psi * torch.exp(-0.5j * t[:, None] * zz)


def _revlin(psi, n):
    for q in range(n - 2, -1, -1):
        psi = _cnot(psi, q, q + 1)
    return psi


def _block(psi, ansatz, n, reps, l, t):
    """V_l: the entangler (none in front of block 0 of the CNOT ansatzes),
    then the rotations; t is (rows, p)."""
    if ansatz in ("hea", "hea_exp"):
        if l >= 1:
            psi = _revlin(psi, n)
        for q in range(n):
            psi = _rz(psi, q, t[:, 2 * q])
            psi = _ry(psi, q, t[:, 2 * q + 1])
    elif ansatz == "strongly_entangling":
        if l >= 1 and n >= 2:
            r = ((reps - l) % (n - 1)) + 1
            for q in range(n):
                psi = _cnot(psi, q, (q + r) % n)
        for q in range(n):
            psi = _rz(psi, q, t[:, 3 * q])
            psi = _ry(psi, q, t[:, 3 * q + 1])
            psi = _rz(psi, q, t[:, 3 * q + 2])
    elif ansatz == "real_amplitudes":
        if l >= 1:
            psi = _revlin(psi, n)
        for q in range(n):
            psi = _ry(psi, q, t[:, q])
    else:
        assert ansatz == "ising"
        bonds = ring(n)
        for e, (a, b) in enumerate(bonds):
            psi = _rzz(psi, a, b, t[:, e])
        for q in range(n):
            psi = _ry(psi, q, t[:, len(bonds) + q])
    return psi


def _encoding(psi, ansatz, n, a):
    """E_l: the encoding angle a (rows,) on every qubit."""
    for q in range(n):
        if ansatz == "real_amplitudes":
            psi = _ry(psi, q, a)
        elif ansatz == "ising":
            psi = _rx(psi, q, a)
        elif ansatz == "hea_exp":
            psi = _rz(psi, q, 3**q * a)
        else:
            psi = _rz(psi, q, a)
    return psi


def zero_state(rows, n, device=None):
    psi = torch.zeros(rows, 2**n, dtype=torch.complex128, device=device)
    psi[:, 0] = 1
    return psi


def measured(psi, n):
    """(1/n) sum_q <Z_q> of each row."""
    index = torch.arange(2**n, device=psi.device)
    bits = torch.stack([(index >> q) & 1 for q in range(n)]).double()
    z_mean = (1 - 2 * bits).mean(0)  # (1/n) sum_q Z_q on each basis state
    return ((psi.real**2 + psi.imag**2) * z_mean).sum(1)


def ref_rows(ansatz, n, reps, x, theta, w, b):
    """One circuit per row: x (rows,), theta (rows, reps + 1, p), w and b
    (rows, reps), all float64. Returns (rows,)."""
    psi = zero_state(x.shape[0], n, x.device)
    for q in range(n):
        psi = _h(psi, q)
    for l in range(reps + 1):
        psi = _block(psi, ansatz, n, reps, l, theta[:, l])
        if l < reps:
            psi = _encoding(psi, ansatz, n, w[:, l] * x + b[:, l])
    return measured(psi, n)


def ref_edges(ansatz, n, reps, x, theta, w, b, rows=ref_rows):
    """What the solver returns, (batch, out_dim, in_dim): x (batch, in_dim),
    theta (out_dim, in_dim, reps + 1, p), w and b (out_dim, in_dim, reps).
    ``rows`` is the reference for one circuit per row."""
    shape = (x.shape[0], *theta.shape[:2])
    values = rows(
        ansatz,
        n,
        reps,
        x.double()[:, None, :].expand(shape).reshape(-1),
        theta.double().expand(shape[0], *theta.shape).reshape(-1, *theta.shape[2:]),
        w.double().expand(shape[0], *w.shape).reshape(-1, reps),
        b.double().expand(shape[0], *b.shape).reshape(-1, reps),
    )
    return values.reshape(shape)


# ---------------------------------------------------------------------------
# Reference: PennyLane
# ---------------------------------------------------------------------------


def _mean_z(qml, circuit, n, rows):
    """circuit queues the gates of one row; returns (rows,) on the CPU."""
    device = qml.device("default.qubit", wires=n)

    @qml.qnode(device, interface="torch", diff_method="backprop")
    def node(*row):
        circuit(*row)
        return [qml.expval(qml.PauliZ(q)) for q in range(n)]

    return torch.stack([torch.stack(list(node(*row))).mean() for row in zip(*rows)])


def ref_pennylane(ansatz, n, reps, x, theta, w, b):
    """The circuits a second time, from PennyLane's own gates. Same arguments
    as ``ref_rows``, on the CPU."""
    qml = pytest.importorskip("pennylane")

    def circuit(x, theta, w, b):
        for q in range(n):
            qml.Hadamard(wires=q)
        for l in range(reps + 1):
            if l >= 1 and ansatz == "strongly_entangling" and n >= 2:
                r = ((reps - l) % (n - 1)) + 1
                for q in range(n):
                    qml.CNOT(wires=[q, (q + r) % n])
            elif l >= 1 and ansatz in ("hea", "hea_exp", "real_amplitudes"):
                for q in reversed(range(n - 1)):
                    qml.CNOT(wires=[q, q + 1])
            if ansatz == "ising":
                for e, bond in enumerate(ring(n)):
                    qml.IsingZZ(theta[l, e], wires=list(bond))
            for q in range(n):
                if ansatz in ("hea", "hea_exp"):
                    qml.RZ(theta[l, 2 * q], wires=q)
                    qml.RY(theta[l, 2 * q + 1], wires=q)
                elif ansatz == "strongly_entangling":
                    qml.Rot(*theta[l, 3 * q : 3 * q + 3], wires=q)
                elif ansatz == "real_amplitudes":
                    qml.RY(theta[l, q], wires=q)
                else:
                    qml.RY(theta[l, len(ring(n)) + q], wires=q)
            if l < reps:
                a = w[l] * x + b[l]
                for q in range(n):
                    if ansatz == "real_amplitudes":
                        qml.RY(a, wires=q)
                    elif ansatz == "ising":
                        qml.RX(a, wires=q)
                    elif ansatz == "hea_exp":
                        qml.RZ(3**q * a, wires=q)
                    else:
                        qml.RZ(a, wires=q)

    return _mean_z(qml, circuit, n, (x, theta, w, b))


def ref_strongly_entangling_layers(n, reps, theta):
    """PennyLane's template with the ring ranges counted from the last block,
    then one Rot layer: strongly_entangling without the encoding. theta is
    (rows, reps + 1, 3 n), on the CPU."""
    qml = pytest.importorskip("pennylane")
    ranges = [((reps - (j + 1)) % (n - 1)) + 1 for j in range(reps)]

    def circuit(theta):
        for q in range(n):
            qml.Hadamard(wires=q)
        qml.StronglyEntanglingLayers(
            theta[:reps].reshape(reps, n, 3), wires=range(n), ranges=ranges
        )
        for q in range(n):
            qml.Rot(*theta[reps, 3 * q : 3 * q + 3], wires=q)

    return _mean_z(qml, circuit, n, (theta,))


# ---------------------------------------------------------------------------
# Inputs, the solver as the layer calls it, comparisons
# ---------------------------------------------------------------------------

SHAPE = (3, 2, 2)  # batch, out_dim, in_dim


def uniform(gen, shape, low, high, dtype=torch.float64):
    value = torch.rand(shape, generator=gen, dtype=torch.float64) * (high - low) + low
    return value.to(dtype).cuda()


def inputs(ansatz, n, reps, dtype=torch.float64, shape=SHAPE):
    """x, theta, preacts_weight, preacts_bias: random leaves on the GPU."""
    batch, out_dim, in_dim = shape
    gen = torch.Generator().manual_seed(zlib.crc32(f"{ansatz}/{n}/{reps}".encode()))
    edge = (out_dim, in_dim)
    leaves = (
        uniform(gen, (batch, in_dim), -2.0, 2.0, dtype),
        uniform(gen, (*edge, reps + 1, width(ansatz, n)), -math.pi, math.pi, dtype),
        uniform(gen, (*edge, reps), 0.5, 1.5, dtype),
        uniform(gen, (*edge, reps), -1.0, 1.0, dtype),
    )
    return tuple(leaf.requires_grad_() for leaf in leaves)


def doubles(leaves):
    """Separate float64 leaves with the same values, for the reference."""
    return tuple(leaf.detach().double().requires_grad_() for leaf in leaves)


def layer_keywords(ansatz, n, theta, precision, **kwargs):
    """The keywords QKANLayer passes to a solver."""
    options = dict(
        device="cuda",
        ansatz=ansatz,
        group=tuple(theta.shape[:2]),
        preacts_trainable=True,
        fast_measure=False,
        out_dim=theta.shape[0],
        dtype=precision.c_dtype,
        checkpoint_reps=False,
        n_qubits=n,
    )
    options.update(kwargs)
    return options


def solve(ansatz, n, reps, x, theta, w, b, precision, **kwargs):
    """The registered solver, with the keywords QKANLayer passes to it."""
    options = layer_keywords(ansatz, n, theta, precision, **kwargs)
    return get_solver("cuqml")(x, theta, w, b, reps, **options)


def weighted(out):
    """A loss with a different weight on every element of ``out``."""
    count = torch.arange(1, out.numel() + 1, dtype=torch.float64, device=out.device)
    return (out.double() * torch.cos(count).reshape(out.shape)).sum()


def close(got, want, atol, what="values"):
    assert got.shape == want.shape, f"{what}: {tuple(got.shape)} for {want.shape}"
    torch.testing.assert_close(
        got.detach().double().cpu(),
        want.detach().double().cpu(),
        rtol=0,
        atol=atol,
        msg=lambda message: f"{what}: {message}",
    )


LEAVES = ("x", "theta", "preacts_weight", "preacts_bias")


def all_close(got, want, atol, names=LEAVES):
    assert len(got) == len(want) == len(names)
    for name, value, reference in zip(names, got, want):
        close(value, reference, atol, name)


def gradient_bar(precision, ansatz, n):
    """hea_exp encodes 3**q * a, so its gradients in x and the pre-activations
    carry 3**q and fp32 returns them to a part of their size: 2.4e-02 off on
    3.5e+04 at 13 qubits. The fp32 bar grows with 3**n from 6 qubits on."""
    if precision is FP32 and ansatz == "hea_exp":
        return precision.gtol * max(1.0, 3.0 ** (n - 6))
    return precision.gtol


# ---------------------------------------------------------------------------
# The references agree with each other (CPU, no cuqml call)
# ---------------------------------------------------------------------------


def cpu_rows(ansatz, n, reps, rows=2):
    gen = torch.Generator().manual_seed(
        zlib.crc32(f"rows/{ansatz}/{n}/{reps}".encode())
    )

    def draw(shape, low, high):
        return (
            torch.rand(shape, generator=gen, dtype=torch.float64) * (high - low) + low
        )

    return (
        draw((rows,), -2.0, 2.0),
        draw((rows, reps + 1, width(ansatz, n)), -math.pi, math.pi),
        draw((rows, reps), 0.5, 1.5),
        draw((rows, reps), -1.0, 1.0),
    )


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5])
@pytest.mark.parametrize("ansatz", MULTI)
def test_the_two_references_agree(ansatz, n):
    """Values, and for one depth the gradient in every argument."""
    for reps in (1, 2, 3):
        rows = cpu_rows(ansatz, n, reps)
        want = ref_pennylane(ansatz, n, reps, *rows)
        close(ref_rows(ansatz, n, reps, *rows), want, 1e-12, f"reps={reps}")
    leaves = [leaf.requires_grad_() for leaf in cpu_rows(ansatz, n, 2)]
    got = torch.autograd.grad(weighted(ref_rows(ansatz, n, 2, *leaves)), leaves)
    want = torch.autograd.grad(weighted(ref_pennylane(ansatz, n, 2, *leaves)), leaves)
    all_close(got, want, 1e-12)


@pytest.mark.parametrize("n, reps", [(2, 1), (3, 2), (4, 2), (4, 3), (5, 3)])
def test_the_reference_is_pennylanes_strongly_entangling_layers(n, reps):
    x, theta, w, b = cpu_rows("strongly_entangling", n, reps)
    got = ref_rows("strongly_entangling", n, reps, x, theta, 0 * w, 0 * b)
    close(got, ref_strongly_entangling_layers(n, reps, theta), 1e-12)


# ---------------------------------------------------------------------------
# Values and gradients of the multi-qubit ansatzes
# ---------------------------------------------------------------------------

GRID = [(a, n, reps) for a in MULTI for n in (1, 2, 3, 4, 5, 6) for reps in (1, 2, 4)]
# Cells in which a wrong gate order, pair, ring range or encoding shows.
SEEING = [
    ("hea", 3, 2),
    ("hea_exp", 3, 1),
    ("strongly_entangling", 3, 2),
    ("strongly_entangling", 4, 3),
    ("strongly_entangling", 5, 2),
    ("real_amplitudes", 4, 2),
    ("ising", 3, 2),
    ("ising", 5, 1),
]


@pytest.mark.parametrize("ansatz, n, reps", GRID)
def test_values_and_gradients_match_the_dense_simulator(precision, ansatz, n, reps):
    """The gradients in x, theta, preacts_weight and preacts_bias."""
    leaves = inputs(ansatz, n, reps, precision.real)
    out = solve(ansatz, n, reps, *leaves, precision)
    twins = doubles(leaves)
    want = ref_edges(ansatz, n, reps, *twins)
    close(out, want, precision.atol)
    got = torch.autograd.grad(weighted(out), leaves)
    want_grads = torch.autograd.grad(weighted(want), twins)
    all_close(got, want_grads, gradient_bar(precision, ansatz, n))
    # theta carries no 3**q: its bar does not grow.
    close(got[1], want_grads[1], precision.gtol, "theta")


@pytest.mark.parametrize("ansatz", MULTI)
def test_thirteen_qubits_match_the_dense_simulator(precision, ansatz):
    """Above the grid, where CuQML applies float32 states in other kernels,
    and where float32 would round the hea_exp angle 3**12 * a by 0.1."""
    test_values_and_gradients_match_the_dense_simulator(precision, ansatz, 13, 2)


def test_hea_exp_reduces_its_angles_before_the_circuit(fp32):
    """3**q * (w * x + b) up to 1.6e10: float32 holds such an angle to 1e3
    rad, and CuQML's fp32 backward returns no gradient of the circuit from
    3.4e7 rad on (entries of 3.9e26 here). The solver hands CuQML the angle
    modulo 4 pi."""
    x, theta, w, b = inputs("hea_exp", 3, 1, FP32.real)
    with torch.no_grad():
        w *= 1e9
    leaves = (x, theta, w, b)
    out = solve("hea_exp", 3, 1, *leaves, FP32)
    twins = doubles(leaves)
    want = ref_edges("hea_exp", 3, 1, *twins)
    close(out, want, FP32.atol)
    (got,) = torch.autograd.grad(weighted(out), theta)
    (want_grad,) = torch.autograd.grad(weighted(want), twins[1])
    close(got, want_grad, FP32.gtol, "theta")


# The next two tests compare the solver with PennyLane directly; the grid and
# the reference tests imply all but their reps=3 cells.
@pytest.mark.parametrize("ansatz, n, reps", SEEING)
def test_values_match_pennylane(fp64, ansatz, n, reps):
    leaves = inputs(ansatz, n, reps)
    out = solve(ansatz, n, reps, *leaves, FP64)
    cpu = (leaf.detach().cpu() for leaf in leaves)
    close(out, ref_edges(ansatz, n, reps, *cpu, rows=ref_pennylane), 1e-10)


@pytest.mark.parametrize("n, reps", [(2, 2), (3, 2), (4, 3), (5, 2)])
def test_strongly_entangling_is_pennylanes_template(fp64, n, reps):
    """With zero pre-activation weight and bias: H, StronglyEntanglingLayers
    with the ranges counted from the last block, one Rot layer."""
    x, theta, w, b = inputs("strongly_entangling", n, reps)
    with torch.no_grad():
        w.zero_()
        b.zero_()
    out = solve("strongly_entangling", n, reps, x, theta, w, b, FP64)
    rows = theta.detach().cpu().flatten(0, 1)  # one row per edge
    want = ref_strongly_entangling_layers(n, reps, rows).reshape(theta.shape[:2])
    close(out, want.expand(SHAPE), 1e-10)


@pytest.mark.parametrize(
    "ansatz, n, reps",
    [
        ("hea", 3, 2),
        ("hea_exp", 2, 2),
        ("strongly_entangling", 4, 2),
        ("real_amplitudes", 3, 1),
        ("ising", 3, 2),
    ],
)
def test_gradients_match_central_differences(fp64, ansatz, n, reps):
    leaves = inputs(ansatz, n, reps)

    def loss():
        return weighted(solve(ansatz, n, reps, *leaves, FP64))

    step = 1e-5
    for name, leaf, grad in zip(LEAVES, leaves, torch.autograd.grad(loss(), leaves)):
        flat = leaf.detach().view(-1)  # shares the leaf's memory
        for k in sorted({0, flat.numel() // 2, flat.numel() - 2}):
            value = flat[k].item()
            flat[k] = value + step
            up = loss().item()
            flat[k] = value - step
            down = loss().item()
            flat[k] = value
            difference = (up - down) / (2 * step)
            assert abs(difference - grad.view(-1)[k].item()) < 1e-6, (name, k)


@pytest.mark.parametrize("ansatz", MULTI)
def test_frozen_preacts_are_still_applied(fp64, ansatz):
    """The multi-qubit ansatzes always encode w * x + b; only pz and real
    encode the raw x when the pre-activations are frozen."""
    leaves = inputs(ansatz, 2, 2)
    out = solve(ansatz, 2, 2, *leaves, FP64, preacts_trainable=False)
    close(out, ref_edges(ansatz, 2, 2, *leaves), 1e-10)


def test_the_solver_function_is_the_registered_solver(fp64):
    from qkan.solver.cuqml import CuqmlSolver, cuqml_solver

    solver = get_solver("cuqml")
    assert isinstance(solver, CuqmlSolver) and solver.name == "cuqml"
    x, theta, w, b = inputs("ising", 3, 1)
    options = layer_keywords("ising", 3, theta, FP64)
    del options["checkpoint_reps"]
    out = cuqml_solver(x, theta, w, b, 1, **options)
    close(out, ref_edges("ising", 3, 1, x, theta, w, b), 1e-10)
    assert torch.equal(out, solver(x, theta, w, b, 1, **options))
    # checkpoint_reps is the exact solver's: taken and ignored, as elsewhere.
    for checkpoint_reps in (False, True):
        again = solver(x, theta, w, b, 1, checkpoint_reps=checkpoint_reps, **options)
        assert torch.equal(out, again)


def test_a_direct_call_without_n_qubits_runs_one_qubit(fp64):
    x, theta, w, b = inputs("hea", 1, 2)
    options = layer_keywords("hea", 1, theta, FP64)
    del options["n_qubits"]
    out = get_solver("cuqml")(x, theta, w, b, 2, **options)
    close(out, ref_edges("hea", 1, 2, x, theta, w, b), 1e-10)


def test_a_direct_call_without_keywords(fp32):
    """The defaults of the docstring: pz_encoding on the raw x at complex64,
    with as many outputs as inputs. The exact solver gets them spelled out,
    with the weight 1 and the bias 0 that the raw x stands for."""
    from qkan.solver.cuqml import cuqml_solver

    leaves = inputs("hea", 1, 2, torch.float32, shape=(5, 3, 3))  # theta as for pz
    x, theta, w, b = (leaf.detach() for leaf in leaves)
    out = cuqml_solver(x, theta, w, b, 2)
    assert out.shape == (5, 3, 3) and out.dtype == torch.float32
    options = dict(ansatz="pz_encoding", preacts_trainable=True, fast_measure=False)
    ones, zeros = torch.ones_like(w), torch.zeros_like(b)
    want = get_solver("exact")(x, theta, ones, zeros, 2, out_dim=3, **options)
    close(out, want, FP32.atol)


def test_one_row(precision):
    leaves = inputs("ising", 3, 2, precision.real, shape=(1, 1, 1))
    out = solve("ising", 3, 2, *leaves, precision)
    twins = doubles(leaves)
    want = ref_edges("ising", 3, 2, *twins)
    close(out, want, precision.atol)
    got = torch.autograd.grad(weighted(out), leaves)
    all_close(got, torch.autograd.grad(weighted(want), twins), precision.gtol)


def test_a_batch_of_zero_rows(precision):
    x, theta, w, b = inputs("hea", 2, 1, precision.real, shape=(0, 2, 2))
    out = solve("hea", 2, 1, x, theta, w, b, precision)
    assert out.shape == (0, 2, 2)
    (grad,) = torch.autograd.grad(out.sum(), theta)
    assert grad.shape == theta.shape and not grad.any()


# ---------------------------------------------------------------------------
# Layers: one state dict for the layer under test and its reference
# ---------------------------------------------------------------------------

RANGES = {
    "theta": (-math.pi, math.pi),
    "preacts_weight": (0.5, 1.5),
    "preacts_bias": (-1.0, 1.0),
    "postact_weights": (0.5, 1.5),
    "postact_bias": (-0.5, 0.5),
    "base_weight": (-1.0, 1.0),
}


def randomize(module, seed=0):
    """Stand-in for training: no parameter keeps its initial value. Loaded as
    a state dict, so the flags a layer derives from its parameters follow."""
    gen = torch.Generator().manual_seed(seed)
    state = module.state_dict()
    for key, value in state.items():
        name = key.rsplit(".", 1)[-1]
        if name in RANGES:
            state[key] = uniform(gen, value.shape, *RANGES[name]).to(value)
    module.load_state_dict(state)
    return module


def make_layer(
    ansatz, precision, solver="cuqml", in_dim=3, out_dim=2, reps=2, **kwargs
):
    kwargs.setdefault("preact_trainable", True)
    return QKANLayer(
        in_dim,
        out_dim,
        reps=reps,
        solver=solver,
        ansatz=ansatz,
        fast_measure=False,
        device="cuda",
        c_dtype=precision.c_dtype,
        p_dtype=precision.real,
        postact_weight_trainable=True,
        postact_bias_trainable=True,
        **kwargs,
    )


def make_model(ansatz, n, precision=FP32, widths=(3, 4, 2), reps=2, state=0, **kwargs):
    kwargs.setdefault("preact_trainable", True)
    kwargs.setdefault("solver", "cuqml")
    model = QKAN(
        list(widths),
        reps=reps,
        ansatz=ansatz,
        n_qubits=n,
        fast_measure=False,
        device="cuda",
        c_dtype=precision.c_dtype,
        p_dtype=precision.real,
        postact_weight_trainable=True,
        postact_bias_trainable=True,
        ba_trainable=True,
        **kwargs,
    )
    return randomize(model, seed=state)


def data(in_dim, precision, batch=8, seed=1):
    gen = torch.Generator().manual_seed(seed)
    return uniform(gen, (batch, in_dim), -2.0, 2.0, precision.real)


def trainable(module):
    return [p for p in module.parameters() if p.requires_grad]


def trainable_names(module):
    return [name for name, p in module.named_parameters() if p.requires_grad]


def run(module, x):
    """The output, and the gradient of a weighted loss in the input and in
    every trainable parameter: none of them may be left without one."""
    x = x.clone().requires_grad_()
    out = module(x)
    return out, torch.autograd.grad(weighted(out), [x, *trainable(module)])


def same_as(test, reference, x, atol, gtol):
    out, grads = run(test, x)
    want, want_grads = run(reference, x)
    close(out, want, atol)
    all_close(grads, want_grads, gtol, ["x", *trainable_names(test)])


def same_parameter_gradients(module, out, want, gtol):
    """The gradients of ``out`` and of its reference ``want`` agree in every
    trainable parameter of ``module``; returns those of ``want``."""
    got = torch.autograd.grad(weighted(out), trainable(module))
    want_grads = torch.autograd.grad(weighted(want), trainable(module))
    all_close(got, want_grads, gtol, trainable_names(module))
    return want_grads


def edge_reference(layer, x):
    """What forward_no_sum returns, (batch, out_dim, in_dim), from the
    layer's parameters and the dense simulator."""

    def oi(parameter):
        return layer._as_oi(parameter).double()

    x = x.double()
    edges = ref_edges(
        layer.ansatz,
        layer.n_qubits,
        layer.reps,
        x,
        layer._theta_natural(),
        layer._preacts_w_natural(),
        layer._preacts_b_natural(),
    )
    base = oi(layer.base_weight) * F.silu(x)[:, None, :]
    edges = (edges + oi(layer.postact_bias)) * oi(layer.postact_weights) + base
    return edges * oi(layer.mask)


def model_reference(model, x):
    for layer in model.layers:
        x = edge_reference(layer, x).sum(2)
    return x


def model_bars(precision):
    """Bars for the values and gradients of a two-layer model. At fp32 the
    second layer multiplies what the first one loses by its slope, up to
    n_qubits * reps * weight per edge."""
    if precision is FP32:
        return 2e-4, 2e-3
    return precision.atol, precision.gtol


# ---------------------------------------------------------------------------
# One qubit
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ansatz", ["hea", "hea_exp"])
def test_one_qubit_hea_is_pz_encoding(precision, ansatz):
    """Same gates and the same theta layout, with trainable pre-activations
    (frozen ones mean the raw x to pz and w * x + b to hea)."""
    layer = randomize(make_layer(ansatz, precision, n_qubits=1))
    exact = make_layer("pz_encoding", precision, solver="exact")
    exact.load_state_dict(layer.state_dict())
    same_as(layer, exact, data(3, precision), precision.atol, precision.gtol)


def test_one_qubit_real_amplitudes_is_a_sine(fp64):
    """All gates are RY: the activation is -sin(sum of every angle)."""
    x, theta, w, b = inputs("real_amplitudes", 1, 3)
    out = solve("real_amplitudes", 1, 3, x, theta, w, b, FP64)
    angle = theta.sum((-2, -1)) + (w * x[:, None, :, None] + b).sum(-1)
    close(out, -torch.sin(angle), 1e-10)


@pytest.mark.parametrize("preact_trainable", [False, True], ids=["frozen", "trainable"])
@pytest.mark.parametrize("ansatz", PORTS)
def test_single_qubit_ports_match_exact(precision, ansatz, preact_trainable):
    """With frozen pre-activations pz and real encode the raw x and rpz
    w * x + b, as in the exact solver; the stored values are not 1 and 0."""
    options = dict(in_dim=4, out_dim=3, reps=3, preact_trainable=preact_trainable)
    layer = randomize(make_layer(ansatz, precision, **options))
    assert layer.n_qubits == 1
    exact = make_layer(ansatz, precision, solver="exact", **options)
    exact.load_state_dict(layer.state_dict())
    same_as(layer, exact, data(4, precision), precision.atol, precision.gtol)


def test_real_defaults_to_complex64(fp32):
    """c_dtype=None is bfloat16 for real elsewhere, which cuqml has no path
    for; nobody asked for it, so here it is complex64."""
    options = dict(reps=2, ansatz="real", fast_measure=False, device="cuda")
    layer = randomize(QKANLayer(3, 2, solver="cuqml", **options))
    assert layer.c_dtype == torch.complex64
    exact = QKANLayer(3, 2, solver="exact", c_dtype=torch.complex64, **options)
    exact.load_state_dict(layer.state_dict())
    same_as(layer, exact, data(3, FP32), FP32.atol, FP32.gtol)


# ---------------------------------------------------------------------------
# group and p_dim=2
# ---------------------------------------------------------------------------

LAYOUT_CASES = [("hea", 2), ("strongly_entangling", 3), ("ising", 3), ("rpz", 1)]


@pytest.mark.parametrize("ansatz, n", LAYOUT_CASES)
def test_p_dim_2_is_the_p_dim_4_layer(fp64, ansatz, n):
    full = randomize(make_layer(ansatz, FP64, n_qubits=n))
    flat = make_layer(ansatz, FP64, n_qubits=n, p_dim=2)
    per_block = full.theta.shape[-1]
    assert full.theta.shape == (2, 3, 3, per_block)
    assert flat.theta.shape == (6, 3 * per_block)
    assert flat._theta_natural().shape == full.theta.shape
    flat.load_state_dict(full.state_dict())
    x = data(3, FP64)
    out, grads = run(flat, x)
    want, want_grads = run(full, x)
    close(out, want, 1e-12)
    for grad, want_grad in zip(grads, want_grads):
        close(grad.reshape(want_grad.shape), want_grad, 1e-12, "gradient")


@pytest.mark.parametrize("p_dim", [4, 2])
@pytest.mark.parametrize("ansatz, n", LAYOUT_CASES)
def test_a_group_shares_parameters_between_inputs(fp64, ansatz, n, p_dim):
    """group=(2,): edge (o, i) reads the parameters of group i % 2, as in the
    other solvers. The reference is the layer with those parameters written
    out for every edge."""
    grouped = randomize(make_layer(ansatz, FP64, n_qubits=n, group=2, p_dim=p_dim))
    full = make_layer(ansatz, FP64, n_qubits=n)
    assert grouped._theta_natural().shape == (2, *full.theta.shape[2:])
    member = torch.arange(3, device="cuda") % 2
    state = full.state_dict()
    for name, natural in (
        ("theta", grouped._theta_natural()),
        ("preacts_weight", grouped._preacts_w_natural()),
        ("preacts_bias", grouped._preacts_b_natural()),
    ):
        state[name] = natural.detach()[member].expand(2, *natural[member].shape)
    for name in ("postact_weights", "postact_bias", "base_weight", "mask"):
        state[name] = grouped.state_dict()[name].reshape(2, 3)
    full.load_state_dict(state)

    x = data(3, FP64)
    out, grads = run(grouped, x)
    want, want_grads = run(full, x)
    close(out, want, 1e-12)
    names = trainable_names(grouped)
    assert names == trainable_names(full)
    close(grads[0], want_grads[0], 1e-12, "x")
    for name, grad, want_grad in zip(names, grads[1:], want_grads[1:]):
        if name in ("theta", "preacts_weight", "preacts_bias"):
            # A shared parameter collects the gradients of its edges.
            per_input = want_grad.sum(0)
            want_grad = torch.zeros_like(per_input[:2]).index_add_(0, member, per_input)
        close(grad.reshape(want_grad.shape), want_grad, 1e-12, name)


@pytest.mark.parametrize("ansatz", ["pz_encoding", "rpz_encoding", "real"])
def test_grouped_ports_match_exact(fp64, ansatz):
    layer = randomize(make_layer(ansatz, FP64, group=2))
    exact = make_layer(ansatz, FP64, solver="exact", group=2)
    exact.load_state_dict(layer.state_dict())
    same_as(layer, exact, data(3, FP64), 1e-10, 1e-9)


# ---------------------------------------------------------------------------
# More rows than one launch carries (65,535)
# ---------------------------------------------------------------------------


def test_rows_across_the_launch_seams(precision):
    """2 * 65,535 + 7 = 5699 * 23 rows, each with its own x: every row's
    value and every row's gradient is compared, on either side of both seams."""
    shape = (5699, 1, 23)
    leaves = inputs("hea", 2, 1, precision.real, shape)
    out = solve("hea", 2, 1, *leaves, precision)
    assert out.numel() == 2 * 65535 + 7
    twins = doubles(leaves)
    want = ref_edges("hea", 2, 1, *twins)
    close(out, want, precision.atol)

    # Weights of size 1: nothing hides a row.
    got = torch.autograd.grad(weighted(out), leaves)
    want_grads = torch.autograd.grad(weighted(want), twins)
    close(got[0], want_grads[0], precision.gtol, "x, one entry per row")
    # theta, weight and bias of an edge collect 5699 rows.
    shared = precision.gtol * (1 if precision is FP64 else 5699**0.5)
    all_close(got[1:], want_grads[1:], shared, LEAVES[1:])


# ---------------------------------------------------------------------------
# A model
# ---------------------------------------------------------------------------


def test_model_matches_the_composed_simulator(fp64):
    """The gradient reaches the first layer through the input of the second."""
    model = make_model("hea", 2, FP64, widths=(2, 3, 1))
    assert [layer.n_qubits for layer in model.layers] == [2, 2]
    x = data(2, FP64, batch=16)
    out, want = model(x), model_reference(model, x)
    close(out, want, 1e-10)
    want_grads = same_parameter_gradients(model, out, want, 1e-9)
    first_theta = trainable_names(model).index("layers.0.theta")
    assert want_grads[first_theta].abs().max() > 1e-2


def test_training_reduces_the_loss(fp32):
    """200 Adam steps. The same network on the dense simulator ends below
    0.002 of its first loss for each of eight seeds."""
    model = QKAN(
        [2, 3, 1],
        reps=2,
        solver="cuqml",
        ansatz="hea",
        n_qubits=2,
        preact_trainable=True,
        fast_measure=False,
        device="cuda",
        seed=0,
    )
    gen = torch.Generator().manual_seed(0)
    x = uniform(gen, (256, 2), -1.0, 1.0, torch.float32)
    y = 0.4 * torch.sin(math.pi * x[:, :1]) + 0.4 * x[:, 1:] ** 2
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    losses = []
    for _ in range(200):
        optimizer.zero_grad()
        loss = F.mse_loss(model(x), y)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1] < 0.05 * losses[0], (losses[0], losses[-1])


# ---------------------------------------------------------------------------
# Everything that rebuilds a layer keeps n_qubits
# ---------------------------------------------------------------------------


def assert_multi_qubit(model, ansatz, n, reps, widths):
    assert model.n_qubits == n and model.ansatz == ansatz and model.solver == "cuqml"
    for layer, in_dim, out_dim in zip(model.layers, widths, widths[1:]):
        assert layer.n_qubits == n and layer.ansatz == ansatz
        natural = (out_dim, in_dim, reps + 1, width(ansatz, n))
        assert layer._theta_natural().shape == natural


@pytest.mark.parametrize("ansatz, n", [("hea", 3), ("ising", 2)])
def test_pruning_keeps_n_qubits(fp32, ansatz, n):
    """prune_node, prune_input and get_subset: the edges that are kept keep
    their activations."""
    model = make_model(ansatz, n, save_act=True)
    x = data(3, FP32, batch=16)
    model(x)  # records what pruning reads

    def edges(layer, values):
        return layer.forward_no_sum(values)

    first, second = model.layers
    hidden = data(4, FP32, batch=16, seed=2)

    pruned = model.prune_node(
        mode="manual", active_neurons_id=[[0, 1, 2], [0, 2, 3], [0, 1]]
    )
    assert_multi_qubit(pruned, ansatz, n, 2, [3, 3, 2])
    close(edges(pruned.layers[0], x), edges(first, x)[:, [0, 2, 3]], 1e-6)
    kept = edges(second, hidden)[:, :, [0, 2, 3]]
    close(edges(pruned.layers[1], hidden[:, [0, 2, 3]]), kept, 1e-6)
    close(pruned(x), model_reference(pruned, x), model_bars(FP32)[0])

    pruned = model.prune_input(active_inputs=[0, 2])
    assert_multi_qubit(pruned, ansatz, n, 2, [2, 4, 2])
    close(edges(pruned.layers[0], x[:, [0, 2]]), edges(first, x)[:, :, [0, 2]], 1e-6)
    # The pruned model takes the whole input and selects its own columns.
    close(pruned(x), model_reference(pruned, x[:, [0, 2]]), model_bars(FP32)[0])

    subset = second.get_subset([1, 3], [1])
    assert subset.n_qubits == n and subset.ansatz == ansatz
    assert subset._theta_natural().shape == (1, 2, 3, width(ansatz, n))
    kept = edges(second, hidden)[:, [1]][:, :, [1, 3]]
    close(edges(subset, hidden[:, [1, 3]]), kept, 1e-6)


def test_a_removed_edge_stays_removed_in_float64(fp64):
    """remove_edge on a multi-qubit layer: the edge adds nothing and its theta
    gets no gradient. Pruning rebuilds the model in float64 without the edge."""
    ansatz, n = "hea", 3
    model = make_model(ansatz, n, precision=FP64, save_act=True)
    x = data(3, FP64, batch=16)
    first = model.layers[0]
    whole = first.forward_no_sum(x)
    model.remove_edge(0, in_idx=1, out_idx=2)

    edges = first.forward_no_sum(x)
    kept = torch.ones(4, 3, dtype=torch.bool, device="cuda")
    kept[2, 1] = False
    assert edges[:, 2, 1].abs().max() == 0 and whole[:, 2, 1].abs().max() > 0
    close(edges[:, kept], whole[:, kept], FP64.atol)
    close(first(x), edges.sum(2), FP64.atol)

    # model(x) also records what pruning reads.
    (grad,) = torch.autograd.grad(weighted(model(x)), first.theta)
    grad = grad.reshape(first._theta_natural().shape).abs().amax((2, 3))
    assert grad[2, 1] == 0 and grad[kept].min() > 0

    pruned = model.prune_input(active_inputs=[0, 1])
    assert_multi_qubit(pruned, ansatz, n, 2, [2, 4, 2])
    assert {p.dtype for p in pruned.parameters()} == {torch.float64}
    close(pruned.layers[0].forward_no_sum(x[:, [0, 1]]), edges[:, :, [0, 1]], FP64.atol)


@pytest.mark.parametrize(
    "ansatz, n", [("strongly_entangling", 3), ("real_amplitudes", 4)]
)
def test_copies_and_state_dicts_keep_n_qubits(fp32, ansatz, n):
    model = make_model(ansatz, n)
    x = data(3, FP32)
    out = model(x)
    close(out, model_reference(model, x), model_bars(FP32)[0])

    clone = copy.deepcopy(model)
    assert_multi_qubit(clone, ansatz, n, 2, [3, 4, 2])
    assert torch.equal(clone(x), out)

    # n_qubits is not in the state dict, like reps and the ansatz.
    state = model.state_dict()
    assert not any("n_qubits" in key for key in state)
    buffer = io.BytesIO()
    torch.save(state, buffer)
    buffer.seek(0)
    loaded = make_model(ansatz, n, state=3)
    assert not torch.equal(loaded.layers[0].theta, model.layers[0].theta)
    loaded.load_state_dict(torch.load(buffer))
    assert_multi_qubit(loaded, ansatz, n, 2, [3, 4, 2])
    assert torch.equal(loaded(x), out)
    with pytest.raises(RuntimeError, match="size mismatch"):
        make_model(ansatz, n - 1).load_state_dict(state)


def test_set_solver_keeps_n_qubits(fp32, select_target):
    model = make_model("hea", 3)
    x = data(3, FP32)
    out = model(x)
    model.set_solver("cuqml")
    assert_multi_qubit(model, "hea", 3, 2, [3, 4, 2])
    assert torch.equal(model(x), out)

    model.set_solver("cuqml", c_dtype=torch.complex128)
    assert_multi_qubit(model, "hea", 3, 2, [3, 4, 2])
    assert [layer.c_dtype for layer in model.layers] == [torch.complex128] * 2
    with pytest.raises(RuntimeError, match=re.escape(FP64_LINE)):
        model(x)
    select_cuqml(select_target, FP64)
    # The parameters, and with them the hidden activations, stay float32.
    close(model(x), model_reference(model, x), model_bars(FP32)[0])
    close(model(x), out, model_bars(FP32)[0])


# ---------------------------------------------------------------------------
# refine
# ---------------------------------------------------------------------------

# (ansatz, n_qubits, preact_trainable) that keep their function. One added
# repetition on three or more qubits: with the source repetitions placed
# first, larger steps and two qubits can keep it by accident.
REFINABLE = [
    ("hea", 3, True),
    ("hea_exp", 3, True),
    ("real_amplitudes", 3, True),
    ("strongly_entangling", 3, True),
    ("strongly_entangling", 4, True),
    ("ising", 3, True),
    ("ising", 3, False),
    ("ising", 4, False),
]


@pytest.mark.parametrize("ansatz, n, preact_trainable", REFINABLE)
def test_refine_keeps_the_function(fp64, ansatz, n, preact_trainable):
    options = dict(widths=(2, 3, 1), preact_trainable=preact_trainable)
    model = make_model(ansatz, n, FP64, **options)
    x = data(2, FP64, batch=16)
    out = model(x)
    close(out, model_reference(model, x), 1e-10)

    refined = model.refine(3)
    assert_multi_qubit(refined, ansatz, n, 3, [2, 3, 1])
    close(refined(x), out, 1e-10)
    close(model(x), out, 1e-12)  # the source is left as it was

    # The source repetitions are the last ones; the added block starts at 0,
    # where the CNOT ansatzes need a zero encoding weight and ising does not.
    for source, target in zip(model.layers, refined.layers):
        theta, weight = target._theta_natural(), target._preacts_w_natural()
        assert torch.equal(theta[..., 1:, :], source._theta_natural())
        assert not theta[..., :1, :].any()
        assert torch.equal(weight[..., 1:], source._preacts_w_natural())
        bias = target._preacts_b_natural()
        assert torch.equal(bias[..., 1:], source._preacts_b_natural())
        expected = 1.0 if ansatz == "ising" else 0.0
        assert (weight[..., :1] == expected).all()

    # Training can go on: the added block gets a gradient.
    params = dict(refined.named_parameters())
    (grad,) = torch.autograd.grad(weighted(refined(x)), params["layers.0.theta"])
    assert grad.reshape(refined.layers[0]._theta_natural().shape)[..., 0, :].any()


@pytest.mark.parametrize("ansatz", ["hea", "strongly_entangling"])
def test_refine_by_two_repetitions(fp64, ansatz):
    model = make_model(ansatz, 4, FP64, widths=(2, 2))
    x = data(2, FP64, batch=16)
    refined = model.refine(4)
    assert_multi_qubit(refined, ansatz, 4, 4, [2, 2])
    close(refined(x), model(x), 1e-10)


@pytest.mark.parametrize("ansatz", CNOT_ANSATZES)
def test_refine_with_frozen_preacts_raises(fp64, ansatz):
    """An added repetition encodes x with the frozen weight 1, which changes
    the function: no initialisation keeps it."""
    model = make_model(ansatz, 3, FP64, widths=(2, 3, 1), preact_trainable=False)
    x = data(2, FP64, batch=16)
    out = model(x)
    with pytest.raises(ValueError, match="preact_trainable=True"):
        model.refine(3)
    assert torch.equal(model(x), out)


# ---------------------------------------------------------------------------
# set_solver
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ansatz", ["pz_encoding", "rpz_encoding", "real"])
def test_set_solver_exact_cuqml_exact(precision, ansatz):
    model = make_model(ansatz, 1, precision, solver="exact")
    x = data(3, precision)
    out, grads = run(model, x)

    model.set_solver("cuqml")
    built = make_model(ansatz, 1, precision)
    assert model.solver == "cuqml"
    for layer, built_layer in zip(model.layers, built.layers):
        assert layer.solver == "cuqml" and layer.n_qubits == 1
        assert layer.c_dtype == built_layer.c_dtype
        assert layer._solver_fn is built_layer._solver_fn
    switched, switched_grads = run(model, x)
    atol, gtol = model_bars(precision)
    close(switched, out, atol)
    all_close(switched_grads, grads, gtol, ["x", *trainable_names(model)])

    model.set_solver("exact")
    assert torch.equal(model(x), out)


@pytest.mark.parametrize("start, target", [("exact", "cuqml"), ("cuqml", "exact")])
def test_set_solver_moves_a_default_real_model_only_with_a_c_dtype(fp32, start, target):
    """real without c_dtype is bfloat16 on exact and complex64 on cuqml: the
    switch is refused, the model computes what it did, and with the c_dtype
    named it is the same function on the other solver."""
    options = dict(reps=2, ansatz="real", fast_measure=False, device="cuda")
    model = randomize(QKAN([3, 4, 2], solver=start, **options))
    x = data(3, FP32)
    out = model(x)
    with pytest.raises(ValueError, match=r"set_solver\(solver, c_dtype=\.\.\.\)"):
        model.set_solver(target)
    assert torch.equal(model(x), out)
    model.set_solver(target, c_dtype=torch.complex64)
    assert [layer.c_dtype for layer in model.layers] == [torch.complex64] * 2
    full = QKAN([3, 4, 2], solver="exact", c_dtype=torch.complex64, **options)
    full.load_state_dict(model.state_dict())
    close(model(x), full(x), model_bars(FP32)[0])


def snapshot(model):
    """Everything set_solver may touch, on the model and on each layer."""
    modules = (model, *model.layers)
    return [(m.solver, m.c_dtype, m.base_activation, m.solver_kwargs) for m in modules]


@pytest.mark.parametrize("solver", ["exact", "flash", "cudaq", "qml", "te"])
def test_a_multi_qubit_model_stays_on_cuqml(fp32, solver):
    model = make_model("ising", 2)
    x = data(3, FP32)
    out, state = model(x), snapshot(model)
    match = "ansatz 'ising' is a multi-qubit circuit, which only solver='cuqml'"
    for module in (model, model.layers[1]):
        with pytest.raises(ValueError, match=match):
            module.set_solver(solver)
    assert snapshot(model) == state
    assert torch.equal(model(x), out)


# ---------------------------------------------------------------------------
# The process-wide CUDA-Q target is read, never changed
# ---------------------------------------------------------------------------


def test_the_target_is_left_as_it_was(precision, monkeypatch):
    """After a forward, a backward and a call that raises. Nothing selects a
    target, not even the active one again: that alone drops a noise model."""
    import cudaq

    before = target_state()
    leaves = inputs("hea", 2, 1, precision.real)
    selections = []
    with monkeypatch.context() as patch:
        for name in ("set_target", "reset_target"):
            patch.setattr(cudaq, name, lambda *args, **kwargs: selections.append(args))
        out = solve("hea", 2, 1, *leaves, precision)
        assert target_state() == before
        weighted(out).backward()
        assert target_state() == before
        with pytest.raises(TypeError, match="shots"):
            solve("hea", 2, 1, *leaves, precision, shots=100)
    assert target_state() == before and not selections
    close(out, ref_edges("hea", 2, 1, *leaves), precision.atol)
    assert leaves[1].grad.abs().max() > 1e-3


def test_the_target_is_read_at_every_call(precision, select_target):
    """Not once per kernel or per layer: a call after the target was changed
    is refused, and the layer runs again once the target is back."""
    layer = randomize(make_layer("ising", precision, n_qubits=2))
    x = data(3, precision)
    out = layer(x)
    close(out, edge_reference(layer, x).sum(2), precision.atol)
    select_target("qpp-cpu")
    with pytest.raises(RuntimeError, match=re.escape(precision.line)):
        layer(x)
    select_cuqml(select_target, precision)
    assert torch.equal(layer(x), out)


@pytest.mark.parametrize("ansatz, n", [("hea", 2), ("rpz", 1)])
@pytest.mark.parametrize("asked", ["fp32", "fp64"])
@pytest.mark.parametrize(
    "active", ["nvidia", "qpp-cpu", "cuqml-tensornet", "cuqml, other precision"]
)
def test_another_target_is_refused_and_stays_selected(
    select_target, active, asked, ansatz, n
):
    """nvidia is what is active when nothing was selected, and CuQML's
    tensor network is another engine than the one asked for. The message
    names the line that selects the target for the layer's c_dtype."""
    precision = PRECISIONS[asked]
    other = FP64 if precision is FP32 else FP32
    if active == "cuqml, other precision":
        select_cuqml(select_target, other)
    elif active == "cuqml-tensornet":  # at the precision asked for
        select_target(active, "fp64" if precision is FP64 else None)
    else:
        select_target(active)
    before = target_state()
    assert before[0] == active.split(",")[0]

    layer = randomize(make_layer(ansatz, precision, n_qubits=n))
    x = data(3, precision)
    calls = [lambda: layer(x), lambda: layer.forward_no_sum(x)]
    if ansatz in MULTI:
        leaves = inputs(ansatz, n, 1, precision.real)
        calls.append(lambda: solve(ansatz, n, 1, *leaves, precision))
    # Under cuqml at the other precision the model can also follow the target.
    follow = f"or build the model with c_dtype={other.c_dtype}"
    for call in calls:
        with pytest.raises(RuntimeError, match=re.escape(precision.line)) as refusal:
            call()
        assert (follow in str(refusal.value)) == (before[0] == "cuqml")
        assert target_state() == before

    # Selected as the message says, the same layer runs.
    select_cuqml(select_target, precision)
    if ansatz in MULTI:
        want = edge_reference(layer, x).sum(2)
    else:
        exact = make_layer(ansatz, precision, solver="exact")
        exact.load_state_dict(layer.state_dict())
        want = exact(x)
    close(layer(x), want, precision.atol)


# ---------------------------------------------------------------------------
# Precision
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "c_dtype, precision",
    [
        (torch.complex64, FP32),
        (torch.float32, FP32),
        (torch.complex128, FP64),
        (torch.float64, FP64),
    ],
    ids=["complex64", "float32", "complex128", "float64"],
)
@pytest.mark.parametrize("p_dtype", [torch.float32, torch.float64])
def test_c_dtype_selects_the_precision(select_target, c_dtype, precision, p_dtype):
    """float32 / float64 name the complex dtype of the same precision; the
    parameters and the output keep p_dtype."""
    layer = randomize(
        QKANLayer(
            3,
            2,
            reps=2,
            solver="cuqml",
            ansatz="hea",
            n_qubits=2,
            preact_trainable=True,
            fast_measure=False,
            device="cuda",
            c_dtype=c_dtype,
            p_dtype=p_dtype,
        )
    )
    x = data(3, PRECISIONS["fp64" if p_dtype == torch.float64 else "fp32"])
    other = FP64 if precision is FP32 else FP32
    select_cuqml(select_target, other)
    with pytest.raises(RuntimeError, match=re.escape(precision.line)):
        layer(x)

    select_cuqml(select_target, precision)
    out = layer(x)
    assert out.dtype == p_dtype
    # fp64 results stored in float32 parameters' dtype are rounded once.
    both_double = precision is FP64 and p_dtype == torch.float64
    close(out, edge_reference(layer, x).sum(2), 1e-10 if both_double else 1e-5)


# ---------------------------------------------------------------------------
# torch.autocast does not reach the circuit
# ---------------------------------------------------------------------------

BF16 = dict(device_type="cuda", dtype=torch.bfloat16)


@pytest.mark.parametrize(
    "ansatz, n", [("hea", 3), ("hea_exp", 5), ("real_amplitudes", 2), ("ising", 3)]
)
def test_autocast_leaves_the_circuit_at_its_precision(precision, ansatz, n):
    """Autocast runs an einsum in bfloat16, and the encoding angles
    w * x + b are one: good to 1e-2 then, which hea_exp multiplies by 3**q.
    The solver computes values and gradients at c_dtype inside autocast too."""
    leaves = inputs(ansatz, n, 2, precision.real)
    with torch.autocast(**BF16):
        out = solve(ansatz, n, 2, *leaves, precision)
        got = torch.autograd.grad(weighted(out), leaves)
    assert out.dtype == precision.real
    twins = doubles(leaves)
    want = ref_edges(ansatz, n, 2, *twins)
    close(out, want, precision.atol)
    want_grads = torch.autograd.grad(weighted(want), twins)
    all_close(got, want_grads, gradient_bar(precision, ansatz, n))


def test_a_layer_under_autocast_rounds_its_output_only(fp32):
    """The output is in the autocast dtype, as with every solver: the fp32
    output rounded to bfloat16, 3e-3 from it here. Angles formed in bfloat16
    gave 0.1."""
    layer = randomize(make_layer("hea_exp", FP32, n_qubits=5))
    x = data(3, FP32, batch=16)
    want = layer(x)
    with torch.autocast(**BF16):
        out = layer(x)
    assert out.dtype == torch.bfloat16
    close(out, want, 2e-2)


# ---------------------------------------------------------------------------
# Derivatives the adjoint sweep does not have
# ---------------------------------------------------------------------------


def test_first_derivative_with_create_graph(precision):
    layer = randomize(make_layer("hea", precision, n_qubits=2))
    x = data(3, precision).requires_grad_()
    (grad,) = torch.autograd.grad(weighted(layer(x)), x, create_graph=True)
    twin = x.detach().clone().requires_grad_()
    (want,) = torch.autograd.grad(weighted(edge_reference(layer, twin).sum(2)), twin)
    close(grad, want, precision.gtol)


def test_input_gradient_of_a_frozen_layer(precision):
    """No parameter asks for a gradient, and the input is not contiguous."""
    layer = randomize(make_layer("strongly_entangling", precision, n_qubits=2))
    layer.requires_grad_(False)
    wide = data(5, precision, batch=3)  # (3, 5)
    x = wide.t()[:, :3].requires_grad_()  # (5, 3), a view of every row of it
    assert not x.is_contiguous()
    (grad,) = torch.autograd.grad(weighted(layer(x)), x)
    twin = x.detach().clone().requires_grad_()
    reference = edge_reference(layer, twin).sum(2)
    close(layer(x), reference, precision.atol)
    (want,) = torch.autograd.grad(weighted(reference), twin)
    close(grad, want, precision.gtol)


def test_second_derivative_raises(fp32):
    """CuQML's refusal reaches the user; nothing is computed in its place."""
    layer = randomize(make_layer("hea", FP32, n_qubits=2))
    x = data(3, FP32).requires_grad_()
    (grad,) = torch.autograd.grad(layer(x).sum(), x, create_graph=True)
    with pytest.raises(RuntimeError, match="second derivative"):
        grad.pow(2).sum().backward()
    # The layer goes on working.
    close(layer(x), edge_reference(layer, x).sum(2), FP32.atol)


def test_a_penalty_on_another_layers_gradient_works(fp64):
    """create_graph=True is refused only where CuQML's own gradient would be
    differentiated again."""
    layer = randomize(make_layer("hea", FP64, n_qubits=2))
    exact = randomize(make_layer("pz_encoding", FP64, solver="exact"), seed=1)
    x = data(3, FP64).requires_grad_()
    (grad,) = torch.autograd.grad(exact(x).sum(), x, create_graph=True)
    (weighted(layer(x)) + grad.pow(2).sum()).backward()
    want = torch.autograd.grad(weighted(edge_reference(layer, x).sum(2)), layer.theta)
    close(layer.theta.grad, want[0], 1e-9)
    assert exact.theta.grad.abs().max() > 1e-6


def test_forward_mode_and_functorch_are_refused_by_torch(fp32):
    import torch.autograd.forward_ad as forward_ad

    layer = randomize(make_layer("hea", FP32, n_qubits=2))
    x = data(3, FP32)
    with pytest.raises(NotImplementedError, match="jvp"):
        with forward_ad.dual_level():
            layer(forward_ad.make_dual(x, torch.ones_like(x)))
    with pytest.raises(RuntimeError, match="setup_context"):
        torch.func.grad(lambda values: layer(values).sum())(x)
    close(layer(x), edge_reference(layer, x).sum(2), FP32.atol)


# ---------------------------------------------------------------------------
# The other routes through a layer
# ---------------------------------------------------------------------------


def test_forward_no_sum_and_saved_activations(fp64):
    model = make_model("ising", 3, FP64, widths=(2, 3, 1), save_act=True)
    x = data(2, FP64)
    first = model.layers[0]
    want = edge_reference(first, x)
    edges = first.forward_no_sum(x)
    assert not edges.requires_grad
    close(edges, want, 1e-10)
    out = model(x)
    close(out, model_reference(model, x), 1e-10)
    close(model.dr_postacts[0], want, 1e-10)
    close(model.dr_postacts[1], edge_reference(model.layers[1], model.acts[1]), 1e-10)


def test_eval_no_grad_and_inference_mode(fp64, monkeypatch):
    """The kernel is first seen under inference_mode, and differentiates
    afterwards."""
    import qkan.solver.cuqml as backend

    monkeypatch.setattr(backend, "_KERNELS", {})
    model = make_model("real_amplitudes", 3, FP64, widths=(2, 3, 1), reps=5)
    x = data(2, FP64)
    want = model_reference(model, x)
    with torch.inference_mode():
        close(model(x), want, 1e-10)
    with torch.no_grad():
        out = model(x)
    assert not out.requires_grad
    close(out, want, 1e-10)
    model.eval()
    close(model(x), want, 1e-10)
    with torch.inference_mode():
        close(model(x), want, 1e-10)
    model.train()

    same_parameter_gradients(model, model(x), want, 1e-9)


def test_a_cached_kernel_does_not_keep_the_first_forward(fp32, monkeypatch):
    """CUDA-Q keeps the stack frames a kernel is built from, and the solver
    keeps the kernel: the batch of the first forward would live as long as
    the process. The cache starts empty, so this forward builds one."""
    import qkan.solver.cuqml as backend

    monkeypatch.setattr(backend, "_KERNELS", {})
    model = make_model("hea", 2, reps=7)

    def first_forward():
        x = data(3, FP32)
        model(x).sum().backward()
        return weakref.ref(x)

    batch = first_forward()
    assert ("hea", 2, 7, 7) in backend._KERNELS
    gc.collect()
    assert batch() is None


@pytest.mark.skipif(not _TRITON_AVAILABLE, reason="needs Triton")
@pytest.mark.parametrize("ansatz, n", [("hea", 3), ("ising", 4), ("pz_encoding", 1)])
def test_fused_epilogue_over_cuqml_postacts(fp32, ansatz, n):
    """The epilogue kernel sums the postacts of any solver; the eager chain
    over the same postacts is the reference."""
    model = make_model(ansatz, n)
    x = data(3, FP32)
    atol, gtol = model_bars(FP32)
    eager, eager_grads = run(model, x)
    if ansatz in MULTI:
        close(eager, model_reference(model, x), atol)
    for layer in model.layers:
        layer.set_fused_epilogue(True)
    fused, fused_grads = run(model, x)
    assert type(fused.grad_fn).__name__ == "QKANEpilogueBackward"
    close(fused, eager, atol)
    all_close(fused_grads, eager_grads, gtol, ["x", *trainable_names(model)])
    model.eval()
    close(model(x), eager, atol)


@pytest.mark.parametrize(
    "ansatz, n", [("hea", 3), ("hea_exp", 3), ("ising", 2), ("rpz_encoding", 1)]
)
def test_graphed_inference_replays_the_eager_forward(fp32, ansatz, n):
    model = make_model(ansatz, n).eval()
    replay = make_graphed_inference(model, data(3, FP32, batch=16))
    x = data(3, FP32, batch=16, seed=2)  # not the input of the capture
    with torch.no_grad():
        want = model(x)
    assert torch.equal(replay(x), want)
    if ansatz in MULTI:
        close(want, model_reference(model, x), model_bars(FP32)[0])


@pytest.mark.parametrize("ansatz, n", [("ising", 3), ("real", 1)])
def test_a_capture_cuqml_cannot_take_raises_torchs_error(fp32, ansatz, n):
    """CuQML copies from host memory for the RZZ layer of ising from three
    qubits on and for the fixed gates of real. The solver refuses nothing by
    name: torch's error reaches the user, the target stays, and the model
    runs eagerly afterwards."""
    model = make_model(ansatz, n).eval()
    x = data(3, FP32, batch=16)
    with torch.no_grad():
        want = model(x)
    before = target_state()
    with pytest.raises(RuntimeError, match="CUDA graph capture"):
        make_graphed_inference(model, x)
    assert target_state() == before
    with torch.no_grad():
        assert torch.equal(model(x), want)


def test_a_training_step_is_not_captured(fp32):
    """CuQML's backward copies from host memory for every kernel."""
    model = make_model("hea", 2)
    x, y = data(3, FP32, batch=16), data(2, FP32, batch=16, seed=2)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    before = target_state()
    with pytest.raises(RuntimeError, match="CUDA graph capture"):
        make_graphed_train_step(model, x, y, F.mse_loss, optimizer)
    assert target_state() == before
    # An eager step afterwards: the forward, and a gradient in every parameter.
    atol, gtol = model_bars(FP32)
    out, want = model(x), model_reference(model, x)
    close(out, want, atol)
    same_parameter_gradients(model, out, want, gtol)


# ---------------------------------------------------------------------------
# Call-time refusals that need CUDA tensors to be reached
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("on_cpu", ["x", "theta"])
def test_cpu_tensors_are_refused_not_moved(fp32, on_cpu):
    x, theta, w, b = inputs("hea", 2, 1, torch.float32)
    if on_cpu == "x":
        x = x.detach().cpu()
    else:
        theta, w, b = theta.detach().cpu(), w.detach().cpu(), b.detach().cpu()
    with pytest.raises(ValueError, match="cpu") as refusal:
        solve("hea", 2, 1, x, theta, w, b, FP32)
    assert "cuda" in str(refusal.value)


def test_a_cpu_layer_is_refused_at_its_first_call(fp32):
    layer = QKANLayer(
        3, 2, solver="cuqml", ansatz="hea", n_qubits=2, fast_measure=False
    )
    with pytest.raises(ValueError, match="cpu"):
        layer(torch.rand(4, 3))
    layer.to("cuda")
    x = data(3, FP32)
    close(layer(x), edge_reference(layer, x).sum(2), FP32.atol)


@pytest.mark.parametrize(
    "what", ["theta of three qubits", "theta of one qubit", "two preact repetitions"]
)
def test_a_block_of_another_width_is_refused(fp64, what):
    """CuQML ignores the columns a kernel does not read: theta of three
    qubits, or one encoding angle too many, would run as another circuit
    without a word. The solver's own check, not CuQML's IndexError."""
    x, theta, w, b = inputs("hea", 2, 1)
    if what == "two preact repetitions":
        w, b = inputs("hea", 2, 2)[2:]
    else:
        theta = inputs("hea", 3 if "three" in what else 1, 1)[1]
    with pytest.raises(RuntimeError, match="solver='cuqml'"):
        solve("hea", 2, 1, x, theta, w, b, FP64)


def test_a_direct_call_without_the_package_is_an_import_error(fp32, monkeypatch):
    """A layer is checked when it is built; a direct call, like a model
    unpickled where cuqml is not installed, when it is made."""
    import qkan.solver.cuqml as backend

    monkeypatch.setattr(backend, "_CUQML_AVAILABLE", False)
    leaves = inputs("hea", 2, 1, torch.float32)
    with pytest.raises(ImportError, match="pip install"):
        solve("hea", 2, 1, *leaves, FP32)


# ---------------------------------------------------------------------------
# Import order
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _FLASH_AVAILABLE, reason="needs Triton for the flash model")
def test_import_order_in_a_fresh_interpreter(run_snippet):
    """import qkan loads triton and cudaq and nothing of CuQML; the first
    call of a cuqml layer imports cuqml after them. Nothing is selected at
    first, so that call is refused under the default target."""
    result = run_snippet(
        """
        import sys

        import torch

        import qkan
        from qkan import QKAN

        assert "cuqml" not in sys.modules, "import qkan imported cuqml"
        import cudaq

        default = cudaq.get_target().name
        assert default != "cuqml", default
        options = dict(reps=2, preact_trainable=True, fast_measure=False, device="cuda")
        model = QKAN([2, 3, 1], solver="cuqml", ansatz="hea", n_qubits=2, seed=0, **options)
        assert "cuqml" not in sys.modules, "building a model imported cuqml"
        x = torch.rand(64, 2, device="cuda") * 2 - 1
        y = 0.4 * torch.sin(3 * x[:, :1]) + 0.4 * x[:, 1:] ** 2

        try:
            model(x)
        except RuntimeError as error:
            assert 'cudaq.set_target("cuqml")' in str(error), error
        else:
            raise AssertionError("ran under target " + default)
        assert cudaq.get_target().name == default

        cudaq.set_target("cuqml")
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
        losses = []
        for _ in range(100):
            optimizer.zero_grad()
            loss = (model(x) - y).pow(2).mean()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        assert "cuqml" in sys.modules
        assert losses[-1] < 0.1 * losses[0], (losses[0], losses[-1])
        assert cudaq.get_target().name == "cuqml"

        # A flash model after it, against the same parameters on cuqml.
        options["preact_trainable"] = False
        flash = QKAN([2, 3, 1], solver="flash", seed=1, **options)
        port = QKAN([2, 3, 1], solver="cuqml", seed=2, **options)
        port.load_state_dict(flash.state_dict())
        out, want = flash(x), port(x)
        assert (out - want).abs().max() < 1e-5, (out - want).abs().max()
        out.sum().backward()
        want.sum().backward()
        grad, want_grad = flash.layers[0].theta.grad, port.layers[0].theta.grad
        assert want_grad.abs().max() > 1e-3
        assert (grad - want_grad).abs().max() < 1e-4, (grad - want_grad).abs().max()
        print("OK", default, losses[0], losses[-1])
        """,
        preamble="",
    )
    assert result.returncode == 0, (
        f"stdout={result.stdout[-500:]}\nstderr={result.stderr[-3000:]}"
    )
    assert result.stdout.strip().splitlines()[-1].startswith("OK ")


def test_the_first_forward_after_the_main_thread_returned(run_snippet):
    """A kernel is built on a worker thread. A thread that outlives the main
    thread, a training loop for instance, has to get one as well: an executor
    takes no work by then."""
    result = run_snippet(
        """
        import threading

        import torch

        from qkan import QKAN

        import cudaq

        cudaq.set_target("cuqml")
        options = dict(reps=1, fast_measure=False, device="cuda")
        model = QKAN([2, 1], solver="cuqml", ansatz="hea", n_qubits=2, **options)


        def later():
            threading.main_thread().join()
            print("OK", tuple(model(torch.rand(4, 2, device="cuda")).shape))


        threading.Thread(target=later).start()
        """,
        preamble="",
    )
    message = f"stdout={result.stdout[-500:]}\nstderr={result.stderr[-3000:]}"
    assert result.returncode == 0 and "OK (4, 1)" in result.stdout, message


def test_stale_targets_name_what_a_qkan_user_does(run_snippet):
    """After cuqml or CUDA-Q is installed or upgraded, the first process that
    imports cudaq before cuqml gets CuQML's ImportError once. import qkan
    imports cudaq, so the solver adds the way out for a qkan user. The error
    is CuQML's own text, raised here by a stand-in for its import."""
    result = run_snippet(
        """
        import importlib.abc
        import sys

        import torch

        from qkan import QKAN

        import cudaq

        STALE = (
            "cuqml: its CUDA-Q targets cuqml and cuqml-tensornet were not current "
            "when cudaq read them. Start a new process, and import cuqml before cudaq"
        )


        class StaleTargets(importlib.abc.MetaPathFinder):
            def find_spec(self, name, path, target=None):
                if name == "cuqml":
                    raise ImportError(STALE)


        options = dict(reps=1, fast_measure=False, device="cuda")
        model = QKAN([2, 1], solver="cuqml", ansatz="hea", n_qubits=2, **options)
        assert "cuqml" not in sys.modules
        cudaq.set_target("cuqml")
        sys.meta_path.insert(0, StaleTargets())
        try:
            model(torch.rand(4, 2, device="cuda"))
        except ImportError as error:
            message = str(error)
            assert "were not current" in message + str(error.__cause__), message
            remedy = 'python -c "import cuqml"' in message or "import qkan" in message
            assert remedy, message
        else:
            raise AssertionError("the call ran")
        print("OK")
        """,
        preamble="",
    )
    assert result.returncode == 0, (
        f"stdout={result.stdout[-500:]}\nstderr={result.stderr[-3000:]}"
    )
    assert result.stdout.strip().splitlines()[-1] == "OK"
