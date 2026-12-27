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
solver="cuqml": a layer as one batched call of CuQML, a GPU engine for CUDA-Q.

Every edge activation is one row of one ``cuqml.observe_batch`` call on
CuQML's state-vector target, with gradients from its adjoint sweep. The solver
runs the single-qubit ``pz``, ``rpz`` and ``real`` circuits and five ansatzes
on ``n = n_qubits`` qubits. With ``R = reps``, ``a_l = w_l * x + b_l`` and
theta ``(*group, R + 1, p)``, whose block ``l`` is ``t_l``, a multi-qubit
circuit is, in time order::

    H on every qubit
    for l = 0 .. R:   V_l;   if l < R:  E_l
    measure  (1/n) * sum_q Z_q

    hea                  V_l: REVLIN if l >= 1; RZ(t_l[2q]) RY(t_l[2q+1]) on q
                         E_l: RZ(a_l) on every qubit                   p = 2n
    hea_exp              as hea, with E_l: RZ(3**q * a_l) on q         p = 2n
    strongly_entangling  V_l: CNOT(q -> (q + r) % n), q = 0..n-1, if l >= 1
                              and n >= 2, with r = (R - l) % (n - 1) + 1;
                              RZ(t_l[3q]) RY(t_l[3q+1]) RZ(t_l[3q+2]) on q
                         E_l: RZ(a_l) on every qubit                   p = 3n
    real_amplitudes      V_l: REVLIN if l >= 1; RY(t_l[q]) on q
                         E_l: RY(a_l) on every qubit                   p = n
    ising                V_l: RZZ(t_l[e]) on bond e; RY(t_l[n_e + q]) on q
                         E_l: RX(a_l) on every qubit                   p = n_e + n

``REVLIN`` is ``CNOT(q -> q + 1)`` for ``q = n-2, ..., 0``. The bonds are those
of a ring, ``(q, q + 1 mod n)``: none for one qubit, one for two, ``n`` from
three on.

The CUDA-Q target is process-wide and the solver never changes it: select it
once with ``cudaq.set_target("cuqml")``, or with ``option="fp64"`` for a
double-precision ``c_dtype``.
"""

import importlib.util
import linecache
import math
import numbers
import threading

import torch

from ._base import QKANSolver, register
from ._param_shift import encoding_angles
from ._utils import MULTI_QUBIT_ANSATZES, check_ansatz

_ALIASES = {"pz_encoding": "pz", "rpz_encoding": "rpz"}
# name -> (rotations of a block on each qubit, encoding gate)
_GATES = {
    "pz": (("rz", "ry"), "rz"),
    "rpz": (("ry",), "rz"),
    "real": (("ry",), "ry"),
    "hea": (("rz", "ry"), "rz"),
    "hea_exp": (("rz", "ry"), "rz"),
    "strongly_entangling": (("rz", "ry", "rz"), "rz"),
    "real_amplitudes": (("ry",), "ry"),
    "ising": (("ry",), "rx"),
}
# The c_dtypes of the fp32 and of the fp64 target.
_FP32 = (torch.complex64, torch.float32)
_FP64 = (torch.complex128, torch.float64)
# What QKANLayer passes: the solver has no options of its own.
_KWARGS = set(
    "ansatz n_qubits preacts_trainable fast_measure out_dim dtype group device "
    "checkpoint_reps".split()
)
# find_spec imports nothing: `import qkan` has none of CuQML's side effects.
_CUQML_AVAILABLE = all(
    importlib.util.find_spec(module) is not None for module in ("cuqml", "cudaq")
)
_NOT_INSTALLED = (
    "solver='cuqml' needs CuQML and CUDA-Q: pip install qkan[cuqml] on top of "
    "CUDA-Q (https://openaqc.github.io/CuQML/), then run "
    '`python -c "import cuqml"` once, which builds its CUDA-Q targets.'
)
_KERNELS: dict = {}


def _ring(n: int) -> list:
    """Bonds of the ising ring: none for one qubit, one for two, n from three."""
    return [(0, 1)] if n == 2 else [(q, (q + 1) % n) for q in range(n) if n > 2]


def theta_width(ansatz: str, n_qubits: int) -> int:
    """Parameters per block of ``ansatz`` on ``n_qubits`` qubits, the last
    axis of theta."""
    bonds = len(_ring(n_qubits)) if ansatz == "ising" else 0
    return bonds + len(_GATES[_ALIASES.get(ansatz, ansatz)][0]) * n_qubits


def check_n_qubits(solver, ansatz, n_qubits) -> None:
    """Raise ``ValueError`` unless ``n_qubits`` is a positive integer, and 1
    for anything but a multi-qubit ansatz of a named solver."""
    if (
        isinstance(n_qubits, bool)
        or not isinstance(n_qubits, numbers.Integral)
        or n_qubits < 1
    ):
        raise ValueError(f"n_qubits must be a positive integer, got {n_qubits!r}")
    if n_qubits == 1:
        return
    if callable(solver) or callable(ansatz):
        raise ValueError(
            "a callable solver or ansatz builds its own circuit and is not "
            f"handed n_qubits: n_qubits must be 1, got {n_qubits}"
        )
    if ansatz not in MULTI_QUBIT_ANSATZES:
        names = ", ".join(repr(name) for name in MULTI_QUBIT_ANSATZES)
        raise ValueError(
            f"ansatz {ansatz!r} is a single-qubit circuit: n_qubits must be 1, "
            f"got {n_qubits}. The multi-qubit ansatzes are {names} "
            "(solver='cuqml')."
        )


def _check_fast_measure(fast_measure) -> None:
    """Raise ``ValueError`` for the fast measurement, which the solver does
    not compute."""
    if fast_measure:
        raise ValueError(
            "solver='cuqml' measures <Z> on the circuit, which is what "
            "fast_measure=False computes: build the model with fast_measure=False"
        )


def _check_cuqml(ansatz, c_dtype, reps) -> None:
    """Raise ``ValueError`` for an ansatz, c_dtype or reps CuQML is not run
    with."""
    check_ansatz(
        "cuqml",
        ansatz,
        (*_ALIASES, *_GATES),
        "'pz_encoding', 'rpz_encoding', 'real' and the multi-qubit 'hea', "
        "'hea_exp', 'strongly_entangling', 'real_amplitudes' and 'ising'",
    )
    if c_dtype not in _FP32 + _FP64:
        raise ValueError(
            f"solver='cuqml' does not support c_dtype={c_dtype}: CuQML's state "
            "vector runs at torch.complex64 (or torch.float32) and "
            "torch.complex128 (or torch.float64)."
        )
    if ansatz == "real" and reps < 1:
        raise ValueError(
            f"solver='cuqml' has no circuit for ansatz 'real' with reps={reps}: "
            "it would have no gate with an angle. Use reps >= 1."
        )


def _backend():
    """``(cuqml, cudaq)``, imported on first use."""
    if not _CUQML_AVAILABLE:
        raise ImportError(_NOT_INSTALLED)
    try:
        import cudaq  # type: ignore
        import cuqml  # type: ignore
    except ImportError as error:
        # CuQML builds its CUDA-Q targets on the first import after an install
        # or upgrade, and cudaq, which `import qkan` loads, has read them by then.
        raise ImportError(
            f"solver='cuqml' could not import cudaq and cuqml: {error}\nAfter "
            "installing or upgrading cuqml or CUDA-Q, run "
            '`python -c "import cuqml"` once, or import cuqml before qkan.'
        ) from error
    return cuqml, cudaq


def _check_target(cudaq, c_dtype) -> None:
    """Raise ``RuntimeError`` unless the active CUDA-Q target is ``cuqml`` at
    the precision of ``c_dtype``. The target is process-wide: selecting it
    here would change it for every other CUDA-Q user of the process."""
    want = "fp64" if c_dtype in _FP64 else "fp32"
    target = cudaq.get_target()
    is_fp64 = target.get_precision() == cudaq.SimulationPrecision.fp64
    active = "fp64" if is_fp64 else "fp32"
    if target.name != "cuqml" or active != want:
        option = ', option="fp64"' if want == "fp64" else ""
        remedy = f'cudaq.set_target("cuqml"{option})'
        if target.name == "cuqml":  # the precision the process did select
            selected = torch.complex128 if is_fp64 else torch.complex64
            remedy += f", or build the model with c_dtype={selected}"
        raise RuntimeError(
            f"solver='cuqml' with c_dtype={c_dtype} runs on the CUDA-Q target "
            f"'cuqml' at {want}, and the active target is {target.name!r} at "
            f"{active}. The solver never changes the process-wide target: "
            "select it once, after importing qkan and before the model runs, "
            f"with {remedy}"
        )


def _gates(name: str, n: int, reps: int, x_cols: int) -> list:
    """``(gate, qubits, column)`` of the circuit in time order. A column
    indexes one row of the block: ``x_cols`` encoding angles, then theta in C
    order."""
    rotations, encoding = _GATES[name]
    bonds = _ring(n) if name == "ising" else []
    p = len(bonds) + len(rotations) * n

    def angle(l, q):  # a column per repetition (and qubit for hea_exp), or one for all
        return l * n + q if name == "hea_exp" else min(l, x_cols - 1)

    gates: list = [("h", (q,), None) for q in range(n)]
    for l in range(reps + (name != "real")):  # real has no closing block
        if l >= 1 and name in ("hea", "hea_exp", "real_amplitudes"):
            gates += [("cx", (q, q + 1), None) for q in range(n - 2, -1, -1)]
        elif l >= 1 and name == "strongly_entangling" and n >= 2:
            # Counted from the last block, so that refine() keeps the rings.
            r = (reps - l) % (n - 1) + 1
            gates += [("cx", (q, (q + r) % n), None) for q in range(n)]
        gates += [("rzz", bond, x_cols + l * p + e) for e, bond in enumerate(bonds)]
        if name == "real":
            gates.append(("x", (0,), None))
        for q in range(n):
            first = x_cols + l * p + len(bonds) + len(rotations) * q
            gates += [(gate, (q,), first + j) for j, gate in enumerate(rotations)]
        if name == "real":
            gates.append(("z", (0,), None))
        if l < reps:
            gates += [(encoding, (q,), angle(l, q)) for q in range(n)]
    return gates


def _kernel(cudaq, name: str, n: int, reps: int, x_cols: int):
    """``(kernel, observable, block width)`` of one circuit, built once: CuQML
    keeps its compiled program per kernel object.

    The kernel is straight-line text, one line per gate with literal indices,
    and every angle is a bare element of ``p``, which CuQML runs as read.
    """
    key = (name, n, reps, x_cols)
    if key not in _KERNELS:
        fn = f"qkan_{name}_n{n}_r{reps}_x{x_cols}"
        gates = _gates(name, n, reps, x_cols)
        lines = [f"def {fn}(p: list[float]):", f"    q = cudaq.qvector({n})"]
        for gate, qubits, column in gates:
            if gate in ("cx", "rzz"):  # CuQML fuses CNOT, RZ, CNOT into one RZZ
                cnot = "    x.ctrl(q[{}], q[{}])".format(*qubits)
                rz = f"    rz(p[{column}], q[{qubits[1]}])"
                lines += [cnot, rz, cnot] if gate == "rzz" else [cnot]
            elif column is None:
                lines.append(f"    {gate}(q[{qubits[0]}])")
            else:
                lines.append(f"    {gate}(p[{column}], q[{qubits[0]}])")
        source = "\n".join(lines) + "\n"
        # cudaq.kernel reads the source of the function it compiles.
        filename = f"<qkan.solver.cuqml {fn}>"
        linecache.cache[filename] = (
            len(source),
            None,
            source.splitlines(True),
            filename,
        )
        scope = {"cudaq": cudaq}
        exec(compile(source, filename, "exec"), scope)
        # CUDA-Q keeps the stack frames cudaq.kernel is called from, and with
        # them the locals of every caller: built here, a cached kernel would
        # hold the tensors of the forward that first asked for it. A worker
        # thread has no callers. A plain thread: an executor takes no work
        # once the main thread has returned.
        built: list = []
        worker = threading.Thread(target=lambda: built.append(cudaq.kernel(scope[fn])))
        worker.start()
        worker.join()
        (kernel,) = built  # empty if cudaq.kernel raised, which the thread printed
        # From the kernel's own n: CuQML answers a Z on a qubit the kernel
        # does not have instead of refusing it.
        z = sum((cudaq.spin.z(q) for q in range(1, n)), cudaq.spin.z(0))
        width = 1 + max(c for _, _, c in gates if c is not None)
        _KERNELS[key] = (kernel, (1.0 / n) * z, width)
    return _KERNELS[key]


def cuqml_solver(
    x: torch.Tensor,
    theta: torch.Tensor,
    preacts_weight: torch.Tensor,
    preacts_bias: torch.Tensor,
    reps: int,
    **kwargs,
) -> torch.Tensor:
    """
    CuQML solver: one ``cuqml.observe_batch`` call for the whole layer, with
    adjoint gradients to ``x``, ``theta`` and the pre-activations.

    The active CUDA-Q target has to be ``cuqml`` at the precision of
    ``dtype``; the solver never selects it. Nothing is moved to CUDA, no
    other precision or circuit is run in place of the one asked for, and
    there are no second derivatives.

    Args
    ----
        x : torch.Tensor
            shape: (batch_size, in_dim), on CUDA
        theta : torch.Tensor
            shape: (\\*group, reps + 1, p), on CUDA, with
            ``p = theta_width(ansatz, n_qubits)``; (\\*group, reps, 1) for ``"real"``
        preacts_weight : torch.Tensor
            shape: (\\*group, reps)
        preacts_bias : torch.Tensor
            shape: (\\*group, reps)
        reps : int
        ansatz : str
            options: "pz_encoding", "rpz_encoding", "real", "hea", "hea_exp",
            "strongly_entangling", "real_amplitudes", "ising", default: "pz_encoding"
        n_qubits : int
            Qubits of a multi-qubit ansatz, default: 1
        preacts_trainable : bool
            Only read for ``"pz_encoding"`` and ``"real"``, which encode ``x``
            itself when it is False, default: False
        fast_measure : bool
            Has to be False: the solver measures <Z>, default: False
        out_dim : int
            Output dimension, default: in_dim
        dtype : torch.dtype
            ``torch.complex64`` / ``torch.float32`` for the fp32 target,
            ``torch.complex128`` / ``torch.float64`` for the fp64 target,
            default: torch.complex64

    Returns
    -------
        torch.Tensor
            shape: (batch_size, out_dim, in_dim)
    """
    unknown = sorted(set(kwargs) - _KWARGS)
    if unknown:
        raise TypeError(f"solver='cuqml' takes no solver_kwargs, got {unknown}")
    ansatz = kwargs.get("ansatz", "pz_encoding")
    c_dtype = kwargs.get("dtype", torch.complex64)
    n = kwargs.get("n_qubits", 1)
    _check_cuqml(ansatz, c_dtype, reps)
    check_n_qubits("cuqml", ansatz, n)
    _check_fast_measure(kwargs.get("fast_measure", False))
    if not (x.is_cuda and theta.is_cuda):
        single = ansatz not in MULTI_QUBIT_ANSATZES
        raise ValueError(
            f"solver='cuqml' runs on CUDA only: x is on {x.device} and theta "
            f"on {theta.device}. Build the model with device='cuda' and give "
            "it CUDA inputs"
            + (", or use solver='exact' on the CPU." if single else ".")
        )
    cuqml, cudaq = _backend()
    _check_target(cudaq, c_dtype)

    name = _ALIASES.get(ansatz, ansatz)
    batch, in_dim = x.shape
    out_dim: int = kwargs.get("out_dim", in_dim)
    real = torch.float64 if c_dtype in _FP64 else torch.float32
    # hea_exp encodes 3**q * a, which float32 holds to 3**q * |a| * 6e-8 rad:
    # its angles are formed in float64.
    wide = torch.float64 if name == "hea_exp" else real
    x, theta = x.to(wide), theta.to(real)
    if theta.dim() != 4:
        theta = theta.unsqueeze(0)
    if theta.shape[1] != in_dim:
        theta = theta.repeat(out_dim, in_dim // theta.shape[1] + 1, 1, 1)[:, :in_dim]
    # A multi-qubit circuit always encodes w * x + b; pz and real with frozen
    # pre-activations encode x itself, as in the exact solver.
    encoded = name in MULTI_QUBIT_ANSATZES or kwargs.get("preacts_trainable", False)
    config = {"ansatz": ansatz, "out_dim": out_dim, "preacts_trainable": encoded}
    # Inside torch.autocast the einsum of the angles would run in bfloat16.
    with torch.autocast("cuda", enabled=False):
        angles = encoding_angles(
            x, preacts_weight.to(wide), preacts_bias.to(wide), config
        )
    x_cols = reps * n if name == "hea_exp" else reps
    if angles is None:
        angles, x_cols = x.reshape(batch, 1, in_dim, 1), 1
    elif name == "hea_exp":
        scale = (3 ** torch.arange(n, device=x.device)).to(wide)
        angles = (angles.unsqueeze(-1) * scale).flatten(-2)
        # fp32 states: the angle modulo 4 pi, the period of RZ. Not at fp64:
        # there a float64 4 pi costs the remainder 1e-10 rad at 13 qubits.
        if real != wide:
            angles = torch.remainder(angles, 4 * math.pi).to(real)
    # One row per circuit: its encoding angles, then its theta in C order.
    shape = (batch, out_dim, in_dim, -1)
    block = torch.cat([angles.expand(shape), theta.flatten(-2).expand(shape)], dim=-1)
    block = block.flatten(0, 2)
    kernel, observable, width = _kernel(cudaq, name, n, reps, x_cols)
    if block.shape[1] != width:  # CuQML ignores columns the kernel does not read
        raise RuntimeError(
            f"solver='cuqml': theta {tuple(theta.shape)} and the pre-activations "
            f"give {block.shape[1]} angles per circuit, and ansatz {ansatz!r} "
            f"with n_qubits={n} and reps={reps} reads {width}"
        )
    return cuqml.observe_batch(kernel, observable, block).reshape(
        batch, out_dim, in_dim
    )


class CuqmlSolver(QKANSolver):
    """CuQML batched state-vector solver (registered as ``"cuqml"``)."""

    name = "cuqml"

    def check(self, ansatz, c_dtype: torch.dtype, reps: int) -> None:
        _check_cuqml(ansatz, c_dtype, reps)
        if not _CUQML_AVAILABLE:
            raise ImportError(_NOT_INSTALLED)

    def __call__(
        self,
        x: torch.Tensor,
        theta: torch.Tensor,
        preacts_weight: torch.Tensor,
        preacts_bias: torch.Tensor,
        reps: int,
        **kwargs,
    ) -> torch.Tensor:
        return cuqml_solver(x, theta, preacts_weight, preacts_bias, reps, **kwargs)


register(CuqmlSolver())
