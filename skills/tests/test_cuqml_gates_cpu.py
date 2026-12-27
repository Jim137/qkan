"""The gate list of qkan.solver.cuqml._gates is the circuit of the solver
guide: applied by the dense simulator of test_cuqml_solver.py, on the CPU.
Needs neither cuqml nor CUDA-Q nor CUDA."""

import pytest
import torch
from test_cuqml_solver import (
    MULTI,
    _cnot,
    _h,
    _rx,
    _ry,
    _rz,
    _rzz,
    close,
    cpu_rows,
    measured,
    ref_rows,
    zero_state,
)

from qkan.solver.cuqml import _gates

APPLY = {"h": _h, "cx": _cnot, "rzz": _rzz, "rx": _rx, "ry": _ry, "rz": _rz}


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5])
@pytest.mark.parametrize("ansatz", MULTI)
def test_the_gate_list_is_the_circuit_of_the_guide(ansatz, n):
    for reps in (1, 2, 3):
        x, theta, w, b = cpu_rows(ansatz, n, reps)
        angles = w * x[:, None] + b
        if ansatz == "hea_exp":
            angles = (angles[:, :, None] * 3.0 ** torch.arange(n)).flatten(1)
        block = torch.cat([angles, theta.flatten(1)], dim=1)
        gates = _gates(ansatz, n, reps, angles.shape[1])
        assert 1 + max(c for _, _, c in gates if c is not None) == block.shape[1]
        psi = zero_state(len(x), n)
        for gate, qubits, column in gates:
            angle = () if column is None else (block[:, column],)
            psi = APPLY[gate](psi, *qubits, *angle)
        want = ref_rows(ansatz, n, reps, x, theta, w, b)
        close(measured(psi, n), want, 1e-12, f"reps={reps}")
