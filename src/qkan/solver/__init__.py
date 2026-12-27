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
QKAN solver backends.

Each solver is implemented in its own module:
- exact: Pure PyTorch reference implementation
- flash: Triton fused kernels
- cute: CuTe DSL CUDA fused kernels
- cutile: cuTile (NVIDIA Tile Language) fused kernels
- flydsl: FlyDSL (AMD ROCm) fused kernels
- mlx: MLX (Apple silicon) fused Metal kernels
- cutn: cuQuantum tensor network contraction
- qml: PennyLane quantum circuits
- qiskit: IBM Quantum backends via Qiskit Runtime
- cudaq: NVIDIA CUDA-Q backends (GPU-accelerated simulation or QPU)
- cuqml: CuQML batched state vectors on CUDA-Q, with multi-qubit ansatzes
- te: the whole layer as one Fourier-feature GEMM (NVFP4/FP8 via Transformer Engine)
"""

from ._activation import make_base_activation
from ._base import QKANSolver, get_registry, get_solver, register
from .cudaq import cudaq_solver
from .cuqml import _CUQML_AVAILABLE, cuqml_solver
from .cute import _CUTE_AVAILABLE, cute_exact_solver
from .cutile import _CUTILE_AVAILABLE, cutile_flash_exact_solver
from .cutn import cutn_solver
from .exact import torch_exact_solver
from .flash import _FLASH_AVAILABLE, flash_exact_solver
from .flydsl import _FLYDSL_AVAILABLE, flydsl_exact_solver
from .layout import (
    DeviceProfile,
    best_subgraph,
    rank_qubits,
    score_layout,
    tile_disjoint,
)
from .mlx import _MLX_AVAILABLE, mlx_contracted_solver, mlx_exact_solver
from .packing import (
    PackedCircuit,
    interaction_of,
    kernel_interaction_of,
    pack_circuit,
)
from .qiskit import best_qubits, qiskit_solver
from .qml import qml_solver
from .te import fourier_layer

__all__ = [
    "_CUQML_AVAILABLE",
    "_CUTE_AVAILABLE",
    "_CUTILE_AVAILABLE",
    "_FLASH_AVAILABLE",
    "_FLYDSL_AVAILABLE",
    "_MLX_AVAILABLE",
    "DeviceProfile",
    "PackedCircuit",
    "QKANSolver",
    "best_qubits",
    "best_subgraph",
    "cudaq_solver",
    "cuqml_solver",
    "cute_exact_solver",
    "cutile_flash_exact_solver",
    "cutn_solver",
    "flash_exact_solver",
    "flydsl_exact_solver",
    "fourier_layer",
    "get_registry",
    "get_solver",
    "interaction_of",
    "kernel_interaction_of",
    "make_base_activation",
    "mlx_contracted_solver",
    "mlx_exact_solver",
    "pack_circuit",
    "qiskit_solver",
    "qml_solver",
    "rank_qubits",
    "register",
    "score_layout",
    "tile_disjoint",
    "torch_exact_solver",
]
