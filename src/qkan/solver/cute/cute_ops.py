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
CuTe DSL CUDA kernels for QKAN quantum circuit simulation.

Uses CUTLASS CuTe tensor abstractions, __sincosf intrinsics, shared-memory
trig caching, and warp-shuffle reductions.

Loading strategy (flash-attention pattern):
  1. Try importing the pre-built extension ``qkan._C`` (compiled by setup.py)
  2. Fall back to JIT compilation via ``torch.utils.cpp_extension.load()``
  3. If neither works, ``_CUTE_KERNELS_AVAILABLE`` stays False

Build the extension with::

    CUTLASS_PATH=/path/to/cutlass pip install -e .[cute]
"""

from __future__ import annotations

import os
import pathlib

import torch

from .._utils import check_c_dtype

# ---------------------------------------------------------------------------
# Extension loading: pre-built → JIT fallback
# ---------------------------------------------------------------------------

_ext = None
_CUTE_KERNELS_AVAILABLE = False


def _find_cutlass_include() -> str | None:
    """Locate CUTLASS include/ directory."""
    # Project root: src/qkan/solver/cute/cute_ops.py → parents[4] = project root
    project_root = pathlib.Path(__file__).resolve().parents[4]
    candidates = [
        os.environ.get("CUTLASS_PATH", ""),
        str(project_root.parent / "cutlass"),  # sibling checkout
        str(project_root / ".cutlass"),  # auto-downloaded by setup.py
        "/usr/local/cutlass",
        os.path.expanduser("~/cutlass"),
    ]
    for base in candidates:
        inc = os.path.join(base, "include")
        if os.path.isfile(os.path.join(inc, "cute", "tensor.hpp")):
            return inc
    return None


def _load_prebuilt():
    """Try importing the extension compiled by setup.py."""
    global _ext, _CUTE_KERNELS_AVAILABLE
    try:
        import qkan._C as _prebuilt  # type: ignore[import-not-found]

        _ext = _prebuilt
        _CUTE_KERNELS_AVAILABLE = True
        return _ext
    except ImportError:
        return None


def _load_jit():
    """Fall back to JIT compilation (requires CUTLASS headers at runtime)."""
    global _ext, _CUTE_KERNELS_AVAILABLE

    cutlass_inc = _find_cutlass_include()
    if cutlass_inc is None:
        raise ImportError(
            "CuTe extension not pre-built and CUTLASS headers not found.\n"
            "Either:\n"
            "  CUTLASS_PATH=/path/to/cutlass pip install -e .[cute]\n"
            "or:\n"
            "  export CUTLASS_PATH=/path/to/cutlass  (for JIT fallback)"
        )

    from torch.utils.cpp_extension import load

    # The .cu sources ship inside the package (src/qkan/csrc, included in
    # wheels via package-data), so the JIT rebuild works from installed
    # packages as well as source checkouts.
    csrc_dir = pathlib.Path(__file__).resolve().parents[2] / "csrc"
    sources = [
        str(csrc_dir / "cute_kernels.cu"),
        str(csrc_dir / "cute_activations.cu"),
        str(csrc_dir / "cute_linear.cu"),
    ]
    _ext = load(
        name="qkan_cute_ops",
        sources=sources,
        extra_include_paths=[cutlass_inc],
        extra_cflags=["-O3", "-std=c++17"],
        extra_cuda_cflags=[
            "-O3",
            "-std=c++17",
            "--expt-relaxed-constexpr",
            "--expt-extended-lambda",
            "--use_fast_math",
            "-lineinfo",
        ],
        verbose=False,
    )
    _CUTE_KERNELS_AVAILABLE = True
    return _ext


_INCOMPATIBLE_IMAGE_MARKERS = (
    "no kernel image is available",
    "invalid device function",
)


def _supports_current_device(ext) -> bool:
    """Whether the extension has a kernel image usable on the current GPU.

    A prebuilt wheel carries SASS for the architectures it was compiled
    for plus PTX for the newest; the driver JIT-compiles the PTX on newer
    GPUs, but a wheel built only for a *newer* architecture than the
    local GPU (e.g. an sm_120 build on an A100), or one whose PTX cannot
    be JIT-compiled, fails at first launch. The embedded images cannot be
    enumerated reliably (fatbin sections are compressed), so probe with a
    one-element kernel launch and catch exactly that failure here rather
    than mid-training.
    """
    if not torch.cuda.is_available():
        return True
    try:
        ext.activation_forward(torch.zeros(1, device="cuda"), 3)  # relu
        return True
    except RuntimeError as error:
        message = str(error).lower()
        if any(marker in message for marker in _INCOMPATIBLE_IMAGE_MARKERS):
            return False
        return True  # some other runtime issue — not an architecture mismatch
    except Exception:
        return True


def _get_ext():
    global _ext, _CUTE_KERNELS_AVAILABLE
    if _ext is not None:
        return _ext
    # Try pre-built first (instant), then JIT (slow first time)
    prebuilt = _load_prebuilt()
    if prebuilt is not None:
        if _supports_current_device(prebuilt):
            return prebuilt
        # _get_ext() is resolved lazily, on the first forward/backward, so a
        # JIT rebuild here would stall a training step for minutes from
        # inside autograd. Fail with the reinstall command instead.
        capability = torch.cuda.get_device_capability()
        # _load_prebuilt() cached the module in _ext on its way here; leaving
        # it set would make a retry return the rejected extension straight from
        # cache at the top of this function, skipping the probe entirely.
        _ext = None
        _CUTE_KERNELS_AVAILABLE = False
        # ImportError is this module's convention for "no CuTe kernels", and
        # what the solver-selection guards in cute.py already catch.
        raise ImportError(
            "qkan._C was built without kernels for this GPU (compute "
            f"capability {capability[0]}.{capability[1]}). Reinstall for the "
            f"local architecture with QKAN_CUDA_ARCHS={capability[0]}{capability[1]} "
            "QKAN_FORCE_BUILD=TRUE pip install --no-build-isolation -e .[cute], "
            "or select a different solver."
        )
    _ext = _load_jit()
    return _ext


# ---------------------------------------------------------------------------
# Eagerly check availability (don't compile, just probe)
# ---------------------------------------------------------------------------

try:
    import qkan._C  # type: ignore[import-not-found]  # noqa: F401

    _CUTE_KERNELS_AVAILABLE = True
except ImportError:
    try:
        if _find_cutlass_include() is not None:
            _CUTE_KERNELS_AVAILABLE = True  # headers found → JIT will work
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Python wrappers matching the fused_ops.py interface
# ---------------------------------------------------------------------------


_SUPPORTED_C_DTYPES = (
    torch.complex64,
    torch.float32,
    torch.bfloat16,
    torch.float8_e4m3fn,
)


def _check_c_dtype(c_dtype: torch.dtype) -> None:
    """Raise ``ValueError`` for a c_dtype the CuTe kernels have no path for."""
    check_c_dtype(
        "cute",
        c_dtype,
        _SUPPORTED_C_DTYPES,
        "torch.complex64 / torch.float32, torch.bfloat16 and torch.float8_e4m3fn",
    )


def _state_bits(c_dtype: torch.dtype) -> int:
    """Map c_dtype to state checkpoint precision bits (32=f32, 16=bf16, 8=nvfp8)."""
    _check_c_dtype(c_dtype)
    if c_dtype == torch.float8_e4m3fn:
        return 8
    if c_dtype == torch.bfloat16:
        return 16
    return 32


def _use_bf16(c_dtype: torch.dtype) -> bool:
    """Whether to use bf16 I/O for forward kernels (halves memory bandwidth)."""
    _check_c_dtype(c_dtype)
    return c_dtype in (torch.bfloat16, torch.float8_e4m3fn)


def _resolve_io_dtype(c_dtype: torch.dtype) -> torch.dtype:
    """Map QKAN compute dtype to I/O dtype for CuTe kernels.

    complex64 → float32 (QKAN uses complex to mean 'full precision float')
    float8_e4m3fn → bfloat16 (bf16 I/O with fp8 checkpoints)
    """
    _check_c_dtype(c_dtype)
    if c_dtype in (torch.complex64, torch.float32):
        return torch.float32
    return torch.bfloat16


def cute_pz_forward(
    x: torch.Tensor,
    theta: torch.Tensor,
    preacts_w: torch.Tensor,
    preacts_b: torch.Tensor,
    preacts_trainable: bool,
    fast_measure: bool = True,
    c_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """CuTe PZ-encoding forward.  Returns (batch, out_dim, in_dim)."""
    ext = _get_ext()
    bf16 = _use_bf16(c_dtype)
    return ext.pz_forward(
        x, theta, preacts_w, preacts_b, preacts_trainable, fast_measure, bf16
    )


def cute_pz_backward(
    x: torch.Tensor,
    theta: torch.Tensor,
    preacts_w: torch.Tensor,
    preacts_b: torch.Tensor,
    grad_output: torch.Tensor,
    preacts_trainable: bool,
    fast_measure: bool = True,
    c_dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    ext = _get_ext()
    io_dtype = _resolve_io_dtype(c_dtype)
    results = ext.pz_backward(
        x.to(io_dtype).contiguous(),
        theta.to(io_dtype).contiguous(),
        preacts_w.to(io_dtype).contiguous() if preacts_trainable else preacts_w,
        preacts_b.to(io_dtype).contiguous() if preacts_trainable else preacts_b,
        grad_output.contiguous(),
        preacts_trainable,
        fast_measure,
        _state_bits(c_dtype),
    )
    return tuple(results)


def cute_rpz_forward(
    x: torch.Tensor,
    theta: torch.Tensor,
    preacts_w: torch.Tensor,
    preacts_b: torch.Tensor,
    fast_measure: bool = True,
    c_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    ext = _get_ext()
    bf16 = _use_bf16(c_dtype)
    return ext.rpz_forward(
        x.contiguous(),
        theta.contiguous(),
        preacts_w.contiguous(),
        preacts_b.contiguous(),
        fast_measure,
        bf16,
    )


def cute_rpz_backward(
    x: torch.Tensor,
    theta: torch.Tensor,
    preacts_w: torch.Tensor,
    preacts_b: torch.Tensor,
    grad_output: torch.Tensor,
    fast_measure: bool = True,
    c_dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    ext = _get_ext()
    io_dtype = _resolve_io_dtype(c_dtype)
    results = ext.rpz_backward(
        x.to(io_dtype).contiguous(),
        theta.to(io_dtype).contiguous(),
        preacts_w.to(io_dtype).contiguous(),
        preacts_b.to(io_dtype).contiguous(),
        grad_output.contiguous(),
        fast_measure,
        _state_bits(c_dtype),
    )
    return tuple(results)


def cute_real_forward(
    x: torch.Tensor,
    theta: torch.Tensor,
    preacts_w: torch.Tensor,
    preacts_b: torch.Tensor,
    preacts_trainable: bool,
    fast_measure: bool = True,
    c_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    ext = _get_ext()
    compute_bf16 = (
        c_dtype in (torch.bfloat16, torch.float8_e4m3fn)
        or _resolve_io_dtype(c_dtype) == torch.bfloat16
    )
    bf16 = _use_bf16(c_dtype)
    return ext.real_forward(
        x.contiguous(),
        theta.contiguous(),
        preacts_w.contiguous(),
        preacts_b.contiguous(),
        preacts_trainable,
        fast_measure,
        compute_bf16,
        bf16,
    )


def cute_real_backward(
    x: torch.Tensor,
    theta: torch.Tensor,
    preacts_w: torch.Tensor,
    preacts_b: torch.Tensor,
    grad_output: torch.Tensor,
    preacts_trainable: bool,
    fast_measure: bool = True,
    c_dtype: torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    ext = _get_ext()
    compute_bf16 = (
        c_dtype in (torch.bfloat16, torch.float8_e4m3fn)
        or _resolve_io_dtype(c_dtype) == torch.bfloat16
    )
    io_dtype = _resolve_io_dtype(c_dtype)
    results = ext.real_backward(
        x.to(io_dtype).contiguous(),
        theta.to(io_dtype).contiguous(),
        preacts_w.to(io_dtype).contiguous(),
        preacts_b.to(io_dtype).contiguous(),
        grad_output.contiguous(),
        preacts_trainable,
        fast_measure,
        compute_bf16,
        _state_bits(c_dtype),
    )
    return tuple(results)


_SECOND_ORDER_KERNELS = {
    "pz_encoding": "pz_second_order",
    "pz": "pz_second_order",
    "rpz_encoding": "rpz_second_order",
    "rpz": "rpz_second_order",
    "real": "real_second_order",
}


def _second_order_kernel(name: str):
    """The second-order kernel ``name`` of the extension. One built before
    these kernels has none of them."""
    kernel = getattr(_get_ext(), name, None)
    if kernel is None:
        raise RuntimeError(
            "this build of the CuTe extension (qkan._C) has no second-order "
            "kernels, so the gradients of the cute solver and of CuTeActivation "
            "cannot be differentiated; rebuild it with QKAN_FORCE_BUILD=TRUE pip "
            "install --no-build-isolation -e .[cute]"
        )
    return kernel


def cute_second_order(
    ansatz: str,
    x: torch.Tensor,
    theta: torch.Tensor,
    preacts_w: torch.Tensor,
    preacts_b: torch.Tensor,
    grad_output: torch.Tensor,
    v_x: torch.Tensor | None,
    v_theta: torch.Tensor | None,
    v_pw: torch.Tensor | None,
    v_pb: torch.Tensor | None,
    preacts_trainable: bool,
    fast_measure: bool = True,
    c_dtype: torch.dtype = torch.float32,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor,
]:
    """The backward of ``cute_{pz,rpz,real}_backward``.

    ``v_x``, ``v_theta``, ``v_pw`` and ``v_pb`` are the cotangents of the four
    gradients those return (None is zero). Returns the cotangents of ``x``,
    ``theta``, ``preacts_w``, ``preacts_b`` and ``grad_output``, in float32;
    those of the pre-activations are None where their gradients are.

    The kernel computes in float32 at the inputs the backward kernels see
    (rounded to bf16 for a bf16 or fp8 ``c_dtype``) and stores no states.
    """
    io_dtype = _resolve_io_dtype(c_dtype)
    kernel = _second_order_kernel(_SECOND_ORDER_KERNELS[ansatz])

    def cotangent(v, primal):
        return torch.zeros_like(primal, dtype=torch.float32) if v is None else v

    if preacts_trainable or ansatz in ("rpz_encoding", "rpz"):
        preacts_w = preacts_w.to(io_dtype)
        preacts_b = preacts_b.to(io_dtype)
        v_pw = cotangent(v_pw, preacts_w)
        v_pb = cotangent(v_pb, preacts_b)
    else:
        # The kernel reads neither the pre-activations nor their cotangents:
        # any tensor stands in.
        v_pw, v_pb = preacts_w, preacts_b
    results = kernel(
        x.to(io_dtype),
        theta.to(io_dtype),
        preacts_w,
        preacts_b,
        grad_output,
        cotangent(v_x, x),
        cotangent(v_theta, theta),
        v_pw,
        v_pb,
        preacts_trainable,
        fast_measure,
    )
    return tuple(results)


# ---------------------------------------------------------------------------
# Pointwise activation kernels (used by QKANLayer's base path)
# ---------------------------------------------------------------------------

# Must match the ActKind enum in src/qkan/csrc/cute_activations.cu.
_ACTIVATION_KIND_MAP: dict[str, int] = {
    "silu": 0,
    "gelu_exact": 1,
    "gelu_tanh": 2,
    "relu": 3,
    "tanh": 4,
    "sigmoid": 5,
}


def _activation_kind_int(kind: str) -> int:
    try:
        return _ACTIVATION_KIND_MAP[kind]
    except KeyError as exc:
        raise ValueError(
            f"Unknown CuTe activation kind '{kind}'. "
            f"Supported: {sorted(_ACTIVATION_KIND_MAP)}"
        ) from exc


def cute_activation_forward(
    x: torch.Tensor,
    kind: str,
    c_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """CuTe pointwise activation forward.

    Args:
        x: input tensor (CUDA, contiguous-ish; will be made contiguous if not).
            Computed in-kernel as f32; I/O in f32 or bf16 depending on ``x.dtype``.
        kind: one of ``"silu"``, ``"gelu_exact"``, ``"gelu_tanh"``, ``"relu"``,
            ``"tanh"``, ``"sigmoid"``.
        c_dtype: compute dtype hint (kept for parity with the rest of cute_ops;
            unused — the kernel always computes in f32 and matches I/O dtype to
            ``x.dtype``).

    Returns:
        Tensor with the same shape and dtype as ``x``.
    """
    del c_dtype  # accepted for API parity; kernel computes in f32 internally
    ext = _get_ext()
    return ext.activation_forward(x, _activation_kind_int(kind))


def cute_activation_backward(
    grad_y: torch.Tensor,
    x: torch.Tensor,
    kind: str,
    c_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """CuTe pointwise activation backward (returns grad_x).

    Args:
        grad_y: upstream gradient with the same shape/dtype as ``x``.
        x: forward input.
        kind: see :func:`cute_activation_forward`.
        c_dtype: compute dtype hint (unused, see :func:`cute_activation_forward`).
    """
    del c_dtype
    ext = _get_ext()
    return ext.activation_backward(grad_y, x, _activation_kind_int(kind))


def cute_activation_backward2(
    v: torch.Tensor,
    grad_y: torch.Tensor,
    x: torch.Tensor,
    kind: str,
) -> torch.Tensor:
    """CuTe pointwise activation second-order backward.

    Returns ``v * grad_y * act''(x)``, the cotangent of ``x`` for the
    cotangent ``v`` of :func:`cute_activation_backward`'s result.

    Args:
        v: cotangent of the gradient, same shape/dtype as ``x``.
        grad_y: upstream gradient the gradient was computed from.
        x: forward input.
        kind: see :func:`cute_activation_forward`.
    """
    kernel = _second_order_kernel("activation_backward2")
    return kernel(v, grad_y, x, _activation_kind_int(kind))


# ---------------------------------------------------------------------------
# Fused HQKAN module: Linear → QKAN → Linear with minimal dispatch overhead
# ---------------------------------------------------------------------------


class FusedHQKAN(torch.nn.Module):
    """Fused Linear→QKAN→Linear as used in HQKANsformer MLP blocks.

    Convenience wrapper replacing ``nn.Sequential(Linear(d, els), QKAN(...), Linear(els, d))``
    with named sub-modules for easier parameter access and serialization.

    Usage::

        block = FusedHQKAN(768, 10, reps=1)
    """

    def __init__(
        self,
        in_features: int,
        qkan_width: int,
        reps: int = 1,
        solver: str = "cute",
        ansatz: str = "pz_encoding",
        c_dtype: torch.dtype = torch.bfloat16,
        p_dtype: torch.dtype = torch.bfloat16,
        device: str = "cuda",
    ):
        super().__init__()
        from qkan import QKAN

        self.down = torch.nn.Linear(
            in_features, qkan_width, device=device, dtype=p_dtype
        )
        self.qkan = QKAN(
            width=[qkan_width, qkan_width],
            reps=reps,
            ba_trainable=True,
            device=device,
            solver=solver,  # type: ignore[arg-type]
            ansatz=ansatz,
            c_dtype=c_dtype,
            p_dtype=p_dtype,
        )
        self.up = torch.nn.Linear(qkan_width, in_features, device=device, dtype=p_dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.up(self.qkan(self.down(x)))
