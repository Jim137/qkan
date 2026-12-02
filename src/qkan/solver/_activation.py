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

"""Resolve a string base-activation kind to a backend-matched ``nn.Module``.

When QKANLayer's ``base_activation`` is a string (e.g. ``"silu"``), this
helper picks the activation kernel matching the chosen ``solver``:

  cute   -> qkan.solver.cute_activation.CuTeActivation
  flash  -> qkan.solver.triton_activation.TritonActivation
  te     -> torch.nn equivalent, marked for its feature kernel to fuse
  cutile -> qkan.solver.cutile_activation.CuTileActivation
  flydsl -> qkan.solver.flydsl.flydsl_activation.FlyDSLActivation
  other  -> torch.nn equivalent (SiLU, GELU, ReLU, Tanh, Sigmoid)

A backend that isn't installed raises its own ImportError here, when the
layer is built or switched (set_solver); the torch.nn equivalent is never
substituted for it.
"""

from __future__ import annotations

from typing import Any, Callable

from torch import nn

# Canonical kinds — what the backend kernels actually implement.
_CANONICAL_KINDS = {"silu", "gelu_exact", "gelu_tanh", "relu", "tanh", "sigmoid"}

# Aliases the user may pass.  ``"gelu"`` defaults to the EXACT (erf-based)
# variant, matching ``torch.nn.functional.gelu(approximate="none")``.
_KIND_ALIASES = {
    "swish": "silu",
    "gelu": "gelu_exact",
}

_TORCH_ACTIVATIONS: dict[str, Callable[[], nn.Module]] = {
    "silu": nn.SiLU,
    "gelu_exact": lambda: nn.GELU(approximate="none"),
    "gelu_tanh": lambda: nn.GELU(approximate="tanh"),
    "relu": nn.ReLU,
    "tanh": nn.Tanh,
    "sigmoid": nn.Sigmoid,
}


def _normalize_kind(kind: str) -> str:
    k = kind.lower()
    k = _KIND_ALIASES.get(k, k)
    if k not in _CANONICAL_KINDS:
        raise ValueError(
            f"Unknown activation kind {kind!r}. "
            f"Supported: {sorted(_CANONICAL_KINDS | _KIND_ALIASES.keys())}"
        )
    return k


# Set on a module that make_base_activation built from a name.
_KIND_ATTR = "_qkan_kind"


def make_base_activation(kind: str, solver: object) -> nn.Module:
    """Return an nn.Module computing the named activation, matched to the solver."""
    k = _normalize_kind(kind)

    act: nn.Module
    if solver == "cute":
        from .cute.cute_activation import CuTeActivation

        act = CuTeActivation(k)
    elif solver == "flash":
        from .flash.triton_activation import TritonActivation

        act = TritonActivation(k)
    elif solver == "cutile":
        from .cutile.cutile_activation import CuTileActivation

        act = CuTileActivation(k)
    elif solver == "flydsl":
        from .flydsl.flydsl_activation import FlyDSLActivation

        act = FlyDSLActivation(k)
    else:
        act = _TORCH_ACTIVATIONS[k]()
        if solver == "te":
            # On CUDA the feature kernel computes it; everywhere else the module does.
            act._te_kind = k  # type: ignore[assignment]
    setattr(act, _KIND_ATTR, k)
    return act


def rematch_base_activation(activation: Any, solver: object) -> Any:
    """``activation`` rebuilt for ``solver`` if make_base_activation built it
    from a name; a module or function the user passed in is returned as is."""
    kind = getattr(activation, _KIND_ATTR, None)
    if kind is None:
        return activation
    return make_base_activation(kind, solver).train(activation.training)
