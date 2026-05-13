"""Deprecated compatibility shim.

Use the raw reward_funcs_registry + GRPOConfig.reward_weights pattern
from src/grpo/trainer.py instead. This module is kept so external scripts
that imported `build_weighted_registry` don't break.
"""

from __future__ import annotations

import warnings
from typing import Callable, Dict

from . import reward_funcs_registry, DEFAULT_WEIGHTS


def _make_weighted(name: str, weight: float) -> Callable:
    base_fn = reward_funcs_registry[name]

    def _weighted(*args, **kwargs):
        raw = base_fn(*args, **kwargs)
        return [r * weight for r in raw]

    _weighted.__name__ = f"{name}_x{weight}"
    return _weighted


def build_weighted_registry(
    weights: Dict[str, float] | None = None,
) -> Dict[str, Callable]:
    warnings.warn(
        "build_weighted_registry is deprecated; use the raw "
        "reward_funcs_registry + GRPOConfig.reward_weights instead.",
        DeprecationWarning, stacklevel=2,
    )
    w = dict(DEFAULT_WEIGHTS)
    if weights:
        w.update(weights)
    return {f"{name}_weighted": _make_weighted(name, w[name]) for name in w}
