"""Reward registry for OneFont GRPO Stage-2 training.

Each entry is registered as an independent reward function; the GRPO
trainer multiplies each by its weight (DEFAULT_WEIGHTS, overridable via
yaml) and sums them before computing the group-relative advantage.

The registry shape matches what `trl.GRPOTrainer.reward_funcs` expects:
each callable returns a List[float] of length len(completions).
"""

from .think_reward import think_reward
from .tool_reward import tool_reward
from .style_reward import style_reward
from .visual_reward import visual_reward

reward_funcs_registry = {
    "think": think_reward,
    "tool": tool_reward,
    "style": style_reward,
    "visual": visual_reward,
}

# Default starting weights — make structural rewards (think/tool) dominate
# early training so the policy locks the schema before perceptual rewards
# (style/visual) take over. Override per-run via the yaml `reward_weights`.
DEFAULT_WEIGHTS = {
    "think": 1.0,
    "tool": 1.0,
    "style": 0.8,
    "visual": 0.5,
}

__all__ = ["reward_funcs_registry", "DEFAULT_WEIGHTS"]
