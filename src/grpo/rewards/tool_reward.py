"""Tool-compliance reward: rule-based check on emitted tool calls.

Three sub-checks over the parsed <tool_call> JSON, using the tool
registry as the ground-truth schema:

  +0.4  tool name exists in the registry
  +0.3  every required `inputs` key for that tool is provided
  +0.3  declared `outputs` paths are well-formed (PNG/SVG/TTF allowed,
        or the "TBG" deferred-resolution sentinel)

The sum lies in [0, 1] and is averaged over emitted tool_calls so a
batch of half-broken calls cannot dilute attention to the well-formed
ones.

An OPT-IN extension `ONEFONT_TOOL_EXPERT_BONUS=1` adds a bonus when the
agent's chosen tool overlaps with the expert `solution` field from the
training data. This is OFF by default.
"""

from __future__ import annotations

import json
import re
from typing import List, Optional

from ..tool_registry import TOOL_REGISTRY

_TOOL_CALL_PAT = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
_VALID_OUTPUT_EXT = {".png", ".jpg", ".jpeg", ".svg", ".ttf", ".otf"}


def _extract_tool_calls(content: str) -> List[dict]:
    """Return parsed tool-call dicts, dropping anything malformed."""
    answer_match = re.search(r"<answer>(.*?)</answer>", content, re.DOTALL)
    if not answer_match:
        return []
    calls = []
    for body in _TOOL_CALL_PAT.findall(answer_match.group(1)):
        try:
            obj = json.loads(body)
            if isinstance(obj, dict):
                calls.append(obj)
        except json.JSONDecodeError:
            continue
    return calls


def _check_one_call(call: dict) -> float:
    """Score a single tool call against the registry. Range [0, 1]."""
    score = 0.0
    name = call.get("tool")
    if name not in TOOL_REGISTRY:
        return 0.0
    score += 0.4
    spec = TOOL_REGISTRY[name]

    inputs = call.get("inputs", {}) or {}
    required = set(spec.required_inputs)
    if isinstance(inputs, dict) and required.issubset(inputs.keys()):
        score += 0.3

    outputs = call.get("outputs", {}) or {}
    if isinstance(outputs, dict) and outputs:
        # "TBG" is the deferred-resolution sentinel that the runtime
        # rewrites into a concrete UUID-suffixed path before dispatch.
        ok = all(
            isinstance(v, str) and (
                v == "TBG"
                or any(v.lower().endswith(ext) for ext in _VALID_OUTPUT_EXT)
            )
            for v in outputs.values()
        )
        if ok:
            score += 0.3

    return score


def _score_one(content: str, solution: Optional[str]) -> float:
    calls = _extract_tool_calls(content)
    if not calls:
        return 0.0

    base = sum(_check_one_call(c) for c in calls) / len(calls)
    base = min(base, 1.0)

    import os
    if solution and os.environ.get("ONEFONT_TOOL_EXPERT_BONUS") == "1":
        try:
            expert = json.loads(solution)
            expert_tools = (
                {expert.get("tool")} if isinstance(expert, dict)
                else {c.get("tool") for c in expert} if isinstance(expert, list)
                else set()
            )
            agent_tools = {c.get("tool") for c in calls}
            if expert_tools and expert_tools & agent_tools:
                base = min(1.0, base + 0.5 * len(expert_tools & agent_tools)
                           / len(expert_tools))
        except (json.JSONDecodeError, TypeError):
            pass

    return base


def tool_reward(completions, solution=None, **kwargs) -> List[float]:
    contents = [c[0]["content"] for c in completions]
    if solution is None:
        solution = [None] * len(contents)
    return [_score_one(c, s) for c, s in zip(contents, solution)]
