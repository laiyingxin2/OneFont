"""Structural reward: scores the well-formedness of the reasoning trace.

Scores the well-formedness of the agent's <think>/<answer> output. Two
strictness levels are exposed via env vars:

  ONEFONT_THINK_REWARD_MODE = binary  -- 1.0 iff all four sub-checks pass
                              4step   -- 0.25 per sub-check (DEFAULT)

  ONEFONT_FORMAT_STRICT     = fullmatch -- whole-string regex match
                              (default)   substring search

The four sub-checks:
  - outer <think>...</think><answer>...</answer> schema is intact
  - all four stage tags (<Planning>/<Generate>/<Verify>/<Refine>) appear
    in order inside <think>
  - <answer> contains at least one <tool_call>{...}</tool_call> block
  - every <tool_call> body is valid JSON with required keys

Binary mode produces sparse advantages early in training (most candidates
either pass or all-fail together) so 4step is the safer default; switch
to binary in late-stage ablations.
"""

from __future__ import annotations

import json
import os
import re
from datetime import datetime
from typing import List

from ..system_prompt import STAGE_TAGS

_OUTER_PAT = re.compile(
    r"<think>.*?</think>\s*<answer>.*?</answer>", re.DOTALL
)
_TOOL_CALL_PAT = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)


def _outer_schema_ok(content: str) -> bool:
    if os.environ.get("ONEFONT_FORMAT_STRICT") == "fullmatch":
        return _OUTER_PAT.fullmatch(content) is not None
    return _OUTER_PAT.search(content) is not None


def _stage_tags_ordered(content: str) -> bool:
    """All four stage tags exist inside <think>, in prescribed order."""
    think_match = re.search(r"<think>(.*?)</think>", content, re.DOTALL)
    if not think_match:
        return False
    inner = think_match.group(1)
    last_pos = -1
    for tag in STAGE_TAGS:
        idx = inner.find(tag)
        if idx <= last_pos:
            return False
        last_pos = idx
    return True


def _has_tool_call(content: str) -> bool:
    answer_match = re.search(r"<answer>(.*?)</answer>", content, re.DOTALL)
    if not answer_match:
        return False
    return _TOOL_CALL_PAT.search(answer_match.group(1)) is not None


def _tool_calls_parse(content: str) -> bool:
    answer_match = re.search(r"<answer>(.*?)</answer>", content, re.DOTALL)
    if not answer_match:
        return False
    bodies = _TOOL_CALL_PAT.findall(answer_match.group(1))
    if not bodies:
        return False
    for body in bodies:
        try:
            obj = json.loads(body)
        except json.JSONDecodeError:
            return False
        if not isinstance(obj, dict):
            return False
        if not {"tool", "inputs", "outputs"}.issubset(obj.keys()):
            return False
    return True


def _score_one(content: str) -> float:
    checks = (
        _outer_schema_ok(content),
        _stage_tags_ordered(content),
        _has_tool_call(content),
        _tool_calls_parse(content),
    )
    if os.environ.get("ONEFONT_THINK_REWARD_MODE", "4step") == "binary":
        return 1.0 if all(checks) else 0.0
    return 0.25 * sum(checks)


def think_reward(completions, **kwargs) -> List[float]:
    contents = [c[0]["content"] for c in completions]
    rewards = [_score_one(c) for c in contents]

    if os.getenv("DEBUG_MODE") == "true":
        log_path = os.getenv("LOG_PATH", "/tmp/onefont_think.log")
        with open(log_path, "a", encoding="utf-8") as f:
            ts = datetime.now().strftime("%d-%H-%M-%S")
            for c, r in zip(contents, rewards):
                f.write(f"[{ts}] r={r:.2f}  {c[:200]!r}\n")

    return rewards
