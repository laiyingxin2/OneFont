"""Aesthetic reward: HPSv2 human-preference score on the rendered image.

Re-uses the cached render produced by the style-alignment reward when
both rewards run on the same generation — see ToolRuntime cache contract
in src/agent/runtime.py. Requires the style-alignment reward to be
listed BEFORE this one in the trainer's reward_funcs list so the cache
is populated first.

Missing-dependency policy is the same as the style-alignment reward:
returns a soft 0.1 on any failure so the group ranking signal survives.
"""

from __future__ import annotations

import json
import logging
import os
import re
from typing import List

logger = logging.getLogger(__name__)

_ANSWER_PAT = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
_TOOL_CALL_PAT = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)

_HPS = None
_RUNTIME = None


def _get_hps():
    global _HPS
    if _HPS is None:
        import hpsv2
        _HPS = hpsv2
    return _HPS


def _get_runtime():
    global _RUNTIME
    if _RUNTIME is None:
        from ...agent.runtime import ToolRuntime
        _RUNTIME = ToolRuntime()
    return _RUNTIME


def _render_or_cached(content: str, prompt_meta: dict):
    runtime = _get_runtime()
    cache_key = prompt_meta.get("cache_key")
    if cache_key and runtime.has_cached(cache_key):
        return runtime.get_cached(cache_key)

    am = _ANSWER_PAT.search(content)
    if not am:
        return None
    calls = []
    for body in _TOOL_CALL_PAT.findall(am.group(1)):
        try:
            calls.append(json.loads(body))
        except json.JSONDecodeError:
            continue
    if not calls:
        return None
    try:
        return runtime.execute_calls(calls, prompt_meta=prompt_meta)
    except Exception as e:
        logger.warning(f"Runtime failed in visual_reward: {e}")
        return None


def _score_one(content: str, prompt_meta: dict) -> float:
    img_path = _render_or_cached(content, prompt_meta)
    if not img_path or not os.path.exists(img_path):
        return 0.1

    try:
        hps = _get_hps()
        style_prompt = prompt_meta.get("style_prompt") \
            or prompt_meta.get("content", "")
        score = hps.score([img_path], style_prompt, hps_version="v2.1")[0]
        return float(max(0.0, min(score, 1.0)))
    except Exception as e:
        logger.warning(f"HPSv2 scoring failed: {e}")
        return 0.1


def visual_reward(completions, prompt_meta=None, **kwargs) -> List[float]:
    contents = [c[0]["content"] for c in completions]
    if prompt_meta is None:
        prompt_meta = [{} for _ in contents]
    return [_score_one(c, m) for c, m in zip(contents, prompt_meta)]
