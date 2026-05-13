"""Style-alignment reward: style + content match on the rendered glyph image.

Combines:
  1. CLIP score against the user's style prompt (style similarity).
  2. EasyOCR readout against the target glyph string (content accuracy).

Aggregation strategy is configurable via ONEFONT_STYLE_AGG:
  - geom (DEFAULT)  R = sqrt(clip * ocr)   — either factor near zero
                                              collapses the total.
  - mean            R = 0.5*clip + 0.5*ocr — lenient; a saturated CLIP
                                              can hide bad OCR.
  - min             R = min(clip, ocr)    — strict bottleneck.

Geometric mean is the default because GRPO advantages need contrast
between high- and low-quality samples; arithmetic mean flattens the
signal when one axis saturates.

Computing this reward requires actually RUNNING the agent's emitted
tool calls through ToolRuntime to obtain an image — see
src/agent/runtime.py for the subprocess + cache contract.

Missing-dependency policy: if CLIP / EasyOCR / runtime fails, the
function returns a soft penalty (0.1 rather than 0.0) so the GRPO group
ranking signal survives even with broken samples.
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

# Lazy-loaded scorers — keep imports cheap during trainer construction.
_CLIP = None
_OCR = None
_RUNTIME = None


def _get_clip():
    global _CLIP
    if _CLIP is None:
        import clip
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model, preprocess = clip.load("ViT-B/32", device=device)
        _CLIP = (model, preprocess, device)
    return _CLIP


def _get_ocr():
    global _OCR
    if _OCR is None:
        import easyocr
        _OCR = easyocr.Reader(["en", "ch_sim", "ja", "ko"], gpu=True)
    return _OCR


def _get_runtime():
    global _RUNTIME
    if _RUNTIME is None:
        from ...agent.runtime import ToolRuntime
        _RUNTIME = ToolRuntime()
    return _RUNTIME


def _extract_calls_and_target(content: str, prompt_meta: dict):
    am = _ANSWER_PAT.search(content)
    if not am:
        return None, None
    calls = []
    for body in _TOOL_CALL_PAT.findall(am.group(1)):
        try:
            calls.append(json.loads(body))
        except json.JSONDecodeError:
            continue
    if not calls:
        return None, None
    target_text = prompt_meta.get("target_text") or prompt_meta.get("content")
    return calls, target_text


def _clip_score(img_path: str, prompt_text: str) -> float:
    """CLIP cosine mapped to [0, 1]. Returns 0.0 if CLIP not installed."""
    try:
        import torch
        from PIL import Image
        model, preprocess, device = _get_clip()
        import clip as _clip
        image = preprocess(Image.open(img_path).convert("RGB"))\
            .unsqueeze(0).to(device)
        text = _clip.tokenize([prompt_text]).to(device)
        with torch.no_grad():
            img_feat = model.encode_image(image)
            txt_feat = model.encode_text(text)
            img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)
            txt_feat = txt_feat / txt_feat.norm(dim=-1, keepdim=True)
            cos = (img_feat * txt_feat).sum(dim=-1).item()
        return (cos + 1.0) / 2.0
    except Exception as e:
        logger.warning(f"CLIP unavailable, skipping: {e}")
        return 0.0


def _ocr_accuracy(img_path: str, target_text: str) -> float:
    """Character-level recall of the target text in OCR output, [0, 1]."""
    try:
        reader = _get_ocr()
        result = reader.readtext(img_path, detail=0)
        recognised = "".join(result).lower().strip()
        target = target_text.lower().strip()
        if not target:
            return 0.0
        if len(recognised) == 0:
            return 0.0
        hits = sum(1 for ch in target if ch in recognised)
        return hits / len(target)
    except Exception as e:
        logger.warning(f"OCR failed for {img_path}: {e}")
        return 0.0


def _score_one(content: str, prompt_meta: dict) -> float:
    calls, target_text = _extract_calls_and_target(content, prompt_meta)
    if calls is None or not target_text:
        return 0.1

    runtime = _get_runtime()
    try:
        rendered_path = runtime.execute_calls(calls, prompt_meta=prompt_meta)
    except Exception as e:
        logger.warning(f"Runtime failed: {e}")
        return 0.1
    if not rendered_path or not os.path.exists(rendered_path):
        return 0.1

    clip_s = _clip_score(rendered_path, prompt_meta.get("style_prompt", target_text))
    ocr_s = _ocr_accuracy(rendered_path, target_text)
    clip_s = max(clip_s, 0.0)
    ocr_s = max(ocr_s, 0.0)

    agg = os.environ.get("ONEFONT_STYLE_AGG", "geom")
    if agg == "mean":
        return 0.5 * clip_s + 0.5 * ocr_s
    if agg == "min":
        return min(clip_s, ocr_s)
    import math
    return math.sqrt(clip_s * ocr_s)


def style_reward(completions, prompt_meta=None, **kwargs) -> List[float]:
    contents = [c[0]["content"] for c in completions]
    if prompt_meta is None:
        prompt_meta = [{} for _ in contents]
    return [_score_one(c, m) for c, m in zip(contents, prompt_meta)]
