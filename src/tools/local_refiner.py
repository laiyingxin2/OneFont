"""Per-glyph correction tool invoked by the planner's local-refine step.

Strategy:
  1. Re-render the failing glyphs in isolation (try AnyText, then a
     TTF baseline as fallback).
  2. Locate their bounding boxes on the base composite via EasyOCR.
  3. Alpha-blend the freshly-rendered glyphs onto the base image at
     those boxes — touching only the failing-glyph pixels.

The "isolate -> regenerate -> composite" pattern keeps the rest of the
canvas unchanged, which is what makes this a *local* refine.
"""

from __future__ import annotations

import logging
import os
import sys

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


def _detect_glyph_boxes(base_image_path: str, glyphs):
    """Return {glyph_char: (x, y, w, h)} or {} if OCR can't locate them."""
    try:
        import easyocr
        # Lazy + reuse: avoid loading the OCR model multiple times per
        # batch. Local-process global cache.
        global _OCR_READER
        try:
            reader = _OCR_READER  # noqa: F823
        except NameError:
            import torch
            gpu = torch.cuda.is_available()
            _OCR_READER = easyocr.Reader(
                ["en", "ch_sim", "ja", "ko"], gpu=gpu
            )
            reader = _OCR_READER
        results = reader.readtext(base_image_path)
    except Exception as e:
        logger.warning(f"OCR detection in refiner failed: {e}")
        return {}

    boxes = {}
    for bbox, text, conf in results:
        xs = [p[0] for p in bbox]
        ys = [p[1] for p in bbox]
        x, y = min(xs), min(ys)
        w, h = max(xs) - x, max(ys) - y
        for ch in glyphs:
            if ch in text and ch not in boxes:
                ch_idx = text.index(ch)
                ch_w = w / max(len(text), 1)
                boxes[ch] = (int(x + ch_idx * ch_w), int(y),
                             int(ch_w), int(h))
    return boxes


def _rerender_glyph(ch: str, style_prompt: str, out_path: str) -> bool:
    """Render a single glyph. Tries AnyText first, then the TTF baseline.

    The baseline path is the only one guaranteed to work when no
    upstream model is installed — important for the Gradio demo.
    """
    inputs = {"text": ch, "style_prompt": style_prompt, "seed": 1337}
    outputs = {"image": out_path}
    try:
        from anytext import run as anytext_run
        if anytext_run(inputs, outputs, {}) == 0:
            return True
    except Exception as e:
        logger.debug(f"AnyText re-render failed for {ch!r}: {e}")
    try:
        from _baseline import baseline_run
        return baseline_run(inputs, outputs, {}, tool_name="local_refiner") == 0
    except Exception as e:
        logger.warning(f"Baseline re-render failed for {ch!r}: {e}")
        return False


def run(inputs, outputs, prompt_meta):
    base_image_path = inputs["base_image"]
    glyphs_str = inputs.get("glyph_index", "")
    issue = inputs.get("issue", "")
    failing_glyphs = [g.strip() for g in glyphs_str.split(",") if g.strip()]

    base = Image.open(base_image_path).convert("RGBA")
    boxes = _detect_glyph_boxes(base_image_path, failing_glyphs)
    style_prompt = prompt_meta.get("style_prompt", "")

    composed = base.copy()
    workdir = os.path.dirname(outputs["refined_image"])
    os.makedirs(workdir, exist_ok=True)

    for ch in failing_glyphs:
        if ch not in boxes:
            logger.info(f"Glyph {ch!r} not localised on base; skipping.")
            continue
        x, y, w, h = boxes[ch]
        glyph_path = os.path.join(workdir, f"refine_{ord(ch)}.png")
        ok = _rerender_glyph(ch, style_prompt, glyph_path)
        if not ok:
            continue
        try:
            patch = Image.open(glyph_path).convert("RGBA").resize((w, h))
        except Exception:
            continue
        composed.paste(patch, (x, y), patch)
        logger.info(f"Composited refined {ch!r} at {(x, y, w, h)}")

    composed.convert("RGB").save(outputs["refined_image"])
    return 0


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from base import tool_main
    tool_main(run)
