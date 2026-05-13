"""Shared TTF baseline used by every tool wrapper as a graceful fallback.

OneFont integrates many external font-generation models. Setting them
all up in one environment is prohibitive (different CUDA versions,
different checkpoints, different conda envs). For demo purposes we want
every tool to produce *some* output so the planner / verifier /
backtracking loop can be exercised end-to-end even without the upstream
model installed.

Baseline pipeline:
  1. Pick a TTF that supports the requested characters (search roots
     are configurable via ONEFONT_FONT_BUNDLE).
  2. Use PIL.ImageDraw to write the text at a sensible size.
  3. Apply lightweight style hints parsed from `style_prompt`:
       bold / italic        -> faux style flag
       big / small          -> font-size delta
       <#hexcolor>          -> stroke colour
       cartoon / playful    -> rounded thickening
       handwriting          -> mild rotation perturbation per glyph

This baseline is intentionally NOT competitive with the real tools.
It's a sanity backstop so the verifier always has *something* to score;
in real training every wrapper should call its upstream model
and only fall through to baseline on exception.
"""

from __future__ import annotations

import logging
import os
import random
from typing import List, Optional, Tuple

from PIL import Image, ImageDraw, ImageFont

logger = logging.getLogger(__name__)

# Where to look for bundled TTFs. We search several roots so the demo
# can find SOMETHING on any reasonable Linux/macOS workstation, and we
# ALSO opportunistically pull from matplotlib's bundled DejaVu set
# (which ships with the python env and covers Latin/Greek/Cyrillic).
_FDR = os.environ.get("FONTDIFFUSER_REPO", "")
_FONT_SEARCH_ROOTS = [
    os.environ.get("ONEFONT_FONT_BUNDLE", ""),
    os.path.join(_FDR, "ttf") if _FDR else "",
    "/usr/share/fonts",                  # most-general Linux root
    "/usr/share/fonts/truetype/noto",
    "/usr/share/fonts/truetype/dejavu",
    "/usr/share/fonts/google-droid",     # Droid Sans Fallback covers CJK
    "/System/Library/Fonts",             # macOS
    "/Library/Fonts",
]
try:
    # matplotlib bundles DejaVuSans + STIX as part of its `mpl-data/fonts/ttf`
    # directory. Pulling it in guarantees Latin coverage in any conda env
    # that has matplotlib installed.
    import matplotlib  # type: ignore
    _MPL_FONT_DIR = os.path.join(
        os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf"
    )
    if os.path.isdir(_MPL_FONT_DIR):
        _FONT_SEARCH_ROOTS.append(_MPL_FONT_DIR)
except Exception:
    pass


def _font_supports_char(font_path: str, char: str) -> bool:
    try:
        from fontTools.ttLib import TTFont
        tt = TTFont(font_path, lazy=True)
        cmap = tt["cmap"]
        return any(ord(char) in subtable.cmap for subtable in cmap.tables)
    except Exception:
        return False


def find_ttf_for_text(text: str, prefer: Optional[str] = None) -> Optional[str]:
    """Best-effort: locate a TTF that covers every char in `text`.

    Strategy:
      1. If `prefer` is provided and covers all chars, return it.
      2. Otherwise scan _FONT_SEARCH_ROOTS for *.ttf/*.otf, return the
         first one whose cmap covers every non-space char in `text`.
    """
    chars = [c for c in text if not c.isspace()]
    if not chars:
        return prefer

    if prefer and all(_font_supports_char(prefer, c) for c in chars):
        return prefer

    for root in _FONT_SEARCH_ROOTS:
        if not root or not os.path.isdir(root):
            continue
        for dirpath, _, files in os.walk(root):
            for f in files:
                if not f.lower().endswith((".ttf", ".otf")):
                    continue
                p = os.path.join(dirpath, f)
                if all(_font_supports_char(p, c) for c in chars):
                    return p
    return prefer  # last resort even if it doesn't cover everything


def _parse_style_prompt(prompt: str) -> dict:
    """Extract crude style cues from the user's free-form style prompt."""
    p = prompt.lower() if prompt else ""
    cues = {
        "bold": "bold" in p or "thick" in p or "heavy" in p,
        "italic": "italic" in p or "oblique" in p,
        "playful": any(k in p for k in ("playful", "cartoon", "cute", "fun")),
        "handwrite": any(k in p for k in ("handwriting", "script", "cursive",
                                          "calligraphy")),
        "size_delta": 0,
        "color": (0, 0, 0),
    }
    if "big" in p or "large" in p or "huge" in p:
        cues["size_delta"] = +24
    if "small" in p or "tiny" in p:
        cues["size_delta"] = -24

    # crude hex-colour extraction
    import re
    m = re.search(r"#([0-9a-fA-F]{6})", prompt or "")
    if m:
        h = m.group(1)
        cues["color"] = (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))
    elif "red" in p:
        cues["color"] = (200, 30, 30)
    elif "blue" in p:
        cues["color"] = (30, 60, 200)
    elif "green" in p:
        cues["color"] = (30, 160, 60)
    elif "metal" in p or "silver" in p:
        cues["color"] = (110, 110, 130)
    return cues


def render_text_baseline(
    text: str,
    out_path: str,
    style_prompt: str = "",
    ttf_path: Optional[str] = None,
    image_size: Tuple[int, int] = (1024, 256),
    seed: int = 42,
) -> bool:
    """Render `text` to `out_path` using a TTF + PIL. Returns True on success.

    The output is a horizontal RGB image with the text centred. Style cues
    are applied best-effort. We don't aim for beauty — we aim for "the
    verifier can OCR this and the CLIP score reflects style hints".
    """
    rng = random.Random(seed)
    cues = _parse_style_prompt(style_prompt)
    base_font_size = 128 + cues["size_delta"]

    font_path = find_ttf_for_text(text, prefer=ttf_path)
    if not font_path or not os.path.exists(font_path):
        logger.warning("No suitable TTF found for text=%r", text)
        return False

    try:
        font = ImageFont.truetype(font_path, size=base_font_size)
    except Exception as e:
        logger.warning("PIL truetype load failed: %s", e)
        return False

    canvas = Image.new("RGB", image_size, (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    # Measure for centring
    try:
        bbox = draw.textbbox((0, 0), text, font=font,
                             stroke_width=2 if cues["bold"] else 0)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        tx = (image_size[0] - tw) // 2 - bbox[0]
        ty = (image_size[1] - th) // 2 - bbox[1]
    except Exception:
        tw = base_font_size * len(text)
        tx = (image_size[0] - tw) // 2
        ty = (image_size[1] - base_font_size) // 2

    if cues["handwrite"]:
        # Per-glyph slight rotation jitter, paste glyphs sequentially.
        x = tx
        for ch in text:
            if ch.isspace():
                x += base_font_size // 3
                continue
            glyph = Image.new("RGBA", (base_font_size * 2, base_font_size * 2),
                              (255, 255, 255, 0))
            gd = ImageDraw.Draw(glyph)
            gd.text((base_font_size // 4, base_font_size // 4), ch,
                    font=font, fill=cues["color"],
                    stroke_width=2 if cues["bold"] else 0,
                    stroke_fill=cues["color"])
            angle = rng.uniform(-8, 8)
            glyph = glyph.rotate(angle, resample=Image.BICUBIC, expand=True)
            canvas.paste(glyph, (x, ty - base_font_size // 4), glyph)
            x += int(base_font_size * 0.8)
    else:
        draw.text((tx, ty), text, font=font, fill=cues["color"],
                  stroke_width=2 if cues["bold"] else 0,
                  stroke_fill=cues["color"])

    if cues["italic"]:
        # PIL has no real italic — apply a shear transform.
        canvas = canvas.transform(
            canvas.size, Image.AFFINE,
            (1, -0.18, 0, 0, 1, 0), Image.BICUBIC, fillcolor=(255, 255, 255),
        )

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    canvas.save(out_path)
    return True


def baseline_run(inputs, outputs, prompt_meta, tool_name: str = "baseline") -> int:
    """Drop-in `run()` body used by every fallback wrapper.

    The tool wrapper imports this and forwards its `run` call when its
    upstream model is unavailable. The signature matches the `tool_main`
    expectation: returns the exit code.
    """
    text = inputs.get("text") or prompt_meta.get("target_text") or ""
    style = inputs.get("style_prompt") or prompt_meta.get("style_prompt") or ""
    out_path = outputs.get("image", "")
    seed = int(inputs.get("seed", 42))
    ttf = inputs.get("ttf_path")

    if not out_path:
        logger.error("[%s baseline] outputs.image missing", tool_name)
        return 2
    if not text:
        logger.error("[%s baseline] inputs.text empty", tool_name)
        return 2

    ok = render_text_baseline(
        text=text, out_path=out_path, style_prompt=style,
        ttf_path=ttf, seed=seed,
    )
    if not ok:
        logger.error("[%s baseline] TTF rendering failed", tool_name)
        return 1
    logger.info("[%s baseline] %d-char render -> %s", tool_name, len(text), out_path)
    return 0
