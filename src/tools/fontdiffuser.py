"""FontDiffuser wrapper.

FontDiffuser is a few-shot per-glyph generator: each call renders ONE
character from a (content, style) image pair. To render multi-character
strings we loop over the text and composite the results into a single
horizontal image.

Contract exposed to the agent (matches the entry in tool_registry.py):
  inputs:
    text          (required)  -- glyph string to render
    style_image   (required)  -- path to a single style reference image
    ttf_path      (optional)  -- TTF used to rasterise the content glyphs
                                 when `content_image` is not given.
                                 Defaults to ONEFONT_DEFAULT_TTF.
    content_image (optional)  -- single pre-rasterised content image;
                                 if given, `text` is ignored.
    seed          (optional)  -- propagated to the sampler.
  outputs:
    image         -- path to the composited horizontal RGB strip.
"""

from __future__ import annotations

import argparse
import copy
import logging
import os
import sys
from typing import Optional

from PIL import Image

logger = logging.getLogger(__name__)

# --- upstream repo discovery -------------------------------------------------
FONTDIFFUSER_REPO = os.environ.get("FONTDIFFUSER_REPO", "")
DEFAULT_CKPT_DIR = os.environ.get(
    "FONTDIFFUSER_CKPT",
    os.path.join(FONTDIFFUSER_REPO, "ckpt") if FONTDIFFUSER_REPO else "",
)
DEFAULT_TTF = os.environ.get(
    "ONEFONT_DEFAULT_TTF",
    os.path.join(FONTDIFFUSER_REPO, "ttf", "KaiXinSongA.ttf")
    if FONTDIFFUSER_REPO else "",
)

# --- module-level cache for the heavy pipeline -------------------------------
_PIPE = None  # FontDiffuserDPMPipeline instance
_ARGS_TEMPLATE: Optional[argparse.Namespace] = None


def _build_args() -> argparse.Namespace:
    """Construct the args Namespace that the FontDiffuser pipeline loader
    expects. Build a parser with all defaults, then patch in the extras
    that the upstream CLI wrapper would set after parsing."""
    sys.path.insert(0, FONTDIFFUSER_REPO)
    from configs.fontdiffuser import get_parser  # type: ignore

    parser = get_parser()
    parser.add_argument("--ckpt_dir", type=str, default=DEFAULT_CKPT_DIR)
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--controlnet", type=bool, default=False)
    parser.add_argument("--character_input", action="store_true")
    parser.add_argument("--content_character", type=str, default=None)
    parser.add_argument("--content_image_path", type=str, default=None)
    parser.add_argument("--style_image_path", type=str, default=None)
    parser.add_argument("--save_image", action="store_true")
    parser.add_argument("--save_image_dir", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--ttf_path", type=str, default=DEFAULT_TTF)

    args = parser.parse_args([])
    args.demo = True              # single-image mode, no disk side-effects
    args.character_input = True   # feed chars via TTF; flipped per call if content_image given
    args.ckpt_dir = DEFAULT_CKPT_DIR
    args.style_image_size = (args.style_image_size, args.style_image_size)
    args.content_image_size = (args.content_image_size, args.content_image_size)
    return args


class _Unavailable(Exception):
    """Signals that the FontDiffuser pipeline cannot be loaded; the
    wrapper will degrade to the TTF baseline instead of crashing.
    Caching this exception in `_PIPE` avoids retrying on every call."""


def _get_pipe():
    global _PIPE, _ARGS_TEMPLATE
    if isinstance(_PIPE, _Unavailable):
        raise _PIPE
    if _PIPE is not None:
        return _PIPE, _ARGS_TEMPLATE

    try:
        sys.path.insert(0, FONTDIFFUSER_REPO)
        from sample import load_fontdiffuer_pipeline  # type: ignore

        _ARGS_TEMPLATE = _build_args()
        if not os.path.exists(_ARGS_TEMPLATE.ckpt_dir):
            raise _Unavailable(
                f"FontDiffuser ckpt dir not found: {_ARGS_TEMPLATE.ckpt_dir}. "
                "Download from the repo's Model Zoo and point FONTDIFFUSER_CKPT, "
                "or just rely on the TTF baseline fallback."
            )
        _PIPE = load_fontdiffuer_pipeline(args=_ARGS_TEMPLATE)
        logger.info("FontDiffuser pipeline loaded.")
        return _PIPE, _ARGS_TEMPLATE
    except _Unavailable as e:
        _PIPE = e
        raise
    except Exception as e:
        # Any other load-time failure (missing torch deps, ckpt corrupt,
        # etc.) is also a degrade-to-baseline signal.
        wrapped = _Unavailable(f"load failed: {e}")
        _PIPE = wrapped
        raise wrapped from e


def _render_one_glyph(
    char: Optional[str],
    content_image_pil: Optional[Image.Image],
    style_image_pil: Image.Image,
    ttf_path: str,
    seed: int,
) -> Optional[Image.Image]:
    """Render a single glyph. Returns None if the char isn't in the TTF."""
    sys.path.insert(0, FONTDIFFUSER_REPO)
    from sample import sampling  # type: ignore
    from utils import is_char_in_font  # type: ignore

    pipe, base_args = _get_pipe()
    args = copy.copy(base_args)  # shallow copy is sufficient
    args.seed = int(seed)
    args.ttf_path = ttf_path

    if content_image_pil is not None:
        # caller pre-rasterised; bypass the TTF path
        args.character_input = False
        args.content_character = None
    else:
        if not char:
            return None
        if not is_char_in_font(font_path=ttf_path, char=char):
            logger.info(f"Char {char!r} not in TTF {ttf_path}; skipping.")
            return None
        args.character_input = True
        args.content_character = char

    # demo mode: single image, no disk side-effects; PIL passed directly.
    out_pil = sampling(
        args=args,
        pipe=pipe,
        content_image=None,           # let TTF rendering handle the content
        style_image=style_image_pil,
    )
    return out_pil


def _composite_strip(glyph_images, gap: int = 0) -> Image.Image:
    """Horizontally tile per-glyph outputs into a single RGB image."""
    glyph_images = [g for g in glyph_images if g is not None]
    if not glyph_images:
        # produce a tiny blank rather than crash — the verifier will see
        # the empty result and trigger backtracking with a new seed/tool.
        return Image.new("RGB", (96, 96), (255, 255, 255))

    h = max(g.height for g in glyph_images)
    widths = [g.width for g in glyph_images]
    total_w = sum(widths) + gap * (len(glyph_images) - 1)
    canvas = Image.new("RGB", (total_w, h), (255, 255, 255))
    x = 0
    for g in glyph_images:
        # pad vertically to centre if heights differ
        y = (h - g.height) // 2
        canvas.paste(g.convert("RGB"), (x, y))
        x += g.width + gap
    return canvas


def run(inputs, outputs, prompt_meta):
    """Tool entry point invoked by src/tools/base.py:tool_main."""

    text: str = inputs.get("text") or ""
    style_image_path: str = inputs.get("style_image") or ""
    ttf_path: str = inputs.get("ttf_path") or DEFAULT_TTF
    seed: int = int(inputs.get("seed", 42))
    content_image_path: Optional[str] = inputs.get("content_image")
    out_path: str = outputs.get("image", "")

    if not out_path:
        logger.error("Missing outputs.image path")
        return 2

    # Any pipeline-load failure (missing ckpt, broken deps, ...) degrades
    # to the shared TTF baseline so the verifier still gets an image.
    try:
        _get_pipe()
    except _Unavailable as e:
        logger.warning("FontDiffuser unavailable: %s. Falling back to TTF baseline.", e)
        from _baseline import baseline_run
        return baseline_run(inputs, outputs, prompt_meta, tool_name="fontdiffuser")

    if not style_image_path or not os.path.exists(style_image_path):
        logger.warning("Style image missing -> baseline.")
        from _baseline import baseline_run
        return baseline_run(inputs, outputs, prompt_meta, tool_name="fontdiffuser")
    if not os.path.exists(ttf_path):
        logger.warning("TTF missing -> baseline.")
        from _baseline import baseline_run
        return baseline_run(inputs, outputs, prompt_meta, tool_name="fontdiffuser")

    style_pil = Image.open(style_image_path).convert("RGB")

    # ---- single-char shortcut (legacy) ------------------------------------
    if content_image_path:
        content_pil = Image.open(content_image_path).convert("RGB")
        glyph = _render_one_glyph(
            char=None,
            content_image_pil=content_pil,
            style_image_pil=style_pil,
            ttf_path=ttf_path,
            seed=seed,
        )
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        (glyph or Image.new("RGB", (96, 96), (255, 255, 255))).save(out_path)
        return 0 if glyph is not None else 1

    # ---- per-character loop ------------------------------------------------
    glyphs = []
    for i, ch in enumerate(text):
        if ch == " ":
            # space → blank glyph the width of the others
            glyphs.append(Image.new("RGB", (48, 96), (255, 255, 255)))
            continue
        glyph = _render_one_glyph(
            char=ch,
            content_image_pil=None,
            style_image_pil=style_pil,
            ttf_path=ttf_path,
            seed=seed + i,   # per-glyph seed perturbation
        )
        glyphs.append(glyph)

    composite = _composite_strip(glyphs)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    composite.save(out_path)

    # exit-code policy:
    #   0  every glyph rendered
    #   1  at least one glyph missing (returned None) — soft failure;
    #      the verifier will catch this via the coverage check and
    #      trigger backtracking.
    success = all(g is not None for g, ch in zip(glyphs, text) if ch != " ")
    return 0 if success else 1


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from base import tool_main
    tool_main(run)
