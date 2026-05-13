"""Stage 1: collect font assets and emit (user_prompt, expert_tool_call)
pairs.

For each font file on disk:
  - infer the language from the filename
  - pick a default tool based on language + filename keywords
  - emit a handful of natural-language user prompts that should map to
    that font
  - record the expected expert tool call as the `solution` field

The output JSONL is consumed by Stage 2 (CoT generation).

This is a SKELETON — fine-tuning per-font tool models is outside its
scope. Replace the heuristic in `pick_tool_for_font` and the per-font
caption logic with the project's actual asset pipeline.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from typing import Iterator

logger = logging.getLogger(__name__)


def enumerate_font_assets(font_dirs):
    """Yield (font_id, ttf_path, language) for each glyph file on disk."""
    for d in font_dirs:
        for root, _, files in os.walk(d):
            for f in files:
                if f.lower().endswith((".ttf", ".otf", ".woff", ".woff2")):
                    font_id = os.path.splitext(f)[0]
                    yield font_id, os.path.join(root, f), _infer_language(f)


def _infer_language(filename: str) -> str:
    name = filename.lower()
    if any(k in name for k in ("chinese", "cjk", "zh", "han")):
        return "zh"
    if any(k in name for k in ("japan", "ja", "kana")):
        return "ja"
    if any(k in name for k in ("korea", "ko", "hangul")):
        return "ko"
    return "en"


def pick_tool_for_font(font_id: str, language: str) -> str:
    """Heuristic tool selection. Replace with a learned router or a
    per-font fine-tuning manifest in production."""
    if language in ("zh", "ja", "ko"):
        return "fontdiffuser"
    if "poster" in font_id.lower() or "art" in font_id.lower():
        return "wordart_designer"
    return "anytext"


def build_user_prompts(font_id: str, language: str) -> Iterator[str]:
    """Deterministic templates. In production replace with LLM-generated
    paraphrases reviewed by a human."""
    style_descriptors = font_id.replace("_", " ").replace("-", " ").lower()
    yield f"Generate a font with style '{style_descriptors}' for the text 'Hello'."
    yield (f"Make a {language} font in '{style_descriptors}' style, "
           f"text content: 'Sample 字'.")
    yield (f"Design typography that looks like '{style_descriptors}', "
           f"render the phrase 'Brand 123'.")


def build_expert_solution(font_id: str, language: str, tool: str,
                          target_text: str) -> dict:
    """One expert tool call. Few-shot tools point at the rasterised
    reference; text-to-font tools take the prompt directly."""
    if tool == "fontdiffuser":
        return {
            "tool": tool,
            "inputs": {
                "content_image": f"fonts/{font_id}/content.png",
                "style_image": f"fonts/{font_id}/style.png",
            },
            "outputs": {"image": "TBG"},
        }
    return {
        "tool": tool,
        "inputs": {
            "text": target_text,
            "style_prompt": font_id.replace("_", " ").lower(),
        },
        "outputs": {"image": "TBG"},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--font_dirs", nargs="+", required=True,
                        help="directories with raw .ttf/.otf files")
    parser.add_argument("--out", required=True, help="output JSONL path")
    args = parser.parse_args()

    n = 0
    with open(args.out, "w", encoding="utf-8") as out:
        for font_id, _ttf, lang in enumerate_font_assets(args.font_dirs):
            tool = pick_tool_for_font(font_id, lang)
            for user_text in build_user_prompts(font_id, lang):
                target = _extract_quoted(user_text) or "Sample"
                solution = build_expert_solution(font_id, lang, tool, target)
                record = {
                    "font_id": font_id,
                    "language": lang,
                    "messages": [
                        {"role": "user", "content": user_text},
                    ],
                    "solution": json.dumps(solution, ensure_ascii=False),
                    "prompt_meta": {
                        "target_text": target,
                        "style_prompt": font_id.replace("_", " ").lower(),
                    },
                }
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
                n += 1
    logger.info(f"Wrote {n} records to {args.out}")


def _extract_quoted(text: str):
    import re
    m = re.search(r"['\"]([^'\"]+)['\"]", text)
    return m.group(1) if m else None


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
