"""Centralised tool registry — the single source of truth that the
tool-compliance reward checks against, and that the system prompt
enumerates for the policy.

The registry is data-driven (not prompt-string) so the reward can
statically validate emitted tool calls without re-parsing free-form text.

Add a new tool by:
  1. Creating an entry below.
  2. Adding a wrapper script in src/tools/.
  3. Mapping its name in src/tools/registry.py.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


@dataclass
class ToolSpec:
    name: str
    task: str  # e.g. "text-to-font", "few-shot-font", ...
    description: str
    required_inputs: List[str] = field(default_factory=list)
    optional_inputs: List[str] = field(default_factory=list)
    languages: List[str] = field(default_factory=lambda: ["en"])

    def to_prompt_line(self) -> str:
        req = ", ".join(self.required_inputs)
        opt = ", ".join(self.optional_inputs) or "-"
        langs = "/".join(self.languages)
        return (
            f"  - {self.name} [{self.task}] ({langs}): {self.description}\n"
            f"      required: {req}   optional: {opt}"
        )


TOOL_REGISTRY = {
    "anytext": ToolSpec(
        name="anytext",
        task="text-to-font",
        description="Multilingual visual text generation with strong content fidelity.",
        required_inputs=["text", "style_prompt"],
        optional_inputs=["layout", "ref_image"],
        languages=["en", "zh", "ja", "ko"],
    ),
    "textdiffuser": ToolSpec(
        name="textdiffuser",
        task="text-to-font",
        description="Diffusion-based text painter; best for ornate english typography.",
        required_inputs=["text", "style_prompt"],
        optional_inputs=["layout"],
        languages=["en"],
    ),
    "textdiffuser2": ToolSpec(
        name="textdiffuser2",
        task="text-to-font",
        description="TextDiffuser-2; better multi-line layout and stroke precision.",
        required_inputs=["text", "style_prompt"],
        optional_inputs=["layout"],
        languages=["en"],
    ),
    "fontdiffuser": ToolSpec(
        name="fontdiffuser",
        # FontDiffuser is a per-glyph few-shot generator. The wrapper
        # internally rasterises each character via a TTF and tiles the
        # per-glyph outputs into a single composite image.
        task="few-shot-font",
        description="One-shot per-glyph diffusion font generation. "
                    "Strong on complex Chinese glyphs. Internally loops "
                    "over the text and composites per-char outputs.",
        required_inputs=["text", "style_image"],
        optional_inputs=["content_image", "ttf_path", "seed"],
        languages=["zh", "ja", "ko"],
    ),
    "dgfont": ToolSpec(
        name="dgfont",
        task="few-shot-font",
        description="Few-shot generation via deformable conv; balanced cost.",
        required_inputs=["content_image", "style_image"],
        languages=["zh"],
    ),
    "lffont": ToolSpec(
        name="lffont",
        task="few-shot-font",
        description="Localised style representations; good for radical-level control.",
        required_inputs=["content_image", "style_image", "radicals"],
        languages=["zh"],
    ),
    "attribute2font": ToolSpec(
        name="attribute2font",
        task="font-retrieval",
        description="Retrieves matching font from attribute vector (no image required).",
        required_inputs=["attribute_vector"],
        languages=["en"],
    ),
    "svgformer": ToolSpec(
        name="svgformer",
        task="vector-font",
        description="Transformer-based continuous SVG path generation.",
        required_inputs=["text", "style_prompt"],
        languages=["en"],
    ),
    "deepvecfontv2": ToolSpec(
        name="deepvecfontv2",
        task="vector-font",
        description="Higher-quality vector synthesis via transformer; slower.",
        required_inputs=["text", "style_prompt"],
        languages=["en"],
    ),
    "dualvector": ToolSpec(
        name="dualvector",
        task="vector-font",
        description="Unsupervised dual-encoder vector font synthesis. "
                    "Robust to under-resourced scripts.",
        required_inputs=["text", "style_prompt"],
        optional_inputs=["ref_image"],
        languages=["en", "zh"],
    ),
    "wordart_designer": ToolSpec(
        name="wordart_designer",
        task="text-to-font",
        description="LLM-driven artistic wordart synthesis; best for posters.",
        required_inputs=["text", "style_prompt"],
        optional_inputs=["ref_image"],
        languages=["en", "zh"],
    ),
    "metadesigner": ToolSpec(
        name="metadesigner",
        task="text-to-font",
        description="Multilingual artistic typography; balanced cost and quality.",
        required_inputs=["text", "style_prompt"],
        languages=["en", "zh"],
    ),
    "local_refiner": ToolSpec(
        name="local_refiner",
        task="font-edit",
        description="Local stroke-level refinement on a specific glyph "
                    "(triggered by verifier backtracking).",
        required_inputs=["base_image", "glyph_index", "issue"],
        optional_inputs=["seed"],
        languages=["en", "zh", "ja", "ko"],
    ),
}


def build_tool_descriptions() -> str:
    return "\n".join(spec.to_prompt_line() for spec in TOOL_REGISTRY.values())
