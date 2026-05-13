"""Aggregator: extract (task, content, style, language) from the policy's
<Planning> block.

Two prompt formats are tolerated, since a non-fine-tuned VL backbone
freely uses either:

  inline:   "task: text-to-font; content: H,e,l,l,o; style: bold;"
  XML:      "<task_type>text-to-font</task_type><content>...</content>"

The class is stateless; it operates on the model's already-emitted
<Planning>...</Planning> block rather than re-running an LLM.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional

_PLAN_PAT = re.compile(r"<Planning>(.*?)</Planning>", re.DOTALL)


def _alt(*pats):
    return re.compile("|".join(f"(?:{p})" for p in pats), re.IGNORECASE)


_TASK_PAT = _alt(
    r"task[\s_]*type?\s*[:=]\s*([A-Za-z][A-Za-z\-]*)",
    r"<task[_\s]?type>\s*([A-Za-z][A-Za-z\-]*)\s*</task[_\s]?type>",
)
_CONTENT_PAT = _alt(
    r"content\s*C?\s*[:=]\s*([^;\n<]+)",
    r"<content>\s*([^<]+)\s*</content>",
)
_STYLE_PAT = _alt(
    r"style\s*su?\s*[:=]\s*([^;\n<]+)",
    r"<style>\s*([^<]+)\s*</style>",
)
_LANG_PAT = _alt(
    r"language\s*[:=]\s*([A-Za-z][A-Za-z/\-]*)",
    r"<language>\s*([A-Za-z][A-Za-z/\-]*)\s*</language>",
)
_TRAILING_PUNCT = ".,;:!?。，；：！？"


@dataclass
class ParsedRequest:
    raw_text: str
    task_type: str = "text-to-font"
    content: List[str] = field(default_factory=list)
    style: List[str] = field(default_factory=list)
    language: str = "en"
    ref_images: List[str] = field(default_factory=list)
    context: Optional[str] = None

    @property
    def target_text(self) -> str:
        return "".join(self.content)


def _split_chars(content_str: str) -> List[str]:
    """Tokenise content into individual glyphs. ASCII alnum runs are kept
    together temporarily then expanded char-by-char so OCR can match each."""
    content_str = content_str.strip().strip("'\"`")
    if not content_str:
        return []
    chars: List[str] = []
    buf = ""
    for ch in content_str:
        if ch.isascii() and (ch.isalnum() or ch == "_"):
            buf += ch
        else:
            if buf:
                chars.extend(list(buf))
                buf = ""
            if not ch.isspace():
                chars.append(ch)
    if buf:
        chars.extend(list(buf))
    return chars


class Aggregator:
    """Stateless functor; instantiable so it can be swapped in tests."""

    def __call__(self, agent_output: str,
                 user_input: str | None = None) -> ParsedRequest:
        plan_match = _PLAN_PAT.search(agent_output)
        plan = plan_match.group(1) if plan_match else agent_output

        task = _safe_match(_TASK_PAT, plan, "text-to-font")
        content = _safe_match(_CONTENT_PAT, plan, "")
        style = _safe_match(_STYLE_PAT, plan, "")
        lang = _safe_match(_LANG_PAT, plan, "en")

        return ParsedRequest(
            raw_text=user_input or "",
            task_type=task.strip(),
            content=_split_chars(content),
            style=[s.strip() for s in re.split(r"[,;，；]", style) if s.strip()],
            language=lang.strip(),
        )


def _safe_match(pat: re.Pattern, src: str, default: str) -> str:
    m = pat.search(src)
    if not m:
        return default
    for g in m.groups():
        if g is not None:
            return g.strip().rstrip(_TRAILING_PUNCT).strip()
    return default
