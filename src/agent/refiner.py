"""Local refiner: called by the planner when the verifier flags one or
more glyphs. Issues a targeted call to the `local_refiner` tool which
operates on the failing glyphs only.
"""

from __future__ import annotations

import logging
from typing import List, Optional

from .runtime import ToolRuntime
from .verifier import VerifyReport

logger = logging.getLogger(__name__)


class LocalRefiner:
    def __init__(self, runtime: Optional[ToolRuntime] = None):
        self.runtime = runtime or ToolRuntime()

    def __call__(
        self,
        base_image: str,
        failing_glyphs: List[str],
        parsed,
        report: VerifyReport,
    ) -> Optional[str]:
        if not failing_glyphs:
            return base_image

        issue_parts = []
        if not report.coverage_ok:
            issue_parts.append(f"missing glyphs: {failing_glyphs}")
        if not report.ocr_ok:
            issue_parts.append("OCR mismatch with target text")
        if report.style_score < report.style_threshold:
            issue_parts.append(
                f"low style score {report.style_score:.2f}"
            )

        call = {
            "tool": "local_refiner",
            "inputs": {
                "base_image": base_image,
                "glyph_index": ",".join(failing_glyphs),
                "issue": "; ".join(issue_parts) or "general quality bump",
            },
            "outputs": {"refined_image": "TBG"},
        }

        prompt_meta = {
            "target_text": parsed.target_text,
            "content": parsed.content,
            "style_prompt": ", ".join(parsed.style) or parsed.raw_text,
            "language": parsed.language,
        }
        return self.runtime.execute_calls([call], prompt_meta)
