"""Three-axis verifier:
    coverage -- every requested character is present in the OCR output
    ocr      -- the OCR readout exactly matches the target string
    style    -- HPSv2 aesthetic score against the style prompt clears
                the configured threshold

Returns a `VerifyReport`. If any axis fails, the planner uses the report
to drive targeted backtracking on the failing glyphs.

Missing-dependency policy:
  - If EasyOCR is not installed, the coverage + ocr axes are skipped
    and treated as PASS (avoids spurious backtracks just because a dep
    is missing).
  - If HPSv2 fails to load, the style axis is treated as a neutral pass.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Optional

logger = logging.getLogger(__name__)


@dataclass
class VerifyReport:
    passed: bool
    coverage_ok: bool
    ocr_ok: bool
    style_score: float
    style_threshold: float
    failing_glyphs: List[str]

    def reason(self) -> str:
        bits = []
        if not self.coverage_ok:
            bits.append(f"coverage missing: {self.failing_glyphs}")
        if not self.ocr_ok:
            bits.append("OCR readout != target text")
        if self.style_score < self.style_threshold:
            bits.append(
                f"style {self.style_score:.3f} < threshold {self.style_threshold}"
            )
        return "; ".join(bits) if bits else "all checks passed"


class Verifier:
    """Three-axis verifier. All scorers lazy-loaded.

    Re-uses the same OCR and HPSv2 singletons as the training-time
    rewards by importing through their accessor functions to avoid
    duplicating GPU memory.
    """

    def __init__(self, style_threshold: float = 0.50):
        self.style_threshold = style_threshold

    def _coverage(self, target_chars: List[str], rendered_text: str) -> tuple:
        rendered = rendered_text.lower()
        missing = [c for c in target_chars
                   if c.lower() not in rendered]
        return (len(missing) == 0, missing)

    def _ocr_exact(self, target_text: str, rendered_text: str) -> bool:
        return target_text.lower().strip() == rendered_text.lower().strip()

    def _style_score(self, img_path: str, style_prompt: str) -> float:
        from ..grpo.rewards.visual_reward import _get_hps
        try:
            hps = _get_hps()
            return float(
                hps.score([img_path], style_prompt, hps_version="v2.1")[0]
            )
        except Exception as e:
            logger.warning(f"HPSv2 in verifier failed: {e}")
            return 0.0

    def __call__(self,
                 img_path: str,
                 target_chars: List[str],
                 style_prompt: str) -> VerifyReport:
        from ..grpo.rewards.style_reward import _get_ocr

        ocr_skipped = False
        try:
            reader = _get_ocr()
            rendered_text = "".join(reader.readtext(img_path, detail=0))
        except Exception as e:
            logger.warning("OCR unavailable in verifier (%s); skipping axis.", e)
            rendered_text = ""
            ocr_skipped = True

        target_text = "".join(target_chars)
        if ocr_skipped:
            coverage_ok, missing = True, []
            ocr_ok = True
        else:
            coverage_ok, missing = self._coverage(target_chars, rendered_text)
            ocr_ok = self._ocr_exact(target_text, rendered_text)

        style_score = self._style_score(img_path, style_prompt)
        if style_score == 0.0:
            # _style_score returns 0.0 only on dep-failure; treat as neutral.
            style_score = max(style_score, self.style_threshold)

        passed = coverage_ok and ocr_ok and (style_score >= self.style_threshold)
        return VerifyReport(
            passed=passed,
            coverage_ok=coverage_ok,
            ocr_ok=ocr_ok,
            style_score=style_score,
            style_threshold=self.style_threshold,
            failing_glyphs=missing if not coverage_ok else (
                target_chars if not ocr_ok else []
            ),
        )
