"""AnyText wrapper — multilingual text/font generation.

Two upstream backends are tried in order:
  - a local clone pointed at by the ANYTEXT_REPO env var
  - the ModelScope `iic/cv_anytext_text_generation_editing` pipeline
On any failure falls back to the shared TTF baseline.
"""

from __future__ import annotations

import logging
import os
import sys

logger = logging.getLogger(__name__)

ANYTEXT_REPO = os.environ.get("ANYTEXT_REPO", "")


_PIPE = None
_LOAD_FAILED = False


def _try_load_pipeline():
    """Best-effort load with two backends: local repo first, ModelScope
    pipeline second. Returns None if neither is available."""
    global _PIPE, _LOAD_FAILED
    if _PIPE is not None:
        return _PIPE
    if _LOAD_FAILED:
        return None

    # Backend A: local repo
    if ANYTEXT_REPO and os.path.isdir(ANYTEXT_REPO):
        try:
            sys.path.insert(0, ANYTEXT_REPO)
            from inference_anytext import AnyTextPipeline  # type: ignore
            _PIPE = AnyTextPipeline.from_pretrained()
            logger.info("AnyText (local repo) loaded.")
            return _PIPE
        except Exception as e:
            logger.warning("AnyText local-repo load failed: %s", e)

    # Backend B: ModelScope pipeline
    try:
        from modelscope.pipelines import pipeline  # type: ignore
        from modelscope.utils.constant import Tasks  # type: ignore
        _PIPE = pipeline(
            Tasks.text_to_image_synthesis,
            model="iic/cv_anytext_text_generation_editing",
        )
        logger.info("AnyText (ModelScope) loaded.")
        return _PIPE
    except Exception as e:
        logger.warning("AnyText ModelScope load failed: %s", e)

    _LOAD_FAILED = True
    return None


def run(inputs, outputs, prompt_meta):
    pipe = _try_load_pipeline()
    if pipe is None:
        from _baseline import baseline_run
        return baseline_run(inputs, outputs, prompt_meta, tool_name="anytext")

    text = inputs.get("text") or prompt_meta.get("target_text") or ""
    style_prompt = inputs.get("style_prompt") or ""
    out_path = outputs.get("image", "")
    seed = int(inputs.get("seed", 42))
    if not out_path or not text:
        from _baseline import baseline_run
        return baseline_run(inputs, outputs, prompt_meta, tool_name="anytext")

    try:
        # Both backends accept either kwargs or a single input dict.
        try:
            img = pipe(prompt=style_prompt, texts=[text], seed=seed)
        except TypeError:
            res = pipe({"prompt": f"{style_prompt}, '{text}'"})
            img = res.get("output_imgs", [None])[0] or res.get("image")
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        img.save(out_path) if hasattr(img, "save") else None
        return 0
    except Exception as e:
        logger.warning("AnyText run failed: %s -> baseline.", e)
        from _baseline import baseline_run
        return baseline_run(inputs, outputs, prompt_meta, tool_name="anytext")


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from base import tool_main
    tool_main(run)
