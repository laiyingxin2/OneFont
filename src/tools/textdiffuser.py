"""TextDiffuser wrapper.

Loads the `JingyeChen22/textdiffuser` HuggingFace pipeline. Falls back
to the shared TTF baseline if the package or weights aren't available.
"""

from __future__ import annotations

import logging
import os
import sys

logger = logging.getLogger(__name__)

_PIPE = None
_LOAD_FAILED = False


def _try_load_pipeline():
    global _PIPE, _LOAD_FAILED
    if _PIPE is not None:
        return _PIPE
    if _LOAD_FAILED:
        return None
    try:
        from diffusers import DiffusionPipeline  # type: ignore
        import torch
        _PIPE = DiffusionPipeline.from_pretrained(
            "JingyeChen22/textdiffuser",
            torch_dtype=torch.float16,
        )
        if torch.cuda.is_available():
            _PIPE.to("cuda")
        logger.info("TextDiffuser loaded.")
        return _PIPE
    except Exception as e:
        logger.warning("TextDiffuser load failed: %s", e)
        _LOAD_FAILED = True
        return None


def run(inputs, outputs, prompt_meta):
    pipe = _try_load_pipeline()
    if pipe is None:
        from _baseline import baseline_run
        return baseline_run(inputs, outputs, prompt_meta, tool_name="textdiffuser")

    text = inputs.get("text") or ""
    style_prompt = inputs.get("style_prompt") or ""
    out_path = outputs.get("image", "")
    seed = int(inputs.get("seed", 42))

    try:
        import torch
        prompt = f"{style_prompt} text '{text}'".strip()
        gen = torch.Generator(device=getattr(pipe, "device", "cpu")).manual_seed(seed)
        img = pipe(prompt=prompt, generator=gen, num_inference_steps=30).images[0]
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        img.save(out_path)
        return 0
    except Exception as e:
        logger.warning("TextDiffuser run failed: %s -> baseline.", e)
        from _baseline import baseline_run
        return baseline_run(inputs, outputs, prompt_meta, tool_name="textdiffuser")


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from base import tool_main
    tool_main(run)
