"""End-to-end inference for OneFont.

Loads a Qwen2.5-VL policy, prompts it with the structured system prompt,
then runs the resulting <think>/<answer> through the GraphBasedPlanner.
Point --model at the GRPO-trained checkpoint when available; nothing
else changes.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from typing import List, Optional, Tuple

from src.agent.generator import GlobalGenerator
from src.agent.planner import GraphBasedPlanner
from src.agent.refiner import LocalRefiner
from src.agent.runtime import ToolRuntime
from src.agent.verifier import Verifier
from src.grpo.system_prompt import build_system_prompt
from src.grpo.tool_registry import build_tool_descriptions

logger = logging.getLogger(__name__)

DEFAULT_MODEL = os.environ.get(
    "ONEFONT_POLICY_MODEL",
    "Qwen/Qwen2.5-VL-7B-Instruct",
)


def _process_vision_info(messages) -> Tuple[List, List]:
    """Extract (image_inputs, video_inputs) from a Qwen2.5-VL chat-format
    messages list. Returns PIL images so the processor handles them
    uniformly regardless of whether the source was a path or a URL.
    """
    from PIL import Image
    image_inputs: List = []
    video_inputs: List = []
    for msg in messages:
        content = msg.get("content", [])
        if not isinstance(content, list):
            continue
        for item in content:
            if not isinstance(item, dict):
                continue
            if item.get("type") == "image":
                src = item.get("image") or item.get("url")
                if src is None:
                    continue
                if isinstance(src, str):
                    image_inputs.append(Image.open(src).convert("RGB"))
                elif isinstance(src, Image.Image):
                    image_inputs.append(src.convert("RGB"))
            elif item.get("type") == "video":
                video_inputs.append(item.get("video"))
    return image_inputs, video_inputs


def _load_qwen_vl(model_path: str, device: str = "auto"):
    """Returns (model, processor). Uses bfloat16 + auto device map so 7B
    fits on a single 80G GPU comfortably and 4-GPU sharded loads also
    work."""
    from transformers import (Qwen2_5_VLForConditionalGeneration,
                              AutoProcessor)
    import torch

    logger.info("Loading Qwen2.5-VL from %s", model_path)
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map=device,
        trust_remote_code=True,
    )
    model.eval()
    return model, processor


class OneFontInferencer:
    def __init__(
        self,
        model_path: str = DEFAULT_MODEL,
        device: str = "auto",
        max_backtracks: int = 3,
        style_threshold: float = 0.50,
    ):
        # Accept either a local checkpoint directory or a HuggingFace
        # model id (which HF will resolve at load time).
        if os.path.sep in model_path and not os.path.isdir(model_path):
            raise FileNotFoundError(
                f"Local policy checkpoint not found at {model_path}. "
                "Pass --model to override, or set ONEFONT_POLICY_MODEL."
            )

        self.model_path = model_path
        self.model, self.processor = _load_qwen_vl(model_path, device=device)

        self.runtime = ToolRuntime()
        self.planner = GraphBasedPlanner(
            generator=GlobalGenerator(runtime=self.runtime),
            refiner=LocalRefiner(runtime=self.runtime),
            verifier=Verifier(style_threshold=style_threshold),
            max_backtracks=max_backtracks,
        )
        self.system_prompt = build_system_prompt(build_tool_descriptions())

    def _format_messages(
        self,
        user_text: str,
        ref_images: Optional[List[str] | str] = None,
    ) -> list:
        """Build a Qwen2.5-VL chat-message list with optional reference
        images. Accepts a single path string as syntactic sugar."""
        if ref_images is None:
            paths: List[str] = []
        elif isinstance(ref_images, str):
            paths = [ref_images]
        else:
            paths = list(ref_images)

        user_content = [{"type": "image", "image": p} for p in paths]
        user_content.append({"type": "text", "text": user_text})
        return [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_content},
        ]

    def _generate(self, messages, max_new_tokens: int = 1536) -> str:
        import torch
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = _process_vision_info(messages)
        inputs = self.processor(
            text=[text],
            images=image_inputs if image_inputs else None,
            videos=video_inputs if video_inputs else None,
            padding=True,
            return_tensors="pt",
        )
        inputs = {k: v.to(self.model.device) if hasattr(v, "to") else v
                  for k, v in inputs.items()}

        with torch.no_grad():
            out = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.processor.tokenizer.eos_token_id,
            )
        prompt_len = inputs["input_ids"].shape[1]
        gen = self.processor.batch_decode(
            out[:, prompt_len:], skip_special_tokens=True
        )[0]
        return gen

    def run(
        self,
        user_text: str,
        ref_image: Optional[str | List[str]] = None,
    ) -> dict:
        msgs = self._format_messages(user_text, ref_image)
        agent_output = self._generate(msgs)
        logger.info("agent output (first 400 chars): %r", agent_output[:400])

        result = self.planner.run(agent_output, user_input=user_text)
        return {
            "model_path": self.model_path,
            "agent_output": agent_output,
            "plan": result.summary(),
            "node_count": len(result.nodes),
            "n_backtracks": result.n_backtracks,
            "success": result.success,
            "final_image": result.final_image,
            "nodes": [_node_to_dict(n) for n in result.nodes],
        }


def _node_to_dict(n) -> dict:
    d = {
        "kind": n.kind.value,
        "tool": n.tool_name,
        "elapsed_s": round(n.elapsed_s, 3),
    }
    if n.kind.value == "verify":
        r = n.state
        d.update({
            "passed": r.passed,
            "coverage_ok": r.coverage_ok,
            "ocr_ok": r.ocr_ok,
            "style_score": round(r.style_score, 3),
            "style_threshold": r.style_threshold,
            "failing": r.failing_glyphs,
        })
    elif n.kind.value == "aggregate":
        p = n.state
        d.update({"task_type": p.task_type, "content": p.content,
                  "style": p.style, "language": p.language})
    elif n.kind.value in ("global_generate", "local_refine"):
        d["artifact"] = n.state
    return d


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--ref_image", default=None)
    parser.add_argument("--out", default="outputs/result.json")
    args = parser.parse_args()

    runner = OneFontInferencer(model_path=args.model)
    res = runner.run(args.prompt, ref_image=args.ref_image)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)s %(name)s | %(message)s",
    )
    main()
