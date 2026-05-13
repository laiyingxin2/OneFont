"""Gradio demo for OneFont.

Loads Qwen2.5-VL-7B-Instruct as the policy backbone — the same model
that the GRPO stage will fine-tune. The structured system prompt is
enough to coax the base model into producing the required
<think>/<answer> structure for most inputs. Once a Stage-2 GRPO
checkpoint is available, pass --model /path/to/ckpt and the same demo
exercises the trained policy.

Showcase example for FontDiffuser:
  Prompt: "Generate a calligraphy-style Chinese font for '辰龙', baby-blue"
  -> Qwen2.5-VL picks `fontdiffuser` via its reasoning trace
  -> ToolRuntime invokes src/tools/fontdiffuser.py
  -> If FontDiffuser ckpt is on disk, real per-glyph diffusion runs
  -> Otherwise the wrapper degrades to the shared TTF baseline
  -> Verifier scores coverage/OCR/style; planner backtracks if needed
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from typing import Optional

logger = logging.getLogger(__name__)


# ---- module-level runner cache (avoid re-loading the 7B model per click) ---
_RUNNER = None


def _get_runner(model_path: str):
    global _RUNNER
    if _RUNNER is None:
        from inference import OneFontInferencer
        _RUNNER = OneFontInferencer(model_path=model_path)
    return _RUNNER


def _format_node_trace(nodes_list) -> str:
    """Render the list of node dicts produced by OneFontInferencer.run()."""
    out = []
    for i, n in enumerate(nodes_list):
        head = f"{i+1}. [{n['kind']}]"
        if n["kind"] == "aggregate":
            head += (f"  task={n.get('task_type')} "
                     f"content={n.get('content')} "
                     f"language={n.get('language')}")
        elif n["kind"] == "global_generate":
            head += f"  tool={n.get('tool')}  ({n.get('elapsed_s')}s)"
            head += f"  -> {n.get('artifact')}"
        elif n["kind"] == "local_refine":
            head += f"  tool={n.get('tool')}  ({n.get('elapsed_s')}s)"
            head += f"  -> {n.get('artifact')}"
        elif n["kind"] == "verify":
            head += (f"  cov={n.get('coverage_ok')} ocr={n.get('ocr_ok')} "
                     f"style={n.get('style_score')}/"
                     f"{n.get('style_threshold')}"
                     f"  -> {'PASS' if n.get('passed') else 'FAIL'}")
            if not n.get("passed") and n.get("failing"):
                head += f"  failing={n['failing']}"
        out.append(head)
    return "\n".join(out)


def render(prompt: str, ref_image, model_path: str):
    if not prompt or not prompt.strip():
        return None, "(please type a prompt)", ""
    try:
        runner = _get_runner(model_path)
    except Exception as e:
        return None, f"Failed to load Qwen2.5-VL from {model_path}\n{e}", ""

    ref_path = ref_image if isinstance(ref_image, str) and ref_image else None
    try:
        res = runner.run(user_text=prompt, ref_image=ref_path)
    except Exception:
        import traceback
        return None, "Planner crashed:\n" + traceback.format_exc(), ""

    summary = (
        f"model: {res['model_path']}\n"
        f"node_count: {res['node_count']}\n"
        f"backtracks: {res['n_backtracks']}\n"
        f"success: {res['success']}\n"
        f"plan: {res['plan']}\n"
        f"final_image: {res['final_image']}\n"
        f"\n--- DAG nodes ---\n"
        + _format_node_trace(res["nodes"])
    )
    return res["final_image"], res["agent_output"], summary


def build_ui(default_model: str):
    import gradio as gr

    with gr.Blocks(title="OneFont — End-to-End Font Agent") as ui:
        gr.Markdown(
            "# OneFont\n"
            "An MLLM agent that picks the right tool, generates glyphs, "
            "verifies output, and selectively re-renders failing glyphs.\n"
            "\nThe Qwen2.5-VL policy is loaded once on first request "
            "(~30 s). Subsequent prompts reuse the cached model."
        )

        with gr.Row():
            with gr.Column(scale=2):
                prompt = gr.Textbox(
                    label="User request",
                    placeholder=(
                        "Generate a calligraphy-style Chinese font for '辰龙', "
                        "baby-blue."
                    ),
                    lines=3,
                )
                ref_image = gr.Image(
                    label="Optional style reference image", type="filepath",
                )
                with gr.Accordion("Model path", open=False):
                    model_path = gr.Textbox(
                        value=default_model,
                        label="Qwen2.5-VL checkpoint",
                        info=("Defaults to a HuggingFace 2.5-VL-7B id; "
                              "swap to a local GRPO-trained checkpoint "
                              "after Stage-2 training."),
                    )
                btn = gr.Button("Generate", variant="primary")

            with gr.Column(scale=3):
                out_img = gr.Image(label="Final glyph image", type="filepath")
                with gr.Tab("Agent <think>/<answer>"):
                    agent_text = gr.Code(
                        label="raw policy output (think + answer)",
                        lines=22, language="markdown",
                    )
                with gr.Tab("Planner DAG"):
                    plan_text = gr.Code(
                        label="aggregate → generate → verify → [refine → verify]*",
                        lines=22, language="markdown",
                    )

        gr.Examples(
            examples=[
                ["Generate a calligraphy-style Chinese font for '辰龙', baby-blue.",
                 None, default_model],
                ["A bold cartoonish font for 'Hello, World!' in English.",
                 None, default_model],
                ["Vector SVG typeface for the word 'AAAI', serif style.",
                 None, default_model],
                ["A handwritten cursive font rendering 'Summer Love'.",
                 None, default_model],
            ],
            inputs=[prompt, ref_image, model_path],
        )

        btn.click(
            fn=render,
            inputs=[prompt, ref_image, model_path],
            outputs=[out_img, agent_text, plan_text],
        )

    return ui


def main():
    from inference import DEFAULT_MODEL
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true",
                        help="Expose the demo via Gradio's public tunnel.")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)s %(name)s | %(message)s",
    )

    ui = build_ui(args.model)
    ui.launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
