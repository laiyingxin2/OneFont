"""Stage 2: generate the expert Chain-of-Thought string for each sample.

Calls a remote teacher LLM with a prompt that asks for a reasoning trace
matching the four-stage schema (Planning / Generate / Verify / Refine),
then validates the output against the same predicate the structural
reward will use at training time.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from typing import Optional

logger = logging.getLogger(__name__)


COT_PROMPT_TEMPLATE = """You are an expert typography designer. Given a user
request and the gold-standard tool call, write the agent's reasoning trace
that connects them. Your output MUST be:

<think>
<Planning> task type: ...; content C: ...; style su: ...; language: ... </Planning>
<Generate> chosen tool: <NAME>; rationale: <one or two sentences>; params: <JSON dict> </Generate>
<Verify> ... (anticipated checks) </Verify>
<Refine> ... or "no-op" </Refine>
</think>
<answer>
<tool_call>{gold_solution_as_one_line_json}</tool_call>
</answer>

User request: {user_text}
Gold tool call: {gold_solution}
Now produce the reasoning trace."""


def call_remote_llm(prompt: str, model: str,
                    api_key: Optional[str] = None) -> str:
    """Pluggable backend. Defaults to a DeepSeek-compatible endpoint;
    swap the base URL + model name for other providers."""
    from openai import OpenAI
    client = OpenAI(
        api_key=api_key or os.environ.get("LLM_API_KEY"),
        base_url=os.environ.get("LLM_BASE_URL", "https://api.deepseek.com/v1"),
    )
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.6,
        max_tokens=2048,
    )
    return resp.choices[0].message.content


def validate_cot(text: str) -> bool:
    """Reject samples that don't satisfy the structural reward's
    predicate. Must stay in sync with src/grpo/rewards/think_reward.py."""
    import json
    import re
    tags = ["<Planning>", "<Generate>", "<Verify>", "<Refine>",
            "<think>", "</think>", "<answer>", "</answer>",
            "<tool_call>", "</tool_call>"]
    if not all(t in text for t in tags):
        return False

    th = re.search(r"<think>(.*?)</think>", text, re.DOTALL)
    if not th:
        return False
    inner = th.group(1)
    last = -1
    for t in ("<Planning>", "<Generate>", "<Verify>", "<Refine>"):
        i = inner.find(t)
        if i <= last:
            return False
        last = i

    am = re.search(r"<answer>(.*?)</answer>", text, re.DOTALL)
    if not am:
        return False
    bodies = re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", am.group(1),
                        re.DOTALL)
    if not bodies:
        return False
    for body in bodies:
        try:
            obj = json.loads(body)
        except json.JSONDecodeError:
            return False
        if not isinstance(obj, dict):
            return False
        if not {"tool", "inputs", "outputs"}.issubset(obj.keys()):
            return False
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in", dest="inp", required=True,
                        help="Stage-1 output JSONL")
    parser.add_argument("--out", required=True, help="Stage-2 output JSONL")
    parser.add_argument("--model", default="deepseek-reasoner")
    parser.add_argument("--max_samples", type=int, default=10000)
    parser.add_argument("--retries", type=int, default=2)
    args = parser.parse_args()

    written = 0
    with open(args.inp, encoding="utf-8") as src, \
         open(args.out, "w", encoding="utf-8") as dst:
        for line in src:
            if written >= args.max_samples:
                break
            rec = json.loads(line)
            user_text = rec["messages"][0]["content"]
            solution = rec["solution"]
            prompt = COT_PROMPT_TEMPLATE.format(
                user_text=user_text,
                gold_solution=solution,
                gold_solution_as_one_line_json=solution,
            )

            for attempt in range(args.retries + 1):
                try:
                    cot = call_remote_llm(prompt, args.model)
                except Exception as e:
                    logger.warning(f"LLM error: {e}; sleep+retry {attempt}")
                    time.sleep(2 ** attempt)
                    continue
                if validate_cot(cot):
                    rec["messages"].append({"role": "assistant", "content": cot})
                    dst.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    written += 1
                    break
            else:
                logger.info(f"Skipped {rec.get('font_id')} — invalid CoT")

    logger.info(f"Wrote {written} CoT records to {args.out}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
