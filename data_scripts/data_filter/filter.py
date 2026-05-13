"""Stage 3: filter records by Consistency / Normativity / Redundancy.

Each record gets a small quality score; records below `--min_quality`
sub-checks are dropped.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from collections import Counter

logger = logging.getLogger(__name__)


def consistency_ok(record) -> bool:
    """messages[-1] (assistant CoT) must reference the same tool as
    record.solution. Catches LLM hallucinations where reasoning diverges
    from the gold call."""
    if len(record.get("messages", [])) < 2:
        return False
    cot = record["messages"][-1]["content"]
    try:
        sol = json.loads(record["solution"])
        tool_name = sol.get("tool")
    except (json.JSONDecodeError, AttributeError):
        return False
    return tool_name is not None and tool_name in cot


def normativity_ok(record) -> bool:
    """Hard format constraints on the CoT (same predicate as
    reasoning_generation/generate_cot.validate_cot)."""
    if len(record.get("messages", [])) < 2:
        return False
    cot = record["messages"][-1]["content"]
    required = ("<think>", "</think>", "<answer>", "</answer>",
                "<tool_call>", "</tool_call>",
                "<Planning>", "<Generate>", "<Verify>", "<Refine>")
    return all(t in cot for t in required)


def dedup_key(record) -> str:
    """Stable hash over (user_text, solution) for redundancy detection."""
    user_text = record["messages"][0]["content"]
    sol = record["solution"]
    return hashlib.sha1(f"{user_text}||{sol}".encode("utf-8")).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in", dest="inp", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--min_quality", type=int, default=2,
                        help="record needs at least this many passing checks")
    args = parser.parse_args()

    seen = set()
    n_in = 0
    n_out = 0
    lang_counter: Counter = Counter()

    with open(args.inp, encoding="utf-8") as src, \
         open(args.out, "w", encoding="utf-8") as dst:
        for line in src:
            n_in += 1
            rec = json.loads(line)
            checks = (consistency_ok(rec), normativity_ok(rec))
            n_pass = sum(checks)

            key = dedup_key(rec)
            if key in seen:
                continue
            if n_pass < args.min_quality:
                continue

            seen.add(key)
            dst.write(line)
            n_out += 1
            lang_counter[rec.get("language", "?")] += 1

    logger.info(f"Kept {n_out}/{n_in} records; per-language: {dict(lang_counter)}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
