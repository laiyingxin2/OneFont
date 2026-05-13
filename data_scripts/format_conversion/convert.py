"""Stage 4: split filtered records into SFT / GRPO / val / test JSONL.

SFT (LLaMA-Factory) expects:
    {"messages": [{"role": "user", ...}, {"role": "assistant", ...}],
     "images": [<path>, ...]}

GRPO (TRL) expects:
    {"messages": [{"role": "system", ...}, {"role": "user", ...}],
     "solution": <expert tool call as JSON string>,
     "prompt_meta": {...},
     "images": [<path>, ...]}

GRPO does NOT include the assistant turn — the policy generates it.
The assistant CoT from Stage 2 is only used for SFT and (optionally) for
the expert-match bonus inside the tool-compliance reward when
ONEFONT_TOOL_EXPERT_BONUS=1 is set.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
from pathlib import Path

logger = logging.getLogger(__name__)


def _collect_images(rec) -> list:
    """Return list[str] of image paths from rec. Accepts both
    `prompt_meta.image` (singular) and `prompt_meta.images` (list)
    for back-compat with older outputs."""
    pm = rec.get("prompt_meta", {}) or {}
    if "images" in pm and isinstance(pm["images"], list):
        return list(pm["images"])
    if "image" in pm:
        return [pm["image"]]
    return []


def to_sft(rec):
    out = {
        "messages": rec["messages"],   # user + assistant
    }
    imgs = _collect_images(rec)
    if imgs:
        out["images"] = imgs
    return out


def to_grpo(rec):
    # Drop the assistant turn — policy will generate it.
    msgs = [m for m in rec["messages"] if m["role"] != "assistant"]
    out = {
        "messages": msgs,
        "solution": rec["solution"],
        "prompt_meta": rec.get("prompt_meta", {}),
    }
    imgs = _collect_images(rec)
    if imgs:
        out["images"] = imgs
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in", dest="inp", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--split", default="8:1:1",
                        help="train:val:test ratio")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    ratios = [int(x) for x in args.split.split(":")]
    s = sum(ratios)
    train_p, val_p, test_p = (r / s for r in ratios)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(args.seed)
    with open(args.inp, encoding="utf-8") as f:
        records = [json.loads(l) for l in f]
    rng.shuffle(records)

    n = len(records)
    n_train = int(n * train_p)
    n_val = int(n * val_p)
    splits = {
        "train": records[:n_train],
        "val": records[n_train:n_train + n_val],
        "test": records[n_train + n_val:],
    }

    for split_name, recs in splits.items():
        with open(outdir / f"fontbench_sft_{split_name}.jsonl", "w") as f:
            for r in recs:
                f.write(json.dumps(to_sft(r), ensure_ascii=False) + "\n")
        with open(outdir / f"fontbench_grpo_{split_name}.jsonl", "w") as f:
            for r in recs:
                f.write(json.dumps(to_grpo(r), ensure_ascii=False) + "\n")
        logger.info(f"{split_name}: {len(recs)} records")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
