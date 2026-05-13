"""Shared scaffolding for tool wrappers.

A tool wrapper is a python script with this skeleton:

    from src.tools.base import tool_main

    def run(inputs, outputs, prompt_meta):
        # ... do the heavy lifting ...
        # Write image to outputs["image"]
        return 0

    if __name__ == "__main__":
        tool_main(run)
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from typing import Callable

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO,
                    format="[%(asctime)s] %(levelname)s %(name)s | %(message)s")


def tool_main(run_fn: Callable):
    """Boilerplate CLI entry. Pass it your tool's `run(inputs, outputs, meta)`
    function and it handles arg parsing, IO, exit codes."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True,
                        help="JSON file with the call dict.")
    args = parser.parse_args()

    with open(args.input, encoding="utf-8") as f:
        call = json.load(f)

    inputs = call.get("inputs", {}) or {}
    outputs = call.get("outputs", {}) or {}
    prompt_meta = call.get("prompt_meta", {}) or {}

    try:
        rc = run_fn(inputs, outputs, prompt_meta)
        sys.exit(int(rc or 0))
    except Exception as e:
        logger.exception(f"Tool failed: {e}")
        sys.exit(1)
