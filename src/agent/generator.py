"""Global generator: extract tool calls from <answer> and dispatch them
via ToolRuntime. Records the last tool name so the planner can attribute
nodes in its DAG.

Includes three layers of tool_call recovery so a slightly-off policy
output still drives the runtime:
  1. Preferred: <answer><tool_call>{...}</tool_call></answer>
  2. <tool_call> blocks anywhere in the agent output
  3. Any balanced { ... } blob with a `tool` key (brace-depth scan)
"""

from __future__ import annotations

import json
import logging
import re
from typing import List, Optional

from .runtime import ToolRuntime

logger = logging.getLogger(__name__)

_ANSWER_PAT = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
_TOOL_CALL_PAT = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)


class GlobalGenerator:
    def __init__(self, runtime: Optional[ToolRuntime] = None):
        self.runtime = runtime or ToolRuntime()
        self.last_tool_used: Optional[str] = None

    @staticmethod
    def _find_jsons_in(text: str) -> List[dict]:
        """Scan `text` for balanced {...} blobs that parse as dicts with a
        `tool` key. Uses brace-depth tracking (not regex) so nested
        `{"inputs":{...}}` is matched as one unit.
        """
        out: List[dict] = []
        i = 0
        n = len(text)
        while i < n:
            if text[i] != "{":
                i += 1
                continue
            depth = 0
            in_string = False
            escape = False
            start = i
            j = i
            while j < n:
                ch = text[j]
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == '"':
                    in_string = not in_string
                elif not in_string:
                    if ch == "{":
                        depth += 1
                    elif ch == "}":
                        depth -= 1
                        if depth == 0:
                            body = text[start:j + 1]
                            try:
                                obj = json.loads(body)
                                if isinstance(obj, dict) and "tool" in obj:
                                    out.append(obj)
                            except json.JSONDecodeError:
                                pass
                            i = j + 1
                            break
                j += 1
            else:
                i = n
        return out

    def _parse_calls(self, agent_output: str) -> List[dict]:
        calls: List[dict] = []
        am = _ANSWER_PAT.search(agent_output)
        if am:
            for body in _TOOL_CALL_PAT.findall(am.group(1)):
                try:
                    obj = json.loads(body)
                    if isinstance(obj, dict):
                        calls.append(obj)
                except json.JSONDecodeError:
                    logger.warning(f"Bad tool_call JSON: {body[:80]!r}")
            if calls:
                return calls

        for body in _TOOL_CALL_PAT.findall(agent_output):
            try:
                obj = json.loads(body)
                if isinstance(obj, dict):
                    calls.append(obj)
            except json.JSONDecodeError:
                continue
        if calls:
            logger.info("recovered tool_call(s) from outside <answer>.")
            return calls

        calls = self._find_jsons_in(agent_output)
        if calls:
            logger.info("recovered raw JSON tool_call(s) from agent output.")
        return calls

    def __call__(self, parsed, agent_output: str) -> Optional[str]:
        """Execute the first non-refinement tool call and return the
        rendered image path.

        Refinement calls are deferred to LocalRefiner — they are filtered
        out here so that the global generation stage produces one composite
        glyph image.
        """
        calls = self._parse_calls(agent_output)
        global_calls = [c for c in calls
                        if c.get("tool") != "local_refiner"]
        if not global_calls:
            return None

        # Run the first global call; subsequent calls are treated as
        # chained post-processing by the runtime, which returns the
        # final artifact of the chain.
        self.last_tool_used = global_calls[0].get("tool")

        prompt_meta = {
            "target_text": parsed.target_text,
            "content": parsed.content,
            "style_prompt": ", ".join(parsed.style) or parsed.raw_text,
            "language": parsed.language,
        }
        return self.runtime.execute_calls(global_calls, prompt_meta)
