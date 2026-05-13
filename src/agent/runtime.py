"""Tool runtime: dispatches font-tool calls as subprocesses, using
file-system blackboard messaging (input.json + UUID-suffixed image
paths) for inter-tool communication.

Two refinements over the simplest "subprocess + JSON" pattern:
  1. Concurrent rollouts: each call gets a fresh UUID working directory
     so parallel GRPO candidates do not collide.
  2. Per-process in-memory cache keyed by (prompt_id, tool-call-hash) so
     successive reward functions reuse the same render instead of
     executing the chain twice per generation.

The cache is intentionally process-local. With multi-GPU training, each
worker has its own cache, which is fine because each generation is
visible to exactly one worker.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import subprocess
import tempfile
import uuid
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


def _hash_calls(calls: List[dict]) -> str:
    body = json.dumps(calls, sort_keys=True, ensure_ascii=False)
    return hashlib.sha1(body.encode("utf-8")).hexdigest()[:12]


class ToolRuntime:
    """Per-process runtime. Construct once, reuse across reward calls."""

    def __init__(self, root_dir: Optional[str] = None,
                 cache_size: int = 512):
        self.root_dir = root_dir or tempfile.mkdtemp(prefix="onefont_runtime_")
        os.makedirs(self.root_dir, exist_ok=True)
        self._cache: Dict[str, str] = {}
        self._cache_size = cache_size

    def _make_key(self, prompt_meta: dict, calls: List[dict]) -> str:
        prompt_id = prompt_meta.get("prompt_id", "anon")
        return f"{prompt_id}:{_hash_calls(calls)}"

    def has_cached(self, key: str) -> bool:
        return key in self._cache

    def get_cached(self, key: str) -> Optional[str]:
        return self._cache.get(key)

    def _evict_if_needed(self):
        if len(self._cache) > self._cache_size:
            # naive FIFO; reward calls are bursty per-batch so LRU
            # gains little.
            for k in list(self._cache.keys())[: len(self._cache) // 4]:
                self._cache.pop(k, None)

    def execute_calls(self, calls: List[dict],
                      prompt_meta: Optional[dict] = None) -> Optional[str]:
        """Execute the tool-call chain. Returns the path of the FINAL
        artifact (the last call's first output) or None on hard failure.

        Chain semantics:
          - Calls are executed in order.
          - "TBG" inputs are resolved by reading the corresponding output
            from a previous call (matched by output key name).
          - Each call's stdio is logged but not piped back; on non-zero
            exit code we abort.
        """
        prompt_meta = prompt_meta or {}
        cache_key = self._make_key(prompt_meta, calls)
        if cache_key in self._cache:
            return self._cache[cache_key]

        work_dir = os.path.join(self.root_dir, uuid.uuid4().hex[:10])
        os.makedirs(work_dir, exist_ok=True)
        prompt_meta = dict(prompt_meta)
        prompt_meta["cache_key"] = cache_key
        prompt_meta["work_dir"] = work_dir

        produced: Dict[str, str] = {}
        last_artifact: Optional[str] = None

        for i, call in enumerate(calls):
            resolved = self._resolve_tbgs(call, produced, work_dir, i)
            ok = self._invoke_tool(resolved, work_dir)
            if not ok:
                logger.warning(f"Call {i} ({call.get('tool')}) failed.")
                return None
            for out_name, out_path in (resolved.get("outputs") or {}).items():
                produced[out_name] = out_path
                last_artifact = out_path

        if last_artifact:
            self._cache[cache_key] = last_artifact
            self._evict_if_needed()
        return last_artifact

    def _resolve_tbgs(
        self,
        call: dict,
        produced: Dict[str, str],
        work_dir: str,
        index: int,
    ) -> dict:
        """Replace 'TBG' inputs/outputs with concrete paths. 'TBG' inputs
        are matched by key-name lookup in `produced`."""
        out = json.loads(json.dumps(call))  # deep copy

        out_specs = out.get("outputs") or {}
        for k, v in list(out_specs.items()):
            if v == "TBG" or not v:
                ext = ".png" if "image" in k or "img" in k else ".json"
                out_specs[k] = os.path.join(
                    work_dir, f"{index}_{k}{ext}"
                )
        out["outputs"] = out_specs

        in_specs = out.get("inputs") or {}
        for k, v in list(in_specs.items()):
            if v == "TBG":
                if k in produced:
                    in_specs[k] = produced[k]
        out["inputs"] = in_specs
        return out

    def _invoke_tool(self, call: dict, work_dir: str) -> bool:
        """Dispatch to src/tools/<tool>.py via subprocess."""
        from ..tools.registry import resolve_tool_script

        tool_name = call.get("tool")
        script = resolve_tool_script(tool_name)
        if script is None:
            logger.warning(f"No script for tool '{tool_name}'")
            return False

        input_path = os.path.join(work_dir, "input.json")
        with open(input_path, "w", encoding="utf-8") as f:
            json.dump(call, f, ensure_ascii=False)

        # CRITICAL: subprocess MUST use the SAME interpreter as the parent
        # (sys.executable). Using a bare "python" finds whatever is first
        # on $PATH, which in conda setups is rarely the env that has
        # torch / PIL / etc. installed.
        import sys as _sys
        try:
            proc = subprocess.run(
                [_sys.executable, script, "--input", input_path],
                cwd=os.path.dirname(script) or ".",
                capture_output=True,
                text=True,
                timeout=180,
            )
        except subprocess.TimeoutExpired:
            logger.warning(f"Tool {tool_name} timeout.")
            return False

        if proc.returncode != 0:
            logger.warning(
                f"Tool {tool_name} exit {proc.returncode}: {proc.stderr[:200]}"
            )
            return False
        return True
