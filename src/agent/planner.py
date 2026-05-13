"""Graph-Based Planner.

Drives the agent loop:
    Aggregate -> Generate -> Verify -> [seed-retry Generate | Refine] x N

Implemented as an explicit DAG state machine. Each operation is a node
holding its produced artifact (parsed request, rendered image path, or
verification report). Edges record which tool/action was taken.

Backtracking policy on verification failure (in order):
  1. Seed-retry: cheaper — re-run the global generator with a fresh
     seed via a hint injected into the tool_call JSON.
  2. Local refine: drop to per-glyph re-rendering of the failing
     glyphs only.

Both pathways are bounded by `max_backtracks` to cap cost.
"""

from __future__ import annotations

import logging
import os
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional

from .aggregator import Aggregator, ParsedRequest
from .verifier import Verifier, VerifyReport

logger = logging.getLogger(__name__)


def _inject_seed_hint(agent_output: str, new_seed: int) -> str:
    """Patch the agent's <tool_call> JSON to add/replace a `seed` field
    inside `inputs`. Minimal-edit textual rewrite — we deliberately do
    NOT reparse-and-redump the JSON, to keep the rest of the agent
    output byte-identical for downstream logging.
    """
    import re
    def _patch_one(m: re.Match) -> str:
        body = m.group(1)
        if '"seed"' in body:
            return m.group(0)
        new_body = re.sub(
            r'("inputs"\s*:\s*\{)',
            rf'\1"seed": {new_seed}, ',
            body,
            count=1,
        )
        return f"<tool_call>{new_body}</tool_call>"
    return re.sub(
        r"<tool_call>(.*?)</tool_call>", _patch_one, agent_output, flags=re.DOTALL
    )


class NodeKind(Enum):
    AGGREGATE = "aggregate"
    GLOBAL_GEN = "global_generate"
    LOCAL_REFINE = "local_refine"
    VERIFY = "verify"


@dataclass
class PlanNode:
    """One node in the planning DAG.

    `state` is the artifact produced by this node:
      - AGGREGATE  -> ParsedRequest
      - GLOBAL_GEN -> path to a rendered composite image
      - LOCAL_REFINE -> path to a refined image (same canvas, one glyph fixed)
      - VERIFY -> VerifyReport
    """
    id: str
    kind: NodeKind
    state: object
    parents: List[str] = field(default_factory=list)
    target_glyphs: List[str] = field(default_factory=list)
    tool_name: Optional[str] = None
    elapsed_s: float = 0.0


@dataclass
class PlanResult:
    final_image: Optional[str]
    success: bool
    nodes: List[PlanNode]
    n_backtracks: int

    def summary(self) -> str:
        kinds = [n.kind.value for n in self.nodes]
        return (f"PlanResult(success={self.success}, "
                f"nodes={len(self.nodes)}, "
                f"backtracks={self.n_backtracks}, "
                f"path={'->'.join(kinds)})")


class GraphBasedPlanner:
    """Composes generator + refiner + verifier behind a single .run() call."""

    def __init__(
        self,
        generator,
        refiner,
        verifier: Optional[Verifier] = None,
        max_backtracks: int = 3,
        seed_retries: int = 1,
    ):
        self.aggregator = Aggregator()
        self.generator = generator
        self.refiner = refiner
        self.verifier = verifier or Verifier()
        self.max_backtracks = max_backtracks
        self.seed_retries = seed_retries

    def run(self, agent_output: str, user_input: str = "") -> PlanResult:
        nodes: List[PlanNode] = []
        n_backtracks = 0

        parsed = self.aggregator(agent_output, user_input=user_input)
        agg = PlanNode(
            id=str(uuid.uuid4()),
            kind=NodeKind.AGGREGATE,
            state=parsed,
        )
        nodes.append(agg)
        logger.info(f"[AGG] task={parsed.task_type} content={parsed.content}")

        t0 = time.time()
        global_img = self.generator(parsed, agent_output)
        gen = PlanNode(
            id=str(uuid.uuid4()),
            kind=NodeKind.GLOBAL_GEN,
            state=global_img,
            parents=[agg.id],
            tool_name=self.generator.last_tool_used,
            elapsed_s=time.time() - t0,
        )
        nodes.append(gen)
        logger.info(f"[GEN] tool={gen.tool_name} -> {global_img}")

        current_artifact_id = gen.id
        current_img = global_img
        style_prompt = ", ".join(parsed.style) or parsed.raw_text

        for _ in range(self.max_backtracks + 1):
            if current_img is None or not os.path.exists(current_img):
                logger.warning("No artifact to verify; aborting.")
                break

            t0 = time.time()
            report = self.verifier(
                img_path=current_img,
                target_chars=parsed.content,
                style_prompt=style_prompt,
            )
            ver = PlanNode(
                id=str(uuid.uuid4()),
                kind=NodeKind.VERIFY,
                state=report,
                parents=[current_artifact_id],
                elapsed_s=time.time() - t0,
            )
            nodes.append(ver)
            logger.info(f"[VER] {report.reason()}")

            if report.passed:
                return PlanResult(
                    final_image=current_img,
                    success=True,
                    nodes=nodes,
                    n_backtracks=n_backtracks,
                )

            if n_backtracks >= self.max_backtracks:
                logger.info("Max backtracks reached; returning best effort.")
                break

            # Cheaper retry first: re-run the global generator with a
            # fresh seed hint injected into the tool_call.
            seed_retries_used = sum(
                1 for n in nodes
                if n.kind == NodeKind.GLOBAL_GEN and n.id != gen.id
            )
            if seed_retries_used < self.seed_retries:
                t0 = time.time()
                retry_seed = 1000 * (seed_retries_used + 1) + n_backtracks
                self.generator.runtime._cache.clear()  # force re-execution
                retry_img = self.generator(
                    parsed, _inject_seed_hint(agent_output, retry_seed)
                )
                retry_node = PlanNode(
                    id=str(uuid.uuid4()),
                    kind=NodeKind.GLOBAL_GEN,
                    state=retry_img,
                    parents=[ver.id],
                    tool_name=self.generator.last_tool_used,
                    elapsed_s=time.time() - t0,
                )
                nodes.append(retry_node)
                logger.info(f"[GEN-retry seed={retry_seed}] -> {retry_img}")

                current_artifact_id = retry_node.id
                current_img = retry_img
                n_backtracks += 1
                continue

            # Drop to per-glyph local refine.
            t0 = time.time()
            refined_img = self.refiner(
                base_image=current_img,
                failing_glyphs=report.failing_glyphs,
                parsed=parsed,
                report=report,
            )
            ref = PlanNode(
                id=str(uuid.uuid4()),
                kind=NodeKind.LOCAL_REFINE,
                state=refined_img,
                parents=[current_artifact_id, ver.id],
                target_glyphs=report.failing_glyphs,
                tool_name="local_refiner",
                elapsed_s=time.time() - t0,
            )
            nodes.append(ref)
            logger.info(f"[REF] glyphs={report.failing_glyphs} -> {refined_img}")

            current_artifact_id = ref.id
            current_img = refined_img
            n_backtracks += 1

        return PlanResult(
            final_image=current_img,
            success=False,
            nodes=nodes,
            n_backtracks=n_backtracks,
        )
