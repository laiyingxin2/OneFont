"""GRPO Stage-2 trainer for OneFont.

Wires the system prompt + reward registry + Qwen2.5-VL processor into a
`trl.GRPOTrainer`. The trainer:

  - per prompt, samples G completions
  - calls each registered reward function (which receives extra dataset
    columns as kwargs)
  - multiplies each reward by its weight (DEFAULT_WEIGHTS or yaml
    override) and sums them
  - normalises the sum into a group-relative advantage
  - updates the policy with the PPO-style clipped GRPO objective with
    a KL penalty against a frozen reference model

Vision-Language compatibility note:
   `trl.GRPOTrainer`'s native VLM support stabilised in trl>=0.17.
   Earlier versions mis-batch image tokens; the version guard below
   raises a clear error in that case.
"""

from __future__ import annotations

import argparse
import logging
from typing import Any, Dict, List

import yaml

from .rewards import reward_funcs_registry, DEFAULT_WEIGHTS
from .system_prompt import build_system_prompt
from .tool_registry import build_tool_descriptions

logger = logging.getLogger(__name__)


def load_config(path: str) -> Dict[str, Any]:
    with open(path) as f:
        return yaml.safe_load(f)


def build_dataset(jsonl_path: str, system_prompt: str):
    """Load a JSONL training file and inject the current system prompt.

    Expected per-line schema:
        {"messages": [{role, content}, ...],
         "solution": <expert tool-call JSON string>,
         "prompt_meta": {"target_text": ..., "style_prompt": ...},
         "images": [<path>, ...]}        # optional
    """
    from datasets import load_dataset
    ds = load_dataset("json", data_files=jsonl_path, split="train")

    def add_system(example):
        """ALWAYS replace any pre-existing system message with the current
        system_prompt. Stale baked-in prompts in older JSONL files would
        desync the policy format from the format the rewards score."""
        msgs = list(example["messages"])
        if msgs and msgs[0].get("role") == "system":
            msgs = msgs[1:]
        msgs = [{"role": "system", "content": system_prompt}] + msgs
        example["messages"] = msgs
        return example

    return ds.map(add_system)


def _resolve_rewards(cfg: Dict[str, Any]):
    """Resolve (callables, weights) lists from the yaml config.

    yaml format:
        reward_funcs: "think tool style visual"
        reward_weights:
          think:  1.0
          tool:   1.0
          style:  0.8
          visual: 0.5
    """
    names: List[str] = cfg["reward_funcs"].split()
    user_weights: Dict[str, float] = dict(DEFAULT_WEIGHTS)
    user_weights.update(cfg.get("reward_weights") or {})

    fns = []
    weights = []
    for n in names:
        if n not in reward_funcs_registry:
            raise KeyError(
                f"Unknown reward '{n}'. "
                f"Available: {list(reward_funcs_registry)}"
            )
        if n not in user_weights:
            raise KeyError(f"Missing weight for reward '{n}' in yaml.")
        fns.append(reward_funcs_registry[n])
        weights.append(float(user_weights[n]))
    logger.info("Active rewards: %s", list(zip(names, weights)))
    return fns, weights


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True,
                        help="path to training_args.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    logger.info(f"Loaded config: {cfg}")

    tool_desc = build_tool_descriptions()
    system_prompt = build_system_prompt(tool_desc)

    reward_funcs, reward_weights = _resolve_rewards(cfg)

    dataset = build_dataset(cfg["train_dataset"], system_prompt)

    from transformers import AutoProcessor
    processor = AutoProcessor.from_pretrained(
        cfg["model_name_or_path"], trust_remote_code=True
    )

    import trl
    from packaging.version import Version
    from trl import GRPOConfig

    if Version(trl.__version__) < Version("0.17"):
        raise RuntimeError(
            f"trl {trl.__version__} predates stable VLM support in "
            f"GRPOTrainer. Upgrade to trl>=0.17."
        )
    from trl import GRPOTrainer

    grpo_cfg_kwargs = dict(
        output_dir=cfg["output_dir"],
        learning_rate=float(cfg.get("learning_rate", 4e-5)),
        weight_decay=float(cfg.get("weight_decay", 1.0)),
        num_train_epochs=int(cfg.get("num_train_epochs", 5)),
        per_device_train_batch_size=int(cfg.get("batch_size", 1)),
        gradient_accumulation_steps=int(cfg.get("grad_accum", 4)),
        max_prompt_length=int(cfg.get("max_prompt_length", 2048)),
        max_completion_length=int(cfg.get("max_completion_length", 1024)),
        num_generations=int(cfg.get("num_generations", 4)),
        reward_weights=reward_weights,
        beta=float(cfg.get("kl_beta", 0.04)),
        epsilon=float(cfg.get("clip_epsilon", 0.2)),
        bf16=True,
        gradient_checkpointing=bool(cfg.get("gradient_checkpointing", True)),
        logging_steps=int(cfg.get("logging_steps", 10)),
        save_steps=int(cfg.get("save_steps", 200)),
        resume_from_checkpoint=bool(cfg.get("resume_from_checkpoint", True)),
    )
    if cfg.get("clip_epsilon_high") is not None:
        try:
            grpo_cfg_kwargs["epsilon_high"] = float(cfg["clip_epsilon_high"])
        except Exception:
            logger.warning("epsilon_high unsupported by this GRPOConfig; ignoring.")
    attn_impl = cfg.get("attn_implementation")
    if attn_impl:
        grpo_cfg_kwargs["model_init_kwargs"] = {"attn_implementation": attn_impl}

    grpo_cfg = GRPOConfig(**grpo_cfg_kwargs)

    trainer_kwargs = dict(
        model=cfg["model_name_or_path"],
        processing_class=processor,
        reward_funcs=reward_funcs,
        args=grpo_cfg,
        train_dataset=dataset,
    )
    if cfg.get("reference_model_path"):
        trainer_kwargs["ref_model"] = cfg["reference_model_path"]

    trainer = GRPOTrainer(**trainer_kwargs)
    trainer.train()
    trainer.save_model(cfg["output_dir"])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="[%(asctime)s] %(levelname)s | %(message)s")
    main()
