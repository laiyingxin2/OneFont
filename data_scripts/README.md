# FontBench Construction Pipeline

Four sequential scripts:

```
data_scripts/
├── font_collection/        # Stage 1: collect fonts + fine-tune tool models
│   └── collect_and_label.py
├── reasoning_generation/   # Stage 2: CoT via a teacher LLM
│   └── generate_cot.py
├── data_filter/            # Stage 3: dedup, copyright, expert review
│   └── filter.py
└── format_conversion/      # Stage 4: SFT JSONL + GRPO JSONL
    └── convert.py
```

Outputs:

- `data/fontbench_sft.jsonl`        -- pairs for Stage-1 SFT
- `data/fontbench_grpo_train.jsonl` -- subset with verified CoT for Stage-2 GRPO
- `data/fontbench_grpo_val.jsonl`   -- held-out validation
- `data/fontbench_grpo_test.jsonl`  -- held-out test
