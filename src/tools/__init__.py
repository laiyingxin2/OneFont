"""Font-tool wrappers.

Each tool is a standalone python script invoked as a subprocess by
ToolRuntime. The script:
  1. Reads its call dict from `--input <path>.json`
  2. Loads its underlying model (the heavy lifting)
  3. Writes its output to the paths declared in call['outputs']
  4. Exits 0 on success, non-zero on failure.

Script-level isolation is intentional: each font model has its own
conda env / CUDA version / weights, and forcing them into a single
process leads to dependency hell. The subprocess overhead is a fair
trade for sanity.

When adding a new tool:
  1. Add a ToolSpec entry in src/grpo/tool_registry.py
  2. Create src/tools/<name>.py exposing `run(inputs, outputs, prompt_meta)`
  3. Add a path mapping in src/tools/registry.py
"""
