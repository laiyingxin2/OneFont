"""OneFont inference-time agent package.

Modules:
  aggregator.py  -- parses user request into (task, content, style, lang)
  generator.py   -- routes a tool_call to ToolRuntime
  refiner.py     -- per-glyph correction tool invocation
  verifier.py    -- coverage / OCR / aesthetic gates
  planner.py     -- DAG state machine that wires the above with
                    selective backtracking on verification failure
  runtime.py     -- subprocess-based tool dispatcher with file-system
                    blackboard messaging and per-call cache
"""
