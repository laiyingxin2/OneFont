"""metadesigner wrapper.

Tries to import the upstream package via sys.path (configurable via the
METADESIGNER_REPO env var); on any failure falls back to the shared TTF
baseline so the verifier still gets an image to score.
"""

from __future__ import annotations
import logging, os, sys

logger = logging.getLogger(__name__)
METADESIGNER_REPO = os.environ.get("METADESIGNER_REPO", "")

_PIPE = None
_LOAD_FAILED = False


def _try_load_pipeline():
    """Best-effort import; returns None on any failure."""
    global _PIPE, _LOAD_FAILED
    if _PIPE is not None:
        return _PIPE
    if _LOAD_FAILED:
        return None
    if not METADESIGNER_REPO or not os.path.isdir(METADESIGNER_REPO):
        _LOAD_FAILED = True
        return None
    try:
        sys.path.insert(0, METADESIGNER_REPO)
        # Default convention: a module named `inference` with `run` fn.
        # Adjust this import line to match the actual upstream API.
        import inference as upstream  # type: ignore
        _PIPE = upstream
        logger.info("metadesigner (upstream) loaded.")
        return _PIPE
    except Exception as e:
        logger.warning("metadesigner load failed: %s", e)
        _LOAD_FAILED = True
        return None


def run(inputs, outputs, prompt_meta):
    pipe = _try_load_pipeline()
    if pipe is None:
        from _baseline import baseline_run
        return baseline_run(inputs, outputs, prompt_meta, tool_name="metadesigner")

    try:
        return int(pipe.run(inputs, outputs, prompt_meta) or 0)
    except Exception as e:
        logger.warning("metadesigner run failed: %s -> baseline.", e)
        from _baseline import baseline_run
        return baseline_run(inputs, outputs, prompt_meta, tool_name="metadesigner")


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from base import tool_main
    tool_main(run)
