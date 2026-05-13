"""Maps tool-name strings to the python script that wraps the model.

The strings here must match the keys in src/grpo/tool_registry.py.
The paths are resolved relative to this file's directory.
"""

from __future__ import annotations

import os
from typing import Optional

_BASE = os.path.dirname(os.path.abspath(__file__))

# Each entry points to a script invokable as
#   python <script> --input <json>
SCRIPT_MAP = {
    "anytext":          os.path.join(_BASE, "anytext.py"),
    "textdiffuser":     os.path.join(_BASE, "textdiffuser.py"),
    "textdiffuser2":    os.path.join(_BASE, "textdiffuser2.py"),
    "fontdiffuser":     os.path.join(_BASE, "fontdiffuser.py"),
    "dgfont":           os.path.join(_BASE, "dgfont.py"),
    "lffont":           os.path.join(_BASE, "lffont.py"),
    "attribute2font":   os.path.join(_BASE, "attribute2font.py"),
    "svgformer":        os.path.join(_BASE, "svgformer.py"),
    "deepvecfontv2":    os.path.join(_BASE, "deepvecfontv2.py"),
    "dualvector":       os.path.join(_BASE, "dualvector.py"),
    "wordart_designer": os.path.join(_BASE, "wordart_designer.py"),
    "metadesigner":     os.path.join(_BASE, "metadesigner.py"),
    "local_refiner":    os.path.join(_BASE, "local_refiner.py"),
}


def resolve_tool_script(name: str) -> Optional[str]:
    p = SCRIPT_MAP.get(name)
    if p and os.path.exists(p):
        return p
    return None
