"""Astrophysical-foreground registry.

Importing this package registers every built-in foreground so that
`get_foreground(name)` can find it -- exactly like `templates/__init__.py`
registers signal templates. The five foregrounds of arXiv:2607.15219:
"WD", "SOBHB", "ExWD" (analytic), "EMRI" (tabulated, free amplitude) and
"MBHB" (tabulated, fixed).
"""
from . import analytic, tabulated  # noqa: F401  (registers WD/SOBHB/ExWD, EMRI/MBHB)
from .base import FOREGROUND_REGISTRY, ForegroundTemplate, get_foreground, get_foregrounds, register_foreground

__all__ = [
    "ForegroundTemplate",
    "FOREGROUND_REGISTRY",
    "get_foreground",
    "get_foregrounds",
    "register_foreground",
]
