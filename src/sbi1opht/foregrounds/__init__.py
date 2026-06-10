"""Astrophysical-foreground registry (empty today; see `base.py`).

A future foreground module registers itself by being imported here, exactly
like `templates/__init__.py` registers signal templates.
"""
from .base import FOREGROUND_REGISTRY, ForegroundTemplate, get_foreground, register_foreground

__all__ = [
    "ForegroundTemplate",
    "FOREGROUND_REGISTRY",
    "get_foreground",
    "register_foreground",
]
