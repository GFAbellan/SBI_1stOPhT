"""Signal-template registry.

Importing this package registers every built-in template so that
`get_template(name)` can find it. A new template (e.g. `soundwaves.py`,
`turbulence.py`) becomes available pipeline-wide simply by adding an
`import` line below -- `prior.py`, `simulator.py`, the scripts, and
`plot_results.py` need no changes (see `base.py` for why).
"""
from . import bubbles, broken_power_law  # noqa: F401  (registers "bubble_envelope", "broken_power_law")
from .base import SignalTemplate, TEMPLATE_REGISTRY, get_template, register_template

__all__ = [
    "SignalTemplate",
    "TEMPLATE_REGISTRY",
    "get_template",
    "register_template",
]
