"""Signal-template registry.

Importing this package registers every built-in template so that
`get_template(name, parametrization)` can find it. A new template (e.g. `soundwaves.py`,
`turbulence.py`) becomes available pipeline-wide simply by adding an
`import` line below -- `prior.py`, `simulator.py`, the scripts, and
`plot_results.py` need no changes (see `base.py` for why).
"""
from . import bubbles  # noqa: F401  (registers "bubble_envelope", "cosmo" and "peak" parametrizations)
from .base import (
    DEFAULT_PARAMETRIZATION,
    SignalTemplate,
    TEMPLATE_REGISTRY,
    alternate_param_names,
    get_template,
    register_template,
)

__all__ = [
    "DEFAULT_PARAMETRIZATION",
    "SignalTemplate",
    "TEMPLATE_REGISTRY",
    "alternate_param_names",
    "get_template",
    "register_template",
]
