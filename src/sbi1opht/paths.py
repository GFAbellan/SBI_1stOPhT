"""Repo-relative path resolution.

The package lives at `<repo>/src/sbi1opht/`; static inputs, configs, and
run outputs live at the repo root in `data/`, `config/`, `outputs/`. Anchoring
on `__file__` works for both editable installs (`pip install -e .`, which map
back to the source tree) and direct execution from the repo.
"""
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_ROOT.parent.parent
DATA_DIR = REPO_ROOT / "data"
CONFIG_DIR = REPO_ROOT / "config"
OUTPUTS_DIR = REPO_ROOT / "outputs"
