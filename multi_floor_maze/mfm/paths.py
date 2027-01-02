"""Shared locations relative to the source tree."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
DEMOS_DIR = OUTPUTS / "demos"
EVALS_DIR = OUTPUTS / "evals"
MAPS_DIR = OUTPUTS / "level_maps"
FIGURES_DIR = ROOT.parent / "docs" / "figures"
FORMULAS_DIR = ROOT.parent / "assets" / "formulas"
DATASETS_DIR = ROOT.parent / "datasets"
