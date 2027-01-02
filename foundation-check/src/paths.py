"""Repo-relative paths. All new work lives under foundation-check/."""
from pathlib import Path

FC = Path(__file__).resolve().parents[1]
REPO = FC.parent
COLAB = REPO / "colab"
SRC = REPO / "src"
PREREG = FC / "preregistered" / "reading.md"
HAB_SPLIT = FC / "src" / "hab_split.csv"
