"""Filesystem locations.

This project expects to sit inside a larger checkout next to the DPRC code::

    <repo root>/
        DPRC/codes/                 DPRC model code (networks.py, reconstruction.py, utils/)
        DPRC/pretrain_networks/     model_r.pth, model_g.pth, model_b.pth
        ICCD_2026/input.png         default input image
        thermal_management/         this project
            results/                default output folder
"""

import os
import sys

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_ROOT = os.path.dirname(PROJECT_DIR)

DPRC_CODES = os.path.join(REPO_ROOT, "DPRC", "codes")
DPRC_WEIGHTS_DIR = os.path.join(REPO_ROOT, "DPRC", "pretrain_networks")
DEFAULT_IMAGES = os.path.join(REPO_ROOT, "ICCD_2026", "input.png")
DEFAULT_OUT_DIR = os.path.join(PROJECT_DIR, "results")


def default_weights(channel: str) -> str:
    return os.path.join(DPRC_WEIGHTS_DIR, f"model_{channel}.pth")


def add_dprc_to_path() -> None:
    """Make the DPRC modules (networks, reconstruction, utils) importable."""
    if DPRC_CODES not in sys.path:
        sys.path.append(DPRC_CODES)
