"""Filesystem locations.

Everything is relative to the repository root::

    DPRC/codes/                 DPRC model code (networks.py, reconstruction.py, utils/)
    DPRC/pretrain_networks/     model_r.pth, model_g.pth, model_b.pth (not in git)
    data/input.png              default input image
    results/                    default output folder (not in git)
"""

import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DPRC_CODES = os.path.join(REPO_ROOT, "DPRC", "codes")
DPRC_WEIGHTS_DIR = os.path.join(REPO_ROOT, "DPRC", "pretrain_networks")
DEFAULT_IMAGES = os.path.join(REPO_ROOT, "data", "input.png")
DEFAULT_OUT_DIR = os.path.join(REPO_ROOT, "results")


def default_weights(channel: str) -> str:
    return os.path.join(DPRC_WEIGHTS_DIR, f"model_{channel}.pth")


def add_dprc_to_path() -> None:
    """Make the DPRC modules (networks, reconstruction, utils) importable."""
    if DPRC_CODES not in sys.path:
        sys.path.append(DPRC_CODES)
