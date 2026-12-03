"""Scheduling schemes, keyed by the name used on the command line (``--scheme``)."""

from .predictive_headroom import PredictiveHeadroom
from .static import OSDVFS, Baseline, Concurrent, Sequential, StaticSchedule
from .threshold_dwell import ThresholdDwell
from .trajectory import ThermalTrajectoryScheduler

SCHEMES = {
    "threshold_dwell": ThresholdDwell,
    "predictive_headroom": PredictiveHeadroom,
    "concurrent": Concurrent,
    "baseline": Baseline,
    "sequential": Sequential,
    "dvfs": OSDVFS,
}

__all__ = [
    "OSDVFS",
    "SCHEMES",
    "Baseline",
    "Concurrent",
    "PredictiveHeadroom",
    "Sequential",
    "StaticSchedule",
    "ThermalTrajectoryScheduler",
    "ThresholdDwell",
]
