"""Scheduling schemes, keyed by the name used on the command line (``--scheme``)."""
from .predictive_headroom import PredictiveHeadroom
from .static import Baseline, Concurrent, OSDVFS, Sequential, StaticSchedule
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
    "SCHEMES",
    "StaticSchedule", "Concurrent", "Baseline", "OSDVFS", "Sequential",
    "ThermalTrajectoryScheduler", "ThresholdDwell", "PredictiveHeadroom",
]
