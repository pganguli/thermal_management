"""Threshold Dwell: consolidate when the temperature reaches theta_hi.

Arm = (theta_hi, theta_lo, d_s, d_c):
  theta_hi  trip temperature (C): consolidate onto one core at or above this
  theta_lo  recover temperature (C): spread back to four cores at or below this
  d_s       minimum time (s) to stay consolidated on one core
  d_c       minimum time (s) to stay spread on four cores
"""

from typing import TYPE_CHECKING, Any, Sequence, Tuple

from .._typing import JobsRemain
from .bandit import Arm
from .trajectory import ThermalTrajectoryScheduler

if TYPE_CHECKING:
    from .._typing import Platform

# Centre of the arm search; edit to taste.
DEFAULT_ANCHOR = (44.5, 42.0, 4.0, 10.0)
# How far the search reaches from the centre in each parameter.
DEFAULT_HALF_WIDTH = (1.0, 2.0, 2.0, 2.0)
# Hard limits each parameter is clipped to. With these values theta_hi >= 44.0
# and theta_lo <= 43.0, so every arm keeps at least a 1 C gap.
DEFAULT_BOUNDS = (
    (44.0, 48.0),
    (37.0, 43.0),
    (1.0, 20.0),
    (1.0, 20.0),
)


class ThresholdDwell(ThermalTrajectoryScheduler):
    name = "threshold_dwell"
    param_names = ("theta_hi", "theta_lo", "d_s", "d_c")

    def __init__(
        self,
        platform: "Platform",
        worker_pids: Sequence[int],
        cores: Sequence[int],
        jobs_remain: JobsRemain,
        anchor: Sequence[float] = DEFAULT_ANCHOR,
        half_width: Sequence[float] = DEFAULT_HALF_WIDTH,
        bounds: Sequence[Tuple[float, float]] = DEFAULT_BOUNDS,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            platform, worker_pids, cores, jobs_remain, anchor, half_width, bounds, **kwargs
        )

    def check_arm(self, arm: Arm) -> None:
        theta_hi, theta_lo = arm[0], arm[1]
        if not theta_lo < theta_hi:
            raise ValueError(f"arm {arm!r} has theta_lo >= theta_hi")

    def trip(self, theta: float, now: float, arm: Arm) -> bool:
        return theta >= arm[0]

    def theta_lo(self, arm: Arm) -> float:
        return arm[1]
