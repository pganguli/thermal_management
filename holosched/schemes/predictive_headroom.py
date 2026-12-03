"""Predictive Headroom: consolidate when the *predicted* temperature crosses the trip.

Same scheduler as Threshold Dwell with a different trip test: the temperature
slope is measured over the last ``window_samples`` control ticks, the
temperature ``L`` seconds ahead is extrapolated, and the workers consolidate if
that prediction reaches ``theta_trip``. Recovery is at a fixed ``theta_lo``.

Arm = (theta_trip, L, d_s, d_c):
  theta_trip  trip temperature (C) for the prediction
  L           look-ahead (s)
  d_s         minimum time (s) to stay consolidated on one core
  d_c         minimum time (s) to stay spread on four cores
"""

import collections
from typing import TYPE_CHECKING, Any, Deque, Dict, Sequence, Tuple

from .._typing import JobsRemain
from .bandit import Arm
from .trajectory import ThermalTrajectoryScheduler

if TYPE_CHECKING:
    from .._typing import Platform

# Centre of the arm search; edit to taste.
DEFAULT_ANCHOR = (44.8, 4.0, 3.0, 15.0)
DEFAULT_HALF_WIDTH = (1.0, 3.0, 2.0, 3.0)
DEFAULT_BOUNDS = (
    (42.0, 47.5),
    (0.5, 15.0),
    (1.0, 15.0),
    (1.0, 25.0),
)
# Always spread back to four cores at or below this temperature (C).
DEFAULT_THETA_LO = 41.5
# Slope window: 20 ticks = 2 s at the default 0.1 s control period.
DEFAULT_WINDOW_SAMPLES = 20


class PredictiveHeadroom(ThermalTrajectoryScheduler):
    name = "predictive_headroom"
    param_names = ("theta_trip", "L", "d_s", "d_c")

    def __init__(
        self,
        platform: "Platform",
        worker_pids: Sequence[int],
        cores: Sequence[int],
        jobs_remain: JobsRemain,
        anchor: Sequence[float] = DEFAULT_ANCHOR,
        half_width: Sequence[float] = DEFAULT_HALF_WIDTH,
        bounds: Sequence[Tuple[float, float]] = DEFAULT_BOUNDS,
        theta_lo: float = DEFAULT_THETA_LO,
        window_samples: int = DEFAULT_WINDOW_SAMPLES,
        **kwargs: Any,
    ) -> None:
        if int(window_samples) < 2:
            raise ValueError("the slope needs a window of at least two samples")
        self.fixed_theta_lo = float(theta_lo)
        self.window: Deque[Tuple[float, float]] = collections.deque(maxlen=int(window_samples))
        self.sigma_hat = 0.0  # estimated slope, C/s
        super().__init__(
            platform, worker_pids, cores, jobs_remain, anchor, half_width, bounds, **kwargs
        )

    def check_arm(self, arm: Arm) -> None:
        if not self.fixed_theta_lo < arm[0]:
            raise ValueError(f"arm {arm!r} has theta_trip <= theta_lo={self.fixed_theta_lo:.2f}")

    def observe(self, theta: float, now: float) -> Dict[str, float]:
        """Add this reading to the window and update the slope estimate (C/s)."""
        self.window.append((now, theta))
        (t_1, theta_1), (t_w, theta_w) = self.window[0], self.window[-1]
        if len(self.window) >= 2 and t_w > t_1:
            self.sigma_hat = (theta_w - theta_1) / (t_w - t_1)
        else:
            self.sigma_hat = 0.0
        return {"sigma_hat": self.sigma_hat}

    def predicted(self, theta: float, lookahead_s: float) -> float:
        return theta + self.sigma_hat * lookahead_s

    def trip(self, theta: float, now: float, arm: Arm) -> bool:
        theta_trip, lookahead_s = arm[0], arm[1]
        return self.predicted(theta, lookahead_s) >= theta_trip

    def theta_lo(self, arm: Arm) -> float:
        return self.fixed_theta_lo
