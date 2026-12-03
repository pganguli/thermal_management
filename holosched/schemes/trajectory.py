"""Shared machinery for the adaptive schemes (Algorithm 1).

Every epoch (default 15 s) the bandit picks one arm, all workers start spread
one per core (m = 4), and every control period (default 0.1 s) the scheduler
reads the temperature:

* on four cores, past the spread dwell, and the subclass's ``trip`` test fires
  -> consolidate every worker onto one core (m = 1) for at least ``d_s``;
* on one core, past the consolidation dwell, and the temperature is at or below
  ``theta_lo`` -> spread back out (m = 4) for at least ``d_c``.

The reward for an arm is the mean of ``freq_mhz * m`` over its control ticks,
i.e. roughly how much compute it delivered.

Subclasses supply ``trip`` and ``theta_lo`` (and optionally ``observe`` and
``check_arm``). Arm layout is ``(trip_param, recover_param, d_s, d_c)``; only
indices 2 and 3 (the dwells) are read here.
"""

import contextlib
import random
import time
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .._typing import Clock, JobsRemain, Log, Row, Sleep
from .bandit import Arm, EpsilonGreedy, make_arms

if TYPE_CHECKING:
    from .._typing import Platform

DEFAULT_EPSILON = 0.25
DEFAULT_EPOCH_S = 15.0
DEFAULT_PERIOD_S = 0.1


class ThermalTrajectoryScheduler:
    name = "thermal_trajectory"
    param_names = ("theta_star", "lambda", "d_s", "d_c")
    clock_locked = True

    def __init__(
        self,
        platform: "Platform",
        worker_pids: Sequence[int],
        cores: Sequence[int],
        jobs_remain: JobsRemain,
        anchor: Sequence[float],
        half_width: Sequence[float],
        bounds: Sequence[Tuple[float, float]],
        epsilon: float = DEFAULT_EPSILON,
        epoch_s: float = DEFAULT_EPOCH_S,
        period_s: float = DEFAULT_PERIOD_S,
        consolidation_core: Optional[int] = None,
        seed: Optional[int] = None,
        clock: Clock = time.monotonic,
        sleep: Sleep = time.sleep,
        log: Log = print,
    ) -> None:
        if len(worker_pids) != len(cores):
            raise ValueError("Algorithm 1 pins one worker per core")
        self.platform = platform
        self.worker_pids = list(worker_pids)
        self.cores = list(cores)
        self.jobs_remain = jobs_remain
        self.epoch_s = float(epoch_s)
        self.period_s = float(period_s)
        self.consolidation_core = (
            self.cores[0] if consolidation_core is None else consolidation_core
        )
        self.clock = clock
        self.sleep = sleep
        self.log = log
        self.arms = make_arms(anchor, half_width, bounds)
        for arm in self.arms:
            self.check_arm(arm)
        self.bandit = EpsilonGreedy(len(self.arms), epsilon, random.Random(seed))

        self.max_cores = len(self.cores)
        self.m = self.max_cores
        self.epochs: List[Row] = []
        self.ticks: List[Row] = []

    @staticmethod
    def worker_cores(cores: Sequence[int]) -> List[List[int]]:
        return [[core] for core in cores]

    # ---- hooks for subclasses -------------------------------------------------

    def check_arm(self, arm: Arm) -> None:
        """Raise ValueError if ``arm`` is not a valid parameter set."""

    def observe(self, theta: float, now: float) -> Dict[str, float]:
        """Called every tick before ``trip``; returned dict is added to the tick log."""
        return {}

    def trip(self, theta: float, now: float, arm: Arm) -> bool:
        """True when the workers should consolidate onto one core."""
        raise NotImplementedError

    def theta_lo(self, arm: Arm) -> float:
        """Temperature at or below which the workers spread back out."""
        raise NotImplementedError

    # ---- placement ------------------------------------------------------------

    def _pin(self, pid: int, cores: Iterable[int]) -> None:
        with contextlib.suppress(OSError):
            self.platform.set_affinity(pid, set(cores))

    def _spread(self) -> None:
        """Each worker on its own core."""
        for pid, core in zip(self.worker_pids, self.cores):
            self._pin(pid, [core])

    def _consolidate(self) -> None:
        """Every worker on the consolidation core."""
        for pid in self.worker_pids:
            self._pin(pid, [self.consolidation_core])

    # ---- main loop ------------------------------------------------------------

    def run(self) -> None:
        run_start = self.clock()
        epoch_index = 0
        while self.jobs_remain():
            a, how = self.bandit.select()
            arm = self.arms[a]
            samples: List[float] = []
            self._spread()
            self.m = self.max_cores
            hold_until = float("-inf")
            epoch_start = self.clock()
            params = ", ".join(f"{k}={v:.2f}" for k, v in zip(self.param_names, arm))
            self.log(f"[{self.name}] epoch {epoch_index}: arm {a} ({how}) {params}")

            # One control tick every period_s for the rest of the epoch.
            next_tick = epoch_start
            while (self.clock() - epoch_start) < self.epoch_s and self.jobs_remain():
                now = self.clock()
                theta = self.platform.read_temp_c()
                f = self.platform.read_freq_mhz()
                samples.append(f * self.m)
                extra = self.observe(theta, now)

                action = ""
                if self.m == self.max_cores and now >= hold_until and self.trip(theta, now, arm):
                    self._consolidate()
                    self.m = 1
                    hold_until = now + arm[2]  # d_s
                    action = "consolidate"
                elif self.m == 1 and now >= hold_until and theta <= self.theta_lo(arm):
                    self._spread()
                    self.m = self.max_cores
                    hold_until = now + arm[3]  # d_c
                    action = "redistribute"

                if action:
                    self.log(
                        f"[{self.name}]   t={now - run_start:.1f}s theta={theta:.1f}C"
                        f" -> {action} (m={self.m})"
                    )
                row: Row = {
                    "t_s": now - run_start,
                    "epoch": epoch_index,
                    "arm": a,
                    "temp_c": theta,
                    "freq_mhz": f,
                    "m": self.m,
                    "action": action,
                }
                row.update(extra)
                self.ticks.append(row)

                next_tick += self.period_s
                delay = next_tick - self.clock()
                if delay > 0:
                    self.sleep(delay)
                else:
                    next_tick = self.clock()

            if samples:
                self.bandit.update(a, samples)
            self.epochs.append(
                {
                    "epoch": epoch_index,
                    "arm": a,
                    "selection": how,
                    "params": dict(zip(self.param_names, arm)),
                    "start_s": epoch_start - run_start,
                    "end_s": self.clock() - run_start,
                    "samples": len(samples),
                    "epoch_mean_fm": (sum(samples) / len(samples)) if samples else None,
                    "arm_running_mean_fm": self.bandit.mean(a),
                }
            )
            epoch_index += 1

        self._spread()
        self.m = self.max_cores

    def best_arm(self) -> Optional[Dict[str, Any]]:
        best = self.bandit.best()
        if best is None:
            return None
        return {
            "arm": best,
            "params": dict(zip(self.param_names, self.arms[best])),
            "running_mean_fm": self.bandit.mean(best),
        }
