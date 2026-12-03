"""
 Same scheduler as Threshold Dwell, but different cool down test. Here, we check how fast the temperature has
 been rising, predict where it will be a bit from now, and cools down if prediction crosses the limit
"""
from __future__ import print_function
import collections
from threshold_dwell import ThermalTrajectoryScheduler

# Change below however
DEFAULT_ANCHOR = (44.8, 4.0, 3.0, 15.0) #(trip when reach, look []s ahead, cool for at least []s, stay on four cores at least []s)
DEFAULT_HALF_WIDTH = (1.0, 3.0, 2.0, 3.0)
DEFAULT_BOUNDS = (
    (42.0, 47.5),
    (0.5, 15.0),
    (1.0, 15.0),
    (1.0, 25.0),
)
DEFAULT_THETA_LO = 41.5 
DEFAULT_WINDOW_SAMPLES = 20 #slope is measured over last 20 readings, 2 seconds.

# Starts slope at zero, run setup.
class PredictiveHeadroom(ThermalTrajectoryScheduler):
    name = "predictive_headroom"
    param_names = ("theta_trip", "L", "d_s", "d_c")
    def __init__(self, platform, worker_pids, cores, jobs_remain, anchor=DEFAULT_ANCHOR, half_width=DEFAULT_HALF_WIDTH, bounds=DEFAULT_BOUNDS, theta_lo=DEFAULT_THETA_LO, window_samples=DEFAULT_WINDOW_SAMPLES, **kwargs):
        if int(window_samples) < 2:
            raise ValueError("the slope needs a window of at least two samples")
        self.fixed_theta_lo = float(theta_lo)
        self.window = collections.deque(maxlen=int(window_samples))
        self.sigma_hat = 0.0
        super(PredictiveHeadroom, self).__init__( platform, worker_pids, cores, jobs_remain, anchor, half_width, bounds, **kwargs)

    def check_arm(self, arm):
        if not self.fixed_theta_lo < arm[0]:
            raise ValueError("arm %r has theta_trip <= theta_lo=%.2f" % (arm, self.fixed_theta_lo))

    # Measure slope, every tick, adds new reading to window and get how fast temp changed in degrees per second.s
    def observe(self, theta, now):
        self.window.append((now, theta))
        (t_1, theta_1), (t_w, theta_w) = self.window[0], self.window[-1]
        if len(self.window) >= 2 and t_w > t_1:
            self.sigma_hat = (theta_w - theta_1) / (t_w - t_1)
        else:
            self.sigma_hat = 0.0
        return {"sigma_hat": self.sigma_hat}

    # predict ahead
    def predicted(self, theta, lookahead_s):
        return theta + self.sigma_hat * lookahead_s

    def trip(self, theta, now, arm):
        theta_trip, lookahead_s = arm[0], arm[1]
        return self.predicted(theta, lookahead_s) >= theta_trip
    # Always go back to four cores at 41.5C 
    def theta_lo(self, arm):
        return self.fixed_theta_lo
