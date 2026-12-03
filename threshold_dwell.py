"""
    When CPU temp gets too hot, move all workers onto one, vice versa. A small 
    learning routine (bandit) tries different threshold and timing settings and keeps the ones that 
    does most work.
"""
from __future__ import print_function
import itertools
import random
import time


# Below can be changed around, the anchor is the center of the search. 
DEFAULT_ANCHOR = (44.5, 42.0, 4.0, 10.0)  #(trip, recover, stay cool for at least [], stay on four cores for at least [])
DEFAULT_HALF_WIDTH = (1.0, 2.0, 2.0, 2.0) # How far search reaches from the center, hard bounds
DEFAULT_BOUNDS = (
    (44.0, 48.0),
    (37.0, 43.0),
    (1.0, 20.0),
    (1.0, 20.0),
)
# We make sure the arms keep at least a 1 degree gap between tripping and recovering.
DEFAULT_EPSILON = 0.25
DEFAULT_EPOCH_S = 15.0
DEFAULT_PERIOD_S = 0.1 


# 16 candidat settings, for each of the four numbers, it tries:
    # "center minus half-width" and "center plus half-width"
    # Take every combination (2x2x2x2) and clip numbers outside this allowed range back to endge. 
def make_arms(anchor, half_width, bounds):
    arms = []
    for sigma in itertools.product((-1.0, 1.0), repeat=len(anchor)):
        arm = []
        for p, d, s, (lo, hi) in zip(anchor, half_width, sigma, bounds):
            arm.append(min(hi, max(lo, p + d * s)))
        arms.append(tuple(arm))
    return arms

# Remember total score collected at each arm, and how many score samples it has.
class EpsilonGreedy(object):
    def __init__(self, n_arms, epsilon, rng):
        self.n_arms = n_arms
        self.epsilon = float(epsilon)
        self.rng = rng
        self.reward_sum = [0.0] * n_arms
        self.reward_count = [0] * n_arms #sample-weighted mean

    def mean(self, i):
        if self.reward_count[i] == 0:
            return None
        return self.reward_sum[i] / self.reward_count[i]

    def best(self):
        tried = [i for i in range(self.n_arms) if self.reward_count[i] > 0]
        if not tried:
            return None
        return max(tried, key=lambda i: (self.mean(i), -i))

    # Epsilon (25%), picks at random to start with, then best 75% of the times.
    def select(self):
        if self.rng.random() < self.epsilon:
            return self.rng.randrange(self.n_arms), "explore"
        best = self.best()
        if best is None:
            return self.rng.randrange(self.n_arms), "explore(no reward yet)"
        return best, "exploit"

    def update(self, i, samples):
        self.reward_sum[i] += float(sum(samples))
        self.reward_count[i] += len(samples)

# read sensors, move workers, worker ID, list of cores, if job remains, checks, create bandit)
class ThermalTrajectoryScheduler(object):
    name = "thermal_trajectory"
    param_names = ("theta_star", "lambda", "d_s", "d_c")
    clock_locked = True

    def __init__(self, platform, worker_pids, cores, jobs_remain, anchor, half_width, bounds, epsilon=DEFAULT_EPSILON, epoch_s=DEFAULT_EPOCH_S, period_s=DEFAULT_PERIOD_S, consolidation_core=None, seed=None, clock=time.monotonic, sleep=time.sleep, log=print):
        if len(worker_pids) != len(cores):
            raise ValueError("Algorithm 1 pins one worker per core")
        self.platform = platform
        self.worker_pids = list(worker_pids)
        self.cores = list(cores)
        self.jobs_remain = jobs_remain
        self.epoch_s = float(epoch_s)
        self.period_s = float(period_s)
        self.consolidation_core = (self.cores[0] if consolidation_core is None else consolidation_core)
        self.clock = clock
        self.sleep = sleep
        self.log = log
        self.arms = make_arms(anchor, half_width, bounds)
        for arm in self.arms:
            self.check_arm(arm)
        self.bandit = EpsilonGreedy(len(self.arms), epsilon, random.Random(seed))

        self.max_cores = len(self.cores)
        self.m = self.max_cores
        self.epochs = []
        self.ticks = []

    @staticmethod
    def worker_cores(cores):
        return [[core] for core in cores]

    def check_arm(self, arm):
        pass

    def observe(self, theta, now):
        return {}

    def trip(self, theta, now, arm):
        raise NotImplementedError

    def theta_lo(self, arm):
        raise NotImplementedError

    # pin, spread, and consolidate are what the scheduler actually changes, put each worker on their own core, or all on one core. 
    def _pin(self, pid, cores):
        try:
            self.platform.set_affinity(pid, set(cores))
        except OSError:
            pass

    def _spread(self):
        for pid, core in zip(self.worker_pids, self.cores):
            self._pin(pid, [core])

    def _consolidate(self):
        for pid in self.worker_pids:
            self._pin(pid, [self.consolidation_core])

    def run(self):
        run_start = self.clock()
        epoch_index = 0
        while self.jobs_remain():
            a, how = self.bandit.select()
            arm = self.arms[a]
            samples = []
            self._spread()
            self.m = self.max_cores
            hold_until = float("-inf")
            epoch_start = self.clock()
            self.log("[%s] epoch %d: arm %d (%s) %s" % (self.name, epoch_index, a, how,", ".join("%s=%.2f" % kv for kv in zip(self.param_names, arm))))

            # ten seconds a time during epoch, reads temp and clock speed, scheme reads this.
            next_tick = epoch_start
            while (self.clock() - epoch_start) < self.epoch_s and self.jobs_remain():
                now = self.clock()
                theta = self.platform.read_temp_c()
                f = self.platform.read_freq_mhz()
                samples.append(f * self.m)
                extra = self.observe(theta, now)

                # Switch single to 4 cores based on ds (arm[2]) and dc (arm[3]) and theta.
                action = ""
                if (self.m == self.max_cores and now >= hold_until and self.trip(theta, now, arm)):
                    self._consolidate()
                    self.m = 1
                    hold_until = now + arm[2]
                    action = "consolidate"
                elif (self.m == 1 and now >= hold_until and theta <= self.theta_lo(arm)):
                    self._spread()
                    self.m = self.max_cores
                    hold_until = now + arm[3]
                    action = "redistribute"
                
                # save to plot
                if action:
                    self.log("[%s]   t=%.1fs theta=%.1fC -> %s (m=%d)" % (self.name, now - run_start, theta, action, self.m))
                row = {"t_s": now - run_start, "epoch": epoch_index, "arm": a, "temp_c": theta, "freq_mhz": f, "m": self.m, "action": action}
                row.update(extra)
                self.ticks.append(row)

                #sleep
                next_tick += self.period_s
                delay = next_tick - self.clock()
                if delay > 0:
                    self.sleep(delay)
                else:
                    next_tick = self.clock()

            if samples:
                self.bandit.update(a, samples)
            self.epochs.append({
                "epoch": epoch_index, "arm": a, "selection": how,
                "params": dict(zip(self.param_names, arm)),
                "start_s": epoch_start - run_start,
                "end_s": self.clock() - run_start,
                "samples": len(samples),
                "epoch_mean_fm": (sum(samples) / len(samples)) if samples else None,
                "arm_running_mean_fm": self.bandit.mean(a),
            })
            epoch_index += 1

        self._spread()
        self.m = self.max_cores

    def best_arm(self):
        best = self.bandit.best()
        if best is None:
            return None
        return {"arm": best, "params": dict(zip(self.param_names, self.arms[best])), "running_mean_fm": self.bandit.mean(best)}

# We add one rule here, cool down when temp reaches theta_hi. 
class ThresholdDwell(ThermalTrajectoryScheduler):
    name = "threshold_dwell"
    param_names = ("theta_hi", "theta_lo", "d_s", "d_c")
    def __init__(self, platform, worker_pids, cores, jobs_remain, anchor=DEFAULT_ANCHOR, half_width=DEFAULT_HALF_WIDTH,bounds=DEFAULT_BOUNDS, **kwargs):
        super(ThresholdDwell, self).__init__( platform, worker_pids, cores, jobs_remain, anchor, half_width, bounds, **kwargs)

    # Trips when sensor reads theta >= theta_high, goes back to four cores at theta_low
    def check_arm(self, arm):
        theta_hi, theta_lo = arm[0], arm[1]
        if not theta_lo < theta_hi:
            raise ValueError("arm %r has theta_lo >= theta_hi" % (arm,))

    def trip(self, theta, now, arm):
        return theta >= arm[0]

    def theta_lo(self, arm):
        return arm[1]
