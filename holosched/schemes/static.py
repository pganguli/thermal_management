"""Fixed (non-learning) schedules.

Each scheme decides how many worker processes run and which cores each may use.
None of them change placement during a run; they just tick, logging
temperature, frequency and active-core count, until the jobs are done.

==============  =======  ====================================================
Scheme          Workers  Placement / clock
==============  =======  ====================================================
concurrent      4        worker i pinned to core i; clock locked at max
baseline        4        Linux chooses the core; clock locked at max
dvfs            4        Linux chooses the core; stock governor manages clock
sequential      1        one worker on the first core; clock locked at max
==============  =======  ====================================================
"""
import time


class StaticSchedule(object):
    """Base class: one worker per core, strict affinity, no learning."""

    name = "static"
    clock_locked = True

    def __init__(self, platform, worker_pids, cores, jobs_remain, period_s=0.1,
                 clock=time.monotonic, sleep=time.sleep, log=print, **ignored):
        self.platform = platform
        self.worker_pids = list(worker_pids)
        self.cores = list(cores)
        self.jobs_remain = jobs_remain
        self.period_s = float(period_s)
        self.clock = clock
        self.sleep = sleep
        self.log = log
        self.m = self.active_cores()
        self.epochs = []
        self.ticks = []

    @staticmethod
    def worker_cores(cores):
        """Allowed cores for each worker: one worker per core."""
        return [[core] for core in cores]

    def active_cores(self):
        return len(self.cores)

    def place(self):
        """Apply the initial placement. The default leaves it to the worker setup."""

    def run(self):
        self.place()
        self.log("[%s] %d worker(s), m=%d, clock %s" % (
            self.name, len(self.worker_pids), self.m,
            "locked" if self.clock_locked else "managed by the governor"))
        run_start = self.clock()
        next_tick = run_start
        while self.jobs_remain():
            now = self.clock()
            self.ticks.append({
                "t_s": now - run_start,
                "temp_c": self.platform.read_temp_c(),
                "freq_mhz": self.platform.read_freq_mhz(),
                "m": self.m,
            })
            next_tick += self.period_s
            delay = next_tick - self.clock()
            if delay > 0:
                self.sleep(delay)
            else:
                next_tick = self.clock()

    def best_arm(self):
        return None


class Concurrent(StaticSchedule):
    """Pin worker 0 to core 0, 1 to 1, 2 to 2, 3 to 3; nothing else."""

    name = "concurrent"

    def place(self):
        for pid, core in zip(self.worker_pids, self.cores):
            try:
                self.platform.set_affinity(pid, {core})
            except OSError:
                pass


class Baseline(StaticSchedule):
    """Four workers, Linux decides which core each runs on; clock locked at max."""

    name = "baseline"
    clock_locked = True

    @staticmethod
    def worker_cores(cores):
        return [list(cores) for _ in cores]


class OSDVFS(StaticSchedule):
    """Four workers placed by Linux; the stock frequency governor manages the clock."""

    name = "dvfs"
    clock_locked = False

    @staticmethod
    def worker_cores(cores):
        return [list(cores) for _ in cores]


class Sequential(StaticSchedule):
    """One worker on one core does every job, one after another."""

    name = "sequential"
    clock_locked = True

    @staticmethod
    def worker_cores(cores):
        return [[cores[0]]]

    def active_cores(self):
        return 1
