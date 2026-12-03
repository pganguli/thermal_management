"""
    One workload across all four cores, strict affinity
"""
from __future__ import print_function
import time

class StaticSchedule(object):
    name = "static"
    clock_locked = True
    def __init__(self, platform, worker_pids, cores, jobs_remain, period_s=0.1, clock=time.monotonic, sleep=time.sleep, log=print, **ignored):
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

    # One worker per core, four, doesn't learn
    @staticmethod
    def worker_cores(cores):
        return [[core] for core in cores]

    def active_cores(self):
        return len(self.cores)

    def place(self):
        pass

    def run(self):
        self.place()
        self.log("[%s] %d worker(s), m=%d, clock %s" % (self.name, len(self.worker_pids), self.m, "locked" if self.clock_locked else "managed by the governor"))
        run_start = self.clock()
        next_tick = run_start
        while self.jobs_remain():
            now = self.clock()
            self.ticks.append({"t_s": now - run_start, "temp_c": self.platform.read_temp_c(), "freq_mhz": self.platform.read_freq_mhz(), "m": self.m})
            next_tick += self.period_s
            delay = next_tick - self.clock()
            if delay > 0:
                self.sleep(delay)
            else:
                next_tick = self.clock()

    def best_arm(self):
        return None

# Pin worker 0 to 0, 1 to 1, 2 to 2, 3 to 3, nothing else. 
class Concurrent(StaticSchedule):
    name = "concurrent"
    def place(self):
        for pid, core in zip(self.worker_pids, self.cores):
            try:
                self.platform.set_affinity(pid, {core})
            except OSError:
                pass
