"""
    Linux decides which core each worker runs on, but they all run at full clock speed.
"""
from __future__ import print_function
from concurrent_scheme import StaticSchedule

class Baseline(StaticSchedule):
    name = "baseline"
    clock_locked = True

    @staticmethod
    def worker_cores(cores):
        return [list(cores) for _ in cores]
