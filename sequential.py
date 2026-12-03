"""
    One worker on one core does everything, sequentially.
"""
from __future__ import print_function
from concurrent_scheme import StaticSchedule

class Sequential(StaticSchedule):
    name = "sequential"
    clock_locked = True

    @staticmethod
    def worker_cores(cores):
        return [[cores[0]]]

    def active_cores(self):
        return 1
