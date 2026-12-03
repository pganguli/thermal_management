"""
    Four workers placed by Linux, normal frequency governor, not max clock speed.
"""
from __future__ import print_function
from concurrent_scheme import StaticSchedule

class OSDVFS(StaticSchedule):
    name = "dvfs"
    clock_locked = False

    @staticmethod
    def worker_cores(cores):
        return [list(cores) for _ in cores]
