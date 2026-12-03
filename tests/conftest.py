import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class FakePlatform(object):
    """Simulated clock and CPU: temperature follows a scripted function of time and m."""

    def __init__(self, temp_fn=None, freq_mhz=1479.0):
        self.t = 0.0
        self.temp_fn = temp_fn or (lambda t, m: 40.0)
        self.freq_mhz = freq_mhz
        self.affinity = {}

    # clock / sleep injected into the schedulers
    def clock(self):
        return self.t

    def sleep(self, seconds):
        self.t += seconds

    # platform interface
    def active_cores(self):
        if not self.affinity:
            return 4
        return len(set().union(*self.affinity.values()))

    def read_temp_c(self):
        return self.temp_fn(self.t, self.active_cores())

    def read_freq_mhz(self):
        return self.freq_mhz

    def set_affinity(self, pid, cores):
        self.affinity[pid] = frozenset(cores)


@pytest.fixture
def make_platform():
    return FakePlatform
