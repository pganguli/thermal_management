"""Jetson platform access: sensors, core affinity, clock/governor setup, start window."""

import glob
import os
import subprocess
import time
from typing import Dict, Iterable, List, Optional, Set, Union

CPUFREQ_GLOB = "/sys/devices/system/cpu/cpu[0-9]*/cpufreq"
CLOCK = time.monotonic


class JetsonPlatform:
    """Reads CPU temperature and clock speed, and moves processes between cores."""

    def __init__(self, thermal_path: str, freq_path: str, use_affinity: bool = True) -> None:
        self.thermal_path = thermal_path
        self.freq_path = freq_path
        self.use_affinity = use_affinity

    @staticmethod
    def _read_milli(path: str) -> float:
        with open(path) as handle:
            return float(handle.read().strip()) / 1000.0

    def read_temp_c(self) -> float:
        return self._read_milli(self.thermal_path)

    def read_freq_mhz(self) -> float:
        try:
            return self._read_milli(self.freq_path)
        except (OSError, ValueError):
            return 0.0

    def set_affinity(self, pid: int, cores: Iterable[int]) -> None:
        if self.use_affinity:
            os.sched_setaffinity(pid, set(cores))


def run_command(command: str) -> int:
    print("+", command)
    return subprocess.call(command, shell=True)


def read_text(path: str) -> Optional[str]:
    try:
        with open(path) as handle:
            return handle.read().strip()
    except OSError:
        return None


def passive_trip_points(thermal_path: str) -> List[str]:
    """Paths of the passive (throttling) trip-point temperatures for this thermal zone."""
    zone_dir = os.path.dirname(thermal_path)
    trips = []
    for type_path in sorted(glob.glob(os.path.join(zone_dir, "trip_point_*_type"))):
        if read_text(type_path) == "passive":
            trips.append(type_path[: -len("_type")] + "_temp")
    return trips


def stock_governor(cpufreq_dir: str) -> str:
    """The default frequency governor to restore for the dvfs scheme."""
    available = (read_text(os.path.join(cpufreq_dir, "scaling_available_governors")) or "").split()
    for name in ("schedutil", "interactive", "ondemand"):
        if name in available:
            return name
    return read_text(os.path.join(cpufreq_dir, "scaling_governor")) or "schedutil"


def prepare_platform(
    thermal_path: str, clock_locked: bool, dvfs_limit_c: float, lifted_trip_c: float
) -> None:
    """Configure power mode, governor and passive trip points (needs sudo).

    Clock-locked schemes: max clocks, ``performance`` governor, and passive trip
    points raised to ``lifted_trip_c`` so the kernel does not throttle.
    The dvfs scheme: stock governor, full frequency range, and passive trip
    points at ``dvfs_limit_c`` (45 C by default) so the kernel does the throttling.
    Critical (shutdown) trip points are never touched.
    """
    run_command("sudo nvpmodel -m 0")
    trips = passive_trip_points(thermal_path)
    if not trips:
        print(f"WARNING: no passive trip points found next to {thermal_path}")
    cpufreq_dirs = sorted(glob.glob(CPUFREQ_GLOB))
    if clock_locked:
        run_command("sudo jetson_clocks")
        for cpufreq_dir in cpufreq_dirs:
            run_command(f"echo performance | sudo tee {cpufreq_dir}/scaling_governor > /dev/null")
        for trip in trips:
            run_command(f"echo {int(lifted_trip_c * 1000)} | sudo tee {trip} > /dev/null")
    else:
        for cpufreq_dir in cpufreq_dirs:
            governor = stock_governor(cpufreq_dir)
            run_command(f"echo {governor} | sudo tee {cpufreq_dir}/scaling_governor > /dev/null")
            run_command(
                f"cat {cpufreq_dir}/cpuinfo_min_freq"
                f" | sudo tee {cpufreq_dir}/scaling_min_freq > /dev/null"
            )
        for trip in trips:
            run_command(f"echo {int(dvfs_limit_c * 1000)} | sudo tee {trip} > /dev/null")


def describe_platform(platform: JetsonPlatform) -> Dict[str, Union[float, str, None]]:
    info: Dict[str, Union[float, str, None]] = {
        "temp_c": platform.read_temp_c(),
        "freq_mhz": platform.read_freq_mhz(),
    }
    info["governor"] = read_text("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
    max_freq = read_text("/sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq")
    info["max_freq_mhz"] = float(max_freq) / 1000.0 if max_freq else None
    return info


def wait_for_start_window(
    platform: JetsonPlatform, target_c: float, tol_c: float, warm_core: int, timeout_s: float
) -> float:
    """Block until the CPU is within ``target_c +/- tol_c`` (39 +/- 1 C by default).

    Too hot: sleep and let it cool. Too cold: spin ``warm_core`` to heat it up.
    """
    give_up = CLOCK() + timeout_s
    last_report = 0.0
    while True:
        temp = platform.read_temp_c()
        if abs(temp - target_c) <= tol_c:
            print(f"Start temperature {temp:.1f} C is inside {target_c:.1f} +/- {tol_c:.1f} C")
            return temp
        if CLOCK() > give_up:
            raise RuntimeError(
                f"temperature {temp:.1f} C did not reach {target_c:.1f} +/- {tol_c:.1f} C"
                f" within {timeout_s:.0f} s"
            )
        if CLOCK() - last_report > 10.0:
            print(
                f"Waiting for start window: {temp:.1f} C (target {target_c:.1f} +/- {tol_c:.1f} C)"
            )
            last_report = CLOCK()
        if temp > target_c + tol_c:
            time.sleep(1.0)
        else:
            spin(warm_core, 0.5, platform.use_affinity)


def spin(core: int, seconds: float, use_affinity: bool) -> None:
    """Busy-loop on ``core`` for ``seconds`` to warm it up."""
    old: Optional[Set[int]] = None
    if use_affinity:
        old = os.sched_getaffinity(0)
        os.sched_setaffinity(0, {core})
    end = time.time() + seconds
    value = 1
    while time.time() < end:
        value = (value * 1103515245 + 12345) & 0x7FFFFFFF
    if old is not None:
        os.sched_setaffinity(0, old)
