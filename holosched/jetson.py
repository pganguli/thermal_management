"""Jetson platform access: sensors, core affinity, clock/governor setup, start window."""
import glob
import os
import subprocess
import time

CPUFREQ_GLOB = "/sys/devices/system/cpu/cpu[0-9]*/cpufreq"
CLOCK = time.monotonic


class JetsonPlatform(object):
    """Reads CPU temperature and clock speed, and moves processes between cores."""

    def __init__(self, thermal_path, freq_path, use_affinity=True):
        self.thermal_path = thermal_path
        self.freq_path = freq_path
        self.use_affinity = use_affinity

    @staticmethod
    def _read_milli(path):
        with open(path, "r") as handle:
            return float(handle.read().strip()) / 1000.0

    def read_temp_c(self):
        return self._read_milli(self.thermal_path)

    def read_freq_mhz(self):
        try:
            return self._read_milli(self.freq_path)
        except (IOError, OSError, ValueError):
            return 0.0

    def set_affinity(self, pid, cores):
        if self.use_affinity:
            os.sched_setaffinity(pid, set(cores))


def run_command(command):
    print("+", command)
    return subprocess.call(command, shell=True)


def read_text(path):
    try:
        with open(path) as handle:
            return handle.read().strip()
    except (IOError, OSError):
        return None


def passive_trip_points(thermal_path):
    """Paths of the passive (throttling) trip-point temperatures for this thermal zone."""
    zone_dir = os.path.dirname(thermal_path)
    trips = []
    for type_path in sorted(glob.glob(os.path.join(zone_dir, "trip_point_*_type"))):
        if read_text(type_path) == "passive":
            trips.append(type_path[:-len("_type")] + "_temp")
    return trips


def stock_governor(cpufreq_dir):
    """The default frequency governor to restore for the dvfs scheme."""
    available = (read_text(os.path.join(cpufreq_dir, "scaling_available_governors")) or "").split()
    for name in ("schedutil", "interactive", "ondemand"):
        if name in available:
            return name
    return read_text(os.path.join(cpufreq_dir, "scaling_governor")) or "schedutil"


def prepare_platform(thermal_path, clock_locked, dvfs_limit_c, lifted_trip_c):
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
        print("WARNING: no passive trip points found next to %s" % thermal_path)
    cpufreq_dirs = sorted(glob.glob(CPUFREQ_GLOB))
    if clock_locked:
        run_command("sudo jetson_clocks")
        for cpufreq_dir in cpufreq_dirs:
            run_command("echo performance | sudo tee %s/scaling_governor > /dev/null" % cpufreq_dir)
        for trip in trips:
            run_command("echo %d | sudo tee %s > /dev/null" % (int(lifted_trip_c * 1000), trip))
    else:
        for cpufreq_dir in cpufreq_dirs:
            run_command("echo %s | sudo tee %s/scaling_governor > /dev/null"
                        % (stock_governor(cpufreq_dir), cpufreq_dir))
            run_command("cat %s/cpuinfo_min_freq | sudo tee %s/scaling_min_freq > /dev/null"
                        % (cpufreq_dir, cpufreq_dir))
        for trip in trips:
            run_command("echo %d | sudo tee %s > /dev/null" % (int(dvfs_limit_c * 1000), trip))


def describe_platform(platform):
    info = {"temp_c": platform.read_temp_c(), "freq_mhz": platform.read_freq_mhz()}
    info["governor"] = read_text("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
    max_freq = read_text("/sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq")
    info["max_freq_mhz"] = float(max_freq) / 1000.0 if max_freq else None
    return info


def wait_for_start_window(platform, target_c, tol_c, warm_core, timeout_s):
    """Block until the CPU is within ``target_c +/- tol_c`` (39 +/- 1 C by default).

    Too hot: sleep and let it cool. Too cold: spin ``warm_core`` to heat it up.
    """
    give_up = CLOCK() + timeout_s
    last_report = 0.0
    while True:
        temp = platform.read_temp_c()
        if abs(temp - target_c) <= tol_c:
            print("Start temperature %.1f C is inside %.1f +/- %.1f C" % (temp, target_c, tol_c))
            return temp
        if CLOCK() > give_up:
            raise RuntimeError("temperature %.1f C did not reach %.1f +/- %.1f C within %.0f s"
                               % (temp, target_c, tol_c, timeout_s))
        if CLOCK() - last_report > 10.0:
            print("Waiting for start window: %.1f C (target %.1f +/- %.1f C)" % (temp, target_c, tol_c))
            last_report = CLOCK()
        if temp > target_c + tol_c:
            time.sleep(1.0)
        else:
            spin(warm_core, 0.5, platform.use_affinity)


def spin(core, seconds, use_affinity):
    """Busy-loop on ``core`` for ``seconds`` to warm it up."""
    old = None
    if use_affinity:
        old = os.sched_getaffinity(0)
        os.sched_setaffinity(0, {core})
    end = time.time() + seconds
    value = 1
    while time.time() < end:
        value = (value * 1103515245 + 12345) & 0x7FFFFFFF
    if old is not None:
        os.sched_setaffinity(0, old)
