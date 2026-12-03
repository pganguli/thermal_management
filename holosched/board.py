"""Board access: sensors, core affinity, clock/governor setup, start window.

Supported boards (``--board``, auto-detected from the device tree):

==============  ==============================  ============================================
Board           Cores used by default           Temperature
==============  ==============================  ============================================
jetson-nano     0-3 (Cortex-A57)                thermal zone ``CPU-therm``
odroid-xu4      4-7 (Cortex-A15 "big" cluster)  hottest of zones ``cpu0-thermal`` ..
                                                ``cpu3-thermal`` (one sensor per A15 core)
==============  ==============================  ============================================
"""

import glob
import os
import subprocess
import time
from typing import Dict, Iterable, List, NamedTuple, Optional, Sequence, Set, Tuple, Union

CPUFREQ_GLOB = "/sys/devices/system/cpu/cpu[0-9]*/cpufreq"
THERMAL_ZONE_GLOB = "/sys/class/thermal/thermal_zone[0-9]*"
DEVICE_TREE_MODEL = "/proc/device-tree/model"
CLOCK = time.monotonic


class Board(NamedTuple):
    name: str
    cores: Tuple[int, ...]  # cores the workers run on
    thermal_zone_types: Tuple[str, ...]  # read all of them, use the hottest
    freq_path: str  # current clock of the worker cores' cluster
    lifted_trip_c: float  # passive trips are raised to this for clock-locked schemes
    setup_commands: Tuple[str, ...]  # run first by --prepare-platform, for every scheme
    max_clock_commands: Tuple[str, ...]  # run by --prepare-platform for clock-locked schemes


BOARDS = {
    "jetson-nano": Board(
        name="jetson-nano",
        cores=(0, 1, 2, 3),
        thermal_zone_types=("CPU-therm",),
        freq_path="/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq",
        lifted_trip_c=80.0,
        setup_commands=("sudo nvpmodel -m 0",),
        max_clock_commands=("sudo jetson_clocks",),
    ),
    # Exynos 5422: cpu0-3 are the Cortex-A7 cluster (max 1.3 GHz), cpu4-7 the Cortex-A15
    # cluster (max 1.8 GHz); each cluster shares one clock. Stock passive trips are 70 and
    # 85 C, the fan's active trips 50/60/70 C and the critical (shutdown) trip 120 C.
    "odroid-xu4": Board(
        name="odroid-xu4",
        cores=(4, 5, 6, 7),
        thermal_zone_types=("cpu0-thermal", "cpu1-thermal", "cpu2-thermal", "cpu3-thermal"),
        freq_path="/sys/devices/system/cpu/cpu4/cpufreq/scaling_cur_freq",
        lifted_trip_c=95.0,
        setup_commands=(),
        max_clock_commands=(),
    ),
}


def detect_board(model_path: str = DEVICE_TREE_MODEL) -> Optional[str]:
    """Name of the board in ``BOARDS`` this is running on, from the device-tree model string."""
    try:
        with open(model_path, "rb") as handle:
            model = handle.read().decode("utf-8", "replace").rstrip("\0").strip()
    except OSError:
        return None
    normalised = model.lower().replace("-", " ")
    if "odroid xu4" in normalised:
        return "odroid-xu4"
    if "jetson nano" in normalised or "jetson-nano" in model.lower():
        return "jetson-nano"
    return None


def find_thermal_zones(zone_types: Iterable[str], zone_glob: Optional[str] = None) -> List[str]:
    """``temp`` paths of the thermal zones whose ``type`` is in ``zone_types``, in that order."""
    by_type = {}
    for zone_dir in sorted(glob.glob(zone_glob or THERMAL_ZONE_GLOB)):
        zone_type = read_text(os.path.join(zone_dir, "type"))
        if zone_type is not None:
            by_type.setdefault(zone_type, os.path.join(zone_dir, "temp"))
    missing = [t for t in zone_types if t not in by_type]
    if missing:
        raise RuntimeError(
            f"thermal zone(s) {', '.join(missing)} not found; available: "
            f"{', '.join(sorted(by_type)) or 'none'} (pass --thermal-path explicitly)"
        )
    return [by_type[t] for t in zone_types]


class SysfsPlatform:
    """Reads CPU temperature and clock speed, and moves processes between cores.

    With several thermal paths, the temperature is the hottest of them.
    """

    def __init__(
        self, thermal_paths: Sequence[str], freq_path: str, use_affinity: bool = True
    ) -> None:
        if not thermal_paths:
            raise ValueError("need at least one thermal path")
        self.thermal_paths = list(thermal_paths)
        self.freq_path = freq_path
        self.use_affinity = use_affinity

    @staticmethod
    def _read_milli(path: str) -> float:
        with open(path) as handle:
            return float(handle.read().strip()) / 1000.0

    def read_temp_c(self) -> float:
        return max(self._read_milli(path) for path in self.thermal_paths)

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


def passive_trip_points(thermal_paths: Iterable[str]) -> List[str]:
    """Paths of the passive (throttling) trip-point temperatures of these thermal zones."""
    trips = []
    for thermal_path in thermal_paths:
        zone_dir = os.path.dirname(thermal_path)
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


def set_trip(trip: str, temp_c: float, only_raise: bool) -> None:
    """Write a trip-point temperature and check it took (needs CONFIG_THERMAL_WRITABLE_TRIPS)."""
    target = int(temp_c * 1000)
    current = read_text(trip)
    if only_raise and current is not None and int(current) >= target:
        print(f"  {trip} is already {int(current) / 1000:.1f} C, leaving it")
        return
    run_command(f"echo {target} | sudo tee {trip} > /dev/null")
    if read_text(trip) != str(target):
        print(
            f"WARNING: {trip} is {read_text(trip)} after writing {target}; this kernel may not "
            "allow writing trip points (CONFIG_THERMAL_WRITABLE_TRIPS)"
        )


def prepare_platform(
    board: Board,
    thermal_paths: Sequence[str],
    clock_locked: bool,
    dvfs_limit_c: float,
    lifted_trip_c: float,
) -> None:
    """Configure power mode, governor and passive trip points (needs sudo).

    Clock-locked schemes: max clocks, ``performance`` governor, and passive trip
    points raised to ``lifted_trip_c`` (never lowered) so the kernel does not throttle.
    The dvfs scheme: stock governor, full frequency range, and every passive trip
    point set to ``dvfs_limit_c`` so the kernel does the throttling.
    Critical (shutdown) and active (fan) trip points are never touched.
    """
    for command in board.setup_commands:
        run_command(command)
    trips = passive_trip_points(thermal_paths)
    if not trips:
        print(f"WARNING: no passive trip points found next to {', '.join(thermal_paths)}")
    cpufreq_dirs = sorted(glob.glob(CPUFREQ_GLOB))
    if clock_locked:
        for command in board.max_clock_commands:
            run_command(command)
        for cpufreq_dir in cpufreq_dirs:
            run_command(f"echo performance | sudo tee {cpufreq_dir}/scaling_governor > /dev/null")
            run_command(
                f"cat {cpufreq_dir}/cpuinfo_max_freq"
                f" | sudo tee {cpufreq_dir}/scaling_max_freq > /dev/null"
            )
        for trip in trips:
            set_trip(trip, lifted_trip_c, only_raise=True)
    else:
        for cpufreq_dir in cpufreq_dirs:
            governor = stock_governor(cpufreq_dir)
            run_command(f"echo {governor} | sudo tee {cpufreq_dir}/scaling_governor > /dev/null")
            for limit in ("max", "min"):
                run_command(
                    f"cat {cpufreq_dir}/cpuinfo_{limit}_freq"
                    f" | sudo tee {cpufreq_dir}/scaling_{limit}_freq > /dev/null"
                )
        for trip in trips:
            set_trip(trip, dvfs_limit_c, only_raise=False)


def describe_platform(platform: SysfsPlatform) -> Dict[str, Union[float, str, None]]:
    cpufreq_dir = os.path.dirname(platform.freq_path)
    info: Dict[str, Union[float, str, None]] = {
        "temp_c": platform.read_temp_c(),
        "freq_mhz": platform.read_freq_mhz(),
    }
    info["governor"] = read_text(os.path.join(cpufreq_dir, "scaling_governor"))
    max_freq = read_text(os.path.join(cpufreq_dir, "scaling_max_freq"))
    info["max_freq_mhz"] = float(max_freq) / 1000.0 if max_freq else None
    return info


def wait_for_start_window(
    platform: SysfsPlatform, target_c: float, tol_c: float, warm_core: int, timeout_s: float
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
