import argparse

import pytest

from holosched import board as board_mod
from holosched.board import (
    BOARDS,
    SysfsPlatform,
    detect_board,
    find_thermal_zones,
    passive_trip_points,
    set_trip,
)
from holosched.cli import resolve_board


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def make_zone(root, index, zone_type, temp_milli, trips=()):
    zone = root / f"thermal_zone{index}"
    write(zone / "type", zone_type + "\n")
    write(zone / "temp", f"{temp_milli}\n")
    for i, (trip_type, trip_temp) in enumerate(trips):
        write(zone / f"trip_point_{i}_type", trip_type + "\n")
        write(zone / f"trip_point_{i}_temp", f"{trip_temp}\n")
    return zone


# XU4: zones 0-3 are the A15 core sensors, zone 4 the GPU; trips as in the mainline DT.
XU4_TRIPS = [
    ("active", 50000),
    ("active", 60000),
    ("active", 70000),
    ("critical", 120000),
    ("passive", 70000),
    ("passive", 85000),
]


@pytest.fixture
def xu4_sysfs(tmp_path):
    temps = [61000, 64500, 59000, 62000]
    for i, temp in enumerate(temps):
        make_zone(tmp_path, i, f"cpu{i}-thermal", temp, XU4_TRIPS)
    make_zone(tmp_path, 4, "gpu-thermal", 70000, XU4_TRIPS)
    return tmp_path


@pytest.mark.parametrize(
    "model,expected",
    [
        (b"Hardkernel Odroid XU4\x00", "odroid-xu4"),
        (b"ODROID-XU4\x00", "odroid-xu4"),
        (b"NVIDIA Jetson Nano Developer Kit\x00", "jetson-nano"),
        (b"Raspberry Pi 4 Model B Rev 1.4\x00", None),
    ],
)
def test_detect_board(tmp_path, model, expected):
    path = tmp_path / "model"
    path.write_bytes(model)
    assert detect_board(str(path)) == expected


def test_detect_board_without_device_tree(tmp_path):
    assert detect_board(str(tmp_path / "missing")) is None


def test_find_thermal_zones_by_type_in_requested_order(xu4_sysfs):
    zone_glob = str(xu4_sysfs / "thermal_zone[0-9]*")
    paths = find_thermal_zones(BOARDS["odroid-xu4"].thermal_zone_types, zone_glob)
    assert paths == [str(xu4_sysfs / f"thermal_zone{i}" / "temp") for i in range(4)]
    gpu_first = find_thermal_zones(["gpu-thermal", "cpu0-thermal"], zone_glob)
    assert [p.split("/")[-2] for p in gpu_first] == ["thermal_zone4", "thermal_zone0"]


def test_find_thermal_zones_reports_what_is_available(xu4_sysfs):
    with pytest.raises(RuntimeError, match=r"CPU-therm not found; available: cpu0-thermal"):
        find_thermal_zones(["CPU-therm"], str(xu4_sysfs / "thermal_zone[0-9]*"))


def test_platform_reads_hottest_sensor(xu4_sysfs):
    paths = [str(xu4_sysfs / f"thermal_zone{i}" / "temp") for i in range(4)]
    platform = SysfsPlatform(paths, str(xu4_sysfs / "no-freq"), use_affinity=False)
    assert platform.read_temp_c() == pytest.approx(64.5)
    assert platform.read_freq_mhz() == 0.0  # unreadable clock is reported as 0


def test_passive_trips_only(xu4_sysfs):
    paths = [str(xu4_sysfs / f"thermal_zone{i}" / "temp") for i in range(2)]
    trips = passive_trip_points(paths)
    assert [t.split("/")[-2:] for t in trips] == [
        ["thermal_zone0", "trip_point_4_temp"],
        ["thermal_zone0", "trip_point_5_temp"],
        ["thermal_zone1", "trip_point_4_temp"],
        ["thermal_zone1", "trip_point_5_temp"],
    ]


@pytest.fixture
def fake_tee(monkeypatch):
    """Stand in for ``echo N | sudo tee PATH``: write N to PATH and record the command."""
    commands = []

    def run(command):
        commands.append(command)
        value, path = command.split(" | sudo tee ")
        with open(path.replace(" > /dev/null", ""), "w") as handle:
            handle.write(value.replace("echo ", "") + "\n")
        return 0

    monkeypatch.setattr(board_mod, "run_command", run)
    return commands


def test_lifting_never_lowers_a_trip(tmp_path, fake_tee):
    low = write(tmp_path / "low", "70000\n")
    high = write(tmp_path / "high", "105000\n")
    set_trip(str(low), 95.0, only_raise=True)
    set_trip(str(high), 95.0, only_raise=True)
    assert low.read_text().strip() == "95000"
    assert high.read_text().strip() == "105000"
    assert len(fake_tee) == 1


def test_dvfs_limit_is_written_even_when_lower(tmp_path, fake_tee):
    trip = write(tmp_path / "trip", "85000\n")
    set_trip(str(trip), 45.0, only_raise=False)
    assert trip.read_text().strip() == "45000"


def test_unwritable_trip_warns(tmp_path, monkeypatch, capsys):
    trip = write(tmp_path / "trip", "70000\n")
    monkeypatch.setattr(board_mod, "run_command", lambda command: 0)  # write has no effect
    set_trip(str(trip), 95.0, only_raise=True)
    assert "CONFIG_THERMAL_WRITABLE_TRIPS" in capsys.readouterr().out


def cli_args(**overrides):
    args = {
        "board": "odroid-xu4",
        "cores": None,
        "thermal_path": None,
        "freq_path": None,
        "lifted_trip": None,
    }
    args.update(overrides)
    return argparse.Namespace(**args)


def test_resolve_board_fills_defaults(xu4_sysfs, monkeypatch):
    monkeypatch.setattr(board_mod, "THERMAL_ZONE_GLOB", str(xu4_sysfs / "thermal_zone[0-9]*"))
    args = cli_args()
    board = resolve_board(args)
    assert board.name == "odroid-xu4"
    assert args.cores == [4, 5, 6, 7]
    assert len(args.thermal_path) == 4
    assert args.freq_path.endswith("cpu4/cpufreq/scaling_cur_freq")
    assert args.lifted_trip == 95.0


def test_resolve_board_keeps_explicit_values():
    args = cli_args(cores=[0, 1], thermal_path=["/t"], freq_path="/f", lifted_trip=70.0)
    resolve_board(args)
    assert (args.cores, args.thermal_path, args.freq_path, args.lifted_trip) == (
        [0, 1],
        ["/t"],
        "/f",
        70.0,
    )


def test_resolve_board_unknown_board_exits(monkeypatch):
    monkeypatch.setattr("holosched.cli.detect_board", lambda: None)
    with pytest.raises(SystemExit, match="--board"):
        resolve_board(cli_args(board="auto"))
