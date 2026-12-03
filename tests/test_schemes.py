import random

import pytest

from holosched.schemes import SCHEMES, PredictiveHeadroom, ThresholdDwell
from holosched.schemes.bandit import EpsilonGreedy, make_arms
from holosched.schemes.predictive_headroom import DEFAULT_BOUNDS as PH_BOUNDS
from holosched.schemes.threshold_dwell import DEFAULT_ANCHOR, DEFAULT_BOUNDS, DEFAULT_HALF_WIDTH

PIDS = [10, 11, 12, 13]
CORES = [0, 1, 2, 3]


def run_scheme(cls, platform, duration_s=60.0, **kwargs):
    s = cls(
        platform,
        PIDS,
        CORES,
        lambda: platform.t < duration_s,
        clock=platform.clock,
        sleep=platform.sleep,
        log=lambda *a: None,
        **kwargs,
    )
    s.run()
    return s


def test_registry_names_match_classes():
    for name, cls in SCHEMES.items():
        assert cls.name == name


@pytest.mark.parametrize(
    "name,expected",
    [
        ("concurrent", [[0], [1], [2], [3]]),
        ("threshold_dwell", [[0], [1], [2], [3]]),
        ("predictive_headroom", [[0], [1], [2], [3]]),
        ("baseline", [CORES] * 4),
        ("dvfs", [CORES] * 4),
        ("sequential", [[0]]),
    ],
)
def test_worker_layouts(name, expected):
    assert SCHEMES[name].worker_cores(CORES) == expected


def test_clock_locked_only_dvfs_unlocked():
    assert [n for n, c in SCHEMES.items() if not c.clock_locked] == ["dvfs"]


def test_make_arms_corners_and_clipping():
    arms = make_arms(DEFAULT_ANCHOR, DEFAULT_HALF_WIDTH, DEFAULT_BOUNDS)
    assert len(arms) == 16 and len(set(arms)) == 16
    for arm in arms:
        for value, (lo, hi) in zip(arm, DEFAULT_BOUNDS):
            assert lo <= value <= hi
        assert arm[0] - arm[1] >= 1.0  # theta_hi - theta_lo gap promised by the bounds


def test_epsilon_greedy_exploits_best():
    b = EpsilonGreedy(3, epsilon=0.0, rng=random.Random(0))
    assert b.select()[1] == "explore(no reward yet)"
    b.update(0, [1.0, 1.0])
    b.update(2, [5.0])
    assert b.best() == 2
    assert b.select() == (2, "exploit")
    assert b.mean(1) is None


def test_threshold_dwell_trips_and_recovers(make_platform):
    # Hot (46 C) while spread on four cores, cool (40 C) while consolidated.
    p = make_platform(lambda t, m: 46.0 if m == 4 else 40.0)
    s = run_scheme(ThresholdDwell, p, duration_s=30.0, seed=1)
    actions = [r["action"] for r in s.ticks if r["action"]]
    assert actions[0] == "consolidate"
    assert "redistribute" in actions
    assert s.epochs and s.best_arm() is not None
    assert s.m == 4 and p.active_cores() == 4  # spread again at the end


def test_threshold_dwell_respects_dwell(make_platform):
    p = make_platform(lambda t, m: 46.0 if m == 4 else 40.0)
    s = run_scheme(ThresholdDwell, p, duration_s=15.0, seed=1, epsilon=0.0)
    d_s = s.arms[s.epochs[0]["arm"]][2]
    switches = [r for r in s.ticks if r["action"]]
    first, second = switches[0], switches[1]
    assert first["action"] == "consolidate" and second["action"] == "redistribute"
    assert second["t_s"] - first["t_s"] >= d_s - 1e-9


def test_threshold_dwell_stays_spread_when_cool(make_platform):
    p = make_platform(lambda t, m: 40.0)
    s = run_scheme(ThresholdDwell, p, duration_s=20.0, seed=0)
    assert not any(r["action"] for r in s.ticks)
    assert all(r["m"] == 4 for r in s.ticks)


def test_predictive_headroom_trips_on_slope(make_platform):
    # Rising at 1 C/s from 40 C: the prediction crosses well before the reading does.
    p = make_platform(lambda t, m: 40.0 + 1.0 * t if m == 4 else 40.0)
    s = run_scheme(PredictiveHeadroom, p, duration_s=10.0, seed=3, epsilon=0.0)
    first = next(r for r in s.ticks if r["action"] == "consolidate")
    arm = s.arms[first["arm"]]
    assert first["temp_c"] < arm[0]  # actual temp still below the trip
    assert first["temp_c"] + first["sigma_hat"] * arm[1] >= arm[0]


def test_predictive_headroom_validation(make_platform):
    p = make_platform()
    with pytest.raises(ValueError):
        PredictiveHeadroom(p, PIDS, CORES, lambda: False, window_samples=1)
    with pytest.raises(ValueError):
        PredictiveHeadroom(p, PIDS, CORES, lambda: False, theta_lo=PH_BOUNDS[0][1])


def test_static_scheme_ticks(make_platform):
    p = make_platform()
    s = run_scheme(SCHEMES["concurrent"], p, duration_s=1.0)
    assert len(s.ticks) in (10, 11)  # 1 s at 0.1 s; float accumulation may add one
    assert p.affinity == {pid: frozenset([c]) for pid, c in zip(PIDS, CORES)}
    assert s.best_arm() is None
