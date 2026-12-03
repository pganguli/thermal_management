from holosched.metrics import (
    compute_deadline_metrics,
    compute_thermal_metrics,
    runs_of_misses,
    severity_metrics,
)


def test_runs_of_misses():
    assert runs_of_misses([]) == []
    assert runs_of_misses([False, False]) == []
    assert runs_of_misses([True, True, False, True, False, False, True, True, True]) == [2, 1, 3]


def test_severity_metrics():
    m = severity_metrics([True, True, False, True, False])
    assert m == {
        "jobs": 5,
        "success_pct": 40.0,
        "N_drop": 3,
        "N_event": 2,
        "S_mean": 1.5,
        "S_max": 2,
    }
    assert severity_metrics([])["success_pct"] is None
    assert severity_metrics([False])["S_mean"] == 0.0


def test_deadline_metrics_periodic_and_latency():
    jobs = [
        {"t_start": 0.0, "t_end": 0.9},  # periodic ok (<=1), latency ok
        {"t_start": 0.9, "t_end": 2.5},  # periodic miss (>2), latency miss (1.6)
        {"t_start": 2.5, "t_end": 2.9},  # periodic ok (<=3), latency ok
    ]
    m = compute_deadline_metrics(list(reversed(jobs)), t0=0.0, deadline_s=1.0)
    assert m["periodic"]["N_drop"] == 1
    assert m["latency"]["N_drop"] == 1
    assert m["periodic"]["jobs"] == 3


def test_thermal_metrics():
    rows = [
        {"t_s": 0.0, "temp_c": 44.0},
        {"t_s": 1.0, "temp_c": 46.0},
        {"t_s": 2.0, "temp_c": 44.0},
        {"t_s": 3.0, "temp_c": 50.0},
    ]
    m = compute_thermal_metrics(rows, t_stop=2.0, threshold_c=45.0)
    assert m["samples"] == 3  # row at t=3 is after t_stop
    assert m["peak_c"] == 46.0
    assert m["residency_pct"] == 50.0  # 1 s of 2 s spent at >= 45 C
    assert compute_thermal_metrics([], 1.0, 45.0)["peak_c"] is None
