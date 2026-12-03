"""Deadline and thermal metrics computed from a run's job and temperature logs."""

from typing import Any, Dict, List, Mapping, Optional, Sequence

Metrics = Dict[str, Optional[float]]


def runs_of_misses(miss_flags: Sequence[bool]) -> List[int]:
    """Lengths of each run of consecutive ``True`` values (missed deadlines)."""
    runs: List[int] = []
    current = 0
    for missed in miss_flags:
        if missed:
            current += 1
        elif current:
            runs.append(current)
            current = 0
    if current:
        runs.append(current)
    return runs


def severity_metrics(miss_flags: Sequence[bool]) -> Metrics:
    """Success rate, total misses (N_drop), miss events (N_event), mean/max event length."""
    runs = runs_of_misses(miss_flags)
    n = len(miss_flags)
    n_drop = sum(runs)
    n_event = len(runs)
    return {
        "jobs": n,
        "success_pct": 100.0 * (n - n_drop) / n if n else None,
        "N_drop": n_drop,
        "N_event": n_event,
        "S_mean": (float(n_drop) / n_event) if n_event else 0.0,
        "S_max": max(runs) if runs else 0,
    }


def compute_deadline_metrics(
    jobs: Sequence[Mapping[str, Any]], t0: float, deadline_s: float
) -> Dict[str, Metrics]:
    """Severity metrics under two deadline definitions, jobs ordered by finish time.

    periodic: the display wants a hologram every D seconds, so the k-th job to
              finish (1-based) must be done by ``t0 + k * D``.
    latency:  each job's own run time must be at most D.
    """
    ordered = sorted(jobs, key=lambda j: j["t_end"])
    periodic = [(j["t_end"] - t0) > (k + 1) * deadline_s for k, j in enumerate(ordered)]
    latency = [(j["t_end"] - j["t_start"]) > deadline_s for j in ordered]
    return {"periodic": severity_metrics(periodic), "latency": severity_metrics(latency)}


def compute_thermal_metrics(
    rows: Sequence[Mapping[str, Any]], t_stop: float, threshold_c: float
) -> Metrics:
    """Peak and mean temperature, and % of time at or above ``threshold_c``, up to ``t_stop``."""
    rows = [r for r in rows if r["t_s"] <= t_stop + 1e-9]
    temps = [r["temp_c"] for r in rows]
    hot = total = 0.0
    for a, b in zip(rows, rows[1:]):
        dt = b["t_s"] - a["t_s"]
        total += dt
        if a["temp_c"] >= threshold_c:
            hot += dt
    return {
        "peak_c": max(temps) if temps else None,
        "avg_c": (sum(temps) / len(temps)) if temps else None,
        "residency_threshold_c": threshold_c,
        "residency_pct": (100.0 * hot / total) if total > 0 else None,
        "samples": len(temps),
    }
