"""Run the DPRC edge-reconstruction workload under one scheduling scheme.

Flow: encode the input image(s) to compressed bitstreams ("server"), start the
worker processes ("edge"), wait for the start temperature window, hand the
workers to the chosen scheme, and record temperatures and job times.

Outputs go to ``<out-dir>/<scheme>_<timestamp>/``:
    jobs.csv           one row per job (worker, times, duration, affinity)
    thermal.csv        temperature / frequency / active cores, every --log-interval
    control_ticks.csv  the scheduler's own control-loop log
    epochs.json        per-epoch arm choices and rewards (adaptive schemes)
    summary.json       headline metrics and the arguments used
    recon/             first phase map and reconstruction per worker (--save-recon)
"""

import argparse
import csv
import datetime
import glob
import json
import multiprocessing as mp
import os
import queue
import sys
import threading
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence

from . import paths
from ._typing import Row
from .dprc import SIZE_MULTIPLE, ModelArgs, load_dprc, load_target_amplitude, server_encode
from .jetson import (
    CLOCK,
    JetsonPlatform,
    describe_platform,
    prepare_platform,
    wait_for_start_window,
)
from .metrics import Metrics, compute_deadline_metrics, compute_thermal_metrics
from .schemes import SCHEMES
from .worker import edge_worker

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp")


def write_csv(
    path: str, rows: Sequence[Mapping[str, Any]], fields: Optional[List[str]] = None
) -> None:
    """Write dict rows to CSV; columns default to every key seen, in first-seen order."""
    if fields is None:
        fields = []
        for row in rows:
            for key in row:
                if key not in fields:
                    fields.append(key)
    with open(path, "w") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run the DPRC edge-reconstruction workload under one scheduling scheme.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    run = p.add_argument_group("run")
    run.add_argument("--scheme", required=True, choices=sorted(SCHEMES))
    run.add_argument("--jobs", type=int, default=128)
    run.add_argument("--deadline", type=float, default=1.0, help="job deadline D in seconds")
    run.add_argument("--cores", type=int, nargs="+", default=[0, 1, 2, 3])
    run.add_argument("--out-dir", default=paths.DEFAULT_OUT_DIR)
    run.add_argument(
        "--save-recon",
        action="store_true",
        help="save each worker's first phase map and reconstruction",
    )

    plat = p.add_argument_group("platform")
    plat.add_argument("--thermal-path", default="/sys/class/thermal/thermal_zone1/temp")
    plat.add_argument(
        "--freq-path", default="/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq"
    )
    plat.add_argument("--log-interval", type=float, default=0.25, help="thermal log period (s)")
    plat.add_argument("--residency-threshold", type=float, default=45.0)
    plat.add_argument("--start-temp", type=float, default=39.0)
    plat.add_argument("--start-tol", type=float, default=1.0)
    plat.add_argument("--start-timeout", type=float, default=1800.0)
    plat.add_argument("--skip-start-window", action="store_true")
    plat.add_argument(
        "--prepare-platform",
        action="store_true",
        help="set governor, clock and CPU trip points for the chosen scheme (sudo)",
    )
    plat.add_argument(
        "--dvfs-limit",
        type=float,
        default=45.0,
        help="passive trip point used for the dvfs scheme (C)",
    )
    plat.add_argument(
        "--lifted-trip",
        type=float,
        default=80.0,
        help="passive trip point used for every other scheme (C)",
    )
    plat.add_argument(
        "--no-affinity",
        action="store_true",
        help="desk testing on systems without sched_setaffinity; not a valid measurement",
    )

    model = p.add_argument_group("model")
    model.add_argument("--channel", choices=["r", "g", "b"], default="r")
    model.add_argument(
        "--weights", default=None, help="default: DPRC/pretrain_networks/model_<channel>.pth"
    )
    model.add_argument(
        "--images",
        default=paths.DEFAULT_IMAGES,
        help="an image file, or a folder whose images are used in turn",
    )
    model.add_argument("--height", type=int, default=144, help=f"a multiple of {SIZE_MULTIPLE}")
    model.add_argument("--width", type=int, default=256, help=f"a multiple of {SIZE_MULTIPLE}")
    model.add_argument("--prop-dist-cm", type=float, default=20.0)
    model.add_argument("--pixel-pitch-um", type=float, default=6.4)

    sched = p.add_argument_group("adaptive schemes (defaults come from the scheme)")
    sched.add_argument("--epoch-s", type=float, default=None, help="epoch length E")
    sched.add_argument("--epsilon", type=float, default=None)
    sched.add_argument("--period-s", type=float, default=None, help="control period")
    sched.add_argument("--seed", type=int, default=None)
    args = p.parse_args(argv)
    for name in ("height", "width"):
        value = getattr(args, name)
        if value <= 0 or value % SIZE_MULTIPLE:
            p.error(
                f"--{name} must be a positive multiple of {SIZE_MULTIPLE} "
                f"(DPRC's network needs it), got {value}"
            )
    return args


def find_images(images: str) -> List[str]:
    if os.path.isfile(images):
        return [images]
    return sorted(
        p for p in glob.glob(os.path.join(images, "*")) if p.lower().endswith(IMAGE_EXTENSIONS)
    )


def encode_images(
    image_paths: Sequence[str], model_args: ModelArgs, args: argparse.Namespace, weights: str
) -> List[Any]:
    """Server side: encode every image to a compressed bitstream."""
    weights_rel = os.path.relpath(weights, paths.REPO_ROOT)
    print(
        f"Server: encoding {len(image_paths)} image(s) at {args.width}x{args.height}"
        f" with {weights_rel}"
    )
    net, _, report = load_dprc(*model_args)
    if report.missing_keys or report.unexpected_keys:
        print(
            f"WARNING: weights missing={len(report.missing_keys)}"
            f" unexpected={len(report.unexpected_keys)}"
        )
    bitstreams: List[Any] = []
    for path in image_paths:
        amp = load_target_amplitude(path, args.channel, args.height, args.width)
        bitstreams.append(server_encode(net, amp))
        print(f"  {os.path.basename(path)}: {bitstreams[-1].total_bits:.0f} bits")
    del net
    return bitstreams


def print_summary(
    args: argparse.Namespace,
    summary: Mapping[str, Any],
    jobs: Sequence[Row],
    epochs: int,
    thermal: Metrics,
    deadline: Mapping[str, Metrics],
    out_dir: str,
) -> None:
    print(f"\n=== {args.scheme} ===")
    t_tot = summary["t_tot_s"]
    print(f"jobs {len(jobs)}/{args.jobs}   t_tot {t_tot:.2f} s   epochs {epochs}")
    if thermal["peak_c"] is not None:
        peak, avg = thermal["peak_c"], thermal["avg_c"]
        residency = thermal["residency_pct"] or 0.0
        print(
            f"peak {peak:.1f} C   avg {avg:.1f} C"
            f"   time >= {args.residency_threshold:.0f} C: {residency:.1f}%"
        )
    for name, m in sorted(deadline.items()):
        print(
            f"deadline D={args.deadline:.2f}s [{name}]: success {m['success_pct']:.1f}%"
            f"  N_drop {m['N_drop']}  N_event {m['N_event']}"
            f"  S_mean {m['S_mean']:.2f}  S_max {m['S_max']}"
        )
    print("results:", out_dir)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    if not args.no_affinity and not hasattr(os, "sched_setaffinity"):
        sys.exit(
            "This system has no sched_setaffinity; run on the Jetson (or pass "
            "--no-affinity for a functional dry run)."
        )
    if len(args.cores) < 2:
        sys.exit("need at least two cores")
    scheme_cls = SCHEMES[args.scheme]
    weights = args.weights or paths.default_weights(args.channel)
    model_args: ModelArgs = (weights, args.channel, args.prop_dist_cm, args.pixel_pitch_um)

    # ---- platform -------------------------------------------------------------
    platform = JetsonPlatform(args.thermal_path, args.freq_path, use_affinity=not args.no_affinity)
    if args.prepare_platform:
        prepare_platform(
            args.thermal_path, scheme_cls.clock_locked, args.dvfs_limit, args.lifted_trip
        )
    platform_info = describe_platform(platform)
    print("Platform:", platform_info)
    governor = platform_info.get("governor")
    if governor is not None and scheme_cls.clock_locked and governor != "performance":
        print(
            f"WARNING: governor is {governor!r} but {args.scheme} expects a locked clock"
            " (use --prepare-platform)."
        )
    if governor is not None and not scheme_cls.clock_locked and governor == "performance":
        print(
            "WARNING: governor is 'performance' but dvfs expects the stock governor "
            "(use --prepare-platform)."
        )

    # ---- output folder --------------------------------------------------------
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = os.path.join(args.out_dir, f"{args.scheme}_{stamp}")
    os.makedirs(out_dir)
    recon_dir = os.path.join(out_dir, "recon") if args.save_recon else None
    if recon_dir:
        os.makedirs(recon_dir)

    # ---- server: encode -------------------------------------------------------
    import torch

    torch.set_num_threads(1)
    image_paths = find_images(args.images)
    if not image_paths:
        sys.exit(f"no images found in {args.images}")
    bitstreams = encode_images(image_paths, model_args, args, weights)

    # ---- edge: start workers --------------------------------------------------
    ctx = mp.get_context("spawn")
    ready_q, result_q, go_event = ctx.Queue(), ctx.Queue(), ctx.Event()
    layout = scheme_cls.worker_cores(args.cores)
    n_workers = len(layout)
    workers: List[Any] = []
    for w, allowed_cores in enumerate(layout):
        job_ids = list(range(w, args.jobs, n_workers))
        proc = ctx.Process(
            target=edge_worker,
            args=(
                w,
                allowed_cores,
                job_ids,
                bitstreams,
                model_args,
                not args.no_affinity,
                ready_q,
                go_event,
                result_q,
                recon_dir,
            ),
        )
        proc.start()
        workers.append(proc)

    pids: Dict[int, int] = {}
    while len(pids) < n_workers:
        msg = ready_q.get(timeout=600)
        if msg[0] == "error":
            for proc in workers:
                proc.terminate()
            sys.exit(f"worker {msg[1]} failed during setup:\n{msg[2]}")
        pids[msg[1]] = msg[2]
    worker_pids = [pids[w] for w in range(n_workers)]
    print(f"Edge: {n_workers} worker(s) ready, allowed cores {layout}")

    start_temp: Optional[float] = None
    if not args.skip_start_window:
        start_temp = wait_for_start_window(
            platform, args.start_temp, args.start_tol, args.cores[0], args.start_timeout
        )

    # ---- run ------------------------------------------------------------------
    jobs: List[Row] = []
    thermal_rows: List[Row] = []
    stop = threading.Event()
    scheduler_box: Dict[str, Any] = {}

    def collect() -> None:
        while not (stop.is_set() and result_q.empty()):
            try:
                msg = result_q.get(timeout=0.2)
            except queue.Empty:
                continue
            if msg[0] == "job":
                _, w, job_id, image_index, t_start, t_end, cores_now = msg
                jobs.append(
                    {
                        "worker": w,
                        "job_id": job_id,
                        "image": image_index,
                        "t_start": t_start,
                        "t_end": t_end,
                        "affinity_cores_at_end": cores_now,
                    }
                )

    def log_thermal(t0: float) -> None:
        next_t = CLOCK()
        while not stop.is_set():
            sched = scheduler_box.get("s")
            thermal_rows.append(
                {
                    "t_s": CLOCK() - t0,
                    "temp_c": platform.read_temp_c(),
                    "freq_mhz": platform.read_freq_mhz(),
                    "m": sched.m if sched is not None else None,
                }
            )
            next_t += args.log_interval
            stop.wait(max(0.0, next_t - CLOCK()))

    def jobs_remain() -> bool:
        if len(jobs) >= args.jobs:
            return False
        if not any(proc.is_alive() for proc in workers):
            time.sleep(0.5)
            return False
        return True

    overrides = {
        k: v
        for k, v in (
            ("epoch_s", args.epoch_s),
            ("epsilon", args.epsilon),
            ("period_s", args.period_s),
        )
        if v is not None
    }
    scheduler = scheme_cls(
        platform, worker_pids, args.cores, jobs_remain, seed=args.seed, clock=CLOCK, **overrides
    )
    scheduler_box["s"] = scheduler

    collector = threading.Thread(target=collect)
    collector.daemon = True
    collector.start()
    t0 = CLOCK()
    logger = threading.Thread(target=log_thermal, args=(t0,))
    logger.daemon = True
    logger.start()
    go_event.set()
    scheduler.run()
    for proc in workers:
        proc.join(timeout=60)
    stop.set()
    logger.join()
    collector.join()
    failed = [w for w, proc in enumerate(workers) if proc.exitcode not in (0, None)]
    if failed or len(jobs) < args.jobs:
        print(f"ERROR: {len(jobs)}/{args.jobs} jobs completed; failed workers: {failed}")
        while not ready_q.empty():
            msg = ready_q.get()
            if msg[0] == "error":
                print(f"worker {msg[1]}:\n{msg[2]}")

    # ---- metrics and output ---------------------------------------------------
    t_last = max(j["t_end"] for j in jobs) if jobs else t0
    thermal = compute_thermal_metrics(thermal_rows, t_last - t0, args.residency_threshold)
    deadline = compute_deadline_metrics(jobs, t0, args.deadline) if jobs else {}
    summary = {
        "scheme": args.scheme,
        "jobs_completed": len(jobs),
        "t_tot_s": t_last - t0,
        "deadline_s": args.deadline,
        "thermal": thermal,
        "deadline": deadline,
        "start_temp_c": start_temp,
        "platform": platform_info,
        "worker_layout": layout,
        "best_arm": scheduler.best_arm(),
        "epochs": len(scheduler.epochs),
        "args": vars(args),
    }

    for job in jobs:
        job["t_start"] -= t0
        job["t_end"] -= t0
        job["duration_s"] = job["t_end"] - job["t_start"]
    jobs.sort(key=lambda j: j["t_end"])
    write_csv(os.path.join(out_dir, "jobs.csv"), jobs)
    write_csv(
        os.path.join(out_dir, "thermal.csv"), thermal_rows, ["t_s", "temp_c", "freq_mhz", "m"]
    )
    write_csv(os.path.join(out_dir, "control_ticks.csv"), scheduler.ticks)
    with open(os.path.join(out_dir, "epochs.json"), "w") as handle:
        json.dump(scheduler.epochs, handle, indent=2)
    with open(os.path.join(out_dir, "summary.json"), "w") as handle:
        json.dump(summary, handle, indent=2)

    print_summary(args, summary, jobs, len(scheduler.epochs), thermal, deadline, out_dir)
    if failed or len(jobs) < args.jobs:
        sys.exit(1)
