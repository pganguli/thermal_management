"""
    Turns image to compressed data, start workers to reconstruct holograms, hands workers 
    to our schemes, record temperature and job times.
"""
from __future__ import print_function
import argparse
import contextlib
import csv
import datetime
import glob
import io
import json
import os
import subprocess
import sys
import threading
import time
import traceback
import multiprocessing as mp
from threshold_dwell import ThresholdDwell
from predictive_headroom import PredictiveHeadroom
from concurrent_scheme import Concurrent
from baseline import Baseline
from sequential import Sequential
from dvfs import OSDVFS
# My paths are a bit messed up, this is an absolute path that should work everywhere
HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
DPRC_CODES = os.path.join(REPO_ROOT, "DPRC", "codes")
if HERE not in sys.path:
    sys.path.insert(0, HERE)
if DPRC_CODES not in sys.path:
    sys.path.append(DPRC_CODES)

SCHEMES = {
    "threshold_dwell": ThresholdDwell,
    "predictive_headroom": PredictiveHeadroom,
    "concurrent": Concurrent,
    "baseline": Baseline,
    "sequential": Sequential,
    "dvfs": OSDVFS,
}
WAVELENGTH_M = {"r": 638e-9, "g": 520e-9, "b": 450e-9} #same as DPRC
CPUFREQ_GLOB = "/sys/devices/system/cpu/cpu[0-9]*/cpufreq"
CLOCK = time.monotonic

# Reads CPU temp and clock speed, move processes between cores.
class JetsonPlatform(object):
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

#Make sure critical shutdown trips are not reached
def passive_trip_points(thermal_path):
    zone_dir = os.path.dirname(thermal_path)
    trips = []
    for type_path in sorted(glob.glob(os.path.join(zone_dir, "trip_point_*_type"))):
        if read_text(type_path) == "passive":
            trips.append(type_path[:-len("_type")] + "_temp")
    return trips

#pick governor
def stock_governor(cpufreq_dir):
    available = (read_text(os.path.join(cpufreq_dir, "scaling_available_governors")) or "").split()
    for name in ("schedutil", "interactive", "ondemand"):
        if name in available:
            return name
    return read_text(os.path.join(cpufreq_dir, "scaling_governor")) or "schedutil"

# Max clock speed, disable throttling (For DVFS, it is at 45)
def prepare_platform(thermal_path, clock_locked, dvfs_limit_c, lifted_trip_c):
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
            run_command("echo %s | sudo tee %s/scaling_governor > /dev/null" % (stock_governor(cpufreq_dir), cpufreq_dir))
            run_command("cat %s/cpuinfo_min_freq | sudo tee %s/scaling_min_freq > /dev/null" % (cpufreq_dir, cpufreq_dir))
        for trip in trips:
            run_command("echo %d | sudo tee %s > /dev/null" % (int(dvfs_limit_c * 1000), trip))


def describe_platform(platform):
    info = {"temp_c": platform.read_temp_c(), "freq_mhz": platform.read_freq_mhz()}
    info["governor"] = read_text("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
    max_freq = read_text("/sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq")
    info["max_freq_mhz"] = float(max_freq) / 1000.0 if max_freq else None
    return info

# Wait till CPU is within 39 += 1C before run starts
def wait_for_start_window(platform, target_c, tol_c, warm_core, timeout_s):
    give_up = CLOCK() + timeout_s
    last_report = 0.0
    while True:
        temp = platform.read_temp_c()
        if abs(temp - target_c) <= tol_c:
            print("Start temperature %.1f C is inside %.1f +/- %.1f C" % (temp, target_c, tol_c))
            return temp
        if CLOCK() > give_up:
            raise RuntimeError("temperature %.1f C did not reach %.1f +/- %.1f C within %.0f s" % (temp, target_c, tol_c, timeout_s))
        if CLOCK() - last_report > 10.0:
            print("Waiting for start window: %.1f C (target %.1f +/- %.1f C)"  % (temp, target_c, tol_c))
            last_report = CLOCK()
        if temp > target_c + tol_c:
            time.sleep(1.0)
        else:
            spin(warm_core, 0.5, platform.use_affinity)

# warm up core
def spin(core, seconds, use_affinity):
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

# Builds DPRC neural network, load trained weights for chosen color, prepare
# compression decoder lookup tables, create light-propagation step to turn phase map into image.
def load_dprc(weights_path, channel, prop_dist_cm, pixel_pitch_um):
    import types
    import torch
    from networks import get_network
    from reconstruction import holo_propagator

    cfg = types.SimpleNamespace(
        compress=True, is_train=False,
        prop_dist=prop_dist_cm * 1e-2,
        wavelength=WAVELENGTH_M[channel],
        feature_size=(pixel_pitch_um * 1e-6, pixel_pitch_um * 1e-6))
    with contextlib.redirect_stdout(io.StringIO()):
        net = get_network(cfg)
    try:
        state = torch.load(weights_path, map_location="cpu", weights_only=False)
    except TypeError:
        state = torch.load(weights_path, map_location="cpu")
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    report = net.load_state_dict(state, strict=False)
    with contextlib.redirect_stdout(io.StringIO()):
        net.hyper_prior.hyperprior_entropy_model.build_tables()
    net.eval()
    propagator = holo_propagator(cfg.wavelength, cfg.prop_dist, cfg.feature_size)
    return net, propagator, report

# Image has one color channel, 16:9 size, shrunk to 256x144 (otherwise, too big for our jetson too run).
def load_target_amplitude(path, channel, height, width):
    import numpy as np
    import torch
    from PIL import Image
    img = Image.open(path).convert("RGB")
    band = img.split()["rgb".index(channel)]
    w, h = band.size
    target_aspect = float(width) / height
    if float(w) / h > target_aspect:
        new_w = int(round(h * target_aspect))
        left = (w - new_w) // 2
        band = band.crop((left, 0, left + new_w, h))
    else:
        new_h = int(round(w / target_aspect))
        top = (h - new_h) // 2
        band = band.crop((0, top, w, top + new_h))
    band = band.resize((width, height), Image.BICUBIC)
    im = np.asarray(band, dtype=np.float64) / 255.0
    low = im <= 0.04045
    im = np.where(low, 25.0 / 323.0 * im, ((200.0 * im + 11.0) / 211.0) ** (12.0 / 5.0))
    im = np.sqrt(im)
    return torch.from_numpy(im).float().view(1, 1, height, width)

# Remote server to compute hologram for the image and compress it into a small bitstream to send to glasses. 
def server_encode(net, target_amp):
    import torch
    import utils.utils as dutils
    with torch.no_grad(), contextlib.redirect_stdout(io.StringIO()):
        init_phase = net.initial_phase(target_amp)
        real, imag = dutils.polar_to_rect(target_amp, init_phase)
        target_complex = torch.stack((real, imag), -1)
        H = net.prop(target_complex, net.feature_size, net.wavelength, net.distance, return_H=True, linear_conv=net.linear_conv)
        slm_field = net.prop(target_complex, net.feature_size, net.wavelength, net.distance, precomped_H=H, linear_conv=net.linear_conv)
        amp, ang = dutils.rect_to_polar(slm_field[..., 0], slm_field[..., 1])
        latent_map = net.final_phase_only.encode(torch.cat((amp, ang), -3))
        return net.hyper_prior.compress_forward(latent_map, spatial_shape=target_amp.size()[2:])

# Workload, from the bitstrem, it decodes the compressed data, runs the neural decoder to get phase pattern for display, then simulates the light to get reconstructed image.
def edge_reconstruct(net, propagator, bitstream):
    import torch
    with torch.no_grad(), contextlib.redirect_stdout(io.StringIO()):
        latents = net.hyper_prior.decompress_forward(bitstream, device=torch.device("cpu"))
        phase = net.final_phase_only.decode(latents)
        recon = propagator(phase)
        recon = torch.sqrt(torch.pow(recon, 2) * 0.95)
    return phase, recon


def save_png(tensor, path):
    import numpy as np
    from PIL import Image

    arr = tensor.detach().cpu().squeeze().numpy().astype(np.float64)
    arr = arr - arr.min()
    if arr.max() > 0:
        arr = arr / arr.max()
    Image.fromarray((arr * 255.0).round().astype(np.uint8)).save(path)

# Worker process
def edge_worker(worker_id, allowed_cores, job_ids, bitstreams, model_args, use_affinity, ready_q, go_event, result_q, recon_dir):
    try:
        if use_affinity:
            os.sched_setaffinity(0, set(allowed_cores))
        import torch
        torch.set_num_threads(1)
        net, propagator, _ = load_dprc(*model_args)
        edge_reconstruct(net, propagator, bitstreams[0])
        ready_q.put(("ready", worker_id, os.getpid()))
        go_event.wait()

        first = None
        for job_id in job_ids:
            image_index = job_id % len(bitstreams)
            t_start = CLOCK()
            phase, recon = edge_reconstruct(net, propagator, bitstreams[image_index])
            t_end = CLOCK()
            cores_now = len(os.sched_getaffinity(0)) if use_affinity else -1
            result_q.put(("job", worker_id, job_id, image_index, t_start, t_end, cores_now))
            if first is None:
                first = (job_id, phase, recon)

        if recon_dir and first is not None:
            job_id, phase, recon = first
            save_png(phase, os.path.join(recon_dir, "worker%d_job%03d_phase.png" % (worker_id, job_id)))
            save_png(recon, os.path.join(recon_dir, "worker%d_job%03d_recon.png" % (worker_id, job_id)))
    except Exception:
        ready_q.put(("error", worker_id, traceback.format_exc()))
        raise

# Count runs of missed deadline
def runs_of_misses(miss_flags):
    runs, current = [], 0
    for missed in miss_flags:
        if missed:
            current += 1
        elif current:
            runs.append(current)
            current = 0
    if current:
        runs.append(current)
    return runs

# From runs, we get success rate, total missed jobs, number of events, average event length, and the longest event.
def severity_metrics(miss_flags):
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

# Two kinds of deadlines, periodic (display wants a hologram every D seconds, so 1st job must be done by D, 2nd by 2D).
# Second is latency: each job's own run time must be at most D.
def compute_deadline_metrics(jobs, t0, deadline_s):
    ordered = sorted(jobs, key=lambda j: j["t_end"])
    periodic = [(j["t_end"] - t0) > (k + 1) * deadline_s for k, j in enumerate(ordered)]
    latency = [(j["t_end"] - j["t_start"]) > deadline_s for j in ordered]
    return {"periodic": severity_metrics(periodic), "latency": severity_metrics(latency)}

def compute_thermal_metrics(rows, t_stop, threshold_c):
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


def write_csv(path, rows, fields=None):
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


def parse_args():
    p = argparse.ArgumentParser(
        description="Run the DPRC edge-reconstruction workload under one scheduling scheme.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--scheme", required=True, choices=sorted(SCHEMES))
    p.add_argument("--jobs", type=int, default=128)
    p.add_argument("--deadline", type=float, default=1.0, help="job deadline D in seconds")
    p.add_argument("--cores", type=int, nargs="+", default=[0, 1, 2, 3])
    p.add_argument("--thermal-path", default="/sys/class/thermal/thermal_zone1/temp")
    p.add_argument("--freq-path", default="/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq")
    p.add_argument("--log-interval", type=float, default=0.25, help="thermal log period (s)")
    p.add_argument("--residency-threshold", type=float, default=45.0)
    p.add_argument("--start-temp", type=float, default=39.0)
    p.add_argument("--start-tol", type=float, default=1.0)
    p.add_argument("--start-timeout", type=float, default=1800.0)
    p.add_argument("--skip-start-window", action="store_true")
    p.add_argument("--prepare-platform", action="store_true",
                   help="set governor, clock and CPU trip points for the chosen scheme (sudo)")
    p.add_argument("--dvfs-limit", type=float, default=45.0,
                   help="passive trip point used for the dvfs scheme (C)")
    p.add_argument("--lifted-trip", type=float, default=80.0,
                   help="passive trip point used for every other scheme (C)")
    p.add_argument("--channel", choices=["r", "g", "b"], default="r")
    p.add_argument("--weights", default=None,
                   help="default: DPRC/pretrain_networks/model_<channel>.pth")
    p.add_argument("--images", default=os.path.join(REPO_ROOT, "ICCD_2026", "input.png"),
                   help="an image file, or a folder whose images are used in turn")
    p.add_argument("--height", type=int, default=144)
    p.add_argument("--width", type=int, default=256)
    p.add_argument("--prop-dist-cm", type=float, default=20.0)
    p.add_argument("--pixel-pitch-um", type=float, default=6.4)
    p.add_argument("--epoch-s", type=float, default=None, help="epoch length E")
    p.add_argument("--epsilon", type=float, default=None)
    p.add_argument("--period-s", type=float, default=None, help="control period")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--out-dir", default=os.path.join(HERE, "results"))
    p.add_argument("--save-recon", action="store_true",
                   help="save each worker's first phase map and reconstruction")
    p.add_argument("--no-affinity", action="store_true",
                   help="desk testing on systems without sched_setaffinity; not a valid measurement")
    return p.parse_args()


def main():
    args = parse_args()
    if not args.no_affinity and not hasattr(os, "sched_setaffinity"):
        sys.exit("This system has no sched_setaffinity; run on the Jetson (or pass " "--no-affinity for a functional dry run).")
    if len(args.cores) < 2:
        sys.exit("need at least two cores")
    scheme_cls = SCHEMES[args.scheme]
    weights = args.weights or os.path.join(REPO_ROOT, "DPRC", "pretrain_networks", "model_%s.pth" % args.channel)
    model_args = (weights, args.channel, args.prop_dist_cm, args.pixel_pitch_um)

    platform = JetsonPlatform(args.thermal_path, args.freq_path, use_affinity=not args.no_affinity)
    if args.prepare_platform:
        prepare_platform(args.thermal_path, scheme_cls.clock_locked, args.dvfs_limit, args.lifted_trip)
    platform_info = describe_platform(platform)
    print("Platform:", platform_info)
    governor = platform_info.get("governor")
    if governor is not None and scheme_cls.clock_locked and governor != "performance":
        print("WARNING: governor is %r but %s expects a locked clock (use --prepare-platform)." % (governor, args.scheme))
    if governor is not None and not scheme_cls.clock_locked and governor == "performance":
        print("WARNING: governor is 'performance' but dvfs expects the stock governor " "(use --prepare-platform).")

    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = os.path.join(args.out_dir, "%s_%s" % (args.scheme, stamp))
    os.makedirs(out_dir)
    recon_dir = os.path.join(out_dir, "recon") if args.save_recon else None
    if recon_dir:
        os.makedirs(recon_dir)
    import torch
    torch.set_num_threads(1)
    if os.path.isfile(args.images):
        image_paths = [args.images]
    else:
        image_paths = sorted(p for p in glob.glob(os.path.join(args.images, "*"))
                             if p.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")))
    if not image_paths:
        sys.exit("no images found in %s" % args.images)
    print("Server: encoding %d image(s) at %dx%d with %s"% (len(image_paths), args.width, args.height, os.path.relpath(weights, REPO_ROOT)))
    net, _, report = load_dprc(*model_args)
    if report.missing_keys or report.unexpected_keys:
        print("WARNING: weights missing=%d unexpected=%d"% (len(report.missing_keys), len(report.unexpected_keys)))
    bitstreams = []
    for path in image_paths:
        amp = load_target_amplitude(path, args.channel, args.height, args.width)
        bitstreams.append(server_encode(net, amp))
        print("  %s: %.0f bits" % (os.path.basename(path), bitstreams[-1].total_bits))
    del net

    ctx = mp.get_context("spawn")
    ready_q, result_q, go_event = ctx.Queue(), ctx.Queue(), ctx.Event()
    layout = scheme_cls.worker_cores(args.cores)
    n_workers = len(layout)
    workers = []
    for w, allowed_cores in enumerate(layout):
        job_ids = list(range(w, args.jobs, n_workers))
        proc = ctx.Process(target=edge_worker, args=(w, allowed_cores, job_ids, bitstreams, model_args,not args.no_affinity, ready_q, go_event, result_q, recon_dir))
        proc.start()
        workers.append(proc)

    pids = {}
    while len(pids) < n_workers:
        msg = ready_q.get(timeout=600)
        if msg[0] == "error":
            for proc in workers:
                proc.terminate()
            sys.exit("worker %d failed during setup:\n%s" % (msg[1], msg[2]))
        pids[msg[1]] = msg[2]
    worker_pids = [pids[w] for w in range(n_workers)]
    print("Edge: %d worker(s) ready, allowed cores %s" % (n_workers, layout))

    start_temp = None
    if not args.skip_start_window:
        start_temp = wait_for_start_window(platform, args.start_temp, args.start_tol, args.cores[0], args.start_timeout)
    jobs, thermal_rows = [], []
    stop = threading.Event()
    scheduler_box = {}

    def collect():
        while not (stop.is_set() and result_q.empty()):
            try:
                msg = result_q.get(timeout=0.2)
            except Exception:
                continue
            if msg[0] == "job":
                _, w, job_id, image_index, t_start, t_end, cores_now = msg
                jobs.append({"worker": w, "job_id": job_id, "image": image_index, "t_start": t_start, "t_end": t_end,"affinity_cores_at_end": cores_now})

    def log_thermal(t0):
        next_t = CLOCK()
        while not stop.is_set():
            sched = scheduler_box.get("s")
            thermal_rows.append({"t_s": CLOCK() - t0, "temp_c": platform.read_temp_c(),"freq_mhz": platform.read_freq_mhz(),"m": sched.m if sched is not None else None})
            next_t += args.log_interval
            stop.wait(max(0.0, next_t - CLOCK()))

    def jobs_remain():
        if len(jobs) >= args.jobs:
            return False
        if not any(proc.is_alive() for proc in workers):
            time.sleep(0.5)
            return False
        return True

    overrides = {k: v for k, v in (("epoch_s", args.epoch_s), ("epsilon", args.epsilon), ("period_s", args.period_s)) if v is not None}
    scheduler = scheme_cls(platform, worker_pids, args.cores, jobs_remain, seed=args.seed, clock=CLOCK, **overrides)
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
        print("ERROR: %d/%d jobs completed; failed workers: %s" % (len(jobs), args.jobs, failed))
        while not ready_q.empty():
            msg = ready_q.get()
            if msg[0] == "error":
                print("worker %d:\n%s" % (msg[1], msg[2]))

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
    write_csv(os.path.join(out_dir, "thermal.csv"), thermal_rows, ["t_s", "temp_c", "freq_mhz", "m"])
    write_csv(os.path.join(out_dir, "control_ticks.csv"), scheduler.ticks)
    with open(os.path.join(out_dir, "epochs.json"), "w") as handle:
        json.dump(scheduler.epochs, handle, indent=2)
    with open(os.path.join(out_dir, "summary.json"), "w") as handle:
        json.dump(summary, handle, indent=2)

    print("\n=== %s ===" % args.scheme)
    print("jobs %d/%d   t_tot %.2f s   epochs %d" % (len(jobs), args.jobs, summary["t_tot_s"], len(scheduler.epochs)))
    if thermal["peak_c"] is not None:
        print("peak %.1f C   avg %.1f C   time >= %.0f C: %.1f%%" % (thermal["peak_c"], thermal["avg_c"], args.residency_threshold,thermal["residency_pct"] or 0.0))
    for name, m in sorted(deadline.items()):
        print("deadline D=%.2fs [%s]: success %.1f%%  N_drop %d  N_event %d  S_mean %.2f  S_max %d" % (args.deadline, name, m["success_pct"], m["N_drop"], m["N_event"], m["S_mean"], m["S_max"]))
    print("results:", out_dir)
    if failed or len(jobs) < args.jobs:
        sys.exit(1)

if __name__ == "__main__":
    main()
