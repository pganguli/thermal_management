# thermal-aware scheduling for DPRC hologram reconstruction

Experiment code for running the DPRC edge-reconstruction workload on a 4-core
Jetson Nano or an Odroid XU4 under different scheduling schemes, and measuring
temperature and deadline misses. The board is auto-detected; for setting up
and calibrating the XU4 see [ODROID-XU4.md](ODROID-XU4.md).

A "server" step encodes each input image into a compressed hologram bitstream.
Worker processes on the board ("edge") then decode and reconstruct holograms
one after another while the chosen scheme decides which cores they may use.

## Layout

```
thermal_management/
├── run_holography.py          entry point (same as `python -m holosched`)
├── holosched/
│   ├── cli.py                 argument parsing and the experiment run loop
│   ├── board.py               board profiles, sensors, core affinity, governor / trip points
│   ├── dprc.py                DPRC model loading, server encode, edge reconstruct
│   ├── worker.py              edge worker process
│   ├── metrics.py             deadline and thermal metrics
│   ├── paths.py               where DPRC, weights, images and results live
│   ├── _typing.py             shared type aliases (and a type-checking-only Platform protocol)
│   └── schemes/
│       ├── static.py          concurrent, baseline, dvfs, sequential
│       ├── bandit.py          arm generation and epsilon-greedy bandit
│       ├── trajectory.py      shared adaptive scheduler loop (Algorithm 1)
│       ├── threshold_dwell.py
│       └── predictive_headroom.py
├── tests/                     unit tests (no board, torch or DPRC needed)
├── data/input.jpg             default input image
├── DPRC/                      vendored DPRC code and its modified CompressAI (see below)
├── setup.cfg, setup.py        package metadata (setup.cfg, so Python 3.6 setuptools can read it)
└── pyproject.toml             build system, ruff and ty config
```

## DPRC

`DPRC/` is the upstream DPRC code ([Wang et al., SIGGRAPH 2022](https://dl.acm.org/doi/10.1145/3528223.3530070)),
vendored as received apart from dropping its sample images (`DPRC/data/`) and stray
backup files, so it is excluded from ruff and ty. To train or run DPRC's own tests,
download DIV2K as `DPRC/README.md` describes. holosched puts
`DPRC/codes` on `sys.path` and imports `networks`, `reconstruction` and `utils.utils`
from it. Before the first run:

1. Install DPRC's modified CompressAI (a library from another source will not decode
   the bitstreams correctly): `pip install DPRC/external_libraries/compressai`.
   DPRC also needs `opencv-python`, `scipy`, `scikit-image`, `torchvision`, `tqdm`
   and `autograd`; see `DPRC/environment_dprc.yaml`.
2. The trained weights, `DPRC/pretrain_networks/model_{r,g,b}.pth`, are stored with
   [Git LFS](https://git-lfs.com). Install `git-lfs` before cloning, or run `git lfs pull`
   afterwards; without it the files are ~130-byte pointer stubs and loading them fails.

The default input is `data/input.jpg` and results go to `results/`; use `--weights`,
`--images` and `--out-dir` to point elsewhere. `--images` also takes a folder, whose
`.png`/`.jpg`/`.jpeg`/`.bmp` files are used in turn (job *k* gets image *k* mod *n*), so
`--images data/` runs over every image added there.

## Running

```bash
pip install -e .                  # plus DPRC's requirements, see above

# one scheme, configuring governor/clock/trip points for it (needs sudo)
python run_holography.py --scheme threshold_dwell --prepare-platform

python run_holography.py --scheme dvfs --prepare-platform --jobs 256 --deadline 1.0
python run_holography.py --help
```

After `pip install -e .` the same entry point is also available as `holosched`.

Each run writes `results/<scheme>_<timestamp>/` with `jobs.csv`, `thermal.csv`,
`control_ticks.csv`, `epochs.json` and `summary.json`.

## Dry run on a laptop

The whole pipeline (DPRC, the workers, a scheme, logging and metrics) can be run on an
x86-64 Linux laptop before using a board. It changes nothing on the laptop:
`--no-affinity` skips every core-pinning call, `--skip-start-window` skips the warm-up
spin, and without `--prepare-platform` no governor, clock or trip point is touched. The
timings are not measurements.

The venv mirrors the boards' old software: Python 3.9 with torch 1.7.1, as Debian
bullseye ships for the Odroid XU4. (The Nano's Python 3.6 is not available from
[uv](https://docs.astral.sh/uv/).)

```bash
uv venv --python 3.9 .venv && . .venv/bin/activate
uv pip install --find-links https://download.pytorch.org/whl/torch_stable.html \
    "torch==1.7.1+cpu" "torchvision==0.8.2+cpu" "numpy==1.19.5" "scipy==1.6.0" \
    "scikit-image==0.18.1" "opencv-python-headless==4.5.1.48" "Pillow==8.1.2" \
    tqdm autograd pytest pip setuptools wheel
pip install --no-deps --no-build-isolation -e .
pip install --no-deps pytorch-msssim==0.2.0
# GCC >= 13 needs <cstdint> force-included to compile torch 1.7.1's bundled pybind11.
# Keep Python's own CFLAGS: without their -DNDEBUG, a broken assert in DPRC's CompressAI
# gets compiled and fails.
CFLAGS="$(python -c 'import sysconfig; print(sysconfig.get_config_var("CFLAGS"))') -include cstdint" \
    pip install --no-deps --no-build-isolation ./DPRC/external_libraries/compressai
```

Pick a CPU temperature sensor (on Intel, `x86_pkg_temp`) and run a scheme with short
epochs, so the scheduler switches a few times. A laptop is not a known board, so name a
profile with `--board`; `jetson-nano` uses cores 0-3 and cpu0's clock, which every
laptop has:

```bash
for z in /sys/class/thermal/thermal_zone*; do echo "$z $(cat $z/type)"; done
holosched --scheme threshold_dwell --board jetson-nano \
    --thermal-path /sys/class/thermal/thermal_zoneN/temp --no-affinity --skip-start-window --jobs 400 --epoch-s 2 --save-recon --out-dir /tmp/dry-run
```

A good run exits with status 0 and prints `jobs 400/400` with no `ERROR` line. Its output
folder has the usual CSV/JSON files and `recon/`. Two warnings are expected: the governor
is not `performance` (nothing was prepared), and `weights missing=17`. Those 17 are
parameters of the hyperprior's entropy model that the checkpoint lacks. DPRC fills them
in identically in every process, so encoding and decoding still agree.

The saved reconstruction at the default 256x144 is a blur. That is physics, not a bug:
the hologram is 1.6 x 0.9 mm at DPRC's 6.4 um pixel pitch, which cannot form a sharp
image 20 cm away. At DPRC's own resolution (`--height 1088 --width 1920 --jobs 8`) it
reconstructs the input clearly, at about 100 times the compute per job.

## Schemes

| Scheme | Workers | Placement | Clock |
|---|---|---|---|
| `concurrent` | 4 | worker *i* pinned to core *i* | locked at max |
| `baseline` | 4 | Linux decides | locked at max |
| `dvfs` | 4 | Linux decides | stock governor, kernel throttles at 45 C |
| `sequential` | 1 | first core | locked at max |
| `threshold_dwell` | 4 | adaptive: consolidate onto one core when hot | locked at max |
| `predictive_headroom` | 4 | adaptive: consolidate when the *predicted* temperature is hot | locked at max |

## Definitions

**Core / worker** — The schemes use 4 CPU cores (all of the Jetson Nano's; the
Cortex-A15 cluster, cores 4-7, on the XU4). A worker is a process that
reconstructs holograms one after another.

**m** — Number of cores in use (4 when spread, 1 when consolidated).

**Trip** — The test that decides it is too hot and the workers should consolidate
onto one core. Threshold Dwell trips when the temperature reaches `theta_hi`;
Predictive Headroom trips when the temperature extrapolated `L` seconds ahead
reaches `theta_trip`.

**Dwell (d_s, d_c)** — Minimum time to stay consolidated on one core (`d_s`) or
spread on four cores (`d_c`) after a switch.

**Epoch (E)** — 15-second slices. Each epoch tries one arm and starts on four cores.

**Arm / bandit** — An arm is one set of the four scheme parameters, e.g.
`(theta_hi, theta_lo, d_s, d_c)`. There are 16 arms: every combination of
"centre minus half-width" and "centre plus half-width" for each parameter,
clipped to hard bounds. Each epoch the epsilon-greedy bandit picks an arm:
usually the best so far, a random one with probability epsilon = 25%. An arm's
reward is the mean of `clock MHz x m` over its control ticks.

The arm centres, half-widths and bounds are at the top of
`holosched/schemes/threshold_dwell.py` and `predictive_headroom.py`.

## Tests

```bash
pip install -e ".[test]"
python -m pytest
```

Lint, format and type-check (config in `pyproject.toml`; ty needs an environment
with the dependencies installed):

```bash
ruff check . && ruff format --check .
ty check
```

The Jetson runs Python 3.6, so keep the code 3.6-compatible (`typing.List`/`Optional`
annotations, no dataclasses); `vermin --eval-annotations -t=3.6- holosched` checks this.
