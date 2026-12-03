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
├── data/input.png             default input image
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

The default input is `data/input.png` and results go to `results/`; use `--weights`,
`--images` and `--out-dir` to point elsewhere.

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

`--no-affinity --skip-start-window` gives a functional dry run on a machine
without `sched_setaffinity`; it is not a valid measurement.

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
