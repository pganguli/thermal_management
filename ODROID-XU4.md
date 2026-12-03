# Running on an Odroid XU4 (Debian 11 "bullseye", headless)

The code was written for a Jetson Nano. On this branch it also supports the Odroid XU4
through board profiles in `holosched/board.py`. The board is detected from
`/proc/device-tree/model`, and the defaults for cores, temperature sensors, clock and trip
points follow from that. This guide covers setting up the XU4, checking it, and
recalibrating the experiment's temperature settings, which were tuned on the Nano and
**will not fit the XU4 unchanged** (see [Calibrate](#4-calibrate-the-temperature-settings)).

## How the XU4 differs from the Jetson Nano

|                    | Jetson Nano                    | Odroid XU4 (Exynos 5422)                                         |
|--------------------|--------------------------------|------------------------------------------------------------------|
| CPU                | 4 x Cortex-A57, 64-bit         | 4 x Cortex-A15 (cpu4-7, max 1.8 GHz) + 4 x Cortex-A7 (cpu0-3, max 1.3 GHz), **32-bit (armhf)** |
| Worker cores       | 0-3                            | **4-7** (the A15 "big" cluster); each cluster shares one clock    |
| Temperature        | zone `CPU-therm`               | **hottest of** zones `cpu0-thermal` .. `cpu3-thermal` (one sensor per A15 core) |
| Clock read from    | cpu0                           | cpu4 (A15 cluster)                                               |
| Stock trip points  | -                              | passive 70 C and 85 C, fan (active) 50/60/70 C, critical 120 C   |
| Cooling            | heatsink                       | heatsink **and a fan**, driven by the active trips               |
| `--prepare-platform` | `nvpmodel -m 0`, `jetson_clocks` | neither (they do not exist); governor, clock limits and trips only |
| Python / PyTorch   | 3.6 / NVIDIA wheel             | 3.9 / Debian's `python3-torch` 1.7.1 (no official armhf wheels)  |

The XU4 profile raises the passive trips to at least **95 C** for clock-locked schemes, where
the Nano used 80 C. The XU4's stock 85 C trip is above 80 C, so lifting to 80 would have
*lowered* it. Trips are never lowered when lifting, and the 120 C critical trip and the fan's
active trips are never touched. Override with `--lifted-trip`.

## 1. Install system packages

```bash
sudo apt update
sudo apt install -y git git-lfs tmux build-essential python3-dev python3-venv python3-pip \
    python3-numpy python3-pil python3-scipy python3-skimage python3-opencv python3-tqdm \
    python3-torch python3-torchvision libtorch-dev pybind11-dev
```

PyTorch publishes no wheels for 32-bit ARM, and building it on the XU4 takes many hours.
Debian bullseye packages 1.7.1 (CPU-only) for armhf, and DPRC was developed on 1.6, so use
Debian's. That is also why everything below runs in a venv with `--system-site-packages`
and pip's `--no-deps`/`--no-build-isolation`: otherwise pip tries to fetch torch from PyPI
and fails.

The XU4 has 2 GB of RAM, and the run starts four worker processes that each load the
model. Add swap before the first run so an out-of-memory kill doesn't end it silently.
Use **zram**, a swap device held compressed in RAM, so nothing is ever written to the
SD card or eMMC. (zswap would not avoid that: it only compresses pages on their way
to an ordinary swap device and writes the overflow there.)

```bash
# 1. zram swap device
sudo apt install -y zram-tools
printf 'ALGO=lz4\nPERCENT=50\nPRIORITY=100\n' | sudo tee /etc/default/zramswap
sudo systemctl restart zramswap

# 2. swap tuning for zram (kernels >= 5.8 accept swappiness up to 200; older ones only 100)
if [ "$(printf '%s\n' 5.8 "$(uname -r)" | sort -V | head -1)" = 5.8 ]; then S=180; else S=100; fi
printf 'vm.swappiness = %s\nvm.page-cluster = 0\n' "$S" | sudo tee /etc/sysctl.d/99-zram.conf
sudo sysctl --system > /dev/null

# 3. check
swapon --show                               # expect only /dev/zram0
sysctl vm.swappiness vm.page-cluster
```

- **`PERCENT=50`:** the zram device is half of RAM, measured before compression. lz4 is the
  fastest algorithm, while `zstd` compresses better at more CPU cost. Most of what fills
  memory here is model weights, which compress poorly, so expect less headroom than the
  nominal size, and watch `free -m` during the smoke test.
- **`vm.swappiness`:** Debian's default of 60 assumes swap goes to a slow disk. Swapping
  to zram costs only CPU time to compress, while dropped file cache has to be re-read from
  the SD card or eMMC. A high value (180, or 100 on kernels before 5.8) makes the kernel
  compress idle memory first.
- **`vm.page-cluster = 0`:** the kernel's default reads 8 pages ahead on every swap-in,
  which helps on a disk but on zram just decompresses pages nobody asked for.
- **Existing flash swap:** if `swapon --show` also lists a swap file or partition (some
  images create one on the SD card or eMMC), switch it off now with `sudo swapoff <path>`
  and permanently by removing its line from `/etc/fstab`.

Swappiness only decides *what* the kernel reclaims once memory runs short. It doesn't
make swapping happen earlier. Ideally, a measured run never swaps: compression runs on
whatever core needs the memory, which can be a worker core, and that adds noise to job
times. Check with `vmstat 1` (columns `si`/`so`) during a run. A run that swapped is not
comparable with one that didn't, so if runs swap, reduce memory use rather than relying on zram. Each of the four workers
holds its own copy of the model whatever `--jobs` is, so the main remaining lever is the
reconstruction size (`--height`/`--width`).

## 2. Install the code

The trained weights (`DPRC/pretrain_networks/model_{r,g,b}.pth`, about 30 MB each) are
stored with Git LFS, so set up git-lfs before cloning:

```bash
git lfs install            # once per user; makes clone/pull fetch LFS files
git clone -b odroid-xu4 https://github.com/pganguli/thermal_management.git
cd thermal_management
ls -l DPRC/pretrain_networks/   # three ~30 MB files; ~130-byte files mean run `git lfs pull`
python3 -m venv --system-site-packages .venv
. .venv/bin/activate

pip install --no-deps --no-build-isolation -e .
# DPRC's modified CompressAI (compiles a small C++ extension; takes a few minutes)
pip install --no-deps --no-build-isolation ./DPRC/external_libraries/compressai
pip install --no-deps pytorch-msssim==0.2.0
pip install autograd
```

Check that everything imports, including the compiled extension:

```bash
python - <<'EOF'
import torch, torchvision, cv2, scipy, skimage, compressai
from compressai import ans
from holosched import paths, dprc
import networks, reconstruction  # DPRC, from DPRC/codes
print("torch", torch.__version__, "- all imports OK")
EOF
```

None of these steps has been run on an XU4 yet. The step most likely to need adjusting is
the CompressAI build against Debian's torch headers (from `libtorch-dev`). If it fails,
keep the compiler output.

## 3. Check the board

```bash
cat /proc/device-tree/model; echo        # should contain "Odroid XU4" (or "ODROID-XU4")
for z in /sys/class/thermal/thermal_zone*; do
    echo "$z  $(cat $z/type)  $(( $(cat $z/temp) / 1000 )) C"
done                                     # expect cpu0-thermal .. cpu3-thermal and gpu-thermal
grep . /sys/devices/system/cpu/cpu{0,4}/cpufreq/{scaling_governor,cpuinfo_max_freq}
```

If the model string isn't recognised, pass `--board odroid-xu4`. If the zones have other
names (some vendor kernels differ), pass them with
`--thermal-path /sys/class/thermal/thermal_zoneN/temp ...`. When several are given, the
hottest is used.

**Writable trip points.** `--prepare-platform` changes the passive trip points, which
needs a kernel built with `CONFIG_THERMAL_WRITABLE_TRIPS`:

```bash
grep WRITABLE_TRIPS /boot/config-$(uname -r)
ls -l /sys/class/thermal/thermal_zone0/trip_point_*_temp    # writable ones are -rw-
```

After writing each trip point, the code reads it back and prints a warning if the value
didn't take. Without writable trips, the clock-locked schemes will still be throttled by
the kernel at 70 C and 85 C, so the comparison is not valid.

**Smoke test** (8 jobs, no start window, results to /tmp). Watch `free -m` in a second
tmux pane:

```bash
sudo -v
holosched --scheme concurrent --prepare-platform --jobs 8 --skip-start-window --out-dir /tmp/smoke
```

The first lines should read `Board: odroid-xu4, cores [4, 5, 6, 7], temperature from [...]`
and show a `performance` governor and a max clock of 1800 MHz.

## 4. Calibrate the temperature settings

Every temperature in the experiment was chosen for the Nano, which idled around 39 C.
With its fan, the XU4 idles and runs considerably hotter. Left unchanged, the start
window would never be reached: the run would wait and then give up after
`--start-timeout`. The adaptive schemes would also trip on every tick.

| Setting | Where | Nano value |
|---|---|---|
| Start window | `--start-temp`, `--start-tol` | 39 +/- 1 C |
| Residency threshold | `--residency-threshold` | 45 C |
| dvfs passive trip | `--dvfs-limit` | 45 C |
| Threshold Dwell arms (`theta_hi`, `theta_lo`) | `DEFAULT_ANCHOR`, `DEFAULT_HALF_WIDTH`, `DEFAULT_BOUNDS` in `holosched/schemes/threshold_dwell.py` | centre 44.5 / 42.0, `theta_hi` in 44-48, `theta_lo` in 37-43 |
| Predictive Headroom arms (`theta_trip`) and recovery | the same constants and `DEFAULT_THETA_LO` in `holosched/schemes/predictive_headroom.py` | centre 44.8, `theta_trip` in 42-47.5, recover at 41.5 |

To measure the XU4's range, run the hottest and coolest schemes long enough to reach
steady state, without the start window:

```bash
holosched --scheme concurrent --prepare-platform --jobs 512 --skip-start-window --out-dir calib
holosched --scheme sequential --prepare-platform --jobs 256 --skip-start-window --out-dir calib
```

Read `temp_c` over time in each run's `thermal.csv`, and the idle temperature after a few
minutes of rest. Then choose:
- **Start temperature:** a little above idle, so the board can reach it from both sides.
  The code cools by waiting and warms up by spinning one worker core.
- **Thresholds:** between the sequential and concurrent steady states, so that
  consolidating actually changes the temperature.
- **Arm bounds:** keep the gap between `theta_hi` and `theta_lo` that the Nano bounds
  guarantee (at least 1 C).

Record the values you settle on. Changing the scheme constants changes the code, so
commit them on this branch.

**dvfs on the XU4.** For the dvfs scheme, `--prepare-platform` sets *both* passive trips
to `--dvfs-limit`. On the XU4, the stock 70 C trip lowers the clock cap by at most two
steps, while the 85 C trip throttles hard (down towards the bottom of the frequency table). At the same temperature, the kernel
throttles hard at the limit, which is the "OS keeps it at the limit" baseline the scheme
represents.

## 5. Run the experiments

Run in tmux so a dropped SSH session doesn't kill the run, and refresh sudo first, since
`--prepare-platform` uses it at the start of each run:

```bash
tmux new -s runs
. .venv/bin/activate
sudo -v
holosched --scheme threshold_dwell --prepare-platform --start-temp <calibrated> ...
```

Settings changed by `--prepare-platform` (governor, clock limits, trip points) last until
reboot, and each run sets them for its own scheme. Reboot to return to stock.

## Things to decide (methodology)

- **The fan.** The fan follows the active trips at 50, 60 and 70 C, so it is a second
  cooling controller running alongside every scheme. `--prepare-platform` leaves it alone,
  so it behaves the same way in all schemes. Decide whether that's what you want (it is
  part of the stock XU4) or whether to run with the fan unplugged and a passive heatsink.
  Either way, report it.
- **Where the controller runs.** On the Nano, the controller (scheduler, thermal logger,
  result collector) shared the four cores with the workers. On the XU4, it can be kept off
  the measured cluster by starting it on the LITTLE cores:

  ```bash
  taskset -c 0-3 holosched --scheme ... --prepare-platform
  ```

  The workers still move themselves to cores 4-7 at startup, and the warm-up spin moves
  itself to core 4. This gives a cleaner measurement, but it isn't the setup used on the
  Nano, so use it for all XU4 runs or for none.
- **The LITTLE cluster's clock.** Clock-locked schemes set every core, the A7s included,
  to `performance` at maximum clock. The A7s sit idle unless you use `taskset`, but they
  share the SoC's heat.
