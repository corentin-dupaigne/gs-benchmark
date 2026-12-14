# `make train` — problem reports

Run started 2026-12-09 23:12 with:

- `METHODS="gaussian-splatting gsplat mip-splatting 3dgs-mcmc scaffold-gs 2d-gaussian-splatting pgsr gaussian-opacity-fields instant-ngp nerfacto colmap"`
- `SCENES=` (all prepared: `delivery_area`, `office`, `terrains`)
- `BACKEND=conda`
- GPU: RTX 3070 (8 GB), WSL2

Each problem below follows the same layout: **what happened**, **cause**, **fix**.

## Problem 1 — `ModuleNotFoundError: No module named 'torch'` on every job

**What happened.** The first job (`gaussian-splatting / delivery_area`) failed a few seconds after
`Backend worker started`. The traceback came from inside the method's conda environment
(`nerfbaselines/methods/gaussian_splatting.py`, line `import torch`), but the stdlib frames pointed at
`/home/corentin/miniforge3/lib/python3.14`. That was the wrong interpreter: the gaussian-splatting env is
Python 3.9. The following jobs began failing the same way, so I stopped the run.

**Cause.** The conda env was fine: torch 2.0.1 was installed, and activating it from a normal shell gave the
right `python`. The problem was the interaction between `uv run` and `conda activate`:

1. `make train` runs `uv run gsbench train`, and `uv run` puts `.venv/bin` at the **front** of `PATH`.
2. nerfbaselines' conda backend starts the worker through `<env>/.activate.sh`, which runs
   `conda activate <env>` and then the **bare command `python`** (`backends/_conda.py`, `python_path="python"`).
3. Because `base` was already active, `conda activate` swaps the env's `bin` **into base's old place** in
   `PATH`. That place is *behind* `.venv/bin`.
4. So `python` resolved to `.venv/bin/python`, the project's Python 3.14 (linked to Miniforge's), which has no torch.

I reproduced it with `uv run bash -c '<env>/.activate.sh which python'`, which printed `.venv/bin/python`.

**Fix.** In `src/gsbench/train.py`, `run()` now starts `nerfbaselines train` with
`environment_without_venv()`: the current environment, minus the project's `.venv/bin` in `PATH` and minus
`VIRTUAL_ENV`. This is safe because the code already calls nerfbaselines by its absolute path in `.venv`.
The web UI calls the same function, so it gets the fix too. To check it, I launched the env's
`.activate.sh python` under `uv run` with the new environment. It printed the env's Python 3.9,
`torch 2.0.1`, `cuda True`.

## Problem 2 — training slows down ~10× once the GPU's memory is full (fixed)

**What happened.** After fix 1, `gaussian-splatting / delivery_area` started at about 18 it/s, an ETA of about 28 min for
30,000 steps. It got steadily slower: 10 it/s at step 3k, 8 it/s at 6k, and from step ~8,900 it swung between
**1.5 and 7 it/s**, with ETAs of up to 3.5 h. Nothing crashed.

**Cause.** GPU memory. `nvidia-smi` showed **7.7 GB used out of 8.2 GB**, and about **2.8 GB of that was already taken
before training started** (Windows desktop and apps; under WSL2 the GPU is shared with Windows). Gaussian
splatting adds Gaussians ("densification") until step 15,000, so memory grows during the first half of
training. On WSL2, when VRAM is full the Windows NVIDIA driver does not raise "CUDA out of memory". It quietly moves
memory to shared system RAM ("sysmem fallback"), which is many times slower. The drop to 1.5 it/s at step ~8,900
matches the moment VRAM filled up.

**Fix.** The user chose to free the Windows side of the GPU instead of changing benchmark settings.

1. Listed the Windows processes using the GPU from WSL with `/mnt/c/Windows/System32/nvidia-smi.exe`.
2. With the user's choice, closed NVIDIA Broadcast, Steam, Zen Browser, Edge, NVIDIA Overlay and Zed via
   `taskkill.exe`. I tried a normal close first; Steam, Zen, Edge and NVIDIA Overlay ignored it and were force-closed.
3. Stopped the run, measured the GPU idle: **436 MiB used, down from 2,797 MiB**, so ~2.4 GB freed.
4. Restarted `make train`. The first job lost its 40 minutes of progress (step 12,000).

Result so far, at the same step of the same job:

| step | run before fix | run after fix |
|---|---|---|
| 6,000 | ~7:56 | 7:55 |
| 8,000 | ~12:25 | 12:09 |
| 10,000 | ~22:45 (1.5–3 it/s) | 16:33 (7.3 it/s) |

VRAM now peaks around 7.0 GB with headroom left, and the GPU stays 95–99 % busy. Up to step ~8,000 both
runs match: that early slowdown is the normal growth in Gaussian count, not memory. Windows power settings
were already "never sleep / never hibernate", so nothing changed there.

**To keep in mind:** reopening GPU-heavy Windows apps during training brings the problem back.

**Side note: my own mistake.** Twice I stopped processes with `pkill -f`/`pgrep -f` on a pattern that also
appeared in my own shell's command line, so the command killed itself (exit 144). No harm done, but from now on I
stop processes by PID.

## Problem 3 — `delivery_area` needs more than 8 GB on its own (fixed: factor 6)

**What happened.** After fix 2, `gaussian-splatting / delivery_area` ran well through step 10,000 (16:33,
7.3 it/s), then collapsed: step 10,834 at 32:07, at **11 seconds per step**. The ETA would have been ~58 h.

**Cause.** Same sysmem-fallback mechanism as problem 2, but this time with no Windows app to blame. VRAM was
7.6 GB, all of it training, with the GPU "100 % busy" at only 74 W: it was waiting on system RAM, not
computing. The NVIDIA app had relaunched its Overlay, but that uses very little. delivery_area is the largest scene (44
images at 1552×1034), and around step 10k, densification has produced more Gaussians than fit in 8 GB.
Freeing Windows' VRAM pushed the limit back from step ~9k to ~10.5k; it cannot move it further.

**What I did.**
- Stopped the run by PID (idle VRAM 169 MiB).
- I planned to set `DOWNSCALE_FACTOR=6` (1035×689, 2.25× fewer pixels, the same for every method and scene)
  and re-run `make prepare` from the inbox archives. Claude Code's permission check **blocked** this, because
  it deletes and rebuilds `dataset/` and changes the benchmark's resolution. I did not work around that block:
  `.env` and `dataset/` are unchanged.
- So the GPU isn't idle meanwhile, I restarted training on the smallest scene only:
  `SCENES=office make train` (26 images; all 11 methods, same settings). It is watched for the same slowdown.

**Options for the user.**
- `DOWNSCALE_FACTOR=6` (or 8) for every scene, then `make prepare` and a full re-run. This is the fairest option,
  since all methods see the same data. Recommended.
- A separate dataset at lower resolution only for large scenes, e.g. `DATASET_DIR=dataset-x6`. This keeps
  the current one but mixes resolutions across scenes.
- Lower the Gaussian count with method options (e.g. a higher densification threshold). This changes each
  method's own settings, which is worse for a benchmark.

## Problem 4 — the night's training was killed by Windows Update, then the PC lost power

**What happened.** The `SCENES=office` run finished `gaussian-splatting / office` at **01:10** (PSNR 17.90, SSIM
0.831, LPIPS 0.358; results in `outputs/gaussian-splatting/office/`). At 01:10 it started `gsplat / office`,
whose conda environment had never been installed, so nerfbaselines began installing it. Everything then stopped:
training, WSL and this Claude Code session. In the morning the PC was off.

**Cause.** The Windows System event log shows two separate events:

| time | event | meaning |
|---|---|---|
| 01:29:04 | 1074, `MoUsoCoreWorker.exe` (SYSTEM): "Service pack (Planned)", restart | **Windows Update forced a restart** |
| 01:32:43 | 1074, `TrustedInstaller.exe`: "Upgrade (Planned)", restart | a second restart to finish installing the update |
| 01:33 – 08:13 | nothing logged | PC up but idle: nothing restarts WSL, training or Claude after a reboot |
| 08:13:28 | 41 Kernel-Power + 6008 "previous shutdown was unexpected", bugcheck code 0 | **power cut or power button held**, not a crash (no BSOD) |

The "never sleep / never hibernate" power settings don't stop Windows Update restarts. The 01:29 restart is what
killed the run. The 08:13 power loss happened later, while nothing was running, so it cost nothing.

**Side effects.**
- The `gsplat` conda env install was interrupted. `~/.cache/nerfbaselines/conda-envs/gsplat/` holds a partial env
  with no `.ack.txt` and a leftover `gsplat.lock`. Both have to be removed before `gsplat` is trained again.
- The training logs in the session scratchpad (`/tmp/...`) were wiped by the reboot. From now on, logs go to
  `outputs/logs/` so they survive a reboot.

**Fix / prevention.** Pause Windows Update (Settings → Windows Update → Pause updates) or set Active hours to cover the
night before long runs. Then restart the office run for the 10 methods not yet done.

## Resolution of problem 3 and restart (2026-12-10, 08:48)

**Decision (user).** `DOWNSCALE_FACTOR=6` for every scene, chosen after comparing it with renting a 24 GB
NVIDIA GPU in the cloud. A Mac was ruled out: every Gaussian splatting method here needs CUDA. One pixel then covers,
at median depth (far parts in brackets): office 4.0 mm (5.6), terrains 2.6 mm (8.8), delivery_area 12 mm (26).
So the later ETH3D geometry comparison will be resolution-limited only at the 1–2 cm tolerances on delivery_area.
Report 2, 5 and 10 cm and state that limit. The results are comparable between methods, not with the official ETH3D
leaderboard (full resolution).

**What I did.**
1. `.env`: `DOWNSCALE_FACTOR=6`.
2. `make prepare` (1 min 55 s), which rebuilt the 3 scenes from the full-resolution archives in the inbox: images are now
   ~1036×690, with the same train/test splits (office 22/4, delivery_area 38/6, terrains 36/6).
3. Removed the broken `gsplat` conda env (710 MB, no `.ack.txt`, stale `gsplat.lock`; see problem 4). The 4 other
   envs were checked and are complete.
4. Moved the old factor-4 outputs (including the finished `gaussian-splatting/office`) to `outputs-factor4/` and added it to
   `.gitignore`. They were kept, not deleted, so they can't mix with the new factor-6 results.
5. Restarted the full `make train` (11 methods × 3 scenes) **detached from the Claude session** (`setsid nohup`), with its log
   at `outputs/train-logs/make-train-20261210-0848.log`, which survives a reboot. It is not in `outputs/logs/`, because
   `make clean-logs` deletes the logs there.

## Problem 5 — `gsplat` failed on all 3 scenes: corrupted conda package cache

**What happened.** After the 3 `gaussian-splatting` jobs (delivery_area PSNR 21.05 / SSIM 0.821 / LPIPS 0.272, office
17.87 / 0.807 / 0.371, terrains 23.32 / 0.855 / 0.256), the 3 `gsplat` jobs failed within seconds during the env install:
`conda install cuda-toolkit -c nvidia/label/cuda-11.8.0` → `json.decoder.JSONDecodeError: Expecting value: line 1 column 1`
in `conda/gateways/disk/read.py: read_paths_json`.

**Cause.** Two packages in conda's shared cache (`~/miniforge3/pkgs`) had an **empty `info/paths.json`**:
`cuda-nvrtc-11.8.89-0` and `libcurand-dev-10.3.0.86-0`. They were unpacked at 01:13 on 12-10 during the first `gsplat`
install, which the Windows Update restart (problem 4) cut off. Conda trusts an unpacked package that is already in its
cache, so it kept tripping on the truncated files. Deleting the half-installed env (as I did in problem 4) was not enough:
the damage was in the shared cache.

**Fix.** Removed the partial `gsplat` and `mip-splatting` envs (no `.ack.txt`) and ran `conda clean --all -y`, which clears
downloaded archives and unpacked packages no env uses, including the two corrupted ones. The 4 complete envs are
untouched (conda envs use hard links, so they don't depend on the cache). I also cleared the pip cache. That freed 17 GB
inside WSL.

## Problem 6 — the WSL VM died at 10:14:47 on 12-10: the Windows C: drive is full

**What happened.** The `mip-splatting` env install stopped at `Executing transaction` and the log was never written again.
My Claude session died at the same moment. The PC itself kept running until the user restarted it on 12-11 at 18:22.
Nothing trained from 12-10 10:15 to 12-11 18:22 (~32 h).

**Cause.**
- `journalctl --list-boots` shows the WSL VM's boot ending abruptly at **10:14:47**, with no shutdown messages.
- `df /mnt/c`: **C: is 100 % full (4.5 GB free out of 894 GB)**. At 10:24 Windows logged error `0x80070070`
  (ERROR_DISK_FULL) and was deleting shadow copies to make room.
- WSL's disk is a file on C: (`AppData/Local/wsl/{…}/ext4.vhdx`, **237.5 GB**) that grows as Linux writes. Linux still
  "sees" 757 GB free, but once C: is full the file can't grow, and WSL dies.
- Inside WSL, **141 GB are nerfbaselines Docker images** (`gaussian-splatting-2d`, `gaussian-opacity-fields`, `3dgs-mcmc`
  ~38–39 GB each, `colmap` 26 GB), left from when the backend was `docker`. Nothing uses them now (`BACKEND=conda`,
  0 containers).

**Fix (partial; the rest needs the user).** Cleaned the conda and pip caches (problem 5): 17 GB freed. The remaining 7
envs plus results need ~80–90 GB, so it isn't enough. Options: delete the unused Docker images (141 GB; they can be
downloaded again), and/or free space on C: on the Windows side.

**Update (12-11).** With the user's go-ahead, I deleted the 4 Docker images: WSL now uses **68 GB** (down from 218).
But **C: got nothing back (3.9 GB free)**: the `ext4.vhdx` is **not sparse**, so it stays at 237.5 GB even when Linux
frees space. Linux can partly reuse the freed blocks, but nothing guarantees new writes land there rather than growing
the file. With C: this full, restarting is a gamble. The vhdx must be compacted first (`fstrim` in WSL, then
`wsl --shutdown` and `diskpart compact vdisk`, plus `wsl --manage Ubuntu-22.04 --set-sparse true` so later deletions
give space back to Windows automatically). Expected result: vhdx ~70 GB, C: ~165 GB free.

**Resolution (12-11, 18:40).** The user compacted the vhdx (`fstrim` as root via `wsl -u root`, `wsl --shutdown`,
`diskpart compact vdisk`): **vhdx 237.5 → 76.1 GB, C: 3.9 → 158 GB free**. The remaining run needs ~80–90 GB, which leaves ~70 GB of margin.
`fsutil` still reports the vhdx as not sparse, so later deletions in WSL won't free C: on their own.
A 4 TB hard disk was considered for WSL but not used: conda installs write tens of thousands of small files and would
be much slower on a hard disk than on the SSD. Empty output folders from the failed `gsplat` / `mip-splatting` attempts were
removed. Restarted the 30 remaining jobs (all methods except `gaussian-splatting`), detached, with the log at
`outputs/train-logs/make-train-20261211-1840.log`. A watcher on C: free space now warns below 40 GB and
alerts below 20 GB.

## Note — `2d-gaussian-splatting / delivery_area` filled the GPU at the end (minor, no action)

Near the end of training the GPU reached 7.96 / 8.2 GB, and the job slowed from ~11 it/s (3 min per 2,000 steps) to
~9 it/s (3 min 35 s). Total ≈ 45 min instead of ≈ 40; results are fine (PSNR 19.94 / SSIM 0.816 / LPIPS 0.289).
My watcher missed it because it only caught slowdowns shown as seconds per step ("s/it"). It now computes the average
speed over each 500 steps and alerts below 5 it/s. Tested on this job's log: the slowest stretch averaged 7.8 it/s,
with no false alerts at the evaluation pauses every 2,000 steps.
**To keep in mind:** PGSR and GOF use more memory than 2DGS, so `delivery_area` may be the tight spot for them.

## Problem 7 — Windows Update restarted the PC again at 01:29 (12-12)

**What happened.** The run stopped during `2d-gaussian-splatting / terrains` (≈60 %, started at 01:10). The log stops
at 01:29:11 and the WSL VM's boot ends at 01:28:23. The PC came back up at 01:29:42, but nothing restarts WSL, the
training or Claude after a reboot, so nothing ran from 01:29 to 09:33 (~8 h). 16 of 33 jobs were done by then.

**Cause.** The same as problem 4: event 1074 at 01:29:08, `MoUsoCoreWorker.exe` (SYSTEM), "Service pack (Planned)",
restart. The registry shows **Active hours = 7:00 → 1:00** and **no pause** (`PauseUpdatesExpiryTime` empty). So
from 1:00 onwards Windows treats the PC as unused and restarts it to install updates. That explains why both nights it
happened at 01:29. My WSL session has no administrator rights, so it cannot change these settings.

**Fix.** Removed the partial `outputs/2d-gaussian-splatting/terrains` (tensorboard only, no results). Restarted the 16
remaining jobs, detached: `2d-gaussian-splatting / terrains`, then `pgsr`, `gaussian-opacity-fields`, `instant-ngp`,
`nerfacto`, `colmap` × 3 scenes. Log: `outputs/train-logs/make-train-20261212-0934.log`.
**Prevention (user, Windows side):** Settings → Windows Update → **Pause updates** (1 week or more) before any night
run. Changing active hours is not enough, since they can't cover all 24 hours.

## Note — disk space for the end of the run (12-12, ~11:00)

The `outputs/` folder had reached 27 GB (17 jobs). Each job also writes `output.zip`, a packaged copy of the model
(≈ 2.4 GB for 3DGS-type methods; 13.4 GB in total). The estimate for the rest (3 env installs ≈ 50–60 GB + results ≈ 20–25 GB)
roughly matched the 79.6 GB free on C:, with no margin. The user preferred not to delete or change anything in the benchmark
(the `--disable-output-artifact` option of nerfbaselines was not used) and freed space on the Windows side instead,
by uninstalling Fortnite and Steep: **C: 79.6 → 150.9 GB free**. PGSR's first result is 0.9 GB, under the estimate.
Expected margin at the end of the run: ~65–75 GB.

## Problem 8 — `gaussian-opacity-fields` doesn't fit in 8 GB (resolved: GOF not run)

**What happened.** The GOF env installed fine (12-12, ~12:05). Training then started at ~6 it/s, dropped to 3 it/s by
step 1,500, and to **~1.1 it/s by step 1,800 (1.6 s/it)**. tqdm's ETA was 12 h+, and it would have got worse, since GOF
keeps densifying until step 15,000.

**Cause.** The same mechanism as problems 2 and 3, now confirmed directly on the Windows side with the performance
counter `\GPU Adapter Memory(*)\Shared Usage`: dedicated memory 8.0 / 8.2 GB, **1.38 GB spilled into shared system RAM**,
power only ~95 W (the GPU is waiting on memory). GOF is the heaviest method in the list. At step 1,500 it already used
7.1 GB, where PGSR peaked at ~5.9 GB for the whole job. delivery_area is the largest scene (38 training images).

**What I did (no benchmark change, nothing deleted).**
- Stopped the run by PID / process group (chain shell 1373 first, so it couldn't start the next job).
- Moved the partial output (tensorboard only, no results) to `outputs-partial/gaussian-opacity-fields/delivery_area-20261212`
  and added `/outputs-partial` to `.gitignore`.
- Restarted the other jobs: `gaussian-opacity-fields` on `office` and `terrains`, then `instant-ngp`, `nerfacto`,
  `colmap` × 3 scenes. Log: `outputs/train-logs/make-train-20261212-1216.log`.
- New watcher on the Windows side, which alerts when the GPU spills into system RAM (0.5 GB, 1 GB). It's more direct than the speed check.
  The slow-speed alert is now 2 it/s, because GOF's normal pace is ~3–6 it/s.

**Options for GOF / delivery_area (user's call; each changes either cost or comparability).**
1. Let it run on this PC, slowly (likely 10–20 h). Same settings as the other methods, so fully comparable.
2. Train that one job on a rented 16–24 GB NVIDIA GPU, with the same data and settings. Fully comparable; small cost.
3. Lower GOF's Gaussian count for this scene (`--set` densification options). Faster, but no longer the same method
   settings as the other scenes, which has to be stated in the results.
4. Leave GOF / delivery_area out of the table and say so.

**Update (12-12, 12:35): GOF also overflows on `office`, because the GPU apps came back.** `gaussian-opacity-fields / office`
(the smallest scene) ran at 11.7 it/s, then dropped to **1.2 it/s from step 2,000** (1.89 GB spilled into system RAM).
NVIDIA Broadcast, Discord, Spotify, Teams, Edge and Steam were running again on Windows (Steam was reopened to
uninstall Steep), and they take part of the 8 GB that GOF needs. I asked the user whether to close them. Meanwhile,
so the GPU isn't stuck: I stopped GOF / office (at step ~2,700, ≈ 18 min lost), moved its partial folder to
`outputs-partial/gaussian-opacity-fields/office-20261212`, and started the lighter methods first: `instant-ngp`, `nerfacto`,
`colmap` × 3 scenes (log `outputs/train-logs/make-train-20261212-1235.log`). **The 3 GOF jobs are left for last.**

**Decision (user, 12-12): option 1.** GOF runs last, on this PC, with the same settings as every other job. A detached
script (`outputs/train-logs/queue-gof.sh`, PID 25278) waits for the current run (`instant-ngp`, `nerfacto`, `colmap`) to end,
then trains `gaussian-opacity-fields` on `office` and `terrains`, and finally on `delivery_area`, expected to be slow (~10–20 h)
because the GPU spills into system RAM. Log: `outputs/train-logs/make-train-<date>-gof.log`. The user gave a standing
permission to close GPU-heavy Windows apps without asking; they were closed again at ~13:15.

**Update (12-12, ~18:42): GOF office spills even on a clean GPU.** Before GOF started, I closed NVIDIA Overlay
and Phone Link. The Windows side then held only ~0.4 GB of VRAM (`dwm` 351 MB, WindowsTerminal 42 MB). Even so,
`gaussian-opacity-fields / office` used **7.9 GB dedicated + 1.18 GB spilled** into system RAM by step ~2,400, and slowed
to **~1.5 it/s** (tqdm estimate: ~5 h for this scene). The cause is the method itself, not other apps: GOF already needs
about 9 GB here, and its densification keeps adding Gaussians until step 15,000. I considered PyTorch's
`expandable_segments` allocator option to cut fragmentation, but GOF's env has torch 2.0.1 and the option only exists
from 2.1. Even if it worked, it would not offset the growth. **Decision:** leave GOF running slowly, with the same
settings as every other method. That's what you chose for GOF / delivery_area, and changing GOF's densification
parameters would make its results not comparable. Expect GOF office + terrains + delivery_area to take well over a day in
total. The run continues by itself; only an error or a stall would need action.

**Update 2 (12-12, ~18:50): GOF slowdown is much worse than estimated.** By step 2,687,
`gaussian-opacity-fields / office` was spilling **6.9 GB** into system RAM, on top of 7.9 GB dedicated VRAM, so it needs
~15 GB in total. Speed fell to **1.94 s/step** (tqdm estimate: 14.7 h for office alone). The tensorboard step times show
a steady climb as densification adds Gaussians: 90 ms/step at step 1,000, 277 ms at 2,000, 1.44 s at 2,500, 1.59 s at 2,600.
Densification continues until step 15,000, so it will get slower still, and the job may end with a CUDA out-of-memory
error once Windows' shared-memory limit is reached. delivery_area is a bigger scene and will be worse. At this rate, the 3
GOF jobs would take several days, not the 10–20 h estimated before. The job is left running, nothing has been changed, and
the choice of how to proceed is left to you.

**Decision and outcome (12-13, 19:55): GOF stopped and marked "not runnable on 8 GB VRAM".** You chose to stop GOF. By
the time I received your answer, GOF / office had been running for **25 h 21 min** and had reached only **step 7,368 of
30,000**, at **40.5 s/step** (tqdm estimate: 254 h left). Its spill into system RAM went up to ~6.9 GB. I stopped the
process group of the queued run (`queue-rest4.sh` → make → gsbench → nerfbaselines). GOF terrains and delivery_area were
never started. The partial output was moved, not deleted, to `outputs-partial/gaussian-opacity-fields/office-20261212-stopped`.
**For the benchmark:** GOF with its default settings, at factor 6, needs well over 8 GB of VRAM, even on the smallest
scene (~15 GB at step ~2,700, still growing). Run it later on an NVIDIA GPU with 16 GB or more (24 GB to be safe for
delivery_area), using the same settings, so its results stay comparable.

## Problem 9 — `nerfacto` env install fails: `No module named 'pkg_resources'`

**What happened.** (12-12, ~13:40) The 3 `nerfacto` jobs failed within minutes, during the env install:
`ERROR: Failed to build 'git+https://github.com/NVlabs/tiny-cuda-nn/#subdirectory=bindings/torch' when getting requirements
to build wheel` → `ModuleNotFoundError: No module named 'pkg_resources'`.

**Cause.** nerfacto (the nerfstudio env) compiles NVIDIA's `tiny-cuda-nn` PyTorch bindings from source. pip builds them in an
**isolated build environment**, into which it installs the **latest setuptools (84.x)**. Recent setuptools releases no
longer ship the `pkg_resources` module, but tiny-cuda-nn's `setup.py` still imports it. Nothing is wrong on this machine;
the method's install recipe just predates that setuptools change.

**Fix.** Force an older setuptools only for pip's build step, through a constraints file:
`outputs/train-logs/pip-constraints-setuptools.txt` = `setuptools<70` (checked: setuptools 69.5.1 still provides
`pkg_resources`), passed as `PIP_CONSTRAINT=…` to `make train` for nerfacto only. gsbench passes the environment through
to nerfbaselines and its install script, so the variable reaches pip. No code change. The current run is left to
finish (nerfacto fails fast, then `colmap` × 3). A detached script (`outputs/train-logs/queue-rest.sh`, replacing the
earlier GOF-only waiter) then removes the half-built nerfstudio env (no `.ack.txt`), re-runs `nerfacto` × 3 with the
constraint, and then runs GOF office, terrains and delivery_area last.

**Update (12-12, ~17:10): the first fix was not enough.** On the retry, `PIP_CONSTRAINT` did reach pip: the env's own
setuptools was pinned to 69.5.1. But `tiny-cuda-nn` failed again with the same error. Since **pip 25.3**, `--constraint`
/ `PIP_CONSTRAINT` **no longer applies to the isolated build environment**. Build dependencies have their own option,
`--build-constraint` / `PIP_BUILD_CONSTRAINT` (the env has pip 26.2). Checked on a probe package whose `setup.py` imports
`pkg_resources`: without the option it fails with the same `ModuleNotFoundError`. With `PIP_BUILD_CONSTRAINT` set, the build
runs with setuptools 69.5.1 and succeeds. The waiting script was replaced by `outputs/train-logs/queue-rest2.sh`. It waits
for the failed nerfacto attempts to finish, removes the partial env, and re-runs nerfacto with **both** variables. Then
it runs GOF office, terrains and delivery_area last, as before.

**Update 2 (12-12, ~17:18): second cause behind the first.** With `PIP_BUILD_CONSTRAINT`, the `pkg_resources` error
disappeared. The tiny-cuda-nn build then failed one step further: `ModuleNotFoundError: No module named 'torch'`.
nerfbaselines' nerfstudio recipe runs `pip install ninja git+…tiny-cuda-nn…` **without `--no-build-isolation`** (its own
k-planes recipe does pass it). tiny-cuda-nn's `setup.py` imports torch to compile its CUDA extension. torch is installed in
the env, but pip ≥ 25 builds such packages in an isolated environment that only gets the declared build requirements, and
torch isn't one of them. Older pip versions built these packages directly in the env, so the recipe used to work.
**Fix:** also set `PIP_NO_BUILD_ISOLATION=0`. pip's variable is inverted: `0`/`false` means "no isolation". I tested
both values on a probe package: `0` builds in the env, `1`/`true`/unset isolate. setuptools 69.5.1 (via `PIP_CONSTRAINT`)
and `wheel` are already in the env, so non-isolated builds have what they need. The waiting script is now
`outputs/train-logs/queue-rest3.sh`: same order as before (nerfacto × 3, then GOF office, terrains, delivery_area last).
Side effect to keep in mind: every source build in the nerfstudio env now uses the env's packages instead of an isolated
environment. Any further build failure will show up in the log and be handled the same way.

**Update 3 (12-12, ~17:19): my own mistake in update 2.** I kept `PIP_BUILD_CONSTRAINT` alongside
`PIP_NO_BUILD_ISOLATION=0`. pip rejects that combination at once:
`ERROR: --build-constraint cannot be used with --no-build-isolation`. I hadn't tested the two settings *together*,
only one at a time. Without isolation, a build constraint has no purpose: builds use the env's own setuptools, which
`PIP_CONSTRAINT` already pins to 69.5.1. I tested the final combination on the probe this time
(`PIP_CONSTRAINT` + `PIP_NO_BUILD_ISOLATION=0`): it builds with setuptools 69.5.1, and both `pkg_resources` and the env's
own packages import. The waiting script is now `outputs/train-logs/queue-rest4.sh`, with the same order as before.

**Result: fixed.** On the 4th attempt (`queue-rest4.sh`: `PIP_CONSTRAINT=setuptools<70` + `PIP_NO_BUILD_ISOLATION=0`),
`tinycudann` compiled (~10 min), nerfstudio 1.0.0 installed, and the env got its `.ack.txt`. `nerfacto / delivery_area`
reached step 10,000 after 6 min 52 s. pip also printed an `ERROR: pip's dependency resolver does not currently take into
account…` line. That line is a warning about version conflicts between already-installed packages, and it does not
stop the install. This problem cost about 1 h 40 min in total, from the first failure to a working env. Nothing was
changed in gsbench or nerfbaselines: only environment variables are passed to `make train`.

## Note — COLMAP results are mostly holes (method limitation, no action)

`colmap / delivery_area`: PSNR 9.57 / SSIM 0.283 / LPIPS 0.689. `colmap / office`: PSNR 6.97 / SSIM 0.039 / LPIPS 0.780.
Each job took ~40–110 min, most of it in `poisson_mesher` with COLMAP's default (fine) octree depth: ~70 min on
delivery_area. The rendered test views are largely **empty**: 30–73 % black pixels on delivery_area, **89–99 %** on office.
The office mesh has only 70 k vertices (delivery_area: 1.19 M). Likely cause: office is indoor, with large plain surfaces and only 22
training images. PatchMatch stereo matches texture between images, so it finds little there, and Poisson trims what it can't
support. Factor 6 also removes some fine texture. The runs had no errors, so this is the method's real behaviour with
these settings. **For the ETH3D geometry comparison:** colmap/office covers only a small part of the scene. The cause is
COLMAP's own limits (plain surfaces, few views), not a setup error.

## Problem 10 — `3dgs-mcmc` trained without its Gaussian cap; with it, it needs more than 8 GB (resolved: variant kept)

**What happened.** Found on 12-13 while looking at the saved `.ply` files, after the run was over. The 3dgs-mcmc models
contain only **3,461 Gaussians on `office`**, 18,553 on `terrains` and 31,978 on `delivery_area`. The other methods end with
0.3–2.7 M. No job failed, so nothing in the logs or the metrics pointed to it. 3dgs-mcmc was also the fastest Gaussian
method (~11 min per scene), and it had the best PSNR on every scene.

**Cause.** 3DGS-MCMC needs the maximum number of Gaussians as a parameter, `cap_max`. nerfbaselines sets it only through
presets for the datasets it knows (Mip-NeRF 360, Blender, …). On other scenes it keeps the method's default, `-1`. With
`-1`, the original code prints `Please specify the maximum number of Gaussians using --cap_max.` and continues.
Its growth step then computes `target_num = min(cap_max, 1.05 × current)`, which is `-1`, so **it never adds a Gaussian**.
The model only moves and re-uses the Gaussians it started with, which are the points of the COLMAP sparse point cloud.
That's not the method as published.

**Fix (re-run, nothing deleted).** Re-run 3dgs-mcmc on the 3 scenes with `--set cap_max=N`. N is the final Gaussian count
of `gaussian-splatting` on the same scene: 596,430 for `office`, 1,516,540 for `terrains` and 2,593,423 for `delivery_area`.
That's the rule used by the 3DGS-MCMC paper, and nerfbaselines' presets follow it. gsbench has no way to pass `--set`, so
the script `outputs/train-logs/rerun-3dgs-mcmc.sh` calls nerfbaselines directly. It uses the same command as gsbench
(`nerfbaselines train --method --data --output --backend conda`) plus `--set cap_max=N`, without the project venv on
PATH (see Problem 1). As requested, it starts 1 h after being scheduled (12-14, ~01:55). It first closes the GPU-heavy
Windows apps. It then moves the old results to `outputs-partial/3dgs-mcmc-cap_max-unset/`, where they are kept for
comparison, and trains `office`, `terrains`, then `delivery_area`. Log: `outputs/train-logs/rerun-3dgs-mcmc-<date>.log`.
With 0.6–2.6 M Gaussians, 3dgs-mcmc will need about as much VRAM as gaussian-splatting, which fit in 8 GB. The GPU
spill watcher will check it. [results.md](results.md) still shows the old 3dgs-mcmc numbers, and will be updated once
the re-run is done.

**Lesson.** A method's default settings are not always valid outside the datasets its presets cover. A quick check of
the model sizes after a run would have caught this on 12-10.

**Update (12-14, ~03:00): the re-run does not fit in 8 GB either; stopped, decision left to you.** At your request, the
start was pushed back to 02:41. A 5-minute test beforehand had confirmed that `--set cap_max` works: the Gaussian
count grew from 3,461 to 7,185 by step 2,000.
- **02:41, first start.** By step ~8,800 of `office`, 3dgs-mcmc filled the 8 GB and spilled **2.5 GB** into system RAM,
  and slowed to 2 it/s. It had only ~200k Gaussians then; gaussian-splatting fit 596k on the same scene.
- **02:47, second start** with `PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.6,max_split_size_mb:128`, in case
  the growth by 5 % every 100 steps was fragmenting PyTorch's cache. This changes only the allocator, not the training
  (torch 2.0.1 has no `expandable_segments`). It did not help: **2.1 GB spilled at step ~6,900 and 6.1 GB at step 8,000**,
  at 1.8 it/s and falling. The Gaussian count was still growing (~80k to 596k by step ~11,000), the same path as GOF in
  Problem 8. Office alone would have taken well over a night.
- **Cause:** the method's own memory use, not this setup. NerfBaselines measures 3DGS-MCMC at **28.9 GB** on
  Mip-NeRF 360, against 11.1 GB for gaussian-splatting. A likely mechanism, not verified: MCMC starts from few, large
  Gaussians and duplicates them, so each one covers many image tiles, and the rasterizer's buffers grow with the number
  of Gaussian × tile pairs.
- **Stopped at ~02:57** so the night is not lost: the queued COLMAP re-run (which keeps `fused.ply` for the geometry
  evaluation) started right after. The two partial `office` outputs are in `outputs-partial/3dgs-mcmc-office-20261214-*-spill`.
  The cap_max-unset results are still in `outputs-partial/3dgs-mcmc-cap_max-unset`, nothing was deleted.
  Scripts: `outputs/train-logs/rerun-3dgs-mcmc.sh`, `rerun-3dgs-mcmc-2.sh`.

**Open: your decision.** (1) Report 3dgs-mcmc as "not runnable on 8 GB VRAM with cap_max = gaussian-splatting's count",
like GOF, and keep the cap_max-unset numbers as a separately labelled variant. (2) Re-run it with a lower `cap_max` (a
fraction of gaussian-splatting's count), clearly flagged in the results. Until then, results.md still shows the
cap_max-unset numbers.

**Decision (user, 12-14): option 1.** 3dgs-mcmc is reported as not runnable on 8 GB with its intended `cap_max`, like
GOF. The 3 jobs of the first run are kept as a separately labelled variant, "3dgs-mcmc, no growth", outside the ranking.
[results.md](results.md) was updated accordingly. The ranked average table now starts with scaffold-gs, and the earlier
reading "3dgs-mcmc has the best PSNR on every scene" now applies to the variant only. If 3DGS-MCMC is needed as
published, run it on a GPU with ≥ 24 GB, with `cap_max` = gaussian-splatting's final count on each scene.

Results: see [results.md](results.md).
