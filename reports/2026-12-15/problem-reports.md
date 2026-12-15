# `gsbench geometry` and `gsbench evaluate` — problem reports

Goal: turn each trained method into a surface point cloud and score it with ETH3D's multi-view evaluation
tool against the laser scans of `office`, `terrains` and `delivery_area`.

Pipeline:

1. `gsbench geometry` renders a depth map for every training view, inside the method's own environment.
2. It checks those depths against the ETH3D COLMAP points seen in each view.
3. It fuses the depths into a surface the way 2DGS's scripts do: Open3D TSDF, then the mesh's largest parts.
   The mesh vertices are written to `surface.ply`. COLMAP keeps its own `fused.ply`.
4. `gsbench evaluate` runs ETH3D's tool in Docker on each `surface.ply`.

Settings:

- Machine: RTX 3070 (8 GB), WSL2, 31.9 GB of RAM on the PC.
- Images: `DOWNSCALE_FACTOR=6`.
- Code: branch `geometry-depth-maps`.

Each problem below follows the same layout: **what happened**, **cause**, **fix**.

## Problem 1 — The method wrappers return depth in different conventions, or none at all

**What happened.** To check the depths, I compared them with the Z depth of the ETH3D COLMAP points seen in
each image. Several methods were off by a constant factor or did not return any depth:

| method | rendered / true depth (mode) |
|---|---|
| nerfacto | 0.93 |
| gsplat | about 1/scale |
| gaussian-splatting, mip-splatting, scaffold-gs | no depth output |

**Cause.** NerfBaselines only standardises colour rendering. For depth, each wrapper has its own convention:

- **nerfacto** renders in a world rescaled by its dataparser (`dataparser_scale`). Its depth is the distance
  along the ray, not Z.
- **gsplat** trains in a normalised world (`parser.transform`).
- **pgsr** returns the distance to the plane, not the plane depth.
- **The original 3DGS rasterizer** (used by gaussian-splatting, mip-splatting and scaffold-gs) has no depth
  output.

**Fix.** `in_method_env.py` extends each wrapper inside the method's own environment:

- **nerfacto:** the depth is divided by the dataparser scale; gsbench converts its along-the-ray depth to Z.
- **gsplat:** the depth is divided by the scale of the transform.
- **pgsr:** the wrapper returns `plane_depth`.
- **3DGS family:** the rasterizer is patched to "paint" each Gaussian's centre depth, then divides by
  the painted opacity.
- **All methods:** pixels with accumulation below 0.5 are set to NaN.

After this, every depth renderer gives a mode within 2 % of 1 on `office`.

## Problem 2 — The depth check rejected good renderers

**What happened.** The first check compared the median rendered/true ratio with 1 and allowed 3 %. It failed
on methods whose renderer was correct. It also failed per view on nerfacto views with almost no
reconstruction.

**Cause.**
- The median mixes two things: a wrong renderer scale, and floaters in front of the surface. Floaters are a
  matter of method quality, which the evaluation itself measures.
- Alpha-blended Gaussians are also biased towards the camera by a few percent where surfaces are thin or
  far, up to 6 % on `delivery_area`.

**Fix.**
- The check uses the **mode** of the ratio (log histogram, 2 % bins), and only catches gross errors
  (`MAX_MODE_ERROR = 0.10`).
- Coverage is checked over all views together (at least 10 % of pixels), not view by view.
- Limit, also stated in the code: a scale error of a few percent cannot be told apart from the blending
  bias. The correctness of each method's scale rests on reading its code (Problem 1).

## Problem 3 — instant-ngp and 3dgs-mcmc give no usable depth

**What happened.**
- **instant-ngp:** the mode is 0.70 on `office` and 0.80 on `terrains`, and the ratio is not even
  consistent within a scene.
- **3dgs-mcmc:** the wrapper raises `KeyError` on depth. The painted depth gives a mode of 0.73, because the
  "no growth" variant is made of a few very large Gaussians.

**Cause.**
- **instant-ngp:** its depth does not map to world depth through any single scale I could derive from its
  code or nerfbaselines'.
- **3dgs-mcmc:** the only trained run is the variant without `cap_max`, which does not reconstruct the scene
  properly (see the 2026-12-13 report, problem 10).

**Fix.** Both are excluded from the geometry evaluation, with the reason written in `depth.renderers()`.
GOF was never trained (not enough VRAM). COLMAP is evaluated on its own `fused.ply`.

## Problem 4 — Open3D 0.20's TSDF volume stays empty

**What happened.** `ScalableTSDFVolume` returned an empty mesh, even for a synthetic plane seen by one
camera.

**Cause.** A bug in Open3D 0.20's sparse TSDF. It happens with every Python and numpy version I tried.
Open3D 0.19 works on the same test.

**Fix.** Pinned `open3d==0.19.*`. A first workaround, a numpy TSDF of my own, was removed once 0.19
worked. Its points matched Open3D's to 0.1 mm (median), so the surfaces it had produced were correct.

## Problem 5 — numpy corrupts an array in place on Python 3.14

**What happened.** The fusion crashed with an `IndexError`. In `total[start + index] += …`, the array
`index` was being modified.

**Cause.** nerfbaselines requires `numpy<2`, and numpy 1.26 is not built for Python 3.14: its "temporary
elision" optimisation reuses an array that is still in use.

**Fix.**
- `requires-python = ">=3.12,<3.13"` in `pyproject.toml`.
- I re-evaluated 3 of the benchmark runs' predictions on Python 3.12 to check that the published
  PSNR/SSIM/LPIPS were not affected. They came out **identical**.

## Problem 6 — 2DGS's automatic depth range cuts the scenes at 0.5 m

**What happened.** With 2DGS's default settings, the fused surfaces only contained what was within half a
metre of the cameras.

**Cause.** 2DGS's `render.py` derives the depth range from the distance between the cameras and the point
they look at. That is a good guess for object-centric scenes, but not for ETH3D's rooms and outdoor scenes.
2DGS's own benchmark scripts set the range by hand per dataset.

**Fix.** The settings, chosen by hand per dataset as 2DGS does:

| setting | value |
|---|---|
| depth range | 99th percentile of the depths of the ETH3D points seen in the views: 4.0 m (`office`), 19 m (`terrains`), 32 m (`delivery_area`) |
| voxel | 1 cm |
| truncation | 4 voxels |
| clusters kept | the 50 largest, of at least 50 triangles |

## Problem 7 — The fusion runs out of memory on `delivery_area`

**What happened.** The process was killed (exit 137):
- first with WSL's default 15.5 GB;
- then with 26 GB, after `C:\Users\coren\.wslconfig` was set to `memory=26GB` and `wsl --shutdown`.

**Cause.** I measured the memory at each step of gaussian-splatting / `delivery_area`, at 2 cm:

| step | memory |
|---|---|
| after 10 views | 8.3 GB |
| after 38 views | 17.4 GB |
| after extracting the mesh | 18.9 GB (12.5 M vertices) |
| after clustering | 23 GB |

About 80 % of the mesh is floaters scattered across a large outdoor scene, removed by the cleaning step:
2.5 M vertices are kept out of 12.5 M. Open3D allocates every voxel block that a floater touches.

**Fix.**
- `delivery_area` is fused with **2 cm voxels** (`VOXEL_BY_SCENE`); the other scenes stay at 1 cm. Its
  images see 1.2 cm per pixel at the median depth (7 m) and 3 cm at 18 m, so 1 cm voxels add little.
- Effect on the scores: its 1 cm scores are lowered for every fused method, but not for COLMAP, whose own
  cloud is not fused. Its 1 cm column should not be used to compare COLMAP with the others.
- Each method and scene is fused in its own process.
- Peak memory at 2 cm was 22–26 GB.
- **nerfacto / `delivery_area` still ran out of memory**: its volume alone takes 25 GB, and the cleaning
  came on top of it in the same process. A process does not give freed memory back to the system, so
  deleting the volume did not help. The volume is now built in a child process, which writes the raw mesh
  to disk and exits; the cleaning then has the memory to itself. pgsr's `office` surface comes out byte for
  byte the same, and nerfacto / `delivery_area` fuses, with 26 GB at its peak.
- This needs WSL's memory raised to 26 GB (`.wslconfig`). With the 15.5 GB default, `terrains` and
  `delivery_area` cannot be fused.

## Problem 8 — ETH3D's tool does not build on Ubuntu 22.04

**What happened.** `docker build` failed with "PCL requires C++14 or above".

**Cause.** ETH3D's `CMakeLists.txt` sets `-std=c++11`, and the PCL in Ubuntu 22.04 (1.12) needs C++14.

**Fix.** The Dockerfile replaces `-std=c++11` with `-std=c++17` before building. The tool is pinned to
commit `0daa4f4`. On COLMAP's `office` cloud, it gives the expected profile: accuracy 0.90 and completeness
0.16 at 2 cm.

## Problem 9 — ETH3D's evaluation ran for hours and scored the surfaces near 0

**What happened.**
- COLMAP `office` (104 k points) took 44 s.
- Every fused surface was still in the "completeness" step after more than 30 minutes, even the ones with
  300 k points.
- A 30 k-point sample of gaussian-splatting / `office` finished in 154 s, with F1 = 0 up to 10 cm.

**Cause.** Open3D writes point coordinates as `double`. COLMAP's `fused.ply` uses `float`. ETH3D's tool
reads the PLY through PCL, which misreads double coordinates. It was therefore evaluating points that were
not where they should be. Its kd-tree searches over those points were slow, and its scores were meaningless.

Two hypotheses were ruled out first:
- my first guess, that the tool scans too many scan points per reconstructed point: this does not explain
  the gap with COLMAP;
- TSDF vertices aligned on the voxel grid degrading the kd-tree: adding 0.1 mm of noise changed nothing.

The same 30 k points written as `float` scored as expected, in 41 s.

**Fix.**
- `surface.write_ply` writes float coordinates. That is a precision of a few micrometres at these scenes'
  size.
- The 20 surfaces already fused were converted with the same writer. Their points read back within 10 µm of
  the originals.
- The scores of the stopped run were never written. A whole evaluation now takes about 30–40 s per surface
  (8 minutes for the 24, 4 at a time).

## Problem 10 — Most of each fused surface is far from the laser scan

**What happened.** The first real scores were much lower than COLMAP's for every fused method. For example,
2DGS `office` has an accuracy of 0.24 at 5 cm, against COLMAP's 0.96.

**Cause.** I checked that this comes from the surfaces, not from the evaluation:

- **Independent measure:** my own nearest-neighbour distances (Open3D, scans aligned with
  `scan_alignment.mlp`) agree with the tool. Median distance from the surface to the scan:

  | method (office) | median distance |
  |---|---|
  | COLMAP | 1.0 cm |
  | nerfacto | 7 cm |
  | gaussian-splatting | 12 cm |
  | 2DGS | 19 cm |

- **No frame or scale error:** the depth maps have a mode of 1.00 against the ETH3D points. COLMAP, in the
  same frame, scores 0.90 at 2 cm.
- **The depth maps themselves are far from the true depth in many places:**

  | method | ETH3D points rendered within 5 % of their true depth |
  |---|---|
  | gaussian-splatting, gsplat | 16–36 % |
  | mip-splatting | 17–40 % |
  | scaffold-gs | 38–65 % |
  | pgsr | 29–73 % |
  | 2DGS | 52–89 % |
  | nerfacto | 70–75 % |

  Most of the rest is rendered in front of the true surface: floaters, which models trained on 22–38 views
  use to explain the images.

**Fix.** Nothing to fix in the pipeline: this is what these models give at this number of views and this
resolution. The results file states it, and reports accuracy and completeness next to F1.
