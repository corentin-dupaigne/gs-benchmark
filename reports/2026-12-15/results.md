# Geometry results — ETH3D multi-view evaluation, December 2026

- Scenes: `office` (22 train views), `terrains` (36) and `delivery_area` (38), ETH3D, downscale factor 6
  (~1036×690 px). These are the models of the [image benchmark](../2026-12-13/results.md), not new ones.
- Ground truth: ETH3D's laser scans (`dslr_scan_eval`), scored with ETH3D's own tool
  (`ETH3DMultiViewEvaluation`, commit `0daa4f4`, in Docker) at its tolerances, from 1 to 50 cm.
- Commands: `make geometry`, then `make evaluate`, on branch `geometry-depth-maps`.
- Problems met and how they were solved: [problem-reports.md](problem-reports.md).

**8 methods out of 11 have a geometry score on all 3 scenes.**

| not scored | reason |
|---|---|
| instant-ngp | its depth has no consistent scale (Problem 3) |
| 3dgs-mcmc | only its "no growth" variant was trained, and it gives no usable depth (Problem 3) |
| gaussian-opacity-fields | not trained (8 GB of VRAM) |

## How each method becomes a point cloud

ETH3D scores a point cloud. Each method gives one as follows:

- **COLMAP (multi-view stereo):** its own dense cloud, `fused.ply`. This is how ETH3D scores MVS methods.
- **Every other method**, as 2DGS's scripts extract surfaces for their benchmarks:
  1. render a depth map for each **training** view;
  2. fuse the depth maps in Open3D's TSDF volume;
  3. mesh it with marching cubes and keep the 50 largest connected parts;
  4. use the mesh's vertices as the cloud.

  Settings:

  | setting | value |
  |---|---|
  | voxel | 1 cm (2 cm on `delivery_area`, for memory: Problem 7) |
  | truncation | 4 voxels |
  | depth range | 99th percentile of the depths of ETH3D's points (4 m, 19 m, 32 m) |

- **Depth checks:** each method's depth was checked against ETH3D's points before fusing, for scale and
  frame (Problems 1–2).

**Groups.** The methods are grouped by what they were built for:
- **multi-view stereo:** COLMAP;
- **surface methods:** 2DGS and PGSR, made to reconstruct surfaces;
- **novel-view synthesis methods:** made for images, with geometry as a by-product.

Within each group, methods are sorted by mean F1 at 5 cm.

## Mean F1 over the 3 scenes, at each tolerance

F1 ↑ is the harmonic mean of accuracy (the share of the reconstruction close to the scan) and completeness
(the share of the scan covered by the reconstruction).

| group | method | 1 cm | 2 cm | 5 cm | 10 cm | 20 cm | 50 cm |
|---|---|---|---|---|---|---|---|
| multi-view stereo | colmap | 0.229 | 0.422 | 0.635 | 0.746 | 0.843 | 0.937 |
| surface methods | 2d-gaussian-splatting | 0.098 | 0.164 | 0.277 | 0.394 | 0.528 | 0.721 |
| surface methods | pgsr | 0.069 | 0.125 | 0.223 | 0.321 | 0.442 | 0.637 |
| novel-view synthesis methods | nerfacto | 0.075 | 0.138 | 0.240 | 0.345 | 0.475 | 0.686 |
| novel-view synthesis methods | mip-splatting | 0.053 | 0.098 | 0.188 | 0.287 | 0.411 | 0.601 |
| novel-view synthesis methods | scaffold-gs | 0.036 | 0.078 | 0.170 | 0.288 | 0.449 | 0.725 |
| novel-view synthesis methods | gaussian-splatting | 0.046 | 0.085 | 0.168 | 0.262 | 0.383 | 0.601 |
| novel-view synthesis methods | gsplat | 0.039 | 0.073 | 0.148 | 0.235 | 0.359 | 0.565 |

## Per scene

Accuracy and completeness are shown at 5 cm: the finest tolerance that is clearly above the images' resolution
(1–3 cm per pixel) and the fusion voxel.

### F1 at 2 cm

| group | method | office | terrains | delivery_area | mean |
|---|---|---|---|---|---|
| multi-view stereo | colmap | 0.272 | 0.573 | 0.421 | **0.422** |
| surface methods | 2d-gaussian-splatting | 0.117 | 0.284 | 0.092 | **0.164** |
| surface methods | pgsr | 0.091 | 0.222 | 0.062 | **0.125** |
| novel-view synthesis methods | nerfacto | 0.157 | 0.163 | 0.095 | **0.138** |
| novel-view synthesis methods | mip-splatting | 0.074 | 0.177 | 0.044 | **0.098** |
| novel-view synthesis methods | scaffold-gs | 0.074 | 0.065 | 0.094 | **0.078** |
| novel-view synthesis methods | gaussian-splatting | 0.077 | 0.148 | 0.029 | **0.085** |
| novel-view synthesis methods | gsplat | 0.065 | 0.132 | 0.022 | **0.073** |

### F1 at 5 cm

| group | method | office | terrains | delivery_area | mean |
|---|---|---|---|---|---|
| multi-view stereo | colmap | 0.469 | 0.743 | 0.694 | **0.635** |
| surface methods | 2d-gaussian-splatting | 0.188 | 0.451 | 0.192 | **0.277** |
| surface methods | pgsr | 0.137 | 0.396 | 0.137 | **0.223** |
| novel-view synthesis methods | nerfacto | 0.247 | 0.267 | 0.206 | **0.240** |
| novel-view synthesis methods | mip-splatting | 0.120 | 0.337 | 0.108 | **0.188** |
| novel-view synthesis methods | scaffold-gs | 0.161 | 0.141 | 0.209 | **0.170** |
| novel-view synthesis methods | gaussian-splatting | 0.128 | 0.299 | 0.076 | **0.168** |
| novel-view synthesis methods | gsplat | 0.101 | 0.281 | 0.062 | **0.148** |

### Accuracy at 5 cm

| group | method | office | terrains | delivery_area | mean |
|---|---|---|---|---|---|
| multi-view stereo | colmap | 0.964 | 0.955 | 0.940 | **0.953** |
| surface methods | 2d-gaussian-splatting | 0.236 | 0.406 | 0.152 | **0.265** |
| surface methods | pgsr | 0.248 | 0.368 | 0.116 | **0.244** |
| novel-view synthesis methods | nerfacto | 0.526 | 0.526 | 0.249 | **0.434** |
| novel-view synthesis methods | mip-splatting | 0.268 | 0.414 | 0.110 | **0.264** |
| novel-view synthesis methods | scaffold-gs | 0.155 | 0.310 | 0.210 | **0.225** |
| novel-view synthesis methods | gaussian-splatting | 0.282 | 0.365 | 0.073 | **0.240** |
| novel-view synthesis methods | gsplat | 0.239 | 0.319 | 0.056 | **0.205** |

### Completeness at 5 cm

| group | method | office | terrains | delivery_area | mean |
|---|---|---|---|---|---|
| multi-view stereo | colmap | 0.310 | 0.608 | 0.550 | **0.489** |
| surface methods | 2d-gaussian-splatting | 0.155 | 0.507 | 0.260 | **0.308** |
| surface methods | pgsr | 0.094 | 0.428 | 0.169 | **0.230** |
| novel-view synthesis methods | nerfacto | 0.162 | 0.179 | 0.175 | **0.172** |
| novel-view synthesis methods | mip-splatting | 0.078 | 0.284 | 0.106 | **0.156** |
| novel-view synthesis methods | scaffold-gs | 0.168 | 0.092 | 0.207 | **0.156** |
| novel-view synthesis methods | gaussian-splatting | 0.083 | 0.254 | 0.079 | **0.139** |
| novel-view synthesis methods | gsplat | 0.064 | 0.251 | 0.069 | **0.128** |

## Reading the results

- **COLMAP is far ahead** at every tolerance (F1 0.64 at 5 cm against 0.28 for the best fused method). Its
  accuracy is 0.94–0.96 at 5 cm on every scene. Multi-view stereo only keeps points that several views agree
  on, so it is accurate but incomplete. It still covers more of the scan than the other methods (completeness
  0.49 at 5 cm).
- **The surface methods come next, as expected.**
  - 2DGS is the best fused method on average, and by far on `terrains` (F1 0.45 at 5 cm).
  - PGSR comes after 2DGS, but behind nerfacto at every tolerance. Its images were also the weakest of the
    Gaussian methods here (18.4 dB).
- **Among the novel-view synthesis methods, nerfacto has the best geometry.** It has the highest accuracy of
  all fused methods (0.43 at 5 cm), and the best F1 on `office`.
- **Image quality and geometry rank the methods differently.** The geometry rank is among the 7 fused
  methods, by F1 at 5 cm:

  | method | images (PSNR) | geometry (F1 at 5 cm) |
  |---|---|---|
  | scaffold-gs | 1st | 5th |
  | gaussian-splatting | 2nd | 6th |
  | 2DGS | 3rd | 1st |

  scaffold-gs's surfaces are made of many small clusters: 1.8 M points on `office`, against 0.4 M for
  gaussian-splatting. It is the best fused method only at 50 cm (F1 0.725, against 0.721 for 2DGS).
- **The fused surfaces are mostly far from the scan.**
  - Accuracy at 5 cm is 0.20–0.43 for these methods, against 0.95 for COLMAP.
  - Their depth maps put many pixels in front of the true surface: floaters, which models trained on only
    22–38 views use to explain the images (Problem 10).
  - The TSDF fusion keeps whatever the depth maps agree on, and its cleaning only removes small,
    disconnected parts.

## Caveats

- **Not comparable with ETH3D's leaderboard.** These models were trained on 6× downscaled images, on the
  training split only (the test views of the image benchmark were held out). The leaderboard's methods see
  every image at full resolution.
- **1 and 2 cm on `delivery_area`.**
  - Fused at 2 cm, so its 1 cm scores are lowered for every fused method, but not for COLMAP.
  - At 6× downscaling, a pixel covers 1–3 cm at these scenes' depths. The finest tolerances are therefore
    close to what the images can resolve, for every method.
- **One extraction protocol for all.** No method's own mesh extraction was used:
  - **For 2DGS:** the protocol is its own.
  - **For PGSR:** its paper uses the same TSDF fusion.
  - **For the others:** it is the usual way to get geometry from a model that only renders depth.
- **Depth from expected values.**
  - 2DGS's depth is its expected depth (`depth_ratio = 0`), its default.
  - The 3DGS-family methods use alpha-blended Gaussian centre depths. These are biased by a few percent
    towards the camera (Problem 2).
- **Run to run.** Each number comes from a single training run per method and scene.

## Reproducing

```
make geometry   # depth maps, check, TSDF fusion -> outputs/<method>/<scene>/geometry/surface.ply
make evaluate   # ETH3D's tool in Docker -> outputs/<method>/<scene>/geometry/eth3d-evaluation.json
```

WSL needs `memory=26GB` in `%UserProfile%\.wslconfig` for the fusion of `terrains` and `delivery_area`.
