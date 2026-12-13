# Benchmark results — `make train`, December 2026

- Scenes: `delivery_area` (38 train / 6 test images), `office` (22 / 4), `terrains` (36 / 6), ETH3D, downscale factor 6 (~1036×690 px)
- Methods: nerfbaselines 1.2.12, default settings for every method, `conda` backend
- Machine: RTX 3070 (8 GB), WSL2 Ubuntu 22.04
- Problems met during the run and how they were solved: [problem-reports.md](problem-reports.md)

**30 of 33 jobs completed.** `gaussian-opacity-fields` (GOF) was not run: it needs ~15 GB of VRAM even on `office`
(see Problem 8 in the problem reports).

## Average over the 3 scenes

Sorted by PSNR. PSNR ↑ (dB), SSIM ↑, LPIPS ↓; training time is the sum over the 3 scenes.

| method | PSNR | SSIM | LPIPS | training time (3 scenes) |
|---|---|---|---|---|
| 3dgs-mcmc | 22.51 | 0.865 | 0.304 | 32 min 33 s |
| scaffold-gs | 21.00 | 0.856 | 0.180 | 1 h 05 min |
| gaussian-splatting | 20.75 | 0.827 | 0.300 | 1 h 18 min |
| 2d-gaussian-splatting | 20.08 | 0.823 | 0.318 | 1 h 46 min |
| mip-splatting | 20.01 | 0.829 | 0.307 | 1 h 27 min |
| gsplat | 19.83 | 0.825 | 0.301 | 1 h 19 min |
| nerfacto | 19.49 | 0.750 | 0.308 | 1 h 00 min |
| pgsr | 18.39 | 0.758 | 0.390 | 1 h 39 min |
| instant-ngp | 17.67 | 0.743 | 0.490 | 21 min 02 s |
| colmap | 10.82 | 0.325 | 0.663 | 3 h 38 min |
| gaussian-opacity-fields | not run | not run | not run | stopped after 25 h 21 min on `office` (step 7,368 / 30,000) |

## Per scene

PSNR ↑ / SSIM ↑ / LPIPS ↓ on the test views.

| method | delivery_area | office | terrains |
|---|---|---|---|
| gaussian-splatting | 21.05 / 0.821 / 0.272 | 17.87 / 0.807 / 0.370 | 23.32 / 0.855 / 0.256 |
| gsplat | 19.00 / 0.810 / 0.293 | 17.28 / 0.807 / 0.364 | 23.20 / 0.859 / 0.245 |
| mip-splatting | 19.60 / 0.819 / 0.300 | 17.51 / 0.808 / 0.361 | 22.90 / 0.859 / 0.260 |
| 3dgs-mcmc | 23.35 / 0.875 / 0.263 | 19.77 / 0.859 / 0.307 | 24.41 / 0.861 / 0.342 |
| scaffold-gs | 19.21 / 0.798 / 0.199 | 19.74 / 0.896 / 0.157 | 24.05 / 0.874 / 0.183 |
| 2d-gaussian-splatting | 19.94 / 0.816 / 0.289 | 16.74 / 0.791 / 0.420 | 23.55 / 0.862 / 0.244 |
| pgsr | 18.27 / 0.720 / 0.387 | 15.41 / 0.736 / 0.472 | 21.49 / 0.819 / 0.312 |
| instant-ngp | 15.85 / 0.638 / 0.654 | 17.41 / 0.812 / 0.337 | 19.77 / 0.777 / 0.480 |
| nerfacto | 18.84 / 0.697 / 0.326 | 18.19 / 0.794 / 0.252 | 21.45 / 0.760 / 0.347 |
| colmap | 9.57 / 0.283 / 0.689 | 6.97 / 0.039 / 0.780 | 15.92 / 0.654 / 0.521 |
| gaussian-opacity-fields | not run | not run | not run |

## Training time per scene

As recorded by nerfbaselines (`total_train_time`): training only, without evaluation or environment installs.

| method | steps | delivery_area | office | terrains | total |
|---|---|---|---|---|---|
| gaussian-splatting | 30,000 | 34 min 54 s | 17 min 04 s | 26 min 09 s | 1 h 18 min |
| gsplat | 30,000 | 35 min 31 s | 17 min 31 s | 26 min 21 s | 1 h 19 min |
| mip-splatting | 30,000 | 39 min 57 s | 18 min 22 s | 28 min 57 s | 1 h 27 min |
| 3dgs-mcmc | 30,000 | 10 min 39 s | 11 min 13 s | 10 min 42 s | 32 min 33 s |
| scaffold-gs | 30,000 | 23 min 19 s | 19 min 29 s | 22 min 13 s | 1 h 05 min |
| 2d-gaussian-splatting | 30,000 | 45 min 16 s | 25 min 17 s | 35 min 33 s | 1 h 46 min |
| pgsr | 30,000 | 43 min 21 s | 22 min 36 s | 33 min 29 s | 1 h 39 min |
| instant-ngp | 35,000 | 7 min 26 s | 6 min 48 s | 6 min 48 s | 21 min 02 s |
| nerfacto | 30,000 | 20 min 15 s | 19 min 53 s | 20 min 32 s | 1 h 00 min |
| colmap | 1 | 1 h 31 min | 42 min 02 s | 1 h 24 min | 3 h 38 min |
| gaussian-opacity-fields | 30,000 | — | stopped after 25 h 21 min at step 7,368 | — | — |

VRAM use was not recorded: nerfbaselines writes `gpu_memory: 0` because WSL does not report per-process GPU memory.
Observed during the run: every method except GOF fits in 8 GB at factor 6 (`2d-gaussian-splatting / delivery_area`
filled it near the end); GOF needs ~15 GB on `office`.

## Reading these numbers

- **3dgs-mcmc** has the best PSNR on every scene and is the second fastest (~11 min per scene, its Gaussian count is capped).
- **scaffold-gs** has by far the best LPIPS (perceptual quality) and the best SSIM on `office` and `terrains`.
- **2d-gaussian-splatting** and **pgsr** target surface reconstruction, not image quality; judge them on geometry too.
- **colmap** renders a mesh with holes (89–99 % empty pixels on `office`), so its scores measure coverage as much as quality.
- Test sets are small (4–6 images per scene): differences under ~0.5 dB are not reliable.
- Absolute scores are 5–7 dB below NerfBaselines' Mip-NeRF 360 results, because these scenes have far fewer training
  images. The ranking of methods matches theirs, except PGSR (weaker here) and Scaffold-GS's LPIPS (better here).
- LPIPS here is nerfbaselines' default `lpips` metric (the only variant in the results), so compare it within this
  benchmark rather than with LPIPS (VGG) tables.
- nerfacto was installed with `PIP_CONSTRAINT=setuptools<70` and `PIP_NO_BUILD_ISOLATION=0` (Problem 9): only how its
  dependencies were built changed, not its training settings.
