# Benchmark results — `make train`, December 2026

- Scenes: `delivery_area` (38 train / 6 test images), `office` (22 / 4), `terrains` (36 / 6), ETH3D, downscale factor 6 (~1036×690 px)
- Methods: nerfbaselines 1.2.12, default settings for every method, `conda` backend
- Machine: RTX 3070 (8 GB), WSL2 Ubuntu 22.04
- Problems met during the run and how they were solved: [problem-reports.md](problem-reports.md)

**27 of 33 jobs completed with the methods' intended settings.** Two methods do not fit in the RTX 3070's 8 GB:
- `gaussian-opacity-fields` (GOF) needs ~15 GB even on `office` (Problem 8).
- `3dgs-mcmc` with its Gaussian cap set as intended (`cap_max` = gaussian-splatting's final count) spills into system RAM
  from ~80k Gaussians on `office` (Problem 10). NerfBaselines measures it at 28.9 GB on Mip-NeRF 360.

The 3 jobs of the first run of 3dgs-mcmc are kept as a separately labelled **variant**, "3dgs-mcmc, no growth":
nerfbaselines left `cap_max` unset on these scenes, so the method never added a Gaussian and trained only the
3,461–31,978 points of the COLMAP sparse cloud. That is not the published method, so the variant is not ranked with
the others (see [Variant](#variant-3dgs-mcmc-no-growth)).

## Average over the 3 scenes

Sorted by PSNR. PSNR ↑ (dB), SSIM ↑, LPIPS ↓; training time is the sum over the 3 scenes.

| method | PSNR | SSIM | LPIPS | training time (3 scenes) |
|---|---|---|---|---|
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
| 3dgs-mcmc | not run | not run | not run | stopped on `office` at step ~8,000, spilling 6 GB into system RAM |

## Per scene

PSNR ↑ / SSIM ↑ / LPIPS ↓ on the test views.

| method | delivery_area | office | terrains |
|---|---|---|---|
| gaussian-splatting | 21.05 / 0.821 / 0.272 | 17.87 / 0.807 / 0.370 | 23.32 / 0.855 / 0.256 |
| gsplat | 19.00 / 0.810 / 0.293 | 17.28 / 0.807 / 0.364 | 23.20 / 0.859 / 0.245 |
| mip-splatting | 19.60 / 0.819 / 0.300 | 17.51 / 0.808 / 0.361 | 22.90 / 0.859 / 0.260 |
| scaffold-gs | 19.21 / 0.798 / 0.199 | 19.74 / 0.896 / 0.157 | 24.05 / 0.874 / 0.183 |
| 2d-gaussian-splatting | 19.94 / 0.816 / 0.289 | 16.74 / 0.791 / 0.420 | 23.55 / 0.862 / 0.244 |
| pgsr | 18.27 / 0.720 / 0.387 | 15.41 / 0.736 / 0.472 | 21.49 / 0.819 / 0.312 |
| instant-ngp | 15.85 / 0.638 / 0.654 | 17.41 / 0.812 / 0.337 | 19.77 / 0.777 / 0.480 |
| nerfacto | 18.84 / 0.697 / 0.326 | 18.19 / 0.794 / 0.252 | 21.45 / 0.760 / 0.347 |
| colmap | 9.57 / 0.283 / 0.689 | 6.97 / 0.039 / 0.780 | 15.92 / 0.654 / 0.521 |
| gaussian-opacity-fields | not run | not run | not run |
| 3dgs-mcmc | not run | not run | not run |

## Training time per scene

As recorded by nerfbaselines (`total_train_time`): training only, without evaluation or environment installs.

| method | steps | delivery_area | office | terrains | total |
|---|---|---|---|---|---|
| gaussian-splatting | 30,000 | 34 min 54 s | 17 min 04 s | 26 min 09 s | 1 h 18 min |
| gsplat | 30,000 | 35 min 31 s | 17 min 31 s | 26 min 21 s | 1 h 19 min |
| mip-splatting | 30,000 | 39 min 57 s | 18 min 22 s | 28 min 57 s | 1 h 27 min |
| scaffold-gs | 30,000 | 23 min 19 s | 19 min 29 s | 22 min 13 s | 1 h 05 min |
| 2d-gaussian-splatting | 30,000 | 45 min 16 s | 25 min 17 s | 35 min 33 s | 1 h 46 min |
| pgsr | 30,000 | 43 min 21 s | 22 min 36 s | 33 min 29 s | 1 h 39 min |
| instant-ngp | 35,000 | 7 min 26 s | 6 min 48 s | 6 min 48 s | 21 min 02 s |
| nerfacto | 30,000 | 20 min 15 s | 19 min 53 s | 20 min 32 s | 1 h 00 min |
| colmap | 1 | 1 h 31 min | 42 min 02 s | 1 h 24 min | 3 h 38 min |
| gaussian-opacity-fields | 30,000 | — | stopped after 25 h 21 min at step 7,368 | — | — |
| 3dgs-mcmc | 30,000 | — | stopped at step ~8,000 (spilling into system RAM) | — | — |

VRAM use was not recorded: nerfbaselines writes `gpu_memory: 0` because WSL does not report per-process GPU memory.
Observed during the run: every method except GOF and 3dgs-mcmc fits in 8 GB at factor 6
(`2d-gaussian-splatting / delivery_area` filled it near the end). GOF needs ~15 GB on `office`; 3dgs-mcmc filled 8 GB
and spilled 6 GB more on `office` by step 8,000.

## Variant: 3dgs-mcmc, no growth

The first run of 3dgs-mcmc, with `cap_max` left unset by nerfbaselines (Problem 10): the method kept the number of
Gaussians it started with, the COLMAP sparse points of each scene. Same 30,000 steps and other settings. Its results
are now in `outputs-partial/3dgs-mcmc-cap_max-unset/`.

| scene | Gaussians | PSNR | SSIM | LPIPS | training time |
|---|---|---|---|---|---|
| delivery_area | 31,978 | 23.35 | 0.875 | 0.263 | 10 min 39 s |
| office | 3,461 | 19.77 | 0.859 | 0.307 | 11 min 13 s |
| terrains | 18,553 | 24.41 | 0.861 | 0.342 | 10 min 42 s |
| **average** | | **22.51** | **0.865** | **0.304** | 32 min 33 s (total) |

With far fewer Gaussians than any other method (0.3–2.6 M), it has the best PSNR on every scene and the best SSIM on
`delivery_area` (scaffold-gs keeps the best SSIM on `office` and `terrains`, and the best LPIPS everywhere). With only
22–38 training images, a few large Gaussians may overfit the training views less than millions of small ones. It is a
striking result, but it does not rank 3DGS-MCMC as published.

## Reading these numbers

- **scaffold-gs** has the best average PSNR of the ranked methods, ahead of gaussian-splatting (21.00 vs 20.75 dB).
- **scaffold-gs** has by far the best LPIPS (perceptual quality) and the best SSIM on `office` and `terrains`.
- **2d-gaussian-splatting** and **pgsr** target surface reconstruction, not image quality; judge them on geometry too.
- **colmap** renders a mesh with holes (89–99 % empty pixels on `office`), so its scores measure coverage as much as quality.
- Test sets are small (4–6 images per scene): differences under ~0.5 dB are not reliable.
- Absolute scores are 5–7 dB below NerfBaselines' Mip-NeRF 360 results, because these scenes have far fewer training
  images. The ranking of the methods run here matches theirs, except PGSR (weaker here) and Scaffold-GS's LPIPS (better
  here). Their first place, 3DGS-MCMC, could not be run as intended on 8 GB.
- LPIPS here is nerfbaselines' default `lpips` metric (the only variant in the results), so compare it within this
  benchmark rather than with LPIPS (VGG) tables.
- nerfacto was installed with `PIP_CONSTRAINT=setuptools<70` and `PIP_NO_BUILD_ISOLATION=0` (Problem 9): only how its
  dependencies were built changed, not its training settings.
