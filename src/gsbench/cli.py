"""gsbench prepare | train | geometry | evaluate | web. Settings come from .env (see .env.example)."""

import argparse
import sys

import uvicorn

from gsbench import prepare, train
from gsbench.config import Settings


def main() -> None:
    parser = argparse.ArgumentParser(prog="gsbench", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare", help="prepare the scenes in the inbox")
    commands.add_parser("train", help="train every method in METHODS on every scene in SCENES")
    geometry = commands.add_parser(
        "geometry", help="extract the surface of the trained METHODS on SCENES as a point cloud, for the ETH3D evaluation",
    )
    geometry.add_argument("--reuse-depth", action="store_true", help="fuse the depth maps already rendered")
    evaluate = commands.add_parser(
        "evaluate", help="score the surfaces of METHODS on SCENES against ETH3D's laser scans, with ETH3D's tool",
    )
    evaluate.add_argument("--jobs", type=int, default=4, help="evaluations run at once (ETH3D's tool uses one core)")
    evaluate.add_argument("--force", action="store_true", help="evaluate again surfaces that already have scores")
    web = commands.add_parser("web", help="start the web UI")
    web.add_argument("--host", default="127.0.0.1")
    web.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    settings = Settings()

    if args.command == "prepare":
        try:
            prepare.prepare_all(settings)
        except ValueError as error:
            sys.exit(f"error: {error}")

    elif args.command == "train":
        scenes = settings.scenes or train.prepared_scenes(settings.dataset_dir)
        failed = []
        for job in train.plan(settings.methods, scenes, settings):
            print(f"==> {job.method} / {job.scene}", flush=True)
            if train.run(job, settings.backend) != 0:
                failed.append(f"{job.method}/{job.scene}")
        if failed:
            sys.exit(f"failed: {', '.join(failed)}")

    elif args.command == "geometry":
        from gsbench.geometry import check, depth, surface  # imports numpy, so only when needed

        scenes = settings.scenes or train.prepared_scenes(settings.dataset_dir)
        renderers = depth.renderers(settings.backend)
        failed = []
        for job in depth.plan(settings.methods, scenes, settings):
            if job.method != "colmap" and job.method not in renderers:
                print(f"--> {job.run} / {job.scene}: no depth renderer for {job.method}, skipped", flush=True)
                continue
            print(f"==> {job.run} / {job.scene}", flush=True)
            try:
                if job.method == "colmap":
                    points = surface.colmap(job.output)
                    print(f"    its dense point cloud: {points} points -> {job.output / surface.SURFACE_FILE}", flush=True)
                    continue
                if not args.reuse_depth:
                    views = depth.write(job, renderers[job.method])
                    print(f"    depth maps of {views} views", flush=True)
                result = check.check(job.output, job.data / "sparse")
                print(f"    check against {result.points} ETH3D points: rendered / true depth "
                      f"{result.mode_ratio:.3f} (mode), {result.median_ratio:.3f} (median)", flush=True)
                if not result.passed:
                    raise ValueError("the depth maps do not match ETH3D's points: their renderer is wrong")
                points = surface.fuse(job.output, job.data / "sparse")
                print(f"    fused with {surface.voxel(job.scene) * 100:g} cm voxels: {points} points "
                      f"-> {job.output / surface.SURFACE_FILE}", flush=True)
            except Exception as error:  # one broken method should not stop the others
                print(f"    error: {error}", flush=True)
                failed.append(f"{job.run}/{job.scene}")
        if failed:
            sys.exit(f"failed: {', '.join(failed)}")

    elif args.command == "evaluate":
        from concurrent.futures import ThreadPoolExecutor, as_completed

        from gsbench.geometry import depth, evaluate as eth3d, surface

        scenes = settings.scenes or train.prepared_scenes(settings.dataset_dir)
        jobs = []
        for job in depth.plan(settings.methods, scenes, settings):
            surface_file, result_file = job.output / surface.SURFACE_FILE, job.output / eth3d.RESULT_FILE
            if not surface_file.exists():
                print(f"--> {job.run} / {job.scene}: no surface, skipped (run gsbench geometry)", flush=True)
            elif result_file.exists() and result_file.stat().st_mtime > surface_file.stat().st_mtime and not args.force:
                print(f"--> {job.run} / {job.scene}: already scored", flush=True)
            else:
                jobs.append(job)
        failed = []
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:  # each job is a docker process: threads suffice
            running = {pool.submit(eth3d.evaluate, job.output, job.data): job for job in jobs}
            for future in as_completed(running):
                job = running[future]
                try:
                    scores = future.result()
                    print(f"==> {job.run} / {job.scene}: F1 " + ", ".join(
                        f"{f:.3f} @ {t * 100:g} cm" for t, f in zip(scores.tolerances, scores.f1)), flush=True)
                except Exception as error:
                    print(f"==> {job.run} / {job.scene}: error: {error}", flush=True)
                    failed.append(f"{job.run}/{job.scene}")
        if failed:
            sys.exit(f"failed: {', '.join(failed)}")

    elif args.command == "web":
        uvicorn.run("gsbench.web:app", host=args.host, port=args.port)
