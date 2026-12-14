"""gsbench prepare | train | geometry | web. Settings come from .env (see .env.example)."""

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

    elif args.command == "web":
        uvicorn.run("gsbench.web:app", host=args.host, port=args.port)
