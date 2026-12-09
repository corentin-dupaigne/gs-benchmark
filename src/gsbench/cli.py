"""gsbench prepare | train | web. Settings come from .env (see .env.example)."""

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

    elif args.command == "web":
        uvicorn.run("gsbench.web:app", host=args.host, port=args.port)
