"""Train nerfbaselines methods on prepared scenes. Results go to <output>/<method>/<scene>."""

import subprocess
import sys
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import IO

from gsbench.config import Settings


@dataclass
class Run:
    method: str
    scene: str
    data: Path
    output: Path


@cache
def supported_methods() -> list[str]:
    import nerfbaselines  # slow to import, so only when needed

    return sorted(nerfbaselines.get_supported_methods())


def prepared_scenes(dataset_dir: Path) -> list[str]:
    return sorted(info.parent.name for info in dataset_dir.glob("*/nb-info.json"))


def plan(methods: list[str], scenes: list[str], settings: Settings) -> list[Run]:
    return [
        Run(method, scene, settings.dataset_dir / scene, settings.output_dir / method / scene)
        for method in methods
        for scene in scenes
    ]


def run(job: Run, backend: str, log: IO[str] | None = None) -> int:
    """Train one method on one scene. Output goes to log, or to the terminal. Returns the exit code."""
    nerfbaselines = Path(sys.executable).parent / "nerfbaselines"  # the one in this project's .venv
    command = [
        str(nerfbaselines), "train",
        "--method", job.method,
        "--data", str(job.data),
        "--output", str(job.output),
        "--backend", backend,
    ]
    return subprocess.run(command, stdout=log, stderr=subprocess.STDOUT if log else None).returncode
