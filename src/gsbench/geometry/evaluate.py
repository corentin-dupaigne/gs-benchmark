"""Step 3 of the geometry evaluation: ETH3D's scores of each surface against the scene's laser scan.

ETH3D's own tool (ETH3DMultiViewEvaluation) compares the surface point cloud with the ground-truth scans, at each
tolerance:
- accuracy: the share of the surface within the tolerance of the scan, counted only where the scanner could see;
- completeness: the share of the scan within the tolerance of the surface;
- F1: their harmonic mean, ETH3D's ranking score.

The tool needs PCL, Boost and Eigen, so it runs in a Docker image built from docker/eth3d-evaluation.Dockerfile,
on first use. Surfaces are already in the scan's frame and metres (step 1), so nothing is aligned here.
"""

import json
import os
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

from gsbench.geometry.surface import SURFACE_FILE

IMAGE = "gsbench/eth3d-evaluation:0daa4f4"
DOCKERFILE = Path(__file__).resolve().parents[3] / "docker" / "eth3d-evaluation.Dockerfile"
SCAN_DIR = "dslr_scan_eval"  # in the prepared scene: scan1.ply, scan2.ply… and scan_alignment.mlp
SCAN_ALIGNMENT = "scan_alignment.mlp"
TOLERANCES = (0.01, 0.02, 0.05, 0.1, 0.2, 0.5)  # metres, ETH3D's
RESULT_FILE = "eth3d-evaluation.json"


@dataclass
class Scores:
    tolerances: list[float]
    accuracy: list[float]
    completeness: list[float]
    f1: list[float]


def ensure_image() -> None:
    """Builds the evaluation image if Docker does not have it yet (a few minutes, once)."""
    found = subprocess.run(["docker", "image", "inspect", IMAGE], capture_output=True)
    if found.returncode != 0:
        subprocess.run(["docker", "build", "-t", IMAGE, "-f", str(DOCKERFILE), str(DOCKERFILE.parent)], check=True)


def parse(output: str) -> Scores:
    """Reads the tool's last lines: 'Tolerances: …', 'Completenesses: …', 'Accuracies: …', 'F1-scores: …'."""
    values = {}
    for line in output.splitlines():
        key, _, rest = line.partition(":")
        if key in ("Tolerances", "Completenesses", "Accuracies", "F1-scores"):
            values[key] = [float(x) for x in rest.split()]
    if len(values) != 4:
        raise ValueError(f"unexpected output from ETH3D's tool:\n{output[-2000:]}")
    return Scores(values["Tolerances"], values["Accuracies"], values["Completenesses"], values["F1-scores"])


def evaluate(geometry: Path, scene: Path) -> Scores:
    """Scores geometry/surface.ply against the scan of the prepared `scene`, and saves them in eth3d-evaluation.json."""
    surface = (geometry / SURFACE_FILE).resolve()
    scans = (scene / SCAN_DIR).resolve()
    if not surface.exists():
        raise ValueError(f"no {surface}: run the geometry step first")
    if not (scans / SCAN_ALIGNMENT).exists():
        raise ValueError(f"no ground truth in {scans}")
    ensure_image()
    command = [
        "docker", "run", "--rm", "--user", f"{os.getuid()}:{os.getgid()}",
        "-v", f"{scans}:/scan:ro", "-v", f"{surface.parent}:/surface:ro",
        IMAGE,
        "--reconstruction_ply_path", f"/surface/{SURFACE_FILE}",
        "--ground_truth_mlp_path", f"/scan/{SCAN_ALIGNMENT}",
        "--tolerances", ",".join(str(t) for t in TOLERANCES),
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ETH3D's tool failed:\n{(result.stdout + result.stderr)[-2000:]}")
    scores = parse(result.stdout)
    (geometry / RESULT_FILE).write_text(json.dumps(asdict(scores), indent=1) + "\n")
    return scores
