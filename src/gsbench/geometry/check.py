"""Checks rendered depth maps against ETH3D's own measurements before they are fused.

ETH3D's COLMAP model (dataset/<scene>/sparse) lists, for each 3D point, the images it was matched in and where. Its
true Z depth in each of those cameras is known in metres, so a depth map can be compared with it at those pixels.
A wrong unit, a wrong depth convention or a method that renders something else than depth shows up as a ratio
rendered / true far from 1, long before any ETH3D score.

The check judges the renderer, not the method: it looks at the most frequent ratio (the mode), which stays at 1 for a
correct renderer however poor the method's geometry is. A method with floaters, such as gaussian-splatting, puts
many pixels in front of the true surface and pulls the median well below 1 (0.74 on office), but where its surface
is right the depth is right, so the mode is still 1 (0.98). A wrong scale moves the mode itself (gsplat's
normalized world: 1.90).
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from gsbench.geometry.depth import CAMERAS_FILE, DEPTH_DIR

CHECK_FILE = "depth-check.json"

# The mode of rendered / true depth, over bins 2 % wide. Alpha-blended Gaussians put the surface a little in front
# of the true one, a property of the method that the evaluation should see: gaussian-splatting's mode is 0.98 on
# office, 0.96 on terrains and delivery_area, gsplat's 0.94 on delivery_area with the same distribution. So this
# check only catches gross renderer errors, such as gsplat's normalized world (1.90) or PGSR's plane distance taken
# for depth (0.42). A scale error of a few percent cannot be told from that bias: a 6 % error on gsplat's
# delivery_area would bring its mode to 1.00. Each renderer's scale comes from the method's code instead
# (depth.renderers), and nerfstudio's 0.93 was found there.
MODE_BIN = 0.02
MAX_MODE_ERROR = 0.10


@dataclass
class DepthCheck:
    points: int  # measurements: (point, image) pairs inside a rendered pixel
    mode_ratio: float  # rendered / true depth: what the check judges
    median_ratio: float  # how good the geometry is, with the two below: for information
    within_5_percent: float
    within_10_percent: float
    passed: bool


def observations(sparse: Path) -> dict[str, np.ndarray]:
    """The world positions of the COLMAP points observed in each image, by image name."""
    points = {}
    for line in (sparse / "points3D.txt").read_text().splitlines():
        if line and not line.startswith("#"):
            fields = line.split()
            points[int(fields[0])] = [float(x) for x in fields[1:4]]
    lines = [line for line in (sparse / "images.txt").read_text().splitlines() if line and not line.startswith("#")]
    observed = {}
    for header, keypoints in zip(lines[0::2], lines[1::2]):  # two lines per image
        ids = [int(x) for x in keypoints.split()[2::3]]  # X, Y, POINT3D_ID; -1 when not triangulated
        observed[header.split()[9]] = np.array([points[i] for i in ids if i in points]).reshape(-1, 3)
    return observed


def ratios(geometry: Path, sparse: Path) -> np.ndarray:
    """Rendered / true Z depth at every pixel where a COLMAP point is observed."""
    observed = observations(sparse)
    cameras = json.loads((geometry / CAMERAS_FILE).read_text())
    result = []
    for name, camera in cameras.items():
        world = observed.get(name)
        if world is None or not len(world):
            continue
        depth = np.load(geometry / DEPTH_DIR / f"{Path(name).stem}.npy")
        camera_to_world = np.array(camera["camera_to_world"])
        rotation, centre = camera_to_world[:, :3], camera_to_world[:, 3]
        local = (world - centre) @ rotation  # world -> camera: R^T (X - C), row by row
        z = local[:, 2]
        u = (camera["fx"] * local[:, 0] / z + camera["cx"]).astype(int)
        v = (camera["fy"] * local[:, 1] / z + camera["cy"]).astype(int)
        inside = (z > 0) & (u >= 0) & (u < camera["width"]) & (v >= 0) & (v < camera["height"])
        rendered = depth[v[inside], u[inside]]
        rendered_ok = np.isfinite(rendered)
        result.append(rendered[rendered_ok] / z[inside][rendered_ok])
    return np.concatenate(result) if result else np.array([])


def mode(r: np.ndarray) -> float:
    """The most frequent ratio, from a histogram of log(ratio) between 0.2 and 5."""
    edges = np.arange(np.log(0.2), np.log(5) + MODE_BIN, MODE_BIN)
    counts, _ = np.histogram(np.log(r[r > 0]), bins=edges)
    peak = int(counts.argmax())
    return float(np.exp((edges[peak] + edges[peak + 1]) / 2))


def check(geometry: Path, sparse: Path) -> DepthCheck:
    """Compares the depth maps in `geometry` with the scene's COLMAP points and writes depth-check.json."""
    r = ratios(geometry, sparse)
    if not len(r):
        raise ValueError("no COLMAP point falls on a rendered pixel")
    peak = mode(r)
    result = DepthCheck(
        points=len(r), mode_ratio=peak, median_ratio=float(np.median(r)),
        within_5_percent=float(np.mean(np.abs(r - 1) < 0.05)),
        within_10_percent=float(np.mean(np.abs(r - 1) < 0.10)),
        passed=abs(peak - 1) <= MAX_MODE_ERROR,
    )
    (geometry / CHECK_FILE).write_text(json.dumps(asdict(result), indent=1) + "\n")
    return result


def passed(geometry: Path) -> bool:
    """Whether the depth maps in `geometry` passed their check."""
    path = geometry / CHECK_FILE
    return path.exists() and json.loads(path.read_text())["passed"]
