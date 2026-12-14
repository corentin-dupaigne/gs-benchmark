"""Step 1 of the geometry evaluation: render depth maps of a trained model from every training camera.

Every renderer, whatever the method, writes the same thing to <output>/<method>/<scene>/geometry:

    depth/<image>.npy   float32, H×W, depth along the camera's Z axis in metres (the ETH3D units),
                        NaN where nothing was rendered
    cameras.json        per image: width, height, fx, fy, cx, cy (pixels) and camera_to_world,
                        a 3×4 matrix in the OpenCV convention (x right, y down, z forward), ETH3D frame

Steps 2 and 3 only read these files, so they know nothing about the methods.
"""

import json
import os
import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Protocol

import numpy as np

from gsbench.config import Settings
from gsbench.train import environment_without_venv

DEPTH_DIR = "depth"
SOURCE_ROOT = Path(__file__).resolve().parents[2]  # the directory holding the gsbench package
CAMERAS_FILE = "cameras.json"

# "z": distance along the camera's Z axis. "ray": distance from the camera centre along the pixel's ray.
# Methods differ and nerfbaselines does not say which one they return: each renderer states its own.
DepthConvention = Literal["z", "ray"]


@dataclass
class DepthJob:
    method: str  # the nerfbaselines method, as the checkpoint records it
    run: str  # the run's directory in <output>, usually the method's name
    scene: str
    checkpoint: Path  # the method's checkpoint directory
    data: Path  # the prepared scene
    output: Path  # <output>/<method>/<scene>/geometry


@dataclass
class DepthFrame:
    """One rendered view, as a renderer returns it, before conversion to the common format."""

    name: str  # image file name, e.g. DSC_0219.JPG
    width: int
    height: int
    intrinsics: tuple[float, float, float, float]  # fx, fy, cx, cy in pixels
    camera_to_world: np.ndarray  # 3×4, OpenCV convention
    depth: np.ndarray  # H×W, in metres, in the renderer's convention
    convention: DepthConvention
    camera: dict = field(init=False)

    def __post_init__(self):
        fx, fy, cx, cy = self.intrinsics
        self.camera = {
            "width": self.width, "height": self.height, "fx": fx, "fy": fy, "cx": cx, "cy": cy,
            "camera_to_world": np.asarray(self.camera_to_world, dtype=float).tolist(),
        }


class DepthRenderer(Protocol):
    """Renders the depth of a trained model from every training camera of its scene."""

    def frames(self, job: DepthJob) -> Iterator[DepthFrame]: ...


def to_z_depth(depth: np.ndarray, intrinsics: tuple[float, float, float, float]) -> np.ndarray:
    """Converts a distance along each pixel's ray to a distance along the camera's Z axis."""
    fx, fy, cx, cy = intrinsics
    height, width = depth.shape
    u, v = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
    ray_length = np.sqrt(((u - cx) / fx) ** 2 + ((v - cy) / fy) ** 2 + 1)  # length of the ray with z = 1
    return depth / ray_length


def common_depth(frame: DepthFrame) -> np.ndarray:
    """The frame's depth in the common format: float32, Z depth in metres, NaN where nothing was rendered."""
    depth = np.asarray(frame.depth, dtype=np.float32).squeeze()
    if depth.shape != (frame.height, frame.width):
        raise ValueError(f"{frame.name}: depth is {depth.shape}, expected {(frame.height, frame.width)}")
    if frame.convention == "ray":
        depth = to_z_depth(depth, frame.intrinsics).astype(np.float32)
    depth[~np.isfinite(depth) | (depth <= 0)] = np.nan
    return depth


def check(depth: np.ndarray, name: str) -> None:
    """Catches a broken renderer here rather than as bad scores in step 3.

    A view may have almost no depth: the sky, or a view a method did not reconstruct (nerfacto puts some views of
    office on its far background). write() checks the coverage over all the views instead.
    """
    valid = np.isfinite(depth)
    if valid.mean() < 0.01:
        return
    median = float(np.median(depth[valid]))
    if not 0.1 < median < 500:  # ETH3D scenes are metres to tens of metres from the camera
        raise ValueError(f"{name}: median depth {median:.3g} is not a plausible distance in metres")


def write(job: DepthJob, renderer: DepthRenderer) -> int:
    """Renders every training view of the job and writes it in the common format. Returns the number of views."""
    partial = job.output.with_name(job.output.name + ".partial")
    shutil.rmtree(partial, ignore_errors=True)
    (partial / DEPTH_DIR).mkdir(parents=True)
    cameras = {}
    covered = pixels = 0
    for frame in renderer.frames(job):
        depth = common_depth(frame)
        check(depth, frame.name)
        covered += int(np.isfinite(depth).sum())
        pixels += depth.size
        np.save(partial / DEPTH_DIR / f"{Path(frame.name).stem}.npy", depth)
        cameras[frame.name] = frame.camera
    if not cameras:
        raise ValueError("the renderer returned no view")
    if covered < 0.1 * pixels:
        raise ValueError(f"only {covered / pixels:.0%} of the pixels have a depth, over all the views")
    (partial / CAMERAS_FILE).write_text(json.dumps(cameras, indent=1) + "\n")
    # Only a complete render replaces the depth maps of an earlier one.
    shutil.rmtree(job.output / DEPTH_DIR, ignore_errors=True)
    job.output.mkdir(parents=True, exist_ok=True)
    (partial / DEPTH_DIR).rename(job.output / DEPTH_DIR)
    (partial / CAMERAS_FILE).replace(job.output / CAMERAS_FILE)
    partial.rmdir()
    return len(cameras)


@contextmanager
def without_venv():
    """nerfbaselines starts the method's conda worker with this process's environment: hide the project's
    .venv from it, as gsbench.train does for training (see environment_without_venv)."""
    saved = dict(os.environ)
    environment = environment_without_venv()  # computed from os.environ, so before clearing it
    os.environ.clear()
    os.environ.update(environment)
    try:
        yield
    finally:
        os.environ.clear()
        os.environ.update(saved)


@dataclass
class NerfbaselinesDepth:
    """For the methods whose nerfbaselines wrapper can render depth: asks it for the "depth" output.

    `nerfbaselines render` cannot be used: it only asks for colour, and stores depth as float16.

    `extension` names one of in_method_env.EXTENSIONS, for the wrappers that cannot render depth in metres by
    themselves: it is loaded into the method's environment and extends its wrapper there.
    """

    backend: str
    convention: DepthConvention
    extension: str | None = None

    @contextmanager
    def method_class(self, method: str):
        from nerfbaselines import backends, build_method_class, get_method_spec  # slow to import

        spec = get_method_spec(method)
        if self.extension is None:
            with build_method_class(spec, backend=self.backend) as method_class:
                yield method_class
            return
        # As nerfbaselines' build_method_class, with the extended class: the worker imports it from this source tree.
        backend = backends.get_backend(spec, self.backend)
        with backend:
            backend.install()
            backend.static_call("site:addsitedir", str(SOURCE_ROOT))
            yield backend.static_call("gsbench.geometry.in_method_env:build", spec, self.extension)

    def frames(self, job: DepthJob) -> Iterator[DepthFrame]:
        from nerfbaselines.datasets import load_dataset

        with without_venv(), self.method_class(job.method) as method_class:
            method = method_class(checkpoint=str(job.checkpoint))
            info = method.get_info()
            # load_features=True: nerfbaselines only scales the cameras to the (downscaled) images when it loads them
            dataset = load_dataset(
                str(job.data), split="train", load_features=True,
                features=info.get("required_features"),
                supported_camera_models=info.get("supported_camera_models"),
            )
            cameras = dataset["cameras"]
            root = Path(dataset["image_paths_root"])
            for i, image_path in enumerate(dataset["image_paths"]):
                camera = cameras[i]
                output = method.render(camera, options={"outputs": ("depth",)})
                width, height = (int(x) for x in camera.image_sizes)
                yield DepthFrame(
                    name=str(Path(image_path).relative_to(root)),
                    width=width, height=height,
                    intrinsics=tuple(float(x) for x in camera.intrinsics),
                    camera_to_world=np.asarray(camera.poses)[:3, :4],
                    depth=np.asarray(output["depth"]),
                    convention=self.convention,
                )


def renderers(backend: str) -> dict[str, DepthRenderer]:
    """The depth renderer of each method, by nerfbaselines method id.

    Each one passes check.check on office: the most frequent rendered / true depth ratio, over ~9,700 ETH3D points,
    is within 2 % of 1 (2d-gaussian-splatting and nerfacto also on terrains, gaussian-splatting 0.96 there).
    - 2d-gaussian-splatting: its wrapper's depth as is.
    - gaussian-splatting, mip-splatting, scaffold-gs: Gaussians painted with their depth ("painted"), as their
      rasterizer cannot render depth.
    - gsplat, nerfacto: their wrapper's depth, brought back from the method's rescaled world to metres.
    - pgsr: its plane depth, not the plane distance its wrapper returns.

    Not listed:
    - instant-ngp: its Z depth, in nerfbaselines' scale, gives ratios that differ by scene (mode 0.70 on office,
      0.80 on terrains) and barely follow the true depth: a wrong scale cannot be told from poor geometry.
    - 3dgs-mcmc: its wrapper returns no depth. Painting gives each Gaussian the depth of its centre, which is right
      for millions of small Gaussians but not for the variant's few thousand large ones (mode 0.73).
    - colmap: its own dense point cloud (fused.ply) is evaluated instead. Its Poisson mesh, rendered, gives
      far-plane values (1e4) in the mesh's holes rather than "nothing rendered".
    - gaussian-opacity-fields: not trained (it needs more than 8 GB).
    """
    return {
        "2d-gaussian-splatting": NerfbaselinesDepth(backend, "z"),
        "gaussian-splatting": NerfbaselinesDepth(backend, "z", "painted"),
        "mip-splatting": NerfbaselinesDepth(backend, "z", "painted"),
        "scaffold-gs": NerfbaselinesDepth(backend, "z", "painted"),
        "gsplat": NerfbaselinesDepth(backend, "z", "gsplat"),
        "nerfacto": NerfbaselinesDepth(backend, "ray", "nerfstudio"),
        "pgsr": NerfbaselinesDepth(backend, "z", "pgsr"),
    }


def latest_checkpoint(run: Path) -> Path | None:
    checkpoints = sorted(run.glob("checkpoint-*"), key=lambda path: int(path.name.split("-")[1]))
    return checkpoints[-1] if checkpoints else None


def plan(runs: list[str], scenes: list[str], settings: Settings) -> list[DepthJob]:
    """The jobs for the trained runs among RUNS × SCENES, where a run is a directory of <output>.

    The method comes from the checkpoint, not from the directory's name, so a run trained with other settings can
    sit beside the default one: e.g. 3dgs-mcmc-no-growth, a link to the 3dgs-mcmc run without cap_max.
    """
    jobs = []
    for name in runs:
        for scene in scenes:
            run = settings.output_dir / name / scene
            if checkpoint := latest_checkpoint(run):
                method = json.loads((checkpoint / "nb-info.json").read_text())["method"]
                jobs.append(DepthJob(method, name, scene, checkpoint, settings.dataset_dir / scene, run / "geometry"))
    return jobs
