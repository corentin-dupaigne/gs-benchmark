"""Turn ETH3D archives from the inbox into scenes nerfbaselines can train on.

Each scene <name> needs two archives, anywhere in the inbox:
    <name>_dslr_undistorted.7z    images and COLMAP calibration
    <name>_dslr_scan_eval.7z      laser scans for evaluation

and becomes:
    <dataset>/<name>/
        dslr_scan_eval/
        sparse/                   COLMAP model
        images/                   shrunk by DOWNSCALE_FACTOR
        nb-info.json, train_list.txt, test_list.txt

A prepared scene's archives are then deleted from the inbox.
"""

import json
import shutil
import subprocess
import tempfile
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path

from PIL import Image

from gsbench.config import Settings

MARKER = "_dslr_"
REQUIRED = ("undistorted", "scan_eval")
IMAGE_SUBDIR = "dslr_images_undistorted"


def scan_inbox(inbox: Path) -> dict[str, dict[str, Path]]:
    """{scene: {kind: archive}} for every *_dslr_*.7z in the inbox and its subfolders."""
    scenes = defaultdict(dict)
    for archive in sorted(inbox.rglob(f"*{MARKER}*.7z")):
        scene, _, kind = archive.stem.partition(MARKER)
        scenes[scene][kind] = archive
    return dict(scenes)


def missing_archives(scenes: dict[str, dict[str, Path]]) -> list[str]:
    return [f"{scene}{MARKER}{kind}.7z" for scene, archives in scenes.items() for kind in REQUIRED if kind not in archives]


@contextmanager
def extract(archive: Path, scene: str, workdir: Path):
    """Extract an archive into a temporary folder and yield its <scene>/ folder."""
    with tempfile.TemporaryDirectory(dir=workdir) as tmp:
        subprocess.run(["7z", "x", "-y", "-bso0", "-bsp0", f"-o{tmp}", str(archive)], check=True)
        yield Path(tmp) / scene


def downscale_images(images_dir: Path, factor: int) -> None:
    """Shrink every image by factor, in place.

    The COLMAP cameras keep their full size: nerfbaselines scales them to match
    the images, using the downscale_factor written in nb-info.json.
    """
    if factor == 1:
        return
    for path in images_dir.iterdir():
        with Image.open(path) as image:
            small = image.resize((round(image.width / factor), round(image.height / factor)), Image.Resampling.LANCZOS)
        small.save(path, quality=95)


def prepare_scene(scene: str, archives: dict[str, Path], settings: Settings) -> Path:
    out = settings.dataset_dir / scene
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)

    with extract(archives["scan_eval"], scene, out) as content:
        shutil.move(content / "dslr_scan_eval", out / "dslr_scan_eval")
    with extract(archives["undistorted"], scene, out) as content:
        shutil.move(content / "dslr_calibration_undistorted", out / "sparse")
        shutil.move(content / "images" / IMAGE_SUBDIR, out / "images")

    # The images now sit directly in images/, so drop their subfolder from the COLMAP model.
    images_txt = out / "sparse" / "images.txt"
    images_txt.write_text(images_txt.read_text().replace(f"{IMAGE_SUBDIR}/", ""))

    downscale_images(out / "images", settings.downscale_factor)

    info = {"loader": "colmap", "id": "eth3d", "scene": scene, "downscale_factor": settings.downscale_factor}
    (out / "nb-info.json").write_text(json.dumps(info, indent=2) + "\n")

    # Every test_every-th image (sorted by name, starting with the first) is for testing.
    images = sorted(path.name for path in (out / "images").iterdir())
    test = images[:: settings.test_every]
    train = [name for name in images if name not in test]
    (out / "train_list.txt").write_text("".join(f"{name}\n" for name in train))
    (out / "test_list.txt").write_text("".join(f"{name}\n" for name in test))
    return out


def clean_inbox(scene: str, archives: dict[str, Path], inbox: Path) -> None:
    """Delete the scene's files next to its archives, then the inbox folders left empty."""
    for folder in {archive.parent for archive in archives.values()}:
        for item in folder.glob(f"{scene}{MARKER}*"):
            shutil.rmtree(item) if item.is_dir() else item.unlink()
    for folder in sorted(inbox.rglob("*"), reverse=True):  # children before their parents
        if folder.is_dir() and not any(folder.iterdir()):
            folder.rmdir()


def prepare_all(settings: Settings, log=print) -> None:
    scenes = scan_inbox(settings.inbox_dir)
    if not scenes:
        raise ValueError(f"no archives in {settings.inbox_dir}")
    if missing := missing_archives(scenes):
        raise ValueError(f"missing archives, nothing was prepared: {', '.join(missing)}")

    for scene, archives in sorted(scenes.items()):
        log(f"preparing {scene}")
        prepare_scene(scene, archives, settings)
        clean_inbox(scene, archives, settings.inbox_dir)
    log("done")
