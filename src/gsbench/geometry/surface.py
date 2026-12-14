"""Step 2 of the geometry evaluation: the surface of a trained model, as a point cloud for ETH3D's evaluation.

Every run ends with the same file, whatever the method:

    <output>/<run>/<scene>/geometry/surface.ply   points in the ETH3D frame, in metres

For the methods with depth maps (step 1), the maps of all the training views are fused in a TSDF volume, the way
the 2DGS and GOF papers extract surfaces, and the points where it crosses zero are kept. Fusing averages the
views: a floater that one view sees in front of a wall is outvoted by the views that see the wall.

COLMAP makes its own dense point cloud, fused.ply, from its multi-view stereo depth maps: that is its surface.
"""

import json
import shutil
from pathlib import Path

import numpy as np

from gsbench.geometry.check import passed
from gsbench.geometry.depth import CAMERAS_FILE, DEPTH_DIR

SURFACE_FILE = "surface.ply"
COLMAP_FUSED_FILE = "fused.ply"  # where gsbench expects COLMAP's dense point cloud, in the run's geometry directory

# ETH3D's tolerances go down to 1 cm; the surface points are interpolated between voxel centres, so they are
# placed finer than the voxel.
VOXEL = 0.01
# How far behind and in front of each depth a view updates the volume: a few voxels, so that thin surfaces seen from
# both sides do not erase each other.
TRUNCATION = 4 * VOXEL
# Depths further than this are not fused: far surfaces are seen at several voxels per pixel, and ETH3D's ground
# truth covers the scene around the cameras.
MAX_DEPTH = 30.0
CHUNK = 4_000_000  # voxels projected at once, to bound memory


class Views:
    """The depth maps of a run with their cameras, as numpy arrays."""

    def __init__(self, geometry: Path):
        self.cameras = json.loads((geometry / CAMERAS_FILE).read_text())
        self.geometry = geometry

    def __iter__(self):
        for name, camera in self.cameras.items():
            depth = np.load(self.geometry / DEPTH_DIR / f"{Path(name).stem}.npy")
            depth[~(depth <= MAX_DEPTH)] = np.nan  # also turns NaN comparisons into NaN, kept as is
            camera_to_world = np.array(camera["camera_to_world"])
            yield camera, depth, camera_to_world[:, :3], camera_to_world[:, 3]


def voxel_keys(points: np.ndarray) -> np.ndarray:
    """One int64 per voxel containing each point: 21 bits per axis, ±10 km at 1 cm."""
    index = np.floor(points / VOXEL).astype(np.int64) + (1 << 20)
    return (index[:, 0] << 42) | (index[:, 1] << 21) | index[:, 2]


def voxel_centres(keys: np.ndarray) -> np.ndarray:
    mask = (1 << 21) - 1
    index = np.stack([keys >> 42, (keys >> 21) & mask, keys & mask], axis=1) - (1 << 20)
    return ((index + 0.5) * VOXEL).astype(np.float32)


def near_surface(views: Views) -> np.ndarray:
    """The voxels within the truncation distance of some depth, along its pixel's ray: the only ones that can
    hold the zero crossing. Sorted keys."""
    keys = np.empty(0, dtype=np.int64)
    offsets = np.arange(-TRUNCATION, TRUNCATION + VOXEL / 2, VOXEL / 2)  # half-voxel steps: no voxel is skipped
    for camera, depth, rotation, centre in views:
        v, u = np.nonzero(np.isfinite(depth))
        z = depth[v, u]
        rays = np.stack([(u + 0.5 - camera["cx"]) / camera["fx"], (v + 0.5 - camera["cy"]) / camera["fy"],
                         np.ones_like(z)], axis=1)
        view = [voxel_keys((rays * (z + offset)[:, None]) @ rotation.T + centre) for offset in offsets]
        keys = np.union1d(keys, np.concatenate(view))
    return keys


def integrate(keys: np.ndarray, views: Views) -> tuple[np.ndarray, np.ndarray]:
    """The truncated signed distance of each voxel, averaged over the views that see it, in units of TRUNCATION:
    positive in front of the surface, negative behind it. Also returns the number of views that see each voxel."""
    total = np.zeros(len(keys), dtype=np.float32)
    weight = np.zeros(len(keys), dtype=np.float32)
    for camera, depth, rotation, centre in views:
        height, width = depth.shape
        for start in range(0, len(keys), CHUNK):
            points = (voxel_centres(keys[start:start + CHUNK]) - centre) @ rotation  # world -> camera
            z = points[:, 2]
            in_front = z > 0
            u = np.full(len(z), -1, dtype=np.int64)
            v = np.full(len(z), -1, dtype=np.int64)
            u[in_front] = np.floor(camera["fx"] * points[in_front, 0] / z[in_front] + camera["cx"])
            v[in_front] = np.floor(camera["fy"] * points[in_front, 1] / z[in_front] + camera["cy"])
            seen = in_front & (u >= 0) & (u < width) & (v >= 0) & (v < height)
            index = np.nonzero(seen)[0]
            distance = depth[v[index], u[index]] - z[index]  # projective distance along the camera's Z axis
            # A voxel far behind the depth is hidden from this view: it says nothing about it
            update = np.isfinite(distance) & (distance > -TRUNCATION)
            index = index[update]
            total[start + index] += np.minimum(distance[update] / TRUNCATION, 1.0)
            weight[start + index] += 1
    with np.errstate(invalid="ignore"):
        return total / weight, weight


def zero_crossings(keys: np.ndarray, tsdf: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """The points where the TSDF changes sign between neighbouring voxels, interpolated linearly."""
    seen = weight > 0
    centres = voxel_centres(keys)
    points = []
    for axis, shift in enumerate((42, 21, 0)):
        neighbour = keys + (1 << shift)  # the next voxel along this axis
        position = np.minimum(np.searchsorted(keys, neighbour), len(keys) - 1)
        found = keys[position] == neighbour
        a, b = tsdf, tsdf[position]
        # Across a surface, neighbours differ by about VOXEL / TRUNCATION. A jump of several times that is where a
        # view's truncation band ends, behind an occluder: not a surface.
        crossing = found & seen & seen[position] & (a * b < 0) & (np.abs(a - b) < 1)
        t = a[crossing] / (a[crossing] - b[crossing])
        point = centres[crossing].copy()
        point[:, axis] += t * VOXEL
        points.append(point)
    return np.concatenate(points)


def write_ply(path: Path, points: np.ndarray) -> None:
    header = (f"ply\nformat binary_little_endian 1.0\nelement vertex {len(points)}\n"
              "property float x\nproperty float y\nproperty float z\nend_header\n")
    with path.open("wb") as file:
        file.write(header.encode("ascii"))
        file.write(np.ascontiguousarray(points, dtype="<f4").tobytes())


def fuse(geometry: Path) -> int:
    """Fuses the depth maps in `geometry` into surface.ply. Returns the number of points."""
    if not passed(geometry):
        raise ValueError("the depth maps did not pass their check: run the depth step again once fixed")
    views = Views(geometry)
    keys = near_surface(views)
    tsdf, weight = integrate(keys, views)
    points = zero_crossings(keys, tsdf, weight)
    if not len(points):
        raise ValueError("the fused volume has no surface")
    return _write(geometry, lambda path: write_ply(path, points), len(points))


def colmap(geometry: Path) -> int:
    """Uses COLMAP's dense point cloud, fused.ply in `geometry`, as its surface. Returns the number of points."""
    fused = geometry / COLMAP_FUSED_FILE
    if not fused.exists():
        raise ValueError(f"no {fused}: train colmap again and keep the fused.ply its dense step writes")
    header = fused.read_bytes()[:1000].decode("ascii", "replace")
    points = int(next(line.split()[2] for line in header.splitlines() if line.startswith("element vertex")))
    return _write(geometry, lambda path: shutil.copyfile(fused, path), points)


def _write(geometry: Path, save, points: int) -> int:
    partial = geometry / (SURFACE_FILE + ".partial")
    save(partial)
    partial.replace(geometry / SURFACE_FILE)  # only a complete file replaces an earlier one
    return points
