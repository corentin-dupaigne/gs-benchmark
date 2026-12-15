"""Step 2 of the geometry evaluation: the surface of a trained model, as a point cloud for ETH3D's evaluation.

Every run ends with the same file, whatever the method:

    <output>/<run>/<scene>/geometry/surface.ply   points in the ETH3D frame, in metres

For the methods with depth maps (step 1), the surface is extracted as 2DGS's own scripts do for its benchmarks
(render.py, extract_mesh_bounded and post_process_mesh): the depth maps of the training views are fused in Open3D's
TSDF volume, its zero level is meshed with marching cubes, and only the largest connected parts are kept. The
vertices of that mesh are the surface points.

2DGS picks the voxel size and the depth range by hand for each dataset (DTU, Tanks and Temples); its automatic
choice assumes cameras around an object and gives 0.5 m on ETH3D. Here they are set from ETH3D itself, see below.

COLMAP makes its own dense point cloud, fused.ply, from its multi-view stereo depth maps: that is its surface.
"""

import json
import shutil
from pathlib import Path

import numpy as np

from gsbench.geometry.check import observations, passed
from gsbench.geometry.depth import CAMERAS_FILE, DEPTH_DIR

SURFACE_FILE = "surface.ply"
COLMAP_FUSED_FILE = "fused.ply"  # where gsbench expects COLMAP's dense point cloud, in the run's geometry directory

VOXEL = 0.01  # metres: ETH3D's finest tolerance
# Open3D's volume takes 32 bytes per voxel: at 1 cm, delivery_area needs more than 26 GB. At 2 cm, a quarter of that.
# Its images (downscaled 6×) see 1.2 cm per pixel at its median depth (7 m) and 3 cm at 18 m, so 1 cm voxels would
# add little there. Its 1 cm scores are lowered for every fused method, but not for COLMAP's own point cloud.
VOXEL_BY_SCENE = {"delivery_area": 0.02}
TRUNCATION_IN_VOXELS = 4  # 2DGS's benchmark scripts: 0.004 / 0.016
# Depths beyond the distance that covers this share of the ETH3D points seen in the views are not fused:
# 4 m on office, 19 m on terrains, 32 m on delivery_area.
DEPTH_RANGE_QUANTILE = 0.99
CLUSTERS_KEPT = 50  # 2DGS's default; its DTU and Tanks and Temples scripts keep 1, as their ground truth is one object
MIN_CLUSTER_TRIANGLES = 50  # 2DGS drops smaller parts even among those kept


def depth_range(geometry: Path, sparse: Path) -> float:
    """The depth, along the cameras' Z axes, that covers DEPTH_RANGE_QUANTILE of the ETH3D points seen in the views."""
    seen = observations(sparse)
    depths = []
    for name, camera in json.loads((geometry / CAMERAS_FILE).read_text()).items():
        camera_to_world = np.array(camera["camera_to_world"])
        z = ((seen[name] - camera_to_world[:, 3]) @ camera_to_world[:, :3])[:, 2]
        depths.append(z[z > 0])
    return float(np.quantile(np.concatenate(depths), DEPTH_RANGE_QUANTILE))


def voxel(scene: str) -> float:
    return VOXEL_BY_SCENE.get(scene, VOXEL)


RAW_MESH_FILE = "partial-tsdf-mesh.ply"


def fuse(geometry: Path, sparse: Path) -> int:
    """Fuses the depth maps in `geometry` into surface.ply. Returns the number of points.

    `sparse` is the prepared scene's COLMAP model, dataset/<scene>/sparse.

    The volume is built in a child process, which writes its mesh to disk before exiting: the volume of an outdoor
    scene takes most of the RAM (about 25 GB for delivery_area), and a process does not give its memory back
    to the system once done with it, which left too little for the cleaning.
    """
    import multiprocessing

    import open3d as o3d  # slow to import, so only when needed

    if not passed(geometry):
        raise ValueError("the depth maps did not pass their check: run the depth step again once fixed")
    raw = geometry / RAW_MESH_FILE
    child = multiprocessing.get_context("spawn").Process(target=_integrate, args=(geometry, sparse, raw))
    child.start()
    child.join()
    if child.exitcode != 0:
        raise RuntimeError(f"the TSDF fusion failed (exit code {child.exitcode}; -9: out of memory)")
    mesh = o3d.io.read_triangle_mesh(str(raw))
    raw.unlink()
    mesh = keep_largest_parts(mesh)
    if not len(mesh.vertices):
        raise ValueError("the fused volume has no surface")
    points = np.asarray(mesh.vertices)
    return _write(geometry, lambda path: write_ply(path, points), len(points))


def _integrate(geometry: Path, sparse: Path, mesh_path: Path) -> None:
    """Fuses the depth maps in Open3D's TSDF volume and writes its mesh to `mesh_path`."""
    import open3d as o3d

    max_depth = depth_range(geometry, sparse)
    size = voxel(sparse.parent.name)
    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=size, sdf_trunc=TRUNCATION_IN_VOXELS * size,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.NoColor,
    )
    for name, camera in json.loads((geometry / CAMERAS_FILE).read_text()).items():
        depth = np.nan_to_num(np.load(geometry / DEPTH_DIR / f"{Path(name).stem}.npy"), nan=0.0)  # 0: not fused
        width, height = camera["width"], camera["height"]
        # Open3D puts pixel centres at integer coordinates, nerfbaselines and COLMAP at +0.5
        intrinsic = o3d.camera.PinholeCameraIntrinsic(
            width, height, camera["fx"], camera["fy"], camera["cx"] - 0.5, camera["cy"] - 0.5,
        )
        image = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(np.zeros((height, width, 3), dtype=np.uint8)),
            o3d.geometry.Image(np.ascontiguousarray(depth, dtype=np.float32)),
            depth_scale=1.0, depth_trunc=max_depth, convert_rgb_to_intensity=False,
        )
        camera_to_world = np.vstack([np.array(camera["camera_to_world"]), [0, 0, 0, 1]])
        volume.integrate(image, intrinsic, np.linalg.inv(camera_to_world))
    if not o3d.io.write_triangle_mesh(str(mesh_path), volume.extract_triangle_mesh()):
        raise OSError(f"could not write {mesh_path}")


def write_ply(path: Path, points: np.ndarray) -> None:
    """Writes `points` as a PLY of float coordinates.

    Open3D writes doubles, and ETH3D's tool (through PCL) misreads double coordinates: it then scores points
    that are not where they should be, and runs for hours.
    """
    header = f"ply\nformat binary_little_endian 1.0\nelement vertex {len(points)}\n"
    header += "".join(f"property float {axis}\n" for axis in "xyz") + "end_header\n"
    with open(path, "wb") as file:
        file.write(header.encode("ascii"))
        file.write(np.ascontiguousarray(points, dtype="<f4").tobytes())


def keep_largest_parts(mesh):
    """2DGS's post_process_mesh: removes all but the CLUSTERS_KEPT largest connected parts, floaters among them."""
    clusters, triangles_per_cluster, _ = mesh.cluster_connected_triangles()
    clusters, triangles_per_cluster = np.asarray(clusters), np.asarray(triangles_per_cluster)
    if not len(triangles_per_cluster):
        return mesh
    smallest_kept = np.sort(triangles_per_cluster)[-min(CLUSTERS_KEPT, len(triangles_per_cluster))]
    mesh.remove_triangles_by_mask(triangles_per_cluster[clusters] < max(smallest_kept, MIN_CLUSTER_TRIANGLES))
    mesh.remove_unreferenced_vertices()
    mesh.remove_degenerate_triangles()
    return mesh


def colmap(geometry: Path) -> int:
    """Uses COLMAP's dense point cloud, fused.ply in `geometry`, as its surface. Returns the number of points."""
    fused = geometry / COLMAP_FUSED_FILE
    if not fused.exists():
        raise ValueError(f"no {fused}: train colmap again and keep the fused.ply its dense step writes")
    header = fused.read_bytes()[:1000].decode("ascii", "replace")
    points = int(next(line.split()[2] for line in header.splitlines() if line.startswith("element vertex")))
    return _write(geometry, lambda path: shutil.copyfile(fused, path), points)


def _write(geometry: Path, save, points: int) -> int:
    partial = geometry / ("partial-" + SURFACE_FILE)
    save(partial)
    partial.replace(geometry / SURFACE_FILE)  # only a complete file replaces an earlier one
    return points
