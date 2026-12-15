"""Depth renders that run inside a method's own environment, next to its nerfbaselines wrapper.

Some wrappers cannot render depth, or return something else than depth in the ETH3D frame (see
depth.renderers). The classes built here extend those wrappers with a "depth" output: Z depth in metres, NaN where
less than half of the pixel is covered.

This module is imported by nerfbaselines' worker, in the method's environment (Python 3.9, the method's own torch),
so it only imports what every environment has, and imports the rest inside the functions that use it.
"""

import contextlib
import importlib
import math
import sys

# Below this accumulated opacity, a pixel shows mostly background: its depth is not a surface.
MIN_ACCUMULATION = 0.5


def _import(path):
    module, name = path.split(":")
    obj = importlib.import_module(module)
    for part in name.split("."):
        obj = getattr(obj, part)
    return obj


@contextlib.contextmanager
def _patched(owner, name, value):
    old = getattr(owner, name)
    setattr(owner, name, value)
    try:
        yield
    finally:
        setattr(owner, name, old)


def _masked_depth(depth_sum, accumulation):
    """Z depth from the accumulated Z and opacity, numpy float32, NaN where the pixel is mostly empty."""
    import numpy as np

    depth_sum = np.asarray(depth_sum, dtype=np.float32)
    accumulation = np.asarray(accumulation, dtype=np.float32)
    depth = np.full(depth_sum.shape, np.nan, dtype=np.float32)
    covered = accumulation >= MIN_ACCUMULATION
    depth[covered] = depth_sum[covered] / accumulation[covered]
    return depth


def _painting_rasterizer(real, captured):
    """A stand-in for diff_gaussian_rasterization's GaussianRasterizer that also renders Z depth.

    It renders the image as usual, then twice more with every Gaussian painted in a flat value instead of its
    colour, over a black background: once with its Z depth in the camera, once with 1. The first gives the
    opacity-weighted sum of the depths, the second the accumulated opacity; their ratio is the pixel's depth.
    Every method built on this rasterizer (gaussian-splatting, mip-splatting, scaffold-gs, 3dgs-mcmc) gives its
    Gaussians to it already filtered, so the depth sees exactly the Gaussians that the colour does.
    """
    import torch

    class PaintingRasterizer:
        def __init__(self, raster_settings):
            self._settings = raster_settings
            self._inner = real(raster_settings=raster_settings)

        def __getattr__(self, name):  # e.g. markVisible, used by scaffold-gs to pick anchors
            return getattr(self._inner, name)

        def __call__(self, *args, **kwargs):
            out = self._inner(*args, **kwargs)
            means = kwargs["means3D"] if "means3D" in kwargs else args[0]
            view = self._settings.viewmatrix  # world -> camera, transposed: camera = [x, 1] @ view
            z = means @ view[:3, 2] + view[3, 2]
            black = real(raster_settings=self._settings._replace(bg=torch.zeros_like(self._settings.bg)))

            def paint(values):
                painted = dict(kwargs, shs=None, colors_precomp=values[:, None].repeat(1, 3).contiguous())
                return black(*args, **painted)[0][0]

            captured["depth_sum"] = paint(z).cpu().numpy()
            captured["accumulation"] = paint(torch.ones_like(z)).cpu().numpy()
            return out

    return PaintingRasterizer


def _with_painted_depth(base):
    """For wrappers whose renderer module is `gaussian_renderer` with diff_gaussian_rasterization."""

    class PaintedDepth(base):
        def render(self, camera, *, options=None):
            outputs = (options or {}).get("outputs") or ()
            if "depth" not in outputs:
                return super().render(camera, options=options)
            renderer = sys.modules["gaussian_renderer"]
            captured = {}
            painting = _painting_rasterizer(renderer.GaussianRasterizer, captured)
            with _patched(renderer, "GaussianRasterizer", painting):
                out = dict(super().render(camera, options=dict(options, outputs=("color",))))
            depth = _masked_depth(captured["depth_sum"], captured["accumulation"])
            scale = getattr(getattr(self, "dataset", None), "scale_coords", None)  # the wrapper may scale the world
            out["depth"] = depth / scale if scale else depth
            out["accumulation"] = captured["accumulation"]
            return out

    return PaintedDepth


def _with_gsplat_depth(base):
    """gsplat's wrapper renders in gsplat's normalized world (rotated, scaled), so its depth is scaled too."""

    class MetricDepth(base):
        def render(self, camera, *, options=None):
            import numpy as np

            out = dict(super().render(camera, options=options))
            if "depth" in out:
                transform = np.asarray(self.runner.parser.transform)
                scale = float(np.linalg.norm(transform[0, :3]))  # a similarity: the same scale on every axis
                depth = np.where(out["accumulation"] >= MIN_ACCUMULATION, out["depth"], np.nan)
                out["depth"] = (depth / scale).astype(np.float32)
            return out

    return MetricDepth


def _with_pgsr_plane_depth(base):
    """PGSR's wrapper returns `rendered_distance`, the distance to each pixel's plane; it also renders `plane_depth`."""

    class PlaneDepth(base):
        def _render(self, camera, *, options=None):
            wrapper = sys.modules[base.__module__]
            real = wrapper.render

            def render_plane_depth(*args, **kwargs):
                package = dict(real(*args, **kwargs))
                package["rendered_distance"] = package["plane_depth"]
                return package

            with _patched(wrapper, "render", render_plane_depth):
                out = super()._render(camera, options=options)
            accumulation = out["accumulation"]
            out["depth"] = out["depth"].masked_fill(accumulation < MIN_ACCUMULATION, math.nan)
            return out

    return PlaneDepth


def _with_ngp_depth(base):
    """instant-ngp can render depth (RenderMode.Depth), but nerfbaselines' wrapper has it commented out."""

    class NgpDepth(base):
        def render(self, camera, *, options=None):
            import numpy as np

            outputs = (options or {}).get("outputs") or ()
            out = dict(super().render(camera, options=options))
            if "depth" not in outputs:
                return out
            testbed = self.testbed
            resolution = testbed.nerf.training.dataset.metadata[0].resolution
            old_mode = testbed.render_mode
            testbed.render_mode = self.RenderMode.Depth
            try:
                rendered = np.array(testbed.render(resolution[0], resolution[1], 8, True))
            finally:
                testbed.render_mode = old_mode
            # instant-ngp shades each sample with its Z depth divided by its own scale (testbed_nerf.cu), so the
            # image holds the opacity-weighted Z depth in nerfbaselines' scaled frame (dataparser_scale)
            accumulation = out["accumulation"]
            scale = float(self.dataparser_params["dataparser_scale"])
            out["depth"] = _masked_depth(rendered[..., 0] / scale, accumulation)
            return out

    return NgpDepth


def _with_nerfstudio_depth(base):
    """nerfstudio scales the scene (dataparser_scale); nerfbaselines' wrapper returns the depth in that scale."""

    class MetricDepth(base):
        def render(self, camera, *, options=None):
            import numpy as np

            out = dict(super().render(camera, options=options))
            if "depth" in out:
                scale = float(self._trainer.pipeline.datamanager.train_dataparser_outputs.dataparser_scale)
                accumulation = np.squeeze(out["accumulation"], -1)  # H×W×1 here
                depth = np.where(accumulation >= MIN_ACCUMULATION, out["depth"], np.nan)
                out["depth"] = (depth / scale).astype(np.float32)
            return out

    return MetricDepth


EXTENSIONS = {
    "painted": _with_painted_depth,
    "gsplat": _with_gsplat_depth,
    "pgsr": _with_pgsr_plane_depth,
    "instant-ngp": _with_ngp_depth,
    "nerfstudio": _with_nerfstudio_depth,
}


def build(spec, extension):
    """The method class of `spec`, extended with `extension`, wrapped the way nerfbaselines wraps its own."""
    from nerfbaselines._method_utils import _wrap_method_class

    base = _import(spec["method_class"])
    return _wrap_method_class(EXTENSIONS[extension](base), spec)
