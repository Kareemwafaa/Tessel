"""Default backend: Zero123++ multi-view diffusion, then a reconstructor.

segmented image --(Zero123++)--> 6 views --(U^2-Net)--> 6 masks
    --> reconstruction, one of:
          instantmesh  feed-forward LRM + FlexiCubes, ~10 s (default)
          neus         per-object NeuS fit + marching cubes, minutes ("classic")
          photo        instantmesh, then the photo's camera is found so that the photo itself
                       can be painted on ("Photo match")
          redraw       photo, and the parts of the views it contradicts are drawn again
                       ("Check and redraw", experimental, benchmark and API only)
    --> cleanup (floaters, holes, Taubin smoothing, quadric decimation)
    --> texture baked from the 6 views (with photo and redraw, also from the photo) --> .glb
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image

from ..pipeline import cameras, multiview, postprocess, segmentation
from .base import PHOTO_METHODS, RECONSTRUCTORS, GenerateOptions, ProgressFn, resolve_device

if TYPE_CHECKING:
    import trimesh

    from ..pipeline.photo_check import PhotoCamera
    from ..pipeline.redraw import Round

log = logging.getLogger(__name__)

# Share of the progress bar for each stage (rough timings on a GPU).
_MV = (0.05, 0.30)
_RECON = (0.35, 0.80)
_CLEAN = 0.82
_TEXTURE = 0.88

# Taubin iterations when the request does not say. NeuS surfaces are noisier.
_SMOOTHING = {"instantmesh": 5, "neus": 10}

# "redraw": diffusion steps of a full schedule (a round runs only its last part). "photo" and
# "redraw": how well the mesh's outline must fit the photo's before the photo is painted on.
_REDRAW_STEPS = 40
_PAINT_MIN_IOU = 0.8


@dataclass
class Reconstruction:
    """A cleaned mesh and what is needed to texture it."""

    mesh: trimesh.Trimesh
    colors: np.ndarray | None
    views: np.ndarray  # the views it was built from (redraw changes them)
    masks: np.ndarray
    photo_camera: PhotoCamera | None = None  # set when the photo can be painted on
    rounds: list[Round] = field(default_factory=list)  # redraw only, for the benchmark


class MultiViewBackend:
    name = "multiview"

    def __init__(
        self,
        model_id: str,
        pipeline_id: str,
        device: str,
        unet: str = "instantmesh",
        instantmesh_variant: str = "large",
        preload_instantmesh: bool = True,
        low_vram: bool | None = None,
        instantmesh_grid_res: int | None = None,
    ) -> None:
        self.device = resolve_device(device)
        self.generator = multiview.Zero123PlusGenerator(model_id, pipeline_id, self.device, unet=unet)
        self.instantmesh_variant = instantmesh_variant
        self.preload_instantmesh = preload_instantmesh
        self.instantmesh_grid_res = instantmesh_grid_res
        # None = decide from the GPU: under 20 GiB (a free T4 has 15), move Zero123++
        # to CPU RAM while reconstructing.
        self.low_vram = _small_gpu(self.device) if low_vram is None else low_vram
        self._lrm = None

    @property
    def lrm(self):
        if self._lrm is None:
            from ..pipeline.instantmesh import InstantMeshReconstructor

            self._lrm = InstantMeshReconstructor(
                self.instantmesh_variant, self.device, grid_res=self.instantmesh_grid_res
            )
        return self._lrm

    def load(self) -> None:
        self.generator.load()
        if self.preload_instantmesh:
            self.lrm.load()

    # --- reconstructors -------------------------------------------------------------
    def _instantmesh(self, view_arr, mask_arr, progress) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        progress(_RECON[0], "reconstructing")
        _free_cuda_cache()
        bg = view_arr[mask_arr < 0.5]
        if bg.size:
            # For diagnosis: InstantMesh expects exactly 1.0 here (we force it below).
            log.info("view background brightness before whitening: mean %.3f", float(bg.mean()))
        out = self.lrm.reconstruct(multiview.whiten_background(view_arr, mask_arr))
        return out.vertices, out.faces, out.vertex_colors

    def _neus(self, view_arr, mask_arr, options: GenerateOptions, progress) -> tuple[np.ndarray, ...]:
        from ..pipeline import meshing, reconstruct

        progress(_RECON[0], "reconstructing")
        cfg = reconstruct.ReconConfig(iters=options.recon_iters)
        model = reconstruct.reconstruct(
            view_arr,
            mask_arr,
            cameras.zero123pp_cameras(view_arr.shape[1]),
            cfg,
            device=self.device,
            progress=lambda f: progress(_RECON[0] + f * (_RECON[1] - _RECON[0]), "reconstructing"),
            seed=options.seed or 0,
        )
        progress(_RECON[1], "meshing")
        mesh = meshing.extract_mesh(model, options.mc_resolution, device=self.device)
        return np.asarray(mesh.vertices), np.asarray(mesh.faces), np.asarray(mesh.visual.vertex_colors)

    # --- the job, in steps (the benchmark calls the steps one by one) -----------------
    def make_views(
        self,
        image: Image.Image,
        options: GenerateOptions,
        progress: ProgressFn | None = None,
        grid_path: Path | None = None,
    ) -> tuple[list[Image.Image], np.ndarray, np.ndarray]:
        """Zero123++ views of the segmented input, and a silhouette mask per view.
        The views are saved to `grid_path` as soon as they exist, so they can be
        shown while the rest runs.
        Returns (views, (6, H, W, 3) float views in [0, 1], (6, H, W) masks)."""
        progress = progress or _no_progress
        progress(_MV[0], "multiview")
        views = self.generator.generate(image, steps=options.diffusion_steps, seed=options.seed)
        if grid_path is not None:
            multiview.make_grid(views).save(grid_path)
        if self.low_vram:
            self.generator.offload()
        progress(_MV[1], "segmenting_views")
        mask_arr = np.stack([segmentation.view_mask(v) for v in views])
        return views, multiview.views_to_arrays(views), mask_arr

    def reconstruct_views(
        self,
        view_arr: np.ndarray,
        mask_arr: np.ndarray,
        options: GenerateOptions,
        progress: ProgressFn | None = None,
    ):
        """Views -> cleaned z-up mesh, with the reconstructor's per-vertex colours.
        Returns (trimesh.Trimesh, (N, 3|4) uint8 colours or None)."""
        progress = progress or _no_progress
        method = options.reconstructor
        if method not in RECONSTRUCTORS:
            raise ValueError(f"Unknown reconstructor {method!r}")
        if method in PHOTO_METHODS:
            raise ValueError(f"{method!r} also needs the photo: call reconstruct()")
        if method == "instantmesh":
            verts, faces, colors = self._instantmesh(view_arr, mask_arr, progress)
        else:
            verts, faces, colors = self._neus(view_arr, mask_arr, options, progress)
        progress(_CLEAN, "meshing")
        smooth = options.smooth_iters if options.smooth_iters is not None else _SMOOTHING[method]
        return postprocess.clean_mesh(
            verts,
            faces,
            colors,
            postprocess.CleanupConfig(smooth_iterations=smooth, target_faces=options.target_faces),
        )

    def reconstruct(
        self,
        image: Image.Image,
        view_arr: np.ndarray,
        mask_arr: np.ndarray,
        options: GenerateOptions,
        progress: ProgressFn | None = None,
    ) -> Reconstruction:
        """reconstruct_views() for every method, including those that look at the photo."""
        progress = progress or _no_progress
        if options.reconstructor in PHOTO_METHODS:
            return self._match_photo(image, view_arr, mask_arr, options, progress)
        mesh, colors = self.reconstruct_views(view_arr, mask_arr, options, progress)
        return Reconstruction(mesh, colors, view_arr, mask_arr)

    def _match_photo(self, image, view_arr, mask_arr, options: GenerateOptions, progress) -> Reconstruction:
        from ..pipeline import photo_check, redraw

        base = replace(options, reconstructor="instantmesh")
        if not photo_check.has_silhouette(image):
            log.warning("the photo's background was not removed, so there is no outline to check against")
            return Reconstruction(*self.reconstruct_views(view_arr, mask_arr, base, progress), view_arr, mask_arr)

        def draw_again(keep, guide, disputed, strength, index):
            views = self.generator.redraw(
                image,
                keep,
                guide,
                disputed,
                strength=strength,
                steps=min(_REDRAW_STEPS, options.diffusion_steps),
                # A rejected round must not be drawn again identically.
                seed=None if options.seed is None else options.seed + 1000 * index,
            )
            if self.low_vram:
                self.generator.offload()
            return multiview.views_to_arrays(views), np.stack([segmentation.view_mask(v) for v in views])

        rounds = options.reconstructor == "redraw"  # otherwise only find the photo's camera

        def round_progress(f: float) -> None:
            if rounds:
                progress(_RECON[0] + f * (_CLEAN - _RECON[0]), "redrawing")

        progress(_RECON[0], "reconstructing")
        result = redraw.check_and_redraw(
            image,
            view_arr,
            mask_arr,
            cameras.zero123pp_cameras(view_arr.shape[1]),
            lambda v, m: self.reconstruct_views(v, m, base),
            draw_again,
            config=None if rounds else redraw.RedrawConfig(strengths=()),
            progress=round_progress,
        )
        best = result.best
        if rounds:
            log.info("redraw: using round %d of %d", best.index, len(result.rounds) - 1)
        camera = best.fit.camera if best.fit.iou >= _PAINT_MIN_IOU else None
        return Reconstruction(best.mesh, best.colors, best.views, best.masks, camera, result.rounds)

    def texture(
        self,
        image: Image.Image,
        recon: Reconstruction,
        options: GenerateOptions,
        albedo_scale: float | None = None,
    ) -> trimesh.Trimesh:
        """Bake the texture. `albedo_scale`: brightness relative to the photo (None = the default)."""
        from ..pipeline.photo_paint import make_painter
        from ..pipeline.texturing import ALBEDO_SCALE, bake_texture

        verts, faces = np.asarray(recon.mesh.vertices), np.asarray(recon.mesh.faces)
        return bake_texture(
            verts,
            faces,
            recon.views,
            cameras.zero123pp_cameras(recon.views.shape[1]),
            masks=recon.masks,
            vertex_colors=recon.colors,
            resolution=options.texture_size,
            reference=_object_pixels(image),
            color_match=options.color_match,
            albedo_scale=ALBEDO_SCALE if albedo_scale is None else albedo_scale,
            repaint=make_painter(recon.photo_camera, verts, faces, image) if recon.photo_camera else None,
        )

    def generate(
        self,
        image: Image.Image,
        options: GenerateOptions,
        out_dir: Path,
        progress: ProgressFn,
    ) -> None:
        from ..pipeline import meshing

        method = options.reconstructor
        if method not in RECONSTRUCTORS:
            raise ValueError(f"Unknown reconstructor {method!r}")
        t0 = time.monotonic()
        _, view_arr, mask_arr = self.make_views(image, options, progress, out_dir / "views.png")
        t1 = time.monotonic()

        recon = self.reconstruct(image, view_arr, mask_arr, options, progress)
        mesh = recon.mesh
        t3 = time.monotonic()

        if options.texture:
            progress(_TEXTURE, "texturing")
            mesh = self.texture(image, recon, options)
        elif recon.colors is not None:
            mesh.visual.vertex_colors = recon.colors
        progress(0.97, "export")
        meshing.export_glb(mesh, out_dir / "result.glb")
        log.info(
            "%s: multiview %.1fs, reconstruction + cleanup %.1fs, texture %.1fs, %d faces",
            method,
            t1 - t0,
            t3 - t1,
            time.monotonic() - t3,
            len(mesh.faces),
        )


def _no_progress(value: float, stage: str | None = None) -> None:
    pass


# Old name, kept so existing imports keep working.
MultiViewNeuSBackend = MultiViewBackend


def _object_pixels(image: Image.Image, limit: int = 200_000) -> np.ndarray | None:
    """RGB values in [0, 1] of the (segmented) input photo's opaque pixels."""
    rgba = np.asarray(image.convert("RGBA"), dtype=np.float64) / 255.0
    px = rgba[rgba[..., 3] > 0.5][:, :3]
    if len(px) < 100:
        return None
    if len(px) > limit:
        px = px[np.random.default_rng(0).choice(len(px), limit, replace=False)]
    return px


def _small_gpu(device: str, threshold_gib: float = 20.0) -> bool:
    if not device.startswith("cuda"):
        return False
    try:
        import torch

        return torch.cuda.get_device_properties(0).total_memory / 2**30 < threshold_gib
    except Exception:  # pragma: no cover - no torch or no GPU
        return False


def _free_cuda_cache() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:  # pragma: no cover
        pass
