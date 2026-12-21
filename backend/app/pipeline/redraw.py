"""The "Check and redraw" loop: draw, check against the photo, redraw what is wrong.

A single pass of Zero123++ is one sample from the many objects the photo could
show, and InstantMesh turns it into a mesh whether or not the six views agree
with each other or with the photo. The benchmark says that is where the quality
goes: with perfect views the same reconstructor gets 98% of the surface right,
with generated views 79%. So, for each round:

  1. Check (photo_check.py). Find the photo's camera, then mark the areas of
     each view that the photo or the other views contradict.
  2. Redraw only those (Zero123PlusGenerator.redraw). The mesh, wearing the
     photo's colours where the photo sees it, is rendered into the disputed
     areas as a rough guide, noise is added, and Zero123++ denoises it again
     while the undisputed areas are held to the original drawing. The six views
     share one canvas, so the model draws the new parts to fit the kept ones.
     The guide is only a starting point: pasting renders in as the final views is known
     to make results worse (3D-Adapter, Chen et al., 2024), because a render
     repeats the mesh's own mistakes.
  3. Reconstruct from the corrected views, and keep the result only if it
     agrees better with the photo. Round 0 is the plain InstantMesh result, so
     by its own score this mode never ends up worse than where it started.

This module holds the loop and no neural network: the two models come in as
functions, which is also how the tests run it on a CPU.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import trimesh
from PIL import Image

from . import photo_check
from .cameras import Camera
from .errors import MeshingError
from .photo_paint import photo_trust

log = logging.getLogger(__name__)


@dataclass
class RedrawConfig:
    # How much noise each round adds (1 = draw from scratch). The first may change shapes,
    # the second mostly settles details.
    strengths: tuple[float, ...] = (0.7, 0.5)
    min_share: float = 0.02  # nothing to do if less of the object than this is disputed
    min_gain: float = 0.003  # smaller improvements of the score are noise
    min_camera_iou: float = 0.6  # below this the camera is not trusted, nor the photo's complaints


@dataclass
class Round:
    index: int
    mesh: trimesh.Trimesh
    colors: np.ndarray | None  # (N, 3|4) uint8, as the reconstructor returned them
    views: np.ndarray
    masks: np.ndarray
    fit: photo_check.Fit
    score: photo_check.Score
    redrawn_share: float = 0.0
    seconds: float = 0.0


@dataclass
class RedrawResult:
    best: Round
    rounds: list[Round] = field(default_factory=list)


# (views, masks) -> (mesh, colours)
Reconstruct = Callable[[np.ndarray, np.ndarray], tuple[trimesh.Trimesh, "np.ndarray | None"]]
# (views to keep, guide views, disputed cells, strength, round number) -> (new views, new masks)
Redraw = Callable[[np.ndarray, np.ndarray, np.ndarray, float, int], tuple[np.ndarray, np.ndarray]]


def unit_colors(colors: np.ndarray | None, n: int) -> np.ndarray:
    if colors is None or len(colors) != n:
        return np.full((n, 3), 0.5)
    return np.asarray(colors, dtype=np.float64)[:, :3] / 255.0


def _geometry(r: Round) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    verts = np.asarray(r.mesh.vertices, dtype=np.float64)
    return verts, np.asarray(r.mesh.faces, dtype=np.int64), unit_colors(r.colors, len(verts))


def guide_views(r: Round, photo: Image.Image, cameras: list[Camera], use_photo: bool) -> np.ndarray:
    """The mesh drawn at the six poses on white, with the photo's colours where it sees the mesh."""
    verts, faces, colors = _geometry(r)
    if use_photo:
        normals = np.asarray(r.mesh.vertex_normals, dtype=np.float64)
        sampled, trust = photo_trust(r.fit.camera, verts, faces, photo, verts, normals, colors)
        if trust.sum() > 0:
            # Keep the drawing's own exposure, so the new parts match the kept ones.
            sampled = sampled - np.average(sampled - colors, axis=0, weights=trust)
            colors = np.clip(colors + trust[:, None] * (sampled - colors), 0, 1)
    out = []
    for cam in cameras:
        image, sil, _ = photo_check.draw_view(cam, verts, faces, colors)
        out.append(np.where(sil[..., None], image, 1.0))
    return np.stack(out).astype(np.float32)


def check_and_redraw(
    photo: Image.Image,
    views: np.ndarray,
    masks: np.ndarray,
    cameras: list[Camera],
    reconstruct: Reconstruct,
    redraw: Redraw,
    config: RedrawConfig | None = None,
    progress: Callable[[float], None] = lambda f: None,
) -> RedrawResult:
    """`photo` is the segmented, centred RGBA input; views (V, H, W, 3) and masks (V, H, W) in [0, 1]."""
    cfg = config or RedrawConfig()

    def build(index: int, views: np.ndarray, masks: np.ndarray, share: float, started: float) -> Round:
        mesh, colors = reconstruct(views, masks)
        verts = np.asarray(mesh.vertices, dtype=np.float64)
        faces = np.asarray(mesh.faces, dtype=np.int64)
        rgb = unit_colors(colors, len(verts))
        fit = photo_check.fit_camera(verts, faces, rgb, photo)
        score = photo_check.score_mesh(verts, faces, rgb, fit, views, masks, cameras)
        r = Round(index, mesh, colors, views, masks, fit, score, share, time.monotonic() - started)
        log.info(
            "round %d: score %.3f (photo outline %.3f, camera az %.1f el %.1f), %.0f%% redrawn, %.1fs",
            index,
            score.total,
            fit.iou,
            fit.camera.azimuth,
            fit.camera.elevation,
            100 * share,
            r.seconds,
        )
        return r

    best = build(0, views, masks, 0.0, time.monotonic())
    result = RedrawResult(best, [best])
    total = len(cfg.strengths) + 1
    for i, strength in enumerate(cfg.strengths, start=1):
        progress(i / total)
        started = time.monotonic()
        trusted = best.fit.iou >= cfg.min_camera_iou
        verts, faces, rgb = _geometry(best)
        errors = photo_check.vertex_errors(verts, faces, rgb, photo, best.fit) if trusted else None
        disputed, share = photo_check.disputed_areas(
            verts, faces, rgb, errors, best.views, best.masks, cameras, cells=best.views.shape[1] // 8
        )
        if share < cfg.min_share:
            log.info("round %d: only %.1f%% disputed, stopping", i, 100 * share)
            break
        guide = guide_views(best, photo, cameras, trusted)
        try:
            new_views, new_masks = redraw(best.views, guide, disputed, strength, i)
            candidate = build(i, new_views, new_masks, share, started)
        except MeshingError as exc:
            log.warning("round %d gave no usable mesh (%s), keeping the earlier one", i, exc)
            continue
        result.rounds.append(candidate)
        gain = candidate.score.total - best.score.total
        if gain > cfg.min_gain and candidate.score.photo >= best.score.photo - cfg.min_gain:
            best = result.best = candidate
        log.info("round %d %s (score %+.3f)", i, "kept" if best is candidate else "rejected", gain)
    progress(1.0)
    return result
