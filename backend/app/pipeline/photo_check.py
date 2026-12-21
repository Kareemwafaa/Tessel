"""Check a reconstructed mesh against the photo it came from.

Zero123++ is told to draw the object from six known poses, but nobody tells us
where the *photo's* camera was: Zero123++ only fixes its azimuth (the input view
is "the front"), not its elevation, distance or framing. So the rest of the
pipeline never looks at the photo again after the views are drawn, and a view
that contradicts it goes unnoticed. This module closes that gap.

1. Camera. `fit_camera` finds the pose from which the mesh looks most like the
   photo ("analysis by synthesis"): render, compare, move, repeat. Zoom and
   shift have a closed-form first guess (match the two silhouettes' bounding
   boxes), which leaves azimuth and elevation for a coarse grid; a pattern
   search then refines all six parameters. The cost is
       (1 - IoU of the silhouettes) + colour difference + small azimuth prior.
   The silhouette alone cannot tell front from back on a symmetric object;
   colour and the prior (the photo is the front) settle that.
2. Score. `score_mesh` says how well a mesh agrees with the photo, and with the
   views it was built from. Only the photo is outside evidence: the views can be
   made to agree with any mesh by drawing them from it. So the photo dominates.
3. Disputed areas. `disputed_areas` marks where each view is contradicted: either
   the mesh (the compromise between all six views) does not look like that view
   there, or the surface seen there is a part that does not match the photo.

The weights and thresholds are reasoned starting points, not tuned values. The
benchmark records the score and the true error of every round (docs/benchmark.md)
so they can be checked.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from .cameras import Camera
from .raster import rasterize
from .texturing import _bilinear, _project

DEFAULT_DISTANCE = 4.0
AZIMUTH_PRIOR = 1e-4  # cost per squared degree away from "the photo is the front"
COLOR_WEIGHT = 0.5


@dataclass(frozen=True)
class PhotoCamera:
    """Pinhole camera orbiting the origin (z-up; azimuth 0 is +x), aimed at it, with a zoom and
    a shift in the image. Image coordinates run from 0 to 1, x right and y down.
    `zoom` is how much of the half-image one unit covers at the origin's depth, so changing
    `distance` changes the strength of the perspective but not the object's size."""

    azimuth: float
    elevation: float
    distance: float = DEFAULT_DISTANCE
    zoom: float = 1.0
    shift_x: float = 0.0
    shift_y: float = 0.0

    @property
    def position(self) -> np.ndarray:
        az, el = math.radians(self.azimuth), math.radians(self.elevation)
        return self.distance * np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])

    def project(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(x, y) in [0, 1] image coordinates, and depth along the view axis."""
        eye = self.position
        back = eye / np.linalg.norm(eye)
        right = np.cross([0.0, 0.0, 1.0], back)
        right /= np.linalg.norm(right)
        up = np.cross(back, right)
        local = points - eye
        depth = np.maximum(-(local @ back), 1e-6)
        persp = self.zoom * self.distance / depth
        x = 0.5 + 0.5 * (persp * (local @ right) + self.shift_x)
        y = 0.5 - 0.5 * (persp * (local @ up) + self.shift_y)
        return x, y, depth


@dataclass
class Fit:
    camera: PhotoCamera
    iou: float
    color_error: float


@dataclass
class Score:
    """Agreements in [0, 1], 1 is best."""

    photo_shape: float
    photo_color: float
    views_shape: float
    views_color: float

    @property
    def photo(self) -> float:
        return (2 * self.photo_shape + self.photo_color) / 3

    @property
    def total(self) -> float:
        return 0.75 * self.photo + 0.25 * (2 * self.views_shape + self.views_color) / 3

    def to_dict(self) -> dict[str, float]:
        return {
            "total": self.total,
            "photo": self.photo,
            "photo_shape": self.photo_shape,
            "photo_color": self.photo_color,
            "views_shape": self.views_shape,
            "views_color": self.views_color,
        }


def photo_arrays(photo: Image.Image, size: int) -> tuple[np.ndarray, np.ndarray]:
    """(size, size, 3) colours and (size, size) alpha of the prepared photo, both in [0, 1]."""
    rgba = np.asarray(photo.convert("RGBA").resize((size, size), Image.BOX), dtype=np.float64) / 255.0
    return rgba[..., :3], rgba[..., 3]


def has_silhouette(photo: Image.Image) -> bool:
    """False when the background was not removed: then there is no outline to compare."""
    _, alpha = photo_arrays(photo, 64)
    return 0.01 < float((alpha > 0.5).mean()) < 0.98


def draw(
    x: np.ndarray, y: np.ndarray, depth: np.ndarray, faces: np.ndarray, values: np.ndarray, size: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Z-buffered render of per-vertex `values` (N, C) at pixel coordinates x, y.
    Returns (image (H, W, C), mask (H, W) bool, depth (H, W), inf where empty)."""
    tri_depth = depth[faces]
    frags = rasterize(np.stack([x, y], -1)[faces], size, size, depth=tri_depth)
    bary = frags.bary.astype(np.float64)
    out = np.zeros((size * size, values.shape[1]))
    mask = np.zeros(size * size, dtype=bool)
    zbuf = np.full(size * size, np.inf)
    out[frags.pixel] = (values[faces[frags.face]] * bary[..., None]).sum(1)
    mask[frags.pixel] = True
    zbuf[frags.pixel] = (tri_depth[frags.face] * bary).sum(1)
    return out.reshape(size, size, -1), mask.reshape(size, size), zbuf.reshape(size, size)


def draw_photo_view(cam: PhotoCamera, vertices, faces, values, size: int):
    x, y, d = cam.project(vertices)
    return draw(x * size, y * size, d, faces, values, size)


def draw_view(cam: Camera, vertices, faces, values):
    x, y, d = _project(vertices, cam)
    return draw(x, y, d, faces, values, cam.width)


def iou(a: np.ndarray, b: np.ndarray) -> float:
    union = np.count_nonzero(a | b)
    return np.count_nonzero(a & b) / union if union else 1.0


def color_offset(target: np.ndarray, rendered: np.ndarray, overlap: np.ndarray) -> np.ndarray:
    """Overall colour difference (exposure, white balance), which is not an error of the mesh."""
    if not overlap.any():
        return np.zeros(3)
    return np.median(target[overlap] - rendered[overlap], axis=0)


def detail_error(target: np.ndarray, rendered: np.ndarray, overlap: np.ndarray) -> float:
    """color_error, half of it without broad differences, so that the photo's shading pulls less
    on the camera. The other half still places objects that have no fine detail."""
    if not overlap.any():
        return 1.0
    sigma = target.shape[0] / 24
    diff = (target - rendered).mean(-1) * overlap
    broad = gaussian_filter(diff, sigma) / np.maximum(gaussian_filter(overlap.astype(np.float64), sigma), 1e-6)
    return (float(np.abs(diff - broad)[overlap].mean()) + color_error(target, rendered, overlap)) / 2


def color_error(target: np.ndarray, rendered: np.ndarray, overlap: np.ndarray) -> float:
    if not overlap.any():
        return 1.0
    diff = target[overlap] - rendered[overlap] - color_offset(target, rendered, overlap)
    return float(np.abs(diff).mean())


# ---------------------------------------------------------------------------- 1. camera


def _box_fit(cam: PhotoCamera, vertices: np.ndarray, mask: np.ndarray) -> PhotoCamera:
    """Zoom and shift that put the mesh's bounding box on the photo's."""
    size = mask.shape[0]
    ys, xs = np.nonzero(mask)
    lo = np.array([xs.min(), ys.min()]) / size
    hi = np.array([xs.max() + 1, ys.max() + 1]) / size
    x, y, _ = replace(cam, zoom=1.0, shift_x=0.0, shift_y=0.0).project(vertices)
    mlo, mhi = np.array([x.min(), y.min()]), np.array([x.max(), y.max()])
    want, have = hi - lo, mhi - mlo
    zoom = float((want @ have) / (have @ have))
    target, centre = (lo + hi) / 2, 0.5 + zoom * ((mlo + mhi) / 2 - 0.5)
    move = 2 * (target - centre)
    return replace(cam, zoom=zoom, shift_x=float(move[0]), shift_y=float(-move[1]))


def _simplify(vertices, faces, colors, target: int = 8000):
    if len(faces) <= target:
        return vertices, faces, colors
    import fast_simplification
    from scipy.spatial import cKDTree

    v, f = fast_simplification.simplify(vertices.astype(np.float32), faces.astype(np.int32), 1 - target / len(faces))
    v = np.asarray(v, dtype=np.float64)
    return v, np.asarray(f, dtype=np.int64), colors[cKDTree(vertices).query(v)[1]]


def fit_camera(vertices: np.ndarray, faces: np.ndarray, colors: np.ndarray, photo: Image.Image) -> Fit:
    """The camera the photo was taken from, relative to the mesh. `colors`: (N, 3) in [0, 1]."""
    full = (vertices, faces, colors)
    light = _simplify(vertices, faces, colors)  # the search needs a few hundred small renders

    def evaluate(
        cam: PhotoCamera, size: int, rgb, mask, model=light, compare=color_error
    ) -> tuple[float, float, float]:
        image, sil, _ = draw_photo_view(cam, *model, size)
        overlap = iou(sil, mask)
        err = compare(rgb, image, sil & mask)
        return 1 - overlap + COLOR_WEIGHT * err + AZIMUTH_PRIOR * cam.azimuth**2, overlap, err

    rgb, alpha = photo_arrays(photo, 64)
    mask = alpha > 0.5
    coarse = []
    for elevation in range(-20, 65, 8):
        for azimuth in (-16, -8, 0, 8, 16):
            cam = _box_fit(PhotoCamera(azimuth, elevation), vertices, mask)
            coarse.append((evaluate(cam, 64, rgb, mask)[0], cam))
    coarse.sort(key=lambda c: c[0])

    # azimuth, elevation, log distance, log zoom, shift x, shift y
    steps = np.array([4.0, 4.0, 0.25, 0.03, 0.02, 0.02])

    def refine(
        cam: PhotoCamera, size: int, first: float, last: float, model=light, compare=color_error
    ) -> tuple[float, PhotoCamera]:
        rgb, alpha = photo_arrays(photo, size)
        mask = alpha > 0.5
        p = np.array([cam.azimuth, cam.elevation, math.log(cam.distance), math.log(cam.zoom), cam.shift_x, cam.shift_y])

        def camera(q: np.ndarray) -> PhotoCamera:
            return PhotoCamera(
                float(np.clip(q[0], -45, 45)),
                float(np.clip(q[1], -45, 80)),
                float(np.clip(math.exp(q[2]), 2.5, 16)),
                math.exp(q[3]),
                float(q[4]),
                float(q[5]),
            )

        best = evaluate(camera(p), size, rgb, mask, model, compare)[0]
        scale = first
        while scale >= last:
            moved, before = False, p.copy()
            for i in range(6):
                for sign in (1.0, -1.0):
                    q = p.copy()
                    q[i] += sign * scale * steps[i]
                    cost = evaluate(camera(q), size, rgb, mask, model, compare)[0]
                    if cost < best - 1e-6:
                        best, p, moved = cost, q, True
                        break
            if not moved:
                scale /= 2
                continue
            # Repeat the whole sweep's move (Hooke & Jeeves, 1961): elevation, distance and shift
            # partly compensate each other, and one at a time they get stuck.
            q = 2 * p - before
            cost = evaluate(camera(q), size, rgb, mask, model, compare)[0]
            if cost < best - 1e-6:
                best, p = cost, q
        return best, camera(p)

    starts = [refine(cam, 96, 1.0, 0.5) for _, cam in coarse[:3]]
    cam = min(starts, key=lambda c: c[0])[1]
    cam = refine(cam, 192, 0.5, 0.05, full, detail_error)[1]
    rgb, alpha = photo_arrays(photo, 192)
    _, overlap, err = evaluate(cam, 192, rgb, alpha > 0.5, full)
    return Fit(cam, overlap, err)


# ---------------------------------------------------------------------------- 2. score


def _color_agreement(error: float) -> float:
    return 1.0 - min(error / 0.3, 1.0)


def score_mesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    colors: np.ndarray,
    fit: Fit,
    views: np.ndarray,
    masks: np.ndarray,
    cameras: list[Camera],
) -> Score:
    shape, color = [], []
    for view, mask, cam in zip(views, masks, cameras, strict=True):
        image, sil, _ = draw_view(cam, vertices, faces, colors)
        inside = mask > 0.5
        shape.append(iou(sil, inside))
        color.append(color_error(view, image, sil & inside))
    return Score(
        fit.iou, _color_agreement(fit.color_error), float(np.mean(shape)), _color_agreement(float(np.mean(color)))
    )


# ---------------------------------------------------------------------------- 3. disputed areas


def error_map(target: np.ndarray, target_mask: np.ndarray, image: np.ndarray, sil: np.ndarray) -> np.ndarray:
    """(H, W) disagreement in [0, 1] between a picture and a render of the mesh.
    Blurred first: a crisp line drawn one pixel off is not a disagreement about the object."""
    size = target.shape[0]
    sigma = size / 80
    overlap = target_mask & sil
    diff = np.abs(target - image - color_offset(target, image, overlap)).mean(-1) * overlap
    weight = gaussian_filter(overlap.astype(np.float64), sigma)
    color = gaussian_filter(diff, sigma) / np.maximum(weight, 0.2)
    outline = gaussian_filter((target_mask ^ sil).astype(np.float64), sigma)
    return np.clip(np.maximum(color / 0.25, outline / 0.6), 0.0, 1.0)


def visible_from_photo(cam: PhotoCamera, vertices, faces, points, size: int = 256, tolerance: float = 0.03):
    """(x, y, visible) of `points` in the photo: not hidden behind another part of the mesh."""
    _, _, zbuf = draw_photo_view(cam, vertices, faces, np.zeros((len(vertices), 1)), size)
    x, y, d = cam.project(points)
    ix, iy = np.floor(x * size).astype(np.int64), np.floor(y * size).astype(np.int64)
    inb = (ix >= 0) & (ix < size) & (iy >= 0) & (iy < size)
    visible = np.zeros(len(points), dtype=bool)
    z = zbuf[iy[inb], ix[inb]]
    # A rim vertex can fall on a pixel whose centre the surface misses (z = inf). It is visible.
    visible[inb] = d[inb] <= z + tolerance
    return x, y, visible


def vertex_errors(vertices, faces, colors, photo: Image.Image, fit: Fit, size: int = 192) -> np.ndarray:
    """(N,) how much the photo contradicts the mesh at each vertex; 0 where the photo cannot see."""
    rgb, alpha = photo_arrays(photo, size)
    image, sil, _ = draw_photo_view(fit.camera, vertices, faces, colors, size)
    err = error_map(rgb, alpha > 0.5, image, sil)
    x, y, visible = visible_from_photo(fit.camera, vertices, faces, vertices)
    return np.where(visible, _bilinear(err[..., None], x * size, y * size)[:, 0], 0.0)


def disputed_areas(
    vertices: np.ndarray,
    faces: np.ndarray,
    colors: np.ndarray,
    photo_error: np.ndarray | None,
    views: np.ndarray,
    masks: np.ndarray,
    cameras: list[Camera],
    cells: int = 40,
    threshold: float = 0.4,
    max_share: float = 0.6,
) -> tuple[np.ndarray, float]:
    """Which cells of each view to draw again: ((V, cells, cells) bool, share of the object).
    One cell is one latent pixel of the diffusion model (8 x 8 image pixels at 320)."""
    values = np.concatenate([colors, np.zeros((len(vertices), 1))], axis=1)
    if photo_error is not None:
        values[:, 3] = photo_error
    levels, objects = [], []
    for view, mask, cam in zip(views, masks, cameras, strict=True):
        image, sil, _ = draw_view(cam, vertices, faces, values)
        inside = mask > 0.5
        err = np.maximum(error_map(view, inside, image[..., :3], sil), image[..., 3])
        levels.append(_cells(err, cells))
        objects.append(_cells((inside | sil).astype(np.float64), cells) > 0.25)
    level, obj = np.stack(levels), np.stack(objects)
    if not obj.any():
        return np.zeros_like(obj), 0.0
    # Keep most of the drawing: with nothing held fixed, this would be a new draw, not a correction.
    threshold = max(threshold, float(np.quantile(level[obj], 1 - max_share)))
    disputed = level > threshold
    share = float((disputed & obj).sum() / obj.sum())
    return np.stack([_grow(d) for d in disputed]), share


def _cells(image: np.ndarray, cells: int) -> np.ndarray:
    small = Image.fromarray(image.astype(np.float32), mode="F").resize((cells, cells), Image.BOX)
    return np.asarray(small, dtype=np.float64)


def _grow(mask: np.ndarray) -> np.ndarray:
    """One cell in every direction, so the new drawing can meet the old one smoothly."""
    p = np.pad(mask, 1)
    h, w = mask.shape
    return np.any([p[dy : dy + h, dx : dx + w] for dy in range(3) for dx in range(3)], axis=0)
