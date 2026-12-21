"""Put the photo's own pixels on the part of the model the photo shows.

The six generated views are 320 px drawings; the photo is the real object at
full resolution. Once `photo_check` has found the photo's camera, the photo is
one more view to project, and the best one: text and small detail survive.

It is also the easiest one to get wrong, since a camera one degree off prints
the picture in the wrong place. So every surface point gets a trust between 0
and 1, the product of:
  * the photo sees it (z-buffer), and not at a grazing angle;
  * it lies well inside the photo's outline;
  * its surroundings already look roughly like the photo (compared as ~1/64
    of the image, which tolerates sharper detail but not a different part);
  * it is not a blown-out reflection that the generated views do not show. A
    reflection belongs to the room, not to the object.
The photo also carries the room's light: edges that turn away are darker. Printed
on the model, that would look like dirt from any other angle, so broad brightness
differences between photo and drawing are removed and only the detail is kept.
Around the painted area the leftover colour difference fades out with
distance, so there is no visible edge between photo and drawing.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from .photo_check import PhotoCamera, visible_from_photo
from .texturing import _bilinear, _from_ycbcr, _to_ycbcr, erode

MAX_PHOTO = 1024
Painter = Callable[[np.ndarray, np.ndarray, np.ndarray, float], np.ndarray]


def _ramp(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    t = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def _bin_means(index: np.ndarray, values: np.ndarray, weight: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    total = np.bincount(index, weight, n)
    sums = np.stack([np.bincount(index, weight * values[:, c], n) for c in range(values.shape[1])], -1)
    return sums / np.maximum(total, 1e-9)[:, None], total


def photo_trust(
    cam: PhotoCamera,
    vertices: np.ndarray,
    faces: np.ndarray,
    photo: Image.Image,
    pos: np.ndarray,
    nrm: np.ndarray,
    color: np.ndarray,
    bins: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    """Photo colour (K, 3) at surface points, and how far to trust it (K,)."""
    size = min(max(photo.size), MAX_PHOTO)
    rgba = np.asarray(photo.convert("RGBA").resize((size, size), Image.BOX), dtype=np.float64) / 255.0
    x, y, visible = visible_from_photo(cam, vertices, faces, pos, size=512, tolerance=0.02)
    sampled = _bilinear(rgba[..., :3], x * size, y * size)

    to_cam = cam.position - pos
    to_cam /= np.linalg.norm(to_cam, axis=1, keepdims=True)
    trust = _ramp((nrm * to_cam).sum(1), 0.25, 0.55) * visible
    small = np.asarray(photo.convert("RGBA").getchannel("A").resize((256, 256), Image.BOX), dtype=np.float64) / 255.0
    trust *= _ramp(_bilinear(erode(small, 3)[..., None], x * 256, y * 256)[:, 0], 0.5, 0.95)
    if not (trust > 0).any():
        return sampled, trust

    offset = np.average(sampled - color, axis=0, weights=trust)
    cell = np.clip((y * bins).astype(np.int64), 0, bins - 1) * bins + np.clip((x * bins).astype(np.int64), 0, bins - 1)
    gap, total = _bin_means(cell, sampled - color - offset, trust, bins * bins)
    trust *= 1 - _ramp(np.abs(gap).mean(-1)[cell], 0.12, 0.28)

    luma = np.array([0.299, 0.587, 0.114])
    # Broad brightness differences are the light in the room: leave them out, keep the detail.
    total = total.reshape(bins, bins)
    blurred = gaussian_filter((gap @ luma).reshape(bins, bins) * total, bins / 16)
    light = blurred / np.maximum(gaussian_filter(total, bins / 16), 1e-9)
    shade = _bilinear(light[..., None], x * bins, y * bins)
    glare = _ramp(sampled @ luma, 0.94, 0.99) * (1 - _ramp((color + offset) @ luma, 0.7, 0.9))
    return np.clip(sampled - shade, 0.0, 1.0), trust * (1 - glare)


def make_painter(cam: PhotoCamera, vertices: np.ndarray, faces: np.ndarray, photo: Image.Image) -> Painter:
    """A `repaint` hook for texturing.bake_texture: (positions, normals, colours, albedo_scale) -> colours."""

    def paint(pos: np.ndarray, nrm: np.ndarray, color: np.ndarray, albedo_scale: float) -> np.ndarray:
        # The colours have had some of the light taken out (texturing.ALBEDO_SCALE); compare
        # and blend in that same state, or the painted part would be brighter than the rest.
        sampled, trust = photo_trust(cam, vertices, faces, photo, pos, nrm, _scale_luma(color, 1 / albedo_scale))
        target = _scale_luma(sampled, albedo_scale)
        out = color + trust[:, None] * (target - color)
        return np.clip(out + _fade(pos, target - color, trust), 0.0, 1.0)

    return paint


def _scale_luma(rgb: np.ndarray, factor: float) -> np.ndarray:
    ycc = _to_ycbcr(rgb)
    ycc[:, 0] *= factor
    return _from_ycbcr(ycc)


def _fade(pos: np.ndarray, gap: np.ndarray, trust: np.ndarray, reach: float = 0.15) -> np.ndarray:
    """Local mean colour gap of the painted area, spread to its surroundings and fading with distance."""
    from scipy.spatial import cKDTree

    out = np.zeros_like(gap)
    solid = np.flatnonzero(trust > 0.8)
    rest = np.flatnonzero(trust < 0.999)
    if len(solid) < 50 or len(rest) == 0:
        return out
    if len(solid) > 5000:
        solid = np.random.default_rng(0).choice(solid, 5000, replace=False)
    dist, near = cKDTree(pos[solid]).query(pos[rest], k=24)
    w = np.exp(-((dist / reach) ** 2)) + 1e-12
    mean = (gap[solid][near] * w[..., None]).sum(1) / w.sum(1, keepdims=True)
    out[rest] = mean * (np.exp(-((dist[:, 0] / reach) ** 2)) * (1 - trust[rest]))[:, None]
    return out
