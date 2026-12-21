"""Stage 2: multi-view diffusion with Zero123++ (Shi et al., 2023).

A single image does not determine the back of an object, so we let a
diffusion model imagine it. Zero123++ is Stable Diffusion 2 fine-tuned to
denoise one 960x640 canvas that tiles six 320x320 views of the object at
fixed poses. Generating all six in one image lets self-attention share
information across views, which is what makes them consistent with each other
(earlier Zero-1-to-3 sampled each view independently and they disagreed).
The input image conditions the model twice: through CLIP image embeddings
(global semantics, via cross-attention) and through "reference attention",
where the UNet's own features for the noised input image are concatenated
into the self-attention keys/values (fine appearance detail).

InstantMesh's authors fine-tuned the Zero123++ UNet to draw the views on a
white background (the background its reconstruction model was trained on).
`unet="instantmesh"` swaps in those weights; "original" keeps sudo-ai's gray.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image

if TYPE_CHECKING:
    import torch

log = logging.getLogger(__name__)

VIEW_SIZE = 320
GRID_ROWS, GRID_COLS = 3, 2


def split_grid(grid: Image.Image) -> list[Image.Image]:
    """Cut Zero123++'s 3x2 canvas into six views, row-major (matches cameras.zero123pp_cameras)."""
    w, h = grid.size
    vw, vh = w // GRID_COLS, h // GRID_ROWS
    return [grid.crop((c * vw, r * vh, (c + 1) * vw, (r + 1) * vh)) for r in range(GRID_ROWS) for c in range(GRID_COLS)]


def make_grid(views: list[Image.Image]) -> Image.Image:
    vw, vh = views[0].size
    grid = Image.new("RGB", (vw * GRID_COLS, vh * GRID_ROWS))
    for i, view in enumerate(views):
        r, c = divmod(i, GRID_COLS)
        grid.paste(view.convert("RGB"), (c * vw, r * vh))
    return grid


class Zero123PlusGenerator:
    def __init__(
        self,
        model_id: str = "sudo-ai/zero123plus-v1.2",
        pipeline_id: str = "sudo-ai/zero123plus-pipeline",
        device: str = "cuda",
        unet: str = "original",
    ) -> None:
        if unet not in ("original", "instantmesh"):
            raise ValueError(f"unet must be 'original' or 'instantmesh', not {unet!r}")
        self.model_id = model_id
        self.pipeline_id = pipeline_id
        self.device = device
        self.unet = unet
        self.pipe = None
        self._offloaded = False

    def load(self) -> None:
        if self.pipe is not None:
            return
        import torch
        from diffusers import DiffusionPipeline, EulerAncestralDiscreteScheduler

        dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        log.info("Loading %s on %s (%s)", self.model_id, self.device, dtype)
        pipe = DiffusionPipeline.from_pretrained(self.model_id, custom_pipeline=self.pipeline_id, torch_dtype=dtype)
        # Settings recommended by the Zero123++ authors.
        pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config, timestep_spacing="trailing")
        if self.unet == "instantmesh":
            from huggingface_hub import hf_hub_download

            from .instantmesh import INSTANTMESH_REPO, WHITE_BG_UNET_FILE

            path = hf_hub_download(INSTANTMESH_REPO, WHITE_BG_UNET_FILE)
            log.info("Using InstantMesh's white-background UNet (%s)", path)
            pipe.unet.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
        pipe.to(self.device)
        pipe.set_progress_bar_config(disable=True)
        self.pipe = pipe

    def generate(self, image: Image.Image, steps: int = 75, seed: int | None = None) -> list[Image.Image]:
        """`image` is the segmented, centred RGBA input. Returns six 320x320 RGB views."""
        self._onload()
        grid = self.pipe(self._condition(image), num_inference_steps=steps, generator=self._rng(seed)).images[0]
        return split_grid(grid)

    def redraw(
        self,
        image: Image.Image,
        keep: np.ndarray,
        guide: np.ndarray,
        disputed: np.ndarray,
        strength: float = 0.7,
        steps: int = 40,
        seed: int | None = None,
    ) -> list[Image.Image]:
        """Draw parts of the six views again and leave the rest as it is.

        image: the photo, as for generate(). keep: (6, 320, 320, 3) current views in [0, 1].
        guide: same shape, a rough picture of what belongs in the disputed areas.
        disputed: (6, 40, 40) bool, the cells to draw again (one latent pixel each).
        strength: how much noise the guide gets. 1 ignores it, 0 returns it unchanged.

        This is SDEdit (Meng et al., 2022) inside the disputed cells: start from the noised
        guide part-way down the noise schedule instead of from pure noise. Everywhere else it
        is RePaint-style inpainting (Lugmayr et al., 2022): after every step the kept cells are
        overwritten with the original latents at that step's noise level, so the model always
        sees the right surroundings and the new parts grow to fit them."""
        import torch
        from diffusers.utils.torch_utils import randn_tensor

        self._onload()
        pipe = self.pipe
        rng = self._rng(seed)
        cells = np.repeat(np.repeat(disputed, 8, axis=1), 8, axis=2)[..., None]
        kept_lat = self._encode(keep)
        start_lat = self._encode(np.where(cells, guide, keep))
        hold = ~torch.from_numpy(_tile(disputed[..., None])[..., 0].copy()).to(self.device)

        def noise() -> torch.Tensor:
            return randn_tensor(kept_lat.shape, generator=rng, device=kept_lat.device, dtype=kept_lat.dtype)

        def hold_kept(step: int, timestep, latents: torch.Tensor) -> None:
            sigma = pipe.scheduler.sigmas[step + 1].to(latents)
            latents[..., hold] = (kept_lat + sigma * noise())[..., hold]

        with _start_partway(pipe.scheduler, strength):
            pipe.scheduler.set_timesteps(steps, device=self.device)
            sigma = pipe.scheduler.init_noise_sigma.to(kept_lat)
            grid = pipe(
                self._condition(image),
                num_inference_steps=steps,
                generator=rng,
                latents=start_lat / sigma + noise(),  # the pipeline multiplies by sigma
                callback=hold_kept,
            ).images[0]
        # Kept pixels come back exactly, not through the VAE; the border is feathered.
        soft = [
            Image.fromarray((d * 255).astype(np.uint8)).resize((VIEW_SIZE, VIEW_SIZE), Image.BICUBIC) for d in disputed
        ]
        return [
            Image.composite(new, Image.fromarray((k * 255 + 0.5).astype(np.uint8)), m)
            for new, k, m in zip(split_grid(grid), keep, soft, strict=True)
        ]

    def _encode(self, views: np.ndarray) -> torch.Tensor:
        """Views -> the latents the UNet works on: the inverse of what the pipeline does
        to its output (its unscale_latents, VAE decode and unscale_image)."""
        import torch

        vae = self.pipe.vae
        x = torch.from_numpy(_tile(views).copy()).permute(2, 0, 1)[None].to(self.device, vae.dtype)
        x = (x * 2 - 1) * 0.5 / 0.8
        with torch.no_grad():
            lat = vae.encode(x).latent_dist.mode() * vae.config.scaling_factor
        return (lat - 0.22) * 0.75

    def _onload(self) -> None:
        self.load()
        if self._offloaded:
            self.pipe.to(self.device)
            self._offloaded = False

    def _rng(self, seed: int | None):
        import torch

        return None if seed is None else torch.Generator(device=self.device).manual_seed(seed)

    def _condition(self, image: Image.Image) -> Image.Image:
        cond = image.convert("RGBA").resize((VIEW_SIZE, VIEW_SIZE), Image.LANCZOS)
        if self.unet == "instantmesh":
            # sudo-ai's pipeline composites an RGBA input onto gray, but InstantMesh's
            # white-background UNet was fine-tuned with inputs composited onto white
            # (InstantMesh ships a copy of the pipeline with that one line changed).
            # Doing it here, an RGB image passes through the pipeline untouched.
            cond = composite_on(cond, (255, 255, 255))
        return cond

    def offload(self) -> None:
        """Park the weights in CPU RAM so the reconstructor has the GPU to itself.
        The next generate() moves them back (a second or two over PCIe)."""
        if self.pipe is None or self._offloaded or not self.device.startswith("cuda"):
            return
        import torch

        self.pipe.to("cpu")
        self._offloaded = True
        torch.cuda.empty_cache()


def _tile(views: np.ndarray) -> np.ndarray:
    """(6, h, w, C) -> (3h, 2w, C), in the order of split_grid."""
    return np.concatenate([np.concatenate(list(views[r * 2 : r * 2 + 2]), axis=1) for r in range(GRID_ROWS)], axis=0)


@contextmanager
def _start_partway(scheduler, strength: float) -> Iterator[None]:
    """Make the scheduler skip its noisiest steps, so sampling can start from a noised picture.
    Patched on the instance because Zero123++'s UNet wrapper keeps its own reference to the
    scheduler (it noises the input photo to the same level at every step), and the two must agree."""
    full = scheduler.set_timesteps

    def set_timesteps(steps: int, device=None) -> None:
        full(steps, device=device)
        skip = min(steps - 1, round(steps * (1 - strength)))
        scheduler.timesteps = scheduler.timesteps[skip:]
        scheduler.sigmas = scheduler.sigmas[skip:]

    scheduler.set_timesteps = set_timesteps
    try:
        yield
    finally:
        del scheduler.set_timesteps


def composite_on(rgba: Image.Image, color: tuple[int, int, int]) -> Image.Image:
    """Flatten an RGBA image onto a solid colour."""
    out = Image.new("RGB", rgba.size, color)
    out.paste(rgba, mask=rgba.getchannel("A"))
    return out


def whiten_background(views: np.ndarray, masks: np.ndarray) -> np.ndarray:
    """(V,H,W,3) views, (V,H,W) foreground masks -> views with a pure white background.
    InstantMesh was trained on renders over exactly 1.0 white; an off-white or gray
    background is read as solid material and reconstructed as a box."""
    m = np.clip(masks, 0.0, 1.0)[..., None]
    return (views * m + (1.0 - m)).astype(np.float32)


def views_to_arrays(views: list[Image.Image]) -> np.ndarray:
    """(V, H, W, 3) float32 in [0, 1]."""
    return np.stack([np.asarray(v.convert("RGB"), dtype=np.float32) / 255.0 for v in views])
