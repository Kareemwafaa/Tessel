"""Tests for the "Check and redraw" mode, on CPU with synthetic objects: the photo's camera
is recovered, disputed areas are found, the loop keeps only improvements, the photo is painted
where it belongs, and the diffusion call holds the undisputed areas fixed. The neural networks
are replaced by stand-ins, so what these tests cannot say is how good the redrawn views are."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import trimesh
from PIL import Image

torch = pytest.importorskip("torch")

from app.backends.base import GenerateOptions  # noqa: E402
from app.bench import metrics, render, report, runner  # noqa: E402
from app.pipeline import cameras, instantmesh, multiview, photo_check, redraw, segmentation  # noqa: E402
from app.pipeline.photo_paint import photo_trust  # noqa: E402

SIZE = 160  # view size


def blob(bump: float = 0.3) -> trimesh.Trimesh:
    """An egg with a bump towards the camera's right, coloured with smooth waves."""
    m = trimesh.creation.icosphere(subdivisions=4, radius=1.0)
    v = np.asarray(m.vertices) * [0.55, 0.75, 0.6]
    v[:, 1] += bump * np.exp(-((v - [0.2, 0.65, 0.2]) ** 2).sum(1) / 0.05)
    v[:, 2] += 0.3 * np.exp(-((v - [0.1, -0.4, 0.5]) ** 2).sum(1) / 0.04)
    c = 0.5 + 0.35 * np.stack([np.sin(5 * v[:, 1]), np.sin(4 * v[:, 2] + 1), np.sin(3 * v[:, 0] + 5 * v[:, 1])], -1)
    out = trimesh.Trimesh(v, m.faces, process=False)
    out.visual.vertex_colors = (c * 255).astype(np.uint8)
    return out


def parts(m: trimesh.Trimesh):
    return (
        np.asarray(m.vertices, float),
        np.asarray(m.faces),
        np.asarray(m.visual.vertex_colors)[:, :3].astype(float) / 255,
    )


def take_photo(m: trimesh.Trimesh, azimuth=0.0, elevation=25.0) -> Image.Image:
    rgb, alpha = render.render(m, cameras.orbit_camera(azimuth, elevation, 5.0, 30.0, 384), shading=False)
    return segmentation.prepare(render.to_rgba_image(rgb, alpha), remove_bg=False, foreground_ratio=0.85)


def take_views(m: trimesh.Trimesh, size=SIZE):
    shots = [render.render(m, c, shading=False) for c in cameras.zero123pp_cameras(size)]
    return np.stack([s[0] for s in shots]), np.stack([s[1] for s in shots])


# ---------------------------------------------------------------------------- the photo's camera


def test_the_photo_camera_is_recovered():
    m = blob()
    fit = photo_check.fit_camera(*parts(m), take_photo(m, azimuth=3.0, elevation=27.0))
    assert fit.camera.azimuth == pytest.approx(3.0, abs=0.75)
    assert fit.camera.elevation == pytest.approx(27.0, abs=0.75)
    assert fit.iou > 0.98 and fit.color_error < 0.02


def test_a_photo_without_a_cutout_has_no_silhouette():
    assert not photo_check.has_silhouette(Image.new("RGBA", (64, 64), (10, 20, 30, 255)))
    assert not photo_check.has_silhouette(Image.new("RGBA", (64, 64), (0, 0, 0, 0)))
    assert photo_check.has_silhouette(take_photo(blob()))


# ---------------------------------------------------------------------------- disputed areas


def test_only_the_view_that_disagrees_is_disputed():
    m = blob()
    views, masks = take_views(m)
    cams = cameras.zero123pp_cameras(SIZE)
    _, share = photo_check.disputed_areas(*parts(m), None, views, masks, cams, cells=20)
    assert share < 0.02  # consistent views: nothing to redraw
    views[2, 60:100, 60:100] = [1.0, 0.0, 1.0]  # one view has a patch the others do not know about
    disputed, share = photo_check.disputed_areas(*parts(m), None, views, masks, cams, cells=20)
    assert disputed[2, 8:12, 8:12].all() and disputed[2].sum() < 80
    assert not disputed[[0, 1, 3, 4, 5]].any() and 0.02 < share < 0.2


def test_what_the_photo_contradicts_is_disputed_only_where_the_photo_sees_it():
    good = blob()
    v, f, c = parts(good)
    wrong = c.copy()
    wrong[(v[:, 0] > 0.3) & (v[:, 2] < 0.2)] = [1.0, 0.0, 1.0]  # a front patch the photo does not have
    bad = trimesh.Trimesh(v, f, process=False)
    bad.visual.vertex_colors = (wrong * 255).astype(np.uint8)
    views, masks = take_views(bad)  # the views agree with the wrong mesh
    photo = take_photo(good)
    fit = photo_check.fit_camera(v, f, wrong, photo)
    errors = photo_check.vertex_errors(v, f, wrong, photo, fit)
    facing = np.asarray(good.vertex_normals) @ (fit.camera.position / np.linalg.norm(fit.camera.position))
    assert errors[v[:, 0] > 0.45].mean() > 0.5
    assert (errors[facing < -0.3] == 0).all()
    disputed, _ = photo_check.disputed_areas(v, f, wrong, errors, views, masks, cameras.zero123pp_cameras(SIZE), 20)
    assert disputed[[0, 5]].any(axis=(1, 2)).all()  # azimuths 30 and 330 see the front
    assert not disputed[[2, 3]].any()  # 150 and 210 see the back


# ---------------------------------------------------------------------------- painting


def test_the_photo_is_trusted_on_the_front_and_nowhere_else():
    m = blob()
    v, f, c = parts(m)
    photo = take_photo(m)
    fit = photo_check.fit_camera(v, f, c, photo)
    normals = np.asarray(m.vertex_normals)
    sampled, trust = photo_trust(fit.camera, v, f, photo, v, normals, c)
    facing = normals @ (fit.camera.position / np.linalg.norm(fit.camera.position))
    assert trust[facing > 0.8].mean() > 0.9
    assert (trust[facing < 0] == 0).all()
    assert np.abs(sampled - c)[trust > 0.9].mean() < 0.02


def test_a_reflection_only_the_photo_shows_is_not_painted():
    m = blob()
    v, f, c = parts(m)
    photo = take_photo(m)
    camera = photo_check.fit_camera(v, f, c, photo).camera
    px = np.asarray(photo).copy()
    n = len(px)
    px[n // 2 - 8 : n // 2 + 8, n // 2 - 8 : n // 2 + 8, :3] = 255
    _, trust = photo_trust(camera, v, f, Image.fromarray(px), v, np.asarray(m.vertex_normals), c)
    x, y, visible = photo_check.visible_from_photo(camera, v, f, v)
    spot = visible & (np.abs(x - 0.5) * n < 5) & (np.abs(y - 0.5) * n < 5)
    assert spot.any() and trust[spot].max() < 0.1


# ---------------------------------------------------------------------------- the loop


def run_loop(first, later):
    truth = blob()
    photo = take_photo(truth)
    built = iter([first, *later])
    calls = []

    def draw_again(keep, guide, disputed, strength, index):
        calls.append((disputed, strength))
        assert guide.shape == keep.shape and guide.min() >= 0 and guide.max() <= 1
        return take_views(truth)

    def reconstruct(views, masks):
        m = next(built)
        return m, np.asarray(m.visual.vertex_colors)

    views, masks = take_views(truth)
    out = redraw.check_and_redraw(photo, views, masks, cameras.zero123pp_cameras(SIZE), reconstruct, draw_again)
    return out, calls


def test_a_better_round_replaces_the_first():
    good = blob()
    out, calls = run_loop(blob(bump=-0.3), [good])
    assert out.best.mesh is good and out.best.index == 1
    assert out.rounds[1].score.total > out.rounds[0].score.total
    assert len(calls) == 1  # nothing left to dispute, so there is no second round


def test_a_worse_round_is_thrown_away():
    start = blob(bump=-0.1)
    worse = blob()
    worse.vertices = np.asarray(worse.vertices) * [1.0, 0.5, 1.4]
    out, calls = run_loop(start, [worse, worse])
    assert out.best.mesh is start and out.best.index == 0
    assert [s for _, s in calls] == list(redraw.RedrawConfig().strengths)


# ---------------------------------------------------------------------------- the diffusion call


class FakeVae:
    """Latents are the image itself, averaged over 8 x 8 blocks (plus an unused fourth channel)."""

    config = SimpleNamespace(scaling_factor=0.18215)
    dtype = torch.float32

    def encode(self, x):
        z = torch.nn.functional.avg_pool2d(x, 8)
        z = torch.cat([z, z[:, :1]], 1) / self.config.scaling_factor
        return SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda: z))

    def decode(self, z):
        return torch.nn.functional.interpolate(z[:, :3] * self.config.scaling_factor, scale_factor=8)


class FakePipe:
    """The sampling loop of StableDiffusionPipeline with Zero123++'s latent scaling, and a
    'network' that always predicts the same clean picture."""

    def __init__(self, predicts: float):
        from diffusers import EulerAncestralDiscreteScheduler

        self.vae = FakeVae()
        self.scheduler = EulerAncestralDiscreteScheduler(timestep_spacing="trailing")
        self.predicts = predicts
        self.steps_run = []

    def __call__(self, cond, num_inference_steps, generator, latents, callback):
        assert cond.mode == "RGB"
        self.scheduler.set_timesteps(num_inference_steps)
        x = latents * self.scheduler.init_noise_sigma
        self.start = x.clone()
        clean = ((self.predicts * 2 - 1) * 0.5 / 0.8 - 0.22) * 0.75
        for i, t in enumerate(self.scheduler.timesteps):
            self.scheduler.scale_model_input(x, t)
            eps = (x - clean) / self.scheduler.sigmas[i]
            x = self.scheduler.step(eps, t, x, generator=generator).prev_sample
            callback(i, t, x)
            self.steps_run.append(float(t))
        image = self.vae.decode((x / 0.75 + 0.22) / self.vae.config.scaling_factor) / 0.5 * 0.8
        arr = ((image[0].permute(1, 2, 0) + 1) / 2).clamp(0, 1).numpy()
        return SimpleNamespace(images=[Image.fromarray((arr * 255 + 0.5).astype(np.uint8))])


def test_redraw_changes_the_disputed_cells_only():
    gen = multiview.Zero123PlusGenerator(device="cpu", unet="instantmesh")
    gen.pipe = FakePipe(predicts=0.2)
    keep = np.linspace(0.3, 0.9, 6, dtype=np.float32)[:, None, None, None] * np.ones((1, 320, 320, 3), np.float32)
    disputed = np.zeros((6, 40, 40), bool)
    disputed[3, 10:20, 5:30] = True
    photo = Image.new("RGBA", (64, 64), (200, 30, 30, 255))
    out = multiview.views_to_arrays(
        gen.redraw(photo, keep, np.zeros_like(keep), disputed, strength=0.5, steps=10, seed=1)
    )
    assert len(gen.pipe.steps_run) == 5 and max(gen.pipe.steps_run) < 500  # started half-way
    assert np.abs(out[3, 96:144, 56:224] - 0.2).max() < 0.02  # redrawn
    np.testing.assert_allclose(out[[0, 1, 2, 4, 5]], keep[[0, 1, 2, 4, 5]], atol=0.004)
    np.testing.assert_allclose(out[3, 180:], keep[3, 180:], atol=0.004)
    # The patch on the scheduler is gone: the next plain run uses the whole schedule.
    gen.pipe.scheduler.set_timesteps(10)
    assert len(gen.pipe.scheduler.timesteps) == 10


def test_encoding_is_the_inverse_of_the_pipelines_decoding():
    gen = multiview.Zero123PlusGenerator(device="cpu")
    gen.pipe = SimpleNamespace(vae=FakeVae())
    lat = gen._encode(np.full((6, 320, 320, 3), 0.7, np.float32))
    assert lat.shape == (1, 4, 120, 80)
    image = gen.pipe.vae.decode((lat / 0.75 + 0.22) / FakeVae.config.scaling_factor) / 0.5 * 0.8
    np.testing.assert_allclose(((image + 1) / 2).numpy(), 0.7, atol=1e-5)


# ---------------------------------------------------------------------------- backend and benchmark


def fake_backend(monkeypatch):
    """A backend whose first mesh is wrong and whose redrawn views give the right one."""
    from app.backends import multiview as mv

    truth = blob()
    view_sets = {"wrong": take_views(blob(bump=-0.3)), "right": take_views(truth)}
    drawn = []

    class Generator:
        def generate(self, image, steps, seed):
            drawn.append("wrong")
            return [Image.fromarray((v * 255).astype(np.uint8)) for v in view_sets["wrong"][0]]

        def redraw(self, image, keep, guide, disputed, strength, steps, seed):
            assert disputed.shape == (6, 20, 20) and disputed.any()
            drawn.append("right")
            return [Image.fromarray((v * 255).astype(np.uint8)) for v in view_sets["right"][0]]

    class Lrm:
        def reconstruct(self, views):
            v, f, c = parts(truth if drawn[-1] == "right" else blob(bump=-0.3))
            return instantmesh.LRMOutput(v.astype(np.float32), f, (c * 255).astype(np.uint8))

    monkeypatch.setattr(segmentation, "view_mask", lambda v: (np.asarray(v).min(-1) < 250).astype(np.float32))
    backend = mv.MultiViewBackend("m", "p", "cpu", preload_instantmesh=False)
    backend.generator, backend._lrm = Generator(), Lrm()
    return backend, truth, drawn


def test_backend_runs_the_mode_end_to_end(tmp_path, monkeypatch):
    pytest.importorskip("xatlas")
    backend, truth, drawn = fake_backend(monkeypatch)
    stages = []
    opts = GenerateOptions(reconstructor="redraw", texture_size=256, target_faces=0, smooth_iters=0, seed=3)
    backend.generate(take_photo(truth), opts, tmp_path, lambda p, s=None: stages.append((p, s)))
    assert drawn[:2] == ["wrong", "right"]
    names = [s for _, s in stages]
    assert names.index("reconstructing") < names.index("redrawing") < names.index("texturing")
    assert [p for p, _ in stages] == sorted(p for p, _ in stages)  # the bar never goes back
    mesh = trimesh.load(tmp_path / "result.glb", force="mesh")
    assert mesh.visual.kind == "texture"
    # The bump (towards +y) is there: it came from the redrawn views.
    assert max(mesh.extents) == pytest.approx(max(truth.extents), rel=0.02)


def test_without_a_cutout_the_mode_falls_back_to_plain_instantmesh(monkeypatch):
    backend, _, drawn = fake_backend(monkeypatch)
    opts = GenerateOptions(reconstructor="redraw", target_faces=0, seed=3)
    photo = Image.new("RGBA", (64, 64), (90, 90, 90, 255))
    _, views, masks = backend.make_views(photo, opts)
    out = backend.reconstruct(photo, views, masks, opts)
    assert drawn == ["wrong"] and out.photo_camera is None and out.rounds == []


def test_photo_match_paints_the_photo_without_redrawing(monkeypatch):
    backend, truth, drawn = fake_backend(monkeypatch)
    opts = GenerateOptions(reconstructor="photo", target_faces=0, seed=3)
    photo = take_photo(truth)
    _, views, masks = backend.make_views(photo, opts)
    stages = []
    out = backend.reconstruct(photo, views, masks, opts, lambda v, stage=None: stages.append(stage))
    assert drawn == ["wrong"] and len(out.rounds) == 1
    assert out.photo_camera is not None
    assert "redrawing" not in stages  # the app has no such step for this mode


def test_the_benchmark_compares_it_on_the_same_views(tmp_path, monkeypatch):
    pytest.importorskip("xatlas")
    backend, truth, drawn = fake_backend(monkeypatch)
    cfg = runner.BenchConfig(n_objects=1, n_points=2000, eval_views=2, texture=True)
    gt, _ = runner.align.normalize_to_unit_cube(truth)
    cams = runner.eval_cameras(cfg, gt)
    ctx = runner._ObjectContext(
        gt,
        metrics.sample_surface(gt, 2000, seed=1),
        take_photo(truth),
        cams,
        [render.render(gt, c, background=1.0) for c in cams],
    )
    _, views, masks = backend.make_views(ctx.image, GenerateOptions(seed=1))
    (tmp_path / "objects" / "o").mkdir(parents=True)
    rows = []
    for method in ("instantmesh", "redraw"):
        drawn.append("wrong")
        stats = {"seconds": 1.0, "peak_gpu_mib": None}
        rows.append(
            runner._reconstruct_and_score(cfg, backend, ctx, "o", method, "generated", views, masks, stats, tmp_path)
        )
    plain, looped = rows
    assert plain["status"] == looped["status"] == "ok", rows
    assert looped["aligned"]["chamfer"] < plain["aligned"]["chamfer"]
    assert plain["front"]["psnr"] > 5 and looped["front"]["psnr"] > plain["front"]["psnr"]
    rounds = looped["rounds"]
    assert [r["kept"] for r in rounds][:2] == [False, True]
    assert rounds[0]["chamfer"] == pytest.approx(plain["aligned"]["chamfer"], rel=0.1)
    assert rounds[0]["moved_from_first"] < rounds[1]["moved_from_first"]
    assert rounds[0]["views_changed"] == 0 < rounds[1]["views_changed"]
    # The second mesh is right, so it fits the first (wrong) views worse and its own as well as before.
    assert rounds[1]["check"]["first_views_shape"] < rounds[0]["check"]["first_views_shape"]
    assert (tmp_path / "objects" / "o" / "redraw_round1_views.jpg").is_file()
    md = report.markdown(rows)
    assert "Check and redraw" in md and "Front PSNR" in md
    assert "agreed with the scan on 1/1" in md
    sheet = report.comparison_sheet(rows, tmp_path, cell=50)  # photo, then front and back of 2 methods + scan
    assert sheet.size == (7 * 50, 24 + 50) and np.asarray(sheet)[24:, 50:].min() < 100
    assert trimesh.load(tmp_path / "objects" / "o" / "redraw_generated.glb", force="mesh").visual.kind == "texture"


def test_the_report_says_which_part_of_the_score_knows_better():
    rows = []
    for i in range(8):
        gain = 0.01 * (i - 3.5)  # half the redraws help
        rounds = [
            {"round": 0, "kept": True, "chamfer": 0.1, "check": {"total": 0.9, "views_shape": 0.9}},
            {
                "round": 1,
                "kept": False,
                "chamfer": 0.1 - gain,
                "check": {"total": 0.9 - gain, "views_shape": 0.9 + gain},
            },
        ]
        rows.append({"object": f"o{i}", "method": "redraw", "views": "generated", "status": "ok", "rounds": rounds})
    md = report.markdown(rows)
    assert "closer to the scan than the first model on 4/8 objects" in md
    assert "| Total score (what the loop uses) | 0/8 | -1.00 |" in md
    assert "| Outline in the round's own views | 8/8 | +1.00 |" in md
    assert "Outline in the first views" not in md  # results from before that was recorded still work
