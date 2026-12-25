<div align="center">

<img src="frontend/public/favicon.svg" alt="Tessel logo" width="72">

# Tessel: Image to 3D mesh

**One photo in, a textured 3D mesh out.**
A diffusion model draws the sides the photo doesn't show, then a second model builds the surface.
Runs on one free Kaggle or Colab GPU, with a web app to drive it.

[![Web app](https://img.shields.io/badge/web%20app-GitHub%20Pages-a5c6ec?labelColor=16181d)](https://kareemwafaa.github.io/Tessel/)

<!-- DEMO VIDEO: save a short recording as docs/media/demo.gif (or drag an .mp4 into a
     GitHub comment and paste the link here), then replace the image below. -->
<img src="docs/media/tessel-landing.png" alt="The Tessel web app: a red sofa on a blue backdrop, half shown as a surface and half as its mesh" width="860">

<sub>The sofa on the start screen is a modelled example, not a Tessel result.</sub>

</div>

## What it does

You upload a photo of a single object. Tessel removes the background, asks a diffusion model to
imagine the object from six new viewpoints, reconstructs a 3D surface from those views, cleans it up
and paints it with a texture projected from the views. The result is a compact, textured mesh you can
open in Blender, Unity or a browser (`.glb`).

```mermaid
flowchart LR
    A[Photo] --> B["Segmentation<br/>U²-Net"]
    B --> C["Multi-view diffusion<br/>Zero123++ v1.2"]
    C -->|6 posed views| E{"Reconstruction"}
    E -->|default| F["InstantMesh<br/>sparse-view LRM + FlexiCubes"]
    E -->|check and redraw| R["InstantMesh, compared with the photo;<br/>disputed areas drawn again"]
    E -->|classic| G["NeuS fit<br/>+ marching cubes"]
    F --> H["Cleanup<br/>holes, smoothing, QEM decimation"]
    G --> H
    H --> I["Texture baking<br/>project the 6 views"]
    I --> J[".glb mesh"]
```

## Run it

Tessel runs as **one Python process on one GPU**. You don't need Docker, a database server or a
cloud account. The web app is already online; you only start the part that needs a graphics card.

The models need an NVIDIA GPU with roughly 12 GB of memory or more. They have been tested on
Kaggle's free T4 (15 GB); Google Colab offers the same card.

### 1. Free GPU on Kaggle or Colab (easiest)

1. Open [`tessel_backend.ipynb`](notebooks/tessel_backend.ipynb)
   [on Kaggle](https://www.kaggle.com/kernels/welcome?src=https://github.com/Kareemwafaa/Tessel/blob/main/notebooks/tessel_backend.ipynb)
   or [on Colab](https://colab.research.google.com/github/Kareemwafaa/Tessel/blob/main/notebooks/tessel_backend.ipynb).
2. Switch on the T4 GPU. On Kaggle, also switch *Internet* on.
3. *Run all*. The first run takes about 10 to 15 minutes, mostly downloading the models.
4. Click the link it prints. It opens the web app, already connected to your GPU.

### 2. Your own NVIDIA GPU (Linux or WSL)

```bash
git clone https://github.com/Kareemwafaa/Tessel && cd Tessel
bash scripts/setup_gpu_env.sh                       # pinned env in /tmp/tessel-env
/tmp/tessel-env/bin/python scripts/serve_public.py --no-tunnel
```

The API is then on `http://127.0.0.1:8000` (interactive docs at `/docs`). To use it, paste that
address into the web app. Drop `--no-tunnel` to
also get a public URL.

No GPU? You can still run the API with a stand-in model that returns a cube:
see [backend/README.md](backend/README.md#development-no-gpu).

### The web app

The web app (Angular, in [`frontend/`](frontend/)) is a static site on GitHub Pages:
**https://kareemwafaa.github.io/Tessel/**. The notebook's link connects it for you. To connect it
yourself, click the GPU status in the top-right corner and paste the backend URL, or add
`?api=<backend URL>` to the page address. Your browser remembers the choice.

A **Give feedback** button beside each finished model lets visitors rate a result and, if they
choose, attach their photo and the model. It goes straight to a private Supabase table with no
server to run; see [docs/feedback.md](docs/feedback.md).

## How it runs

```mermaid
flowchart LR
    W["Web app<br/>GitHub Pages"] -- "photo" --> A
    subgraph P["One Python process on your GPU machine"]
        A["API<br/>FastAPI"] --> Q["Job queue<br/>in memory"] --> K["Worker<br/>the 3D pipeline"]
        A --- D[("SQLite + files<br/>on local disk")]
        K --- D
    end
    K -. "progress" .-> A
    A -- ".glb mesh" --> W
```

This is the default, called **lite mode** (`python -m app.lite`). It is what the notebook and the
commands above start, and it is the right size for one person or a demo. A mesh takes about a minute
of GPU time, so the queue makes jobs wait their turn instead of failing.

The same code can also run as several services for many users at once. That is a design for growth,
not something you need: see [Scaling to many users](#scaling-to-many-users).

## How the pipeline works

A single image does not determine the back of an object, so the problem is ill-posed. Tessel first
imagines the missing views, then rebuilds the surface from them:

1. **Hallucinate, consistently.** Zero123++ (Shi et al., 2023) is Stable Diffusion fine-tuned to
   denoise six views of an object *on one canvas*. Self-attention spans the whole canvas, so the views
   agree with each other, and the cameras are fixed and known, so no pose estimation is needed.
2. **Reconstruct.** Three interchangeable modes turn the six posed views into a surface:
   - **InstantMesh (default, seconds).** A Large Reconstruction Model (Xu et al., 2024): a DINO
     ViT encodes each view together with its camera, a transformer decodes the tokens into a
     *triplane* (three axis-aligned feature planes, a factorised 3D feature volume), and small MLPs
     read an SDF and colour at any point. FlexiCubes extracts the mesh; because that extraction is
     differentiable, the model was trained on rendered depth and normals of its own mesh, which is
     why its surfaces come out smooth. It learned a prior over shapes from ~270k objects, so small
     disagreements between the generated views are averaged away instead of carved into the surface.
   - **NeuS (classic, minutes).** Fits a signed distance function `f(x)` to the six views by
     gradient descent through an *unbiased* volume renderer (Wang et al., 2021):
     `L = L_rgb + 0.5 · L_mask + 0.1 · L_eikonal`. Silhouette loss acts as a soft visual hull and
     the Eikonal term `(‖∇f‖ − 1)²` keeps `f` a true distance field. Marching cubes extracts the mesh.
     Kept as a selectable mode so the two approaches can be compared on the same views.
   - **Check and redraw (experimental, estimated at two minutes).** This project's own addition. The other
     modes never look at the photo again once the views are drawn. This one finds the camera the
     photo was taken from, compares the InstantMesh result with the photo and the six views, has
     Zero123++ draw only the contradicted areas again, and keeps the new mesh only if it fits the
     photo better. Then it paints the photo itself onto the side it shows. It has **not
     been shown to beat the default**, which is why InstantMesh stays the default;
     [`notebooks/tessel_head_to_head.ipynb`](notebooks/tessel_head_to_head.ipynb) compares the two. The reasoning is in [ADR 0012](docs/architecture/adr/0012-check-and-redraw.md).
3. **Clean up.** Floaters are removed, small holes closed, the surface smoothed with a few
   Laplacian steps (which remove small bumps and shrink the object very slightly) and simplified
   with quadric error metrics to ~40k triangles, which keeps detail where the surface curves and makes the file about 10x smaller.
4. **Texture.** The mesh is UV-unwrapped (xatlas) and every texel is coloured by projecting it into
   the six views, using a z-buffer for visibility and weighting each view by `max(0, n·d)¹²`, so the
   camera that sees the surface most head-on wins. Unseen texels fall back to the model's colour.
   The result is then colour-matched to the photo.

Why InstantMesh became the default, with the theory and the measured problems of the NeuS-only
version, is in [ADR 0010](docs/architecture/adr/0010-instantmesh-texture-baking-cleanup.md).

The full derivations, design trade-offs (why not Gaussian splatting, why not a single feed-forward
network) and references are in [backend/README.md](backend/README.md#the-theory-stage-by-stage).

## Results

Three real results with the default settings. Everything after the first column comes from that one
photo.

| Photo | Six generated views | Model, side in the photo | Model, from behind |
| :---: | :---: | :---: | :---: |
| <img src="docs/media/results/rubber-duck-photo.webp" alt="Photo of a rubber duck" width="200"> | <img src="docs/media/results/rubber-duck-views.webp" alt="Six generated views of the rubber duck" width="200"> | <img src="docs/media/results/rubber-duck-front.webp" alt="3D model of the rubber duck, seen from the side in the photo" width="200"> | <img src="docs/media/results/rubber-duck-back.webp" alt="3D model of the rubber duck, seen from behind" width="200"> |
| <img src="docs/media/results/sneaker-photo.webp" alt="Photo of a sneaker" width="200"> | <img src="docs/media/results/sneaker-views.webp" alt="Six generated views of the sneaker" width="200"> | <img src="docs/media/results/sneaker-front.webp" alt="3D model of the sneaker, seen from the side in the photo" width="200"> | <img src="docs/media/results/sneaker-back.webp" alt="3D model of the sneaker, seen from behind" width="200"> |
| <img src="docs/media/results/toy-car-photo.webp" alt="Photo of a toy car" width="200"> | <img src="docs/media/results/toy-car-views.webp" alt="Six generated views of the toy car" width="200"> | <img src="docs/media/results/toy-car-front.webp" alt="3D model of the toy car, seen from the side in the photo" width="200"> | <img src="docs/media/results/toy-car-back.webp" alt="3D model of the toy car, seen from behind" width="200"> |

These are good cases: the photos were chosen because the background came off cleanly. Each model is
the only one made from its photo, not the best of several. For a fair measure, see the
[benchmark](#accuracy-benchmark) below.

<sub>Photos by Nataniel Ruiz (duck, sneaker) and Varun Jampani (car), from the
[DreamBooth dataset](https://huggingface.co/datasets/google/dreambooth),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The photos are resized; the views and 3D
models are made from them.</sub>

**Speed:** on a free Kaggle T4, a photo of a mug became a textured 1.6 MB mesh in 1 min 19 s with the
default method.

### Accuracy benchmark

How close do the meshes come to the real object? Both reconstruction methods are scored on 30
objects from **Google Scanned Objects** (real household items scanned by Google Research, CC BY 4.0):
one rendered photo in, the mesh compared with the scan after similarity alignment, using Chamfer
distance, F-score, normal consistency, silhouette IoU and PSNR in novel views, plus time and peak GPU
memory, with bootstrap confidence intervals and a paired Wilcoxon test. An "oracle views" run (perfect
views instead of Zero123++'s) separates the diffusion model's error from the reconstructor's.

<img src="docs/media/benchmark-chart.svg" alt="Benchmark chart: F-score, Chamfer distance and reconstruction time for InstantMesh and NeuS, with Zero123++ views and with ground-truth views" width="860">

| Method (30 objects, Kaggle T4) | Chamfer ↓ | F@0.1 ↑ | Normal cons. ↑ | Recon. time | Peak GPU |
| --- | ---: | ---: | ---: | ---: | ---: |
| **InstantMesh** (default) | **0.070** | **0.787** | **0.761** | **3.2 s** | 2.9 GiB |
| NeuS (classic) | 0.077 | 0.752 | 0.675 | 232 s | 3.1 GiB |
| InstantMesh, ground-truth views | 0.017 | 0.978 | 0.916 | 3.1 s | 2.9 GiB |
| NeuS, ground-truth views | 0.025 | 0.952 | 0.863 | 231 s | 3.1 GiB |

What this says, in plain words:

- **InstantMesh is the better default.** It is about **70 times faster** (3 s against 4 minutes) and at
  least as accurate. Its surfaces are clearly smoother and truer: normal consistency is better on
  28 of 30 objects (Wilcoxon p = 2.6·10⁻⁸). It also puts more of the surface within 10% of the right
  place (F@0.1, better on 21 of 30, p = 0.015). At the loosest tolerance (F@0.2) the two are a tie.
- **The bottleneck is the imagined views, not the reconstruction.** Given perfect views of the
  object, InstantMesh gets 97.8% of the surface right (F@0.1) and Chamfer drops 4×. So most of the
  error comes from Zero123++ guessing the unseen sides; a better multi-view model is the biggest lever.
- **Colour is the weakest part.** PSNR in new views is about 15 dB (23 dB with perfect views):
  the shape is mostly right, but colours of the hidden sides are guesses.

Full table with confidence intervals and per-metric tests: [docs/benchmark-results.md](docs/benchmark-results.md).
Protocol and caveats: [docs/benchmark.md](docs/benchmark.md). Run it yourself with
[`notebooks/tessel_benchmark.ipynb`](notebooks/tessel_benchmark.ipynb) on a free T4 (about 5 to 6 hours).

### Known limitations

Best results come from **a single solid object on a plain white background**. From hands-on tests:

| Input | How it does |
| --- | --- |
| Solid objects (mugs, shoes, toys, tools) | Good: right shape and colour |
| Busy backgrounds | Fine, as the background is removed first |
| Thin parts (handles, straps) | Usually kept, sometimes thinner than real |
| Small printed text and logos | Blurry: the generated views are only 320 px each |
| Faces and people | Experimental: the shape is rough and the likeness is weak |
| Glass and see-through objects | Not supported yet: the views have no consistent surface to rebuild |

These come from the multi-view diffusion stage, which was trained mostly on solid, opaque objects.

## Scaling to many users

One process on one GPU does one job at a time. To serve many people you need several GPUs, and jobs
that survive a crashed machine. The repository includes that version too, started with
`docker compose`. **Tessel does not need it today**: nothing is deployed this way, and it has not
served real traffic. It is here to show how the same pipeline would grow.

| Part | Lite mode (default) | Full stack |
| --- | --- | --- |
| Worker | Inside the API process | Separate containers, one GPU each |
| Job queue | In memory | Redis Streams |
| Job records | SQLite | Postgres |
| Photos and meshes | Local folder | S3-compatible storage |

Each part sits behind a small interface with two versions, so the API, the worker loop and the 3D
pipeline are the same code in both ([ADR 0008](docs/architecture/adr/0008-one-codebase-swappable-adapters.md)).
What the full stack adds:

- **More GPUs means more workers.** The API never touches a GPU. Workers take jobs from the shared
  queue, so adding capacity means starting another worker.
- **A crashed worker loses no job.** A worker holds a lease on its job and renews it while it runs.
  If the worker dies, the lease runs out and another worker takes the job.
- **Shared state.** Postgres is the source of truth for every job, and rate limits hold across all
  copies of the API.

Retries with backoff, a dead-letter queue, timeouts, `Idempotency-Key`, API keys and live progress
work in both modes.

To try it on any machine, with a stand-in model instead of the real one:

```bash
docker compose --profile cpu up --build
```

CI starts this stack on backend changes, sends a job through it, and runs integration tests against
real Postgres, Redis and S3-compatible storage. That checks the job system, not the models: the GPU
profile (`--profile gpu`) is not covered by CI.

Diagrams, the failure-handling table and the design decision records are in
[docs/architecture/](docs/architecture/README.md).

## Repository layout

| Path | What is there |
| --- | --- |
| [`backend/`](backend/) | The API, the worker and the 3D pipeline, one module per stage |
| [`frontend/`](frontend/) | Tessel, the Angular web app |
| [`notebooks/`](notebooks/) | Colab and Kaggle notebooks: run Tessel, run the accuracy benchmark, or compare Check and redraw with the default |
| [`scripts/`](scripts/) | `setup_gpu_env.sh` (pinned environment) and `serve_public.py` (server + tunnel) |
| [`docs/`](docs/) | Architecture, design decisions (ADRs), the benchmark protocol and screenshots |
| [`deploy/`](deploy/), `docker-compose.yml` | The optional full stack (S3 config, smoke test) and the feedback table |

## License

Tessel's own code is open source under the [MIT License](LICENSE): use it, change it and share it,
commercially or not, as long as you keep the copyright notice.

**That does not cover the models Tessel downloads when it runs.** They keep their own terms, and one
of them rules out commercial products:

| Downloaded at run time | Terms |
| --- | --- |
| [Zero123++](https://github.com/SUDO-AI-3D/zero123plus#license) model weights | **CC BY-NC 4.0, non-commercial.** The authors allow free use of the outputs |
| [InstantMesh](https://github.com/TencentARC/InstantMesh) code and weights | Apache 2.0. Some of its source files, including FlexiCubes, carry NVIDIA notices with stricter terms |
| [DINO](https://huggingface.co/facebook/dino-vitb16) and [U²-Net](https://github.com/xuebinqin/U-2-Net) | Apache 2.0 |

So Tessel as it stands is fine for learning, research and personal projects. To use it in a
commercial product, replace Zero123++ and check the InstantMesh files first.

The example photos in [`docs/media/results/`](docs/media/results/), and the pictures made from them,
are not under the MIT License. They are CC BY 4.0, credited under [Results](#results).

## References

- Shi et al., *Zero123++: a Single Image to Consistent Multi-view Diffusion Base Model*, 2023.
- Xu et al., *InstantMesh: Efficient 3D Mesh Generation from a Single Image with Sparse-view Large Reconstruction Models*, 2024.
- Hong et al., *LRM: Large Reconstruction Model for Single Image to 3D*, ICLR 2024.
- Shen et al., *Flexible Isosurface Extraction for Gradient-Based Mesh Optimization* (FlexiCubes), SIGGRAPH 2023.
- Wang et al., *NeuS: Learning Neural Implicit Surfaces by Volume Rendering for Multi-view Reconstruction*, NeurIPS 2021.
- Müller et al., *Instant Neural Graphics Primitives with a Multiresolution Hash Encoding*, SIGGRAPH 2022.
- Li et al., *Neuralangelo: High-Fidelity Neural Surface Reconstruction*, CVPR 2023.
- Gropp et al., *Implicit Geometric Regularization for Learning Shapes*, ICML 2020.
- Lorensen & Cline, *Marching Cubes*, SIGGRAPH 1987.
- Garland & Heckbert, *Surface Simplification Using Quadric Error Metrics*, SIGGRAPH 1997.
- Downs et al., *Google Scanned Objects: A High-Quality Dataset of 3D Scanned Household Items*, ICRA 2022.
- Knapitsch et al., *Tanks and Temples: Benchmarking Large-Scale Scene Reconstruction* (F-score), SIGGRAPH 2017.
- Qin et al., *U²-Net: Going Deeper with Nested U-Structure for Salient Object Detection*, 2020.
