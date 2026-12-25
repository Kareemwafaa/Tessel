# Tessel (Image to 3D): frontend

Angular app for the Image-to-3D platform: upload an image, watch the job's
progress, view the generated mesh in 3D and download it as `.glb`.

## Run locally

```bash
npm install
npm start            # http://localhost:4200
```

### Which backend it talks to

One static build works with any backend; nothing is baked in at build time. The URL is chosen at
runtime, first match wins:

1. `?api=<url>` in the page address. It is saved in the browser and removed from the address. The
   free-GPU notebook prints a link like this, so visitors connect with one click.
2. The URL saved in this browser, set from the **GPU connected** / **No GPU connected** button in the top-right
   corner (it checks `GET /health` before switching).
3. `apiUrl` in `public/config.json` (`dist/frontend/browser/config.json` after a build): the
   deployment's default. Editing it needs no rebuild.
4. `http://localhost:8000`, only when the page itself is opened from this computer. Elsewhere the
   visitor pastes a link, because looking for a local server makes Chrome ask them for access to
   their local devices.

When no backend answers, the strip under the studio asks for a link. The backend must allow
this app's origin in `CORS_ORIGINS` (`*` is fine: the API uses no cookies).

### Feedback form

The **Give feedback** button, shown beside a finished model, sends a rating, a message and, only if
the person opts in, the photo and the generated `.glb` straight to a Supabase project (no server of
ours). It stays hidden until `feedback.supabaseUrl` and `feedback.supabaseAnonKey` are filled in `public/config.json`. Setup
steps and the privacy rules: [`docs/feedback.md`](../docs/feedback.md).

## Build and test

```bash
npm run build        # static files in dist/frontend/browser, host on any static host
npx ng test --watch=false
```

## How it talks to the backend

| Call | Used for |
| --- | --- |
| `POST /generate` (multipart `image`, `remove_background`, `mc_resolution`) | starts a job, returns `{job_id}` |
| `GET /jobs/{job_id}` every 2.5 s | status, `progress` 0..1, optional `stage` (segmenting, multiview, segmenting_views, reconstructing, redrawing, meshing, texturing), `error`; up to 5 transient failures are retried |
| `GET /health` every 30 s | the GPU status in the top bar |
| `GET {views_url}` | the six generated views, 2 across and 3 down, shown while the mesh is built |
| `GET /jobs/{job_id}/result` | the `.glb`, fetched once and reused for the viewer and the download |

## The studio

The first screen is a photo studio: the object stands on a coloured paper backdrop, and one line
you can drag splits it into its surface and its mesh. It is drawn with
[three.js](https://threejs.org) in `src/app/studio/`, loaded lazily and only redrawn when something
changes. The strip underneath (`app.html`) holds every state of a job: choose a photo, settings,
progress, download, and errors with a way out (`messages.ts`).

The sofa on the start screen is a modelled stand-in, not a Tessel result. To show a real one,
replace `public/studio/example.glb` and `public/studio/example-photo.webp` (4:3); any size and
position works, facing +Z with Y up.

Client-side limits (PNG/JPEG/WebP, 10 MB) are a guess; the backend has the final say.

Jobs take a few minutes, so the running job's id is kept in the address bar
(`?job=...`). Reloading the page resumes it instead of losing it.

## Deploy

Pushed to GitHub Pages by `.github/workflows/pages.yml` on every change to `frontend/` on `main`.
One-time setup: repo Settings → Pages → Source: "GitHub Actions".
