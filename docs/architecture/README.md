# System architecture

The backend is built around one scarce resource: GPU time. By default it is a
single process on one GPU (`python -m app.lite`): an API, an in-memory queue and
a worker, with SQLite and local files.

The same code can also run as a small distributed system (`docker compose up`),
designed for many users and several GPUs. A stateless API gateway accepts work, a
durable queue hands it to GPU workers, Postgres records what happened, and object
storage holds the files. Most of this page explains that design.

- [Run modes](#run-modes)
- [Components](#components)
- [Life of a job](#life-of-a-job)
- [Job state machine](#job-state-machine)
- [Failure handling](#failure-handling)
- [API](#api)
- [Logging](#logging)
- [Code map](#code-map)
- [Scaling path](#scaling-path)
- [Decision records](#decision-records)

## Run modes

**Lite mode is the default way to run Tessel**: the notebook, `scripts/serve_public.py` and the Modal
script all use it. The full stack is the design for many users. CI runs it with a mock model, but
nothing is deployed that way today.

Each piece of infrastructure sits behind a small interface with two
implementations; `app/container.py` is the only place that picks one.

| Interface | Lite (`python -m app.lite`) | Full (`docker compose`) |
| --- | --- | --- |
| Job store | SQLite (WAL), same models and migrations | Postgres, Alembic migrations |
| Queue | In-process asyncio queue with the same semantics | Redis Streams consumer group, delayed ZSET, dead-letter stream |
| Events | In-process broadcaster | Redis pub/sub |
| Storage | Local directory | SeaweedFS, or any S3 (AWS, R2, B2, MinIO) |
| Rate limiter | In-memory token bucket | Redis token bucket (Lua) |
| Worker | Background task in the API process | Separate containers, one GPU each |

Compose profiles: `gpu` adds the real worker (NVIDIA GPU), and `cpu` adds a
worker with a mock model for laptops and CI. Scale workers with
`docker compose --profile cpu up --scale worker-cpu=3`.

The rest of this page describes the full stack. Lite mode follows the same steps with the simpler
parts from the table.

## Components

```mermaid
flowchart LR
    client["Web app / API client"]

    subgraph gw["API gateway (FastAPI, stateless, N replicas)"]
        auth["Auth + rate limit"]
        idem["Idempotency"]
        sse["SSE relay"]
    end

    subgraph redis["Redis"]
        stream[("Stream i3d:jobs<br/>consumer group")]
        delayed[("ZSET<br/>delayed retries")]
        dead[("Stream<br/>dead letters")]
        pubsub(["Pub/sub<br/>job events"])
        buckets[("Token buckets")]
    end

    pg[("Postgres<br/>jobs, api_keys")]
    s3[("S3 (SeaweedFS locally)<br/>inputs, meshes")]

    subgraph workers["GPU workers (M replicas)"]
        w1["Worker<br/>Zero123++ → InstantMesh → texture"]
    end

    client -- "POST /v1/jobs" --> gw
    client -. "GET /v1/jobs/{id}/events (SSE)" .-> sse
    auth --> buckets
    gw -- "insert job" --> pg
    gw -- "put image (sha256)" --> s3
    gw -- "XADD" --> stream
    stream -- "XREADGROUP" --> w1
    w1 -- "guarded state updates" --> pg
    w1 -- "results" --> s3
    w1 -- "progress" --> pubsub
    pubsub --> sse
    w1 -- "retry" --> delayed
    delayed -- "due → XADD" --> stream
    w1 -- "exhausted" --> dead
```

| Component | Responsibility | State |
| --- | --- | --- |
| Gateway (`app/api`, `app/services`) | Validate, authenticate, rate-limit, deduplicate, store the input, enqueue, serve status, SSE and files | None (any replica can serve any request) |
| Queue (`app/jobqueue`) | Deliver each job to one worker at a time, with leases, retries and dead letters | Redis stream, delayed ZSET, dead-letter stream |
| Worker (`app/worker`) | Run the ML pipeline, report progress, record the outcome | The loaded models only |
| Job store (`app/db`) | Source of truth for every job and API key | Postgres (SQLite in lite mode) |
| Object storage (`app/storage`) | Inputs (content-addressed) and outputs (per job) | Any S3: SeaweedFS locally, AWS/R2/B2 in production (local disk in lite mode) |
| Event bus (`app/bus`) | Progress fan-out and worker heartbeats | Redis pub/sub and expiring keys |

## Life of a job

```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant G as Gateway
    participant DB as Postgres
    participant S as S3
    participant Q as Redis stream
    participant W as Worker

    C->>G: POST /v1/jobs (image, Idempotency-Key)
    G->>G: API key, token bucket, in-flight cap
    G->>DB: same (owner, key) seen before?
    alt replay
        DB-->>G: existing job
        G-->>C: 200 + Idempotent-Replayed: true
    else new
        G->>S: put inputs/<sha256>.png
        G->>DB: INSERT job (queued)
        G->>Q: XADD {job_id}
        G-->>C: 202 + Location + events_url
    end
    C->>G: GET /v1/jobs/{id}/events
    G-->>C: event: snapshot
    W->>Q: XREADGROUP (lease starts)
    W->>DB: UPDATE … SET running WHERE status IN (queued, running)
    loop every progress tick
        W->>W: deadline check (cooperative timeout)
        W-->>G: publish progress (pub/sub)
        G-->>C: event: progress
        W->>Q: XCLAIM JUSTID (renew lease)
    end
    W->>S: put jobs/<id>/result.glb, views.png
    W->>DB: UPDATE … SET succeeded WHERE status = running
    W->>Q: XACK + XDEL
    W-->>G: publish done
    G-->>C: event: done
    C->>G: GET /v1/jobs/{id}/result
    G->>S: stream object
    G-->>C: model/gltf-binary
```

If the enqueue in step 6 is lost (the gateway crashes between the insert and
the `XADD`), the job row still says `queued`. A reconciler in every worker
re-enqueues jobs that have been `queued` for longer than
`STALE_QUEUED_AFTER_S`, so a job can be delayed but never lost.

## Job state machine

```mermaid
stateDiagram-v2
    [*] --> queued: POST /v1/jobs
    queued --> running: worker claims the message
    running --> succeeded: outputs uploaded
    running --> queued: transient error, attempts left
    running --> failed: permanent error or timeout
    running --> failed: retries exhausted (dead_lettered = true)
    failed --> queued: admin re-drive (dead letters only)
    succeeded --> [*]
    failed --> [*]
```

Every transition is a guarded `UPDATE … WHERE status IN (…)`, so a duplicate
or late message can never move a finished job backwards. A worker that
receives a message for a finished job acknowledges it and does nothing.

## Failure handling

Delivery is **at-least-once**; every consumer step is idempotent, so that is
enough for exactly-once *effects*.

| Failure | What happens | Where |
| --- | --- | --- |
| Client retries a submit | Same `Idempotency-Key` returns the original job; the key with a different body is a 422 | `services/jobs.py`, unique `(owner, idempotency_key)` |
| Two submits race with one key | The unique index lets one insert win; the loser reads the winner's row | `db/repository.py` |
| Worker crashes mid-job | Its lease is not renewed; another worker takes the message with `XAUTOCLAIM` after `VISIBILITY_TIMEOUT_S` | `jobqueue/redis_streams.py` |
| Transient error (OOM, network, storage) | Retried with exponential backoff and jitter, via a delayed ZSET (no blocked worker while waiting) | `worker/runner.py`, `core/errors.py` |
| Permanent error (bad image, no foreground, empty mesh) | Failed at once with a typed `error_code` | `core/errors.py` |
| Unknown error | Treated as transient; after `MAX_ATTEMPTS` it is dead-lettered | `worker/runner.py` |
| Job runs too long | The deadline is checked at every progress tick; `JobTimeout` fails the job and keeps the models loaded | `worker/runner.py` |
| Database or Redis down while recording a failure | The message is left unacknowledged and is redelivered later | `worker/runner.py` |
| Gateway crashes after insert, before enqueue | The reconciler re-enqueues stale `queued` jobs | `worker/runner.py` |
| Shutdown (SIGTERM) | The worker stops taking messages and finishes the current job within the grace period | `worker/__main__.py` |

Tests for each row live in `backend/tests/test_worker.py` (lite mode) and
`backend/tests/test_integration.py` (real Postgres, Redis and S3).

## API

Interactive docs are served at `/docs`. Versioned routes live under `/v1`;
the original routes stay as aliases so the web app keeps working.

| Route | Purpose |
| --- | --- |
| `POST /v1/jobs` (alias `POST /generate`) | Upload an image. `202` with `Location`; honours `Idempotency-Key` |
| `GET /v1/jobs/{id}` (alias `/jobs/{id}`) | Job snapshot, for polling |
| `GET /v1/jobs/{id}/events` | Server-Sent Events: `snapshot`, `progress`, `status`, `retrying`, `done` |
| `GET /v1/jobs/{id}/result`, `/views` | The `.glb` mesh and the six generated views, streamed from storage |
| `GET /v1/jobs` | The caller's jobs, newest first, cursor pagination |
| `/v1/admin/api-keys` | Create, list and revoke API keys (admin) |
| `/v1/admin/dead-letters`, `/v1/admin/jobs/{id}/redrive` | Inspect and re-drive dead-lettered jobs (admin) |
| `/v1/admin/queue` | Queue depth by state and live workers (admin) |
| `/healthz`, `/readyz`, `/health` | Liveness, readiness, legacy status |

**Auth.** Keys look like `i3d_<prefix>_<secret>`; only a SHA-256 hash is
stored. Send them as `X-API-Key` or `Authorization: Bearer`. With
`AUTH_MODE=optional` anonymous callers are allowed with per-IP limits, which
is how the public web app works without a key.

**Limits.** A token bucket per key or IP (an atomic Lua script in Redis, so
all gateway replicas share it) and a cap on jobs in flight per caller.
Responses carry `RateLimit-Limit` and `RateLimit-Remaining`; a refusal is a
429 with `Retry-After`.

**Errors.** Every error is an RFC 9457 `application/problem+json` body with
a stable `code` and the `request_id`.

## Logging

structlog writes one line per event with `request_id`, `job_id`, `attempt` and
`worker_id`, bound through context variables, so one job's lines can be picked
out of the log. JSON in the full stack, plain text in lite mode. Queue depth
and live workers are at `/v1/admin/queue`.

## Code map

```
backend/app/
  main.py            app factory, middleware, problem+json handlers
  lite.py            single-process entry point for notebooks
  container.py       composition root: picks the adapters for the mode
  api/               routes (jobs, admin, health), auth, schemas
  services/jobs.py   submit use case: validation, idempotency, enqueue
  jobqueue/          JobQueue interface, Redis Streams and in-memory
  bus/               EventBus interface, Redis and in-memory
  storage/           ObjectStorage interface, S3 and local
  db/                models, repositories, Alembic migrations
  worker/            the worker loop and the pipeline adapter
  core/              config, errors, logging, rate limiting
  pipeline/          the ML: segmentation, Zero123++, InstantMesh, NeuS, texturing
```

## Scaling path

1. **More GPUs:** add worker replicas. The consumer group spreads jobs over them.
2. **Bursts:** the queue depth (`/v1/admin/queue`) and the in-flight cap can drive autoscaling
   (KEDA on Kubernetes, or Modal).
3. **Hot reads:** job snapshots are tiny; read replicas or a short cache come
   before any change of architecture.
4. **Big files:** presigned URLs and a CDN in front of the bucket (ADR 0007).
5. **More models:** one stream per backend, with workers subscribing to the
   streams they can serve.

## Decision records

| # | Decision |
| --- | --- |
| [0001](adr/0001-separate-gateway-and-gpu-workers.md) | Separate the API gateway from the GPU workers |
| [0002](adr/0002-redis-streams-queue.md) | Redis Streams with a small hand-written consumer |
| [0003](adr/0003-postgres-source-of-truth.md) | Postgres is the source of truth; Redis is transport |
| [0004](adr/0004-content-addressed-uploads.md) | Store uploads once, addressed by SHA-256 |
| [0005](adr/0005-sse-for-progress.md) | Server-Sent Events for progress, polling kept |
| [0006](adr/0006-cooperative-timeouts.md) | Cooperative timeouts instead of killing processes |
| [0007](adr/0007-stream-files-through-gateway.md) | Stream files through the gateway |
| [0008](adr/0008-one-codebase-swappable-adapters.md) | One code base with swappable adapters (full and lite) |
| [0009](adr/0009-s3-server-for-local-runs.md) | SeaweedFS as the local S3 server |
| [0010](adr/0010-instantmesh-texture-baking-cleanup.md) | InstantMesh by default, texture baking and mesh cleanup |
| [0011](adr/0011-benchmark-protocol.md) | An accuracy benchmark on Google Scanned Objects |
| [0012](adr/0012-check-and-redraw.md) | Check and redraw, an experimental mode that looks at the photo again |
