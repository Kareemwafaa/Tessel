"""Worker reliability: retries, dead letters, timeouts, duplicates, crash recovery."""

from __future__ import annotations

import asyncio
import sqlite3
import threading
import time
import uuid

from app.backends.mock import MockBackend
from app.core.errors import TransientJobError
from app.db.models import Job
from app.worker.runner import Worker

from .conftest import ADMIN_KEY, client_for, make_settings, submit, wait_for


class FlakyBackend(MockBackend):
    """Fails with a transient error `failures` times, then works."""

    def __init__(self, failures: int) -> None:
        self.failures = failures
        self.calls = 0

    def generate(self, image, options, out_dir, progress):
        self.calls += 1
        if self.calls <= self.failures:
            raise TransientJobError("storage blip", code="transient")
        return super().generate(image, options, out_dir, progress)


class SlowBackend(MockBackend):
    """Reports progress every 50 ms for `seconds`, then writes the mesh."""

    def __init__(self, seconds: float) -> None:
        self.seconds = seconds

    def generate(self, image, options, out_dir, progress):
        end = time.monotonic() + self.seconds
        i = 0
        while time.monotonic() < end:
            i += 1
            progress(min(0.9, i / 100), "reconstructing")
            time.sleep(0.05)
        return super().generate(image, options, out_dir, progress)


class CountingSlowBackend(SlowBackend):
    calls = 0

    def generate(self, image, options, out_dir, progress):
        self.calls += 1
        return super().generate(image, options, out_dir, progress)


class CrashBackend(MockBackend):
    def generate(self, image, options, out_dir, progress):
        raise RuntimeError("CUDA error: an illegal memory access was encountered")


class PausingBackend(MockBackend):
    """Draws the views, then waits for `resume` before building the mesh. The
    first `failures` attempts fail after drawing them."""

    def __init__(self, failures: int = 0) -> None:
        self.failures = failures
        self.calls = 0
        self.resume = threading.Event()

    def generate(self, image, options, out_dir, progress):
        self.calls += 1
        if self.calls <= self.failures:
            image.convert("RGB").save(out_dir / "views.png")
            progress(0.5, "segmenting_views")
            raise TransientJobError("storage blip", code="transient")
        if self.failures:
            progress(0.1, "multiview")
            self.resume.wait(10)
        image.convert("RGB").save(out_dir / "views.png")
        progress(0.5, "segmenting_views")
        self.resume.wait(10)
        super().generate(image, options, out_dir, progress)


def container(client):
    return client.app.state.container


def test_transient_failures_are_retried(tmp_path):
    backend = FlakyBackend(failures=2)
    with client_for(make_settings(tmp_path, max_attempts=3), backend=backend) as client:
        job_id = submit(client).json()["job_id"]
        body = wait_for(client, job_id)
        assert body["status"] == "succeeded" and body["attempts"] == 3
        assert backend.calls == 3


def test_exhausted_retries_go_to_dead_letter_and_can_be_redriven(tmp_path):
    backend = FlakyBackend(failures=2)
    with client_for(make_settings(tmp_path, max_attempts=2), backend=backend) as client:
        job_id = submit(client).json()["job_id"]
        body = wait_for(client, job_id)
        assert body["status"] == "failed" and body["dead_lettered"] is True and body["attempts"] == 2

        admin = {"X-API-Key": ADMIN_KEY}
        dead = client.get("/v1/admin/dead-letters", headers=admin).json()
        assert [j["job_id"] for j in dead["jobs"]] == [job_id]
        assert dead["messages"][0]["job_id"] == job_id

        # The backend now works (its failures are used up): re-drive succeeds.
        assert client.post(f"/v1/admin/jobs/{job_id}/redrive", headers=admin).status_code == 200
        body = wait_for(client, job_id, states=("succeeded",))
        assert body["dead_lettered"] is False
        assert client.post(f"/v1/admin/jobs/{job_id}/redrive", headers=admin).status_code == 409


def test_unknown_errors_are_retried_then_dead_lettered(tmp_path):
    with client_for(make_settings(tmp_path, max_attempts=2), backend=CrashBackend()) as client:
        body = wait_for(client, submit(client).json()["job_id"])
        assert body["status"] == "failed" and body["error_code"] == "internal" and body["dead_lettered"]


def test_timeout_is_permanent(tmp_path):
    with client_for(make_settings(tmp_path, job_timeout_s=0.3), backend=SlowBackend(seconds=5)) as client:
        body = wait_for(client, submit(client).json()["job_id"])
        assert body["status"] == "failed" and body["error_code"] == "timeout" and body["attempts"] == 1


def test_progress_is_visible_while_running(tmp_path):
    with client_for(make_settings(tmp_path), backend=SlowBackend(seconds=1.0)) as client:
        job_id = submit(client).json()["job_id"]
        running = wait_for(client, job_id, states=("running",))
        deadline = time.time() + 3
        while running["progress"] == 0 and time.time() < deadline:
            running = client.get(f"/v1/jobs/{job_id}").json()
        assert running["stage"] in ("reconstructing", "segmenting") and running["progress"] > 0
        assert wait_for(client, job_id)["status"] == "succeeded"


def poll(client, job_id, ready, timeout=5):
    deadline = time.time() + timeout
    while time.time() < deadline:
        body = client.get(f"/v1/jobs/{job_id}").json()
        if ready(body):
            return body
        time.sleep(0.03)
    raise AssertionError(f"never got there: {body}")


def test_views_are_available_while_the_mesh_is_being_built(tmp_path):
    backend = PausingBackend()
    with client_for(make_settings(tmp_path), backend=backend) as client:
        job_id = submit(client).json()["job_id"]
        try:
            body = poll(client, job_id, lambda b: b["views_url"])
            assert body["status"] == "running" and body["result_url"] is None
            views = client.get(body["views_url"])
            assert views.status_code == 200 and views.content.startswith(b"\x89PNG")
            assert views.headers["cache-control"] == "no-store"  # a retry draws new ones
        finally:
            backend.resume.set()
        done = wait_for(client, job_id)
        assert done["status"] == "succeeded" and done["views_url"]
        assert "max-age" in client.get(done["views_url"]).headers["cache-control"]


def test_a_retry_does_not_show_the_failed_attempts_views(tmp_path):
    backend = PausingBackend(failures=1)
    with client_for(make_settings(tmp_path), backend=backend) as client:
        job_id = submit(client).json()["job_id"]
        try:
            body = poll(client, job_id, lambda b: b["attempts"] == 2 and b["stage"] == "multiview")
            assert body["views_url"] is None
        finally:
            backend.resume.set()
        assert wait_for(client, job_id)["status"] == "succeeded"


def test_a_slow_progress_write_cannot_overwrite_a_newer_one(tmp_path, monkeypatch):
    backend = PausingBackend()
    with client_for(make_settings(tmp_path), backend=backend) as client:
        jobs = container(client).jobs
        set_progress, written = jobs.set_progress, []

        async def slow_at_first(job_id, progress, stage):
            if stage == "segmenting":
                await asyncio.sleep(0.2)
            await set_progress(job_id, progress, stage)
            written.append(stage)

        monkeypatch.setattr(jobs, "set_progress", slow_at_first)
        job_id = submit(client).json()["job_id"]
        try:
            deadline = time.time() + 5
            while len(written) < 3 and time.time() < deadline:
                time.sleep(0.03)
            assert written == ["segmenting", "segmenting", "segmenting_views"]
            assert client.get(f"/v1/jobs/{job_id}").json()["stage"] == "segmenting_views"
        finally:
            backend.resume.set()
        wait_for(client, job_id)


def test_a_failed_early_views_upload_does_not_fail_the_job(tmp_path, monkeypatch):
    with client_for(make_settings(tmp_path)) as client:
        storage = container(client).storage
        put_file, failed = storage.put_file, []

        async def flaky(key, path, content_type):
            if key.endswith("views.png") and not failed:
                failed.append(key)
                raise OSError("storage blip")
            await put_file(key, path, content_type)

        monkeypatch.setattr(storage, "put_file", flaky)
        done = wait_for(client, submit(client).json()["job_id"])
        assert failed and done["status"] == "succeeded" and done["attempts"] == 1
        assert client.get(done["views_url"]).status_code == 200


def test_duplicate_messages_do_not_rerun_jobs(tmp_path):
    with client_for(make_settings(tmp_path)) as client:
        c = container(client)
        job_id = submit(client).json()["job_id"]
        wait_for(client, job_id)
        client.portal.call(c.queue.enqueue, job_id)  # a redelivery of a finished job
        time.sleep(0.5)
        body = client.get(f"/v1/jobs/{job_id}").json()
        assert body["attempts"] == 1
        depth = client.portal.call(c.queue.depth)
        assert depth["ready"] == 0 and depth["inflight"] == 0


def test_crashed_worker_lease_is_reclaimed(tmp_path):
    """A message taken by a worker that died is redelivered after the visibility timeout."""
    with client_for(make_settings(tmp_path, visibility_timeout_s=0.5), backend=SlowBackend(seconds=0.1)) as client:
        c = container(client)
        client.app.state.worker.stop()  # pause the real worker so the ghost gets the message
        time.sleep(2.2)
        job_id = submit(client).json()["job_id"]
        msg = client.portal.call(c.queue.receive, "ghost-worker", 1.0)
        assert msg is not None and msg.job_id == job_id

        from app.worker.runner import Worker

        worker = Worker(c, SlowBackend(seconds=0.1), worker_id="rescuer")
        running = client.portal.start_task_soon(worker.run)
        body = wait_for(client, job_id, timeout=10)
        worker.stop()
        running.result(timeout=15)
        assert body["status"] == "succeeded"
        assert client.portal.call(c.queue.depth)["inflight"] == 0


def test_reconciler_enqueues_orphaned_jobs(tmp_path):
    """A job row whose enqueue was lost (crash between insert and XADD) still runs."""
    with client_for(make_settings(tmp_path, stale_queued_after_s=0)) as client:
        c = container(client)
        submit(client)  # stores the input image under its hash
        first = client.get("/v1/jobs").json()["items"][0]
        wait_for(client, first["job_id"])
        src = client.portal.call(c.jobs.get, uuid.UUID(first["job_id"]))
        orphan = Job(
            owner=src.owner,
            backend="mock",
            options=src.options,
            input_key=src.input_key,
            input_sha256=src.input_sha256,
            max_attempts=3,
        )
        client.portal.call(c.jobs.create, orphan)
        client.portal.call(client.app.state.worker._reconcile)
        assert wait_for(client, str(orphan.id))["status"] == "succeeded"


def test_poison_message_is_dead_lettered(tmp_path):
    """A job whose every attempt killed its worker is dead-lettered, not redelivered forever."""
    with client_for(make_settings(tmp_path)) as client:
        c = container(client)
        first = submit(client).json()["job_id"]
        src = client.portal.call(c.jobs.get, uuid.UUID(wait_for(client, first)["job_id"]))
        job = Job(
            owner=src.owner,
            backend="mock",
            options=src.options,
            input_key=src.input_key,
            input_sha256=src.input_sha256,
            max_attempts=2,
        )
        client.portal.call(c.jobs.create, job)
        for _ in range(2):  # two workers took it and died before recording anything
            client.portal.call(c.jobs.start_attempt, job.id, "crashed-worker")

        client.portal.call(c.queue.enqueue, str(job.id))  # the lease expired: redelivery
        body = wait_for(client, str(job.id))
        assert body["status"] == "failed" and body["error_code"] == "worker_lost"
        assert body["dead_lettered"] and body["attempts"] == 2
        dead = client.get("/v1/admin/dead-letters", headers={"X-API-Key": ADMIN_KEY}).json()
        assert [m["job_id"] for m in dead["messages"]] == [str(job.id)]


def test_failure_classification_does_not_need_torch():
    """CPU workers (mock model) have no torch; classifying a failure must not import it."""
    import subprocess
    import sys

    code = (
        "import sys; sys.modules['torch'] = None\n"
        "from app.core.errors import classify\n"
        "from app.pipeline.errors import MeshingError, PreprocessError\n"
        "assert classify(PreprocessError('x')).code == 'no_foreground'\n"
        "assert classify(MeshingError('x')).code == 'empty_mesh'\n"
        "assert classify(RuntimeError('x')).code == 'internal'\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True, cwd=str(__import__("pathlib").Path(__file__).parents[1]))


def test_jobs_cut_off_by_a_restart_run_again_in_lite_mode(tmp_path):
    """Stopping a notebook cell mid-job used to leave the job running forever, and two of
    them used up the owner's in-flight limit for good."""
    s = make_settings(tmp_path, anon_max_inflight=2)
    with client_for(s) as client:
        ids = [submit(client).json()["job_id"] for _ in range(2)]
        for job_id in ids:
            wait_for(client, job_id)
    with sqlite3.connect(tmp_path / "test.db") as db:  # as a killed process leaves them
        db.execute("UPDATE jobs SET status = 'running', result_key = NULL, attempts = 1")
    db.close()
    with client_for(s) as client:
        for job_id in ids:
            body = wait_for(client, job_id)
            assert body["status"] == "succeeded" and body["attempts"] == 2
        assert submit(client).status_code == 202


def test_a_duplicate_message_does_not_run_a_job_twice(tmp_path):
    backend = CountingSlowBackend(seconds=1.0)
    s = make_settings(tmp_path, visibility_timeout_s=30)
    with client_for(s, backend=backend) as client:
        c = container(client)
        others = [Worker(c, backend) for _ in range(3)]
        for w in others:
            client.portal.start_task_soon(w.run)
        job_id = submit(client).json()["job_id"]
        wait_for(client, job_id, states=("running",))
        poll(client, job_id, lambda j: j["progress"] > 0)
        for _ in range(3):  # what the reconciler does when the line is long
            client.portal.call(c.queue.enqueue, job_id)
        body = wait_for(client, job_id)
        for w in others:
            w.stop()
        assert body["status"] == "succeeded" and body["attempts"] == 1
        assert backend.calls == 1
