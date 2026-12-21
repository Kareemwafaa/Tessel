"""GPU worker process: `python -m app.worker`.

Shuts down gracefully on SIGTERM/SIGINT: it stops taking messages and finishes
the current job (an unfinished job's lease simply expires and another worker
picks it up).
"""

from __future__ import annotations

import asyncio
import signal

from ..container import build_container
from ..core.config import get_settings
from ..core.logging import get_logger, setup_logging
from .pipeline import create_backend
from .runner import Worker


async def main() -> None:
    s = get_settings()
    setup_logging(s.log_level, s.log_json)
    log = get_logger("app.worker")
    c = build_container(s)
    await c.start()
    worker = Worker(c, create_backend(s))
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, worker.stop)
    log.info("worker_process_started")
    try:
        await worker.run()
    finally:
        await c.close()


if __name__ == "__main__":
    asyncio.run(main())
