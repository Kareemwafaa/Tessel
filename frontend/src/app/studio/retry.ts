/**
 * Calls `load` until it succeeds, waiting `waitMs` after each failure.
 * Resolves with null once `signal` aborts.
 */
export async function retry<T>(
  load: () => Promise<T>,
  signal: AbortSignal,
  waitMs: number,
  onFailure?: (err: unknown) => void,
): Promise<T | null> {
  while (!signal.aborted) {
    try {
      return await load();
    } catch (err) {
      if (signal.aborted) break;
      onFailure?.(err);
      await new Promise<void>((resolve) => {
        const done = () => {
          clearTimeout(timer);
          signal.removeEventListener('abort', done);
          resolve();
        };
        const timer = setTimeout(done, waitMs);
        signal.addEventListener('abort', done);
      });
    }
  }
  return null;
}
