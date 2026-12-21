import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { retry } from './retry';

describe('retry', () => {
  beforeEach(() => vi.useFakeTimers());
  afterEach(() => vi.useRealTimers());

  it('asks again after a failure until it succeeds', async () => {
    const load = vi
      .fn<() => Promise<string>>()
      .mockRejectedValueOnce(new Error('tunnel'))
      .mockRejectedValueOnce(new Error('tunnel'))
      .mockResolvedValue('views');
    const failed = vi.fn();
    const result = retry(load, new AbortController().signal, 3000, failed);

    await vi.advanceTimersByTimeAsync(2999);
    expect(load).toHaveBeenCalledTimes(1);
    await vi.advanceTimersByTimeAsync(3001);

    expect(await result).toBe('views');
    expect(load).toHaveBeenCalledTimes(3);
    expect(failed).toHaveBeenCalledTimes(2);
  });

  it('stops asking once it is no longer wanted', async () => {
    const load = vi.fn<() => Promise<string>>().mockRejectedValue(new Error('tunnel'));
    const wanted = new AbortController();
    const result = retry(load, wanted.signal, 3000);

    await vi.advanceTimersByTimeAsync(100);
    wanted.abort();
    await vi.advanceTimersByTimeAsync(10_000);

    expect(await result).toBeNull();
    expect(load).toHaveBeenCalledTimes(1);
  });
});
