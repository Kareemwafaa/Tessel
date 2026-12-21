import { ApiError } from './api.service';

export interface Problem {
  title: string;
  detail: string;
  /** Set when the fix is a different GPU link rather than a different photo. */
  connection?: boolean;
}

export const WRONG_TYPE: Problem = {
  title: 'That file won’t work',
  detail: 'Use a JPG, PNG or WebP photo.',
};

export const TOO_LARGE: Problem = {
  title: 'That photo is too large',
  detail: 'The limit is 10 MB. Save a smaller copy and try again.',
};

export const JOB_GONE: Problem = {
  title: 'That model is no longer on the server',
  detail: 'Choose the photo again to make a new one.',
};

/** Turns whatever stopped a job into something a person can act on. */
export function explain(err: unknown): Problem {
  // fetch() rejects with TypeError when it gets no answer at all.
  if (err instanceof TypeError) {
    return {
      title: 'The GPU stopped answering',
      detail:
        'Check that the notebook is still running, then try again. Your photo and settings are still here.',
      connection: true,
    };
  }
  const message = err instanceof Error ? err.message : String(err);
  if (/no foreground/i.test(message)) {
    return {
      title: 'No object found in this photo',
      detail:
        'Nothing was left after removing the background. Try a photo with one object that stands out, or turn off “Remove background” if it’s already cut out.',
    };
  }
  if (/no surface|empty|bounding box|grid/i.test(message) && !(err instanceof ApiError)) {
    return {
      title: 'No shape came out of this photo',
      detail:
        'Try again, or use a photo with one solid object on a plain background. Glass and see-through things don’t work yet.',
    };
  }
  if (err instanceof ApiError) {
    if (err.status === 413) return TOO_LARGE;
    if (err.status === 429 || err.status === 503) {
      return { title: 'The GPU is busy', detail: 'Wait a minute, then try again.' };
    }
    // Cloudflare tunnels answer 502 or 5xx codes from 520 up once the notebook behind them has stopped.
    if (err.status === 502 || err.status === 504 || err.status >= 520)
      return explain(new TypeError());
  }
  return { title: 'The model didn’t finish', detail: message };
}
