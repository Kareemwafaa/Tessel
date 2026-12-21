import { ApiError } from './api.service';
import { explain, TOO_LARGE } from './messages';

describe('explain', () => {
  it('points at the connection when there is no answer', () => {
    expect(explain(new TypeError('Failed to fetch')).connection).toBe(true);
    expect(explain(new ApiError(502, 'Bad gateway')).connection).toBe(true);
    expect(explain(new ApiError(530, 'Tunnel error')).connection).toBe(true);
  });

  it('turns known pipeline errors into advice', () => {
    expect(
      explain(new Error('No foreground found in the image after background removal.')).title,
    ).toContain('No object');
    expect(
      explain(new Error('InstantMesh returned the empty-shape fallback (a box).')).title,
    ).toContain('No shape');
  });

  it('covers size and rate limits', () => {
    expect(explain(new ApiError(413, 'Too large'))).toBe(TOO_LARGE);
    expect(explain(new ApiError(429, 'Slow down')).title).toContain('busy');
  });

  it('passes anything else through', () => {
    expect(explain(new Error('Something odd')).detail).toBe('Something odd');
  });
});
