/** What stands in the studio. */
export type StudioSubject =
  /** The home page's sample object. */
  | { kind: 'example' }
  /** The chosen photo, as a print standing on the floor. */
  | { kind: 'photo'; url: string }
  /** A running job: six prints around the photo, blank until the views arrive. */
  | { kind: 'views'; photo: string | null; grid: string | null }
  /** A finished model (object URL of the .glb). */
  | { kind: 'model'; url: string };

/** How a model is drawn. */
export type Surface = 'colour' | 'clay' | 'mesh';

export function sameSubject(a: StudioSubject, b: StudioSubject): boolean {
  return JSON.stringify(a) === JSON.stringify(b);
}
