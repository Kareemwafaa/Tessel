import {
  ChangeDetectionStrategy,
  Component,
  DestroyRef,
  ElementRef,
  afterNextRender,
  effect,
  inject,
  input,
  output,
  signal,
  viewChild,
} from '@angular/core';
import { StudioScene } from './studio-scene';
import { StudioSubject, Surface } from './studio-types';

/** The 3D canvas. Loaded with @defer, so three.js stays out of the first download. */
@Component({
  selector: 'app-studio',
  changeDetection: ChangeDetectionStrategy.OnPush,
  template: `<canvas #canvas tabindex="0" role="img" [attr.aria-label]="label()"></canvas>`,
})
export class Studio {
  readonly subject = input.required<StudioSubject>();
  readonly surface = input<Surface>('colour');
  readonly wipe = input(1);
  readonly spin = input(false);
  readonly label = input('3D model');
  /** The subject is on screen; carries its triangle count (0 for prints). */
  readonly shown = output<{ subject: StudioSubject; triangles: number }>();
  /** It could not be drawn: no WebGL, or a file that would not load. */
  readonly failed = output<StudioSubject>();

  private readonly canvas = viewChild.required<ElementRef<HTMLCanvasElement>>('canvas');
  private readonly scene = signal<StudioScene | null>(null);

  constructor() {
    const destroyRef = inject(DestroyRef);

    afterNextRender(() => {
      const canvas = this.canvas().nativeElement;
      let scene: StudioScene;
      try {
        scene = new StudioScene(canvas);
      } catch {
        this.failed.emit(this.subject());
        return;
      }
      const observer = new ResizeObserver(() =>
        scene.resize(canvas.clientWidth, canvas.clientHeight),
      );
      observer.observe(canvas);
      scene.resize(canvas.clientWidth, canvas.clientHeight);
      this.scene.set(scene);
      destroyRef.onDestroy(() => {
        observer.disconnect();
        scene.dispose();
      });
    });

    effect(() => {
      const scene = this.scene();
      const subject = this.subject();
      scene?.show(subject).then(
        (triangles) => {
          if (triangles !== null) this.shown.emit({ subject, triangles });
        },
        (err: unknown) => {
          if (!(err instanceof DOMException && err.name === 'AbortError'))
            this.failed.emit(subject);
        },
      );
    });
    effect(() => this.scene()?.setSurface(this.surface()));
    effect(() => this.scene()?.setWipe(this.wipe()));
    effect(() => this.scene()?.setSpin(this.spin()));
  }
}
