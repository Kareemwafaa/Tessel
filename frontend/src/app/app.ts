import {
  ChangeDetectionStrategy,
  Component,
  computed,
  effect,
  ElementRef,
  HostListener,
  inject,
  OnDestroy,
  OnInit,
  signal,
  untracked,
  viewChild,
} from '@angular/core';
import { ApiError, ApiService, JobStatus, normalizeApiUrl, Reconstructor } from './api.service';
import { FeedbackDialog } from './feedback-dialog';
import { FeedbackService } from './feedback.service';
import {
  explain,
  JOB_GONE,
  JOB_LOST,
  JOB_UNREACHABLE,
  NO_GPU,
  Problem,
  TOO_LARGE,
  UNREADABLE,
  WRONG_TYPE,
} from './messages';
import { LINKS, PageSections } from './page-sections';
import { Studio } from './studio/studio';
import { sameSubject, StudioSubject, Surface } from './studio/studio-types';

const POLL_MS = 2500;
// Consecutive failed status checks tolerated before giving up (network blips
// and 5xx are common over a multi-minute job).
const MAX_POLL_FAILURES = 5;
const HEALTH_MS = 30000;
const ACCEPTED = ['image/png', 'image/jpeg', 'image/webp'];
// Client-side guard only; the backend enforces its own limit (413).
const MAX_BYTES = 10 * 1024 * 1024;

interface Done {
  kind: 'done';
  jobId: string;
  modelUrl: string;
  size: number;
  seconds: number;
}

type Phase =
  | { kind: 'idle' }
  | { kind: 'uploading' }
  | {
      kind: 'processing';
      jobId: string;
      status: JobStatus;
      progress: number | null;
      stage: string | null;
      viewsUrl: string | null;
    }
  | { kind: 'fetching'; jobId: string; viewsUrl: string | null }
  | Done
  // back: the finished model that was showing when a file was refused
  | { kind: 'error'; problem: Problem; jobId?: string; back?: Done };

// Steps shown while a job runs. All but the first two and the last match the
// backend's "stage" field on GET /jobs/{id}.
const PIPELINE = [
  { key: 'upload', label: 'Upload', status: 'Uploading the photo' },
  { key: 'queue', label: 'Wait in line', status: 'Waiting for the GPU' },
  { key: 'segmenting', label: 'Cut out', status: 'Cutting out the object' },
  { key: 'multiview', label: 'Draw six views', status: 'Drawing six views' },
  { key: 'reconstructing', label: 'Build surface', status: 'Building the surface' },
  { key: 'redrawing', label: 'Check and redraw', status: 'Checking against your photo' },
  { key: 'meshing', label: 'Clean up', status: 'Cleaning up the mesh' },
  { key: 'texturing', label: 'Add colour', status: 'Adding the colour' },
  { key: 'export', label: 'Save file', status: 'Saving the file' },
] as const;
type StepKey = (typeof PIPELINE)[number]['key'];

/** Backdrop papers. The colours live in styles.css under the same names. */
const PAPERS = [
  { name: 'sky', label: 'Sky blue' },
  { name: 'rose', label: 'Rose' },
  { name: 'sun', label: 'Yellow' },
  { name: 'fern', label: 'Green' },
  { name: 'white', label: 'White' },
  { name: 'black', label: 'Black' },
] as const;
const PAPER_KEY = 'tessel.paper';

type View = Surface | 'split';
const VIEWS: readonly { value: View; label: string }[] = [
  { value: 'colour', label: 'Colour' },
  { value: 'clay', label: 'Clay' },
  { value: 'mesh', label: 'Mesh' },
  { value: 'split', label: 'Split' },
];
const REVEAL_MS = 1600;

@Component({
  selector: 'app-root',
  imports: [FeedbackDialog, PageSections, Studio],
  changeDetection: ChangeDetectionStrategy.OnPush,
  templateUrl: './app.html',
})
export class App implements OnInit, OnDestroy {
  private readonly api = inject(ApiService);
  private readonly feedback = inject(FeedbackService);
  private readonly fileInput = viewChild<ElementRef<HTMLInputElement>>('fileInput');
  private readonly dock = viewChild<ElementRef<HTMLElement>>('dock');
  private readonly set = viewChild<ElementRef<HTMLElement>>('set');
  private readonly serverDialog = viewChild<ElementRef<HTMLDialogElement>>('serverDialog');
  private readonly feedbackDialog = viewChild(FeedbackDialog);
  /** The Feedback button shows only when config.json points at a Supabase project. */
  protected readonly feedbackOn = computed(() => this.feedback.config() !== null);
  private abort?: AbortController;
  private timer?: ReturnType<typeof setInterval>;
  private healthTimer?: ReturnType<typeof setInterval>;
  private jobId?: string;

  /** Whether the running job removes the background (adds the Segment step). */
  private readonly segmentStep = signal(true);
  /** A job resumed after a reload turned out to be a "Check and redraw" one. */
  private readonly redrawSeen = signal(false);
  protected readonly steps = computed(() =>
    PIPELINE.filter(
      (s) =>
        (s.key !== 'segmenting' || this.segmentStep()) &&
        (s.key !== 'redrawing' || this.engine() === 'redraw' || this.redrawSeen()),
    ),
  );
  protected readonly resolutions = [
    { value: 128, label: 'Fast' },
    { value: 256, label: 'Balanced' },
    { value: 320, label: 'Fine' },
  ];
  protected readonly engines = [
    { value: 'instantmesh', label: 'InstantMesh', time: 'About a minute' },
    { value: 'redraw', label: 'Check and redraw', time: 'About two minutes' },
    { value: 'neus', label: 'NeuS', time: 'About six minutes' },
  ] as const;
  protected readonly engine = signal<Reconstructor>('instantmesh');
  /** What the strip under the studio offers. */
  protected readonly panel = computed<'empty' | 'offline' | 'ready' | 'working' | 'done' | 'error'>(
    () => {
      const k = this.phase().kind;
      if (k === 'done' || k === 'error') return k;
      if (this.busy()) return 'working';
      if (this.file()) return 'ready';
      return this.apiOnline() === false ? 'offline' : 'empty';
    },
  );

  // ---------- Studio ----------
  protected readonly links = LINKS;
  protected readonly papers = PAPERS;
  protected readonly paper = signal<string>(loadPaper());
  protected readonly views = VIEWS;
  protected readonly view = signal<View>('split');
  protected readonly spin = signal(false);
  /** Where the dividing line stands, 0 (left edge) to 1. */
  protected readonly wipe = signal(0.5);
  /** The line is sweeping across a new model. */
  protected readonly revealing = signal(false);
  protected readonly triangles = signal<number | null>(null);
  protected readonly studioFailed = signal(false);
  protected readonly subject = computed<StudioSubject>(
    () => {
      const p = this.phase();
      const photo = this.preview();
      if (p.kind === 'done') return { kind: 'model', url: p.modelUrl };
      if (this.busy()) return { kind: 'views', photo, grid: this.viewsUrl() };
      return photo ? { kind: 'photo', url: photo } : { kind: 'example' };
    },
    { equal: sameSubject },
  );
  protected readonly hasLine = computed(() => {
    const k = this.subject().kind;
    return k === 'example' || (k === 'model' && (this.view() === 'split' || this.revealing()));
  });
  protected readonly surface = computed<Surface>(() => {
    const v = this.view();
    return this.subject().kind !== 'model' || v === 'split' ? 'colour' : v;
  });
  /** What the canvas draws: the line's position when there is one, otherwise a single surface. */
  protected readonly drawnWipe = computed(() => (this.hasLine() ? this.wipe() : 1));
  protected readonly studioLabel = computed(() => {
    switch (this.subject().kind) {
      case 'example':
        return 'Example 3D model of a red sofa. Drag or use the arrow keys to turn it.';
      case 'photo':
        return 'Your photo';
      case 'views':
        return this.viewsUrl()
          ? 'Your photo and the six generated views'
          : 'Your photo, waiting for six views';
      case 'model':
        return `3D model made from ${this.baseName()}. Drag or use the arrow keys to turn it.`;
    }
  });
  protected readonly wipePercent = computed(() => Math.round(this.wipe() * 100));
  private revealFrame = 0;

  protected readonly accept = ACCEPTED.join(',');
  protected readonly file = signal<File | null>(null);
  protected readonly preview = signal<string | null>(null);
  protected readonly removeBg = signal(true);
  protected readonly resolution = signal(256);
  protected readonly phase = signal<Phase>({ kind: 'idle' });
  protected readonly dragging = signal(false);
  protected readonly elapsed = signal(0);
  protected readonly apiOnline = signal<boolean | null>(null);
  protected readonly apiUrl = this.api.baseUrl;
  protected readonly apiSource = this.api.source;
  /** "Server" dialog: the URL being typed and the result of testing it. */
  protected readonly serverDraft = signal('');
  protected readonly serverTest = signal<'idle' | 'testing' | 'ok' | 'fail' | 'invalid'>('idle');

  protected readonly linkStatus = computed(() => {
    switch (this.serverTest()) {
      case 'testing':
        return 'Checking the link…';
      case 'ok':
        return 'Connected.';
      case 'fail':
        return 'No answer from that link. It may still be starting, or it may not allow this site (CORS).';
      case 'invalid':
        return 'That doesn’t look like a web address.';
      default:
        return '';
    }
  });

  /** False when the file itself is the problem, so running it again cannot help. */
  protected readonly canRetry = computed(() => {
    const p = this.phase();
    return (
      this.file() !== null &&
      p.kind === 'error' &&
      p.problem !== WRONG_TYPE &&
      p.problem !== TOO_LARGE
    );
  });
  /** The connection dropped during a job that may still be running. */
  protected readonly canResume = computed(() => {
    const p = this.phase();
    return p.kind === 'error' && !!p.problem.connection && !!p.jobId;
  });
  /** A refused file can be dismissed, back to the photo or the model that was there before. */
  protected readonly canGoBack = computed(() => {
    const p = this.phase();
    return this.file() !== null || (p.kind === 'error' && !!p.back);
  });
  protected readonly busy = computed(() => {
    const k = this.phase().kind;
    return k === 'uploading' || k === 'processing' || k === 'fetching';
  });
  protected readonly baseName = computed(() => this.file()?.name.replace(/\.[^.]+$/, '') || 'mesh');

  private readonly stepKey = computed<StepKey | null>(() => {
    const p = this.phase();
    if (p.kind === 'uploading') return 'upload';
    if (p.kind === 'fetching') return 'export';
    if (p.kind !== 'processing') return null;
    if (p.status === 'queued') return 'queue';
    // Backend stages that belong to a broader step in the UI.
    const alias: Record<string, StepKey> = { segmenting_views: 'multiview', done: 'meshing' };
    const stage = p.stage ? (alias[p.stage] ?? p.stage) : null;
    const known = this.steps().find((s) => s.key === stage);
    return known ? known.key : this.segmentStep() ? 'segmenting' : 'multiview';
  });
  protected readonly viewsUrl = computed(() => {
    const p = this.phase();
    return p.kind === 'processing' || p.kind === 'fetching' ? p.viewsUrl : null;
  });
  /** Index into steps() of the step currently running. */
  protected readonly stepIndex = computed(() =>
    this.steps().findIndex((s) => s.key === this.stepKey()),
  );
  protected readonly statusText = computed(() => this.steps()[this.stepIndex()]?.status ?? '');
  /** Read out by screen readers as the job moves on. */
  protected readonly announcement = computed(() => {
    const p = this.phase();
    if (p.kind === 'done') return 'Your 3D model is ready.';
    return this.busy() ? this.statusText() : '';
  });
  /** Object URL of the finished model, offered as a feedback attachment. */
  protected readonly modelUrl = computed(() => {
    const p = this.phase();
    return p.kind === 'done' ? p.modelUrl : null;
  });
  /** What was run, so a report can be reproduced. */
  protected readonly feedbackContext = computed(() => {
    const p = this.phase();
    return {
      screen: this.panel(),
      engine: this.engine(),
      removeBackground: this.removeBg(),
      resolution: this.engine() === 'neus' ? this.resolution() : null,
      jobId: this.currentJobId() ?? null,
      seconds: p.kind === 'done' ? p.seconds : null,
      modelBytes: p.kind === 'done' ? p.size : null,
      error: p.kind === 'error' ? `${p.problem.title}: ${p.problem.detail}` : null,
    };
  });

  protected readonly currentJobId = computed(() => {
    const p = this.phase();
    return 'jobId' in p ? p.jobId : undefined;
  });

  constructor() {
    // Swapping the strip removes the button that was just pressed. Move focus
    // to the new strip so keyboard users are not sent back to the page's top.
    let previous = this.panel();
    effect(() => {
      const panel = this.panel();
      if (panel === previous) return;
      previous = panel;
      const hadFocus = untracked(() => this.dock()?.nativeElement.contains(document.activeElement));
      setTimeout(() => {
        const dock = this.dock()?.nativeElement;
        if (hadFocus && dock && !dock.contains(document.activeElement))
          dock.focus({ preventScroll: true });
      });
    });
  }

  ngOnInit() {
    this.feedback.load();
    this.checkHealth();
    this.healthTimer = setInterval(() => this.checkHealth(), HEALTH_MS);

    // A job id in the URL means a reload during a long job: pick it back up.
    const jobId = new URLSearchParams(location.search).get('job');
    if (jobId) this.run(null, jobId);
  }

  ngOnDestroy() {
    this.cancel();
    cancelAnimationFrame(this.revealFrame);
    clearInterval(this.healthTimer);
    this.setPreview(null);
    this.setPhase({ kind: 'idle' });
  }

  private async checkHealth() {
    const url = this.apiUrl();
    const ok = await this.api.health();
    // Ignore an answer about a server the user has since switched away from.
    if (url === null || url === this.apiUrl()) this.apiOnline.set(ok);
  }

  protected setPaper(name: string) {
    this.paper.set(name);
    try {
      localStorage.setItem(PAPER_KEY, name);
    } catch {
      // storage blocked: the choice lasts for this page load only
    }
  }

  protected setView(view: View) {
    this.stopReveal();
    if (view === 'split') this.wipe.set(0.5);
    this.view.set(view);
  }

  protected onShown(e: { subject: StudioSubject; triangles: number }) {
    this.studioFailed.set(false);
    if (e.subject.kind !== 'model') return;
    this.triangles.set(Math.round(e.triangles));
    this.reveal();
  }

  protected onStudioFailed(subject: StudioSubject) {
    // A slow failure can arrive after something else took the subject's place.
    if (sameSubject(subject, this.subject())) this.studioFailed.set(true);
  }

  /** The line sweeps across once: the mesh first, then its colour. */
  private reveal() {
    this.stopReveal();
    if (matchMedia('(prefers-reduced-motion: reduce)').matches) return;
    this.wipe.set(0);
    this.revealing.set(true);
    const start = performance.now();
    const step = (now: number) => {
      const t = Math.min(1, Math.max(0, (now - start) / REVEAL_MS));
      this.wipe.set(t * t * (3 - 2 * t));
      if (t < 1) this.revealFrame = requestAnimationFrame(step);
      else this.stopReveal();
    };
    this.revealFrame = requestAnimationFrame(step);
  }

  private stopReveal() {
    cancelAnimationFrame(this.revealFrame);
    this.revealing.set(false);
  }

  protected dragLine(e: PointerEvent) {
    const line = e.currentTarget as HTMLElement;
    if (e.type === 'pointerdown') {
      this.stopReveal();
      line.setPointerCapture(e.pointerId);
      return;
    }
    if (!line.hasPointerCapture(e.pointerId)) return;
    const box = this.set()!.nativeElement.getBoundingClientRect();
    this.wipe.set(Math.min(1, Math.max(0, (e.clientX - box.left) / box.width)));
  }

  protected keyLine(e: KeyboardEvent) {
    const by: Record<string, number> = { ArrowLeft: -0.03, ArrowRight: 0.03, Home: -1, End: 1 };
    if (!(e.key in by)) return;
    e.preventDefault();
    this.wipe.update((x) => Math.min(1, Math.max(0, x + by[e.key])));
  }

  protected openServerDialog() {
    this.serverDraft.set(this.apiSource() === 'custom' ? (this.apiUrl() ?? '') : '');
    this.serverTest.set('idle');
    this.serverDialog()?.nativeElement.showModal();
  }

  protected openFeedback() {
    this.feedbackDialog()?.open();
  }

  /** In-page links. A plain #hash would drop the running job's ?job= because of <base href>. */
  protected jumpTo(e: Event, id: string) {
    e.preventDefault();
    const target = document.getElementById(id);
    if (!target) return;
    const calm = matchMedia('(prefers-reduced-motion: reduce)').matches;
    target.scrollIntoView({ behavior: calm ? 'auto' : 'smooth' });
    target.setAttribute('tabindex', '-1');
    target.focus({ preventScroll: true });
  }

  protected closeServerDialog() {
    this.serverDialog()?.nativeElement.close();
  }

  /** Checks the typed URL, and switches to it if it answers. */
  protected async connectServer(e?: Event) {
    e?.preventDefault();
    const url = normalizeApiUrl(this.serverDraft());
    if (!url) {
      this.serverTest.set('invalid');
      return;
    }
    this.serverTest.set('testing');
    const ok = await this.api.health(url);
    if (!ok) {
      this.serverTest.set('fail');
      return;
    }
    this.serverTest.set('ok');
    await this.useServer(url);
    this.closeServerDialog();
  }

  /** Keep a URL that did not answer (it may still be starting up). */
  protected async saveServerAnyway() {
    const url = normalizeApiUrl(this.serverDraft());
    if (!url) return;
    await this.useServer(url);
    this.closeServerDialog();
  }

  protected async useDefaultServer() {
    await this.useServer(null);
    this.closeServerDialog();
  }

  private async useServer(url: string | null) {
    this.apiOnline.set(null);
    await this.api.setBaseUrl(url);
    await this.checkHealth();
  }

  protected onFileChange(e: Event) {
    const input = e.target as HTMLInputElement;
    const file = input.files?.[0];
    // Otherwise choosing the same file again later would not fire "change".
    input.value = '';
    this.pickFile(file);
  }

  // The whole window accepts a dropped image.
  @HostListener('window:dragover', ['$event'])
  protected onDragOver(e: DragEvent) {
    e.preventDefault();
    if (!this.busy() && e.dataTransfer?.types.includes('Files')) this.dragging.set(true);
  }

  @HostListener('window:dragleave', ['$event'])
  protected onDragLeave(e: DragEvent) {
    if (!e.relatedTarget) this.dragging.set(false);
  }

  @HostListener('window:drop', ['$event'])
  protected onDrop(e: DragEvent) {
    e.preventDefault();
    this.dragging.set(false);
    if (!this.busy()) this.pickFile(e.dataTransfer?.files?.[0]);
  }

  protected browse() {
    this.fileInput()?.nativeElement.click();
  }

  private pickFile(f: File | undefined) {
    if (!f) return;
    const refused = !ACCEPTED.includes(f.type) ? WRONG_TYPE : f.size > MAX_BYTES ? TOO_LARGE : null;
    if (refused) {
      const p = this.phase();
      const back = p.kind === 'done' ? p : p.kind === 'error' ? p.back : undefined;
      this.setPhase({ kind: 'error', problem: refused, back });
      return;
    }
    this.cancel();
    setJobInUrl(null);
    this.spin.set(false);
    this.file.set(f);
    this.setPreview(URL.createObjectURL(f));
    this.setPhase({ kind: 'idle' });
  }

  /** The browser cannot decode the chosen photo, so neither could the backend. */
  protected onPreviewFailed(e: Event) {
    if ((e.target as HTMLImageElement).src !== this.preview() || this.panel() !== 'ready') return;
    this.reset();
    this.setPhase({ kind: 'error', problem: UNREADABLE });
  }

  protected generate() {
    const file = this.file();
    const p = this.phase();
    // After a dropped connection the job may still be running: follow it instead of starting another.
    if (p.kind === 'error' && this.canResume()) this.run(file, p.jobId);
    else if (file) this.run(file);
    // On short screens the settings are taller than the progress that replaces them.
    setTimeout(() => {
      const dock = this.dock()?.nativeElement;
      if (dock && dock.getBoundingClientRect().top < 0) dock.scrollIntoView({ block: 'end' });
    });
  }

  /** Uploads `file` as a new job, or follows the existing job `resumeId`, until the mesh is loaded. */
  private async run(file: File | null, resumeId?: string): Promise<void> {
    this.cancel();
    const ctrl = new AbortController();
    this.abort = ctrl;
    const { signal } = ctrl;
    this.jobId = resumeId;
    let start = this.startTimer();
    this.redrawSeen.set(false);

    try {
      let jobId: string;
      if (file && !resumeId) {
        this.segmentStep.set(this.removeBg());
        this.view.set('colour');
        this.spin.set(false);
        this.triangles.set(null);
        this.setPhase({ kind: 'uploading' });
        jobId = await this.api.createJob(
          file,
          {
            removeBackground: this.removeBg(),
            reconstructor: this.engine(),
            // The marching-cubes grid only applies to NeuS; InstantMesh has a fixed FlexiCubes grid.
            resolution: this.engine() === 'neus' ? this.resolution() : undefined,
          },
          signal,
        );
      } else {
        this.view.set('colour');
        jobId = resumeId!;
      }
      this.jobId = jobId;
      setJobInUrl(jobId);
      this.setPhase({
        kind: 'processing',
        jobId,
        status: 'queued',
        progress: null,
        stage: null,
        viewsUrl: null,
      });

      let failures = 0;
      for (;;) {
        let job;
        try {
          job = await this.api.getJob(jobId, signal);
          if (job.status === 'succeeded') {
            // Fetch the .glb once and reuse it for both the viewer and the download
            // link (an <a download> pointing at another origin is ignored by browsers).
            this.setPhase({ kind: 'fetching', jobId, viewsUrl: job.viewsUrl });
            const glb = await this.api.fetchResult(job, signal);
            const end = (resumeId && job.finishedAt) || Date.now();
            if (resumeId && job.createdAt) start = job.createdAt;
            this.setPhase({
              kind: 'done',
              jobId,
              modelUrl: URL.createObjectURL(glb),
              size: glb.size,
              seconds: Math.max(0, Math.round((end - start) / 1000)),
            });
            return;
          }
          failures = 0;
        } catch (err) {
          const transient =
            err instanceof TypeError || (err instanceof ApiError && err.status >= 500);
          if (!transient || ++failures >= MAX_POLL_FAILURES) throw err;
          await sleep(POLL_MS * failures, signal);
          continue;
        }
        if (resumeId && job.createdAt && job.createdAt < start)
          start = this.startTimer(job.createdAt);
        if (job.status === 'failed')
          throw new Error(job.error || 'The reconstruction failed on the server.');
        if (job.stage === 'redrawing') this.redrawSeen.set(true);
        this.setPhase({
          kind: 'processing',
          jobId,
          status: job.status,
          progress: job.progress,
          stage: job.stage,
          viewsUrl: job.viewsUrl,
        });
        await sleep(POLL_MS, signal);
      }
    } catch (err) {
      if (signal.aborted) return;
      let problem = explain(err);
      if (this.jobId && err instanceof ApiError && (err.status === 404 || err.status === 410)) {
        setJobInUrl(null);
        // The GPU was restarted since the connection dropped, so there is nothing to resume.
        if (file && resumeId) return this.run(file);
        problem = file ? JOB_LOST : JOB_GONE;
      } else if (problem.connection) {
        if (this.jobId) problem = JOB_UNREACHABLE;
        else if (this.apiOnline() === false) problem = NO_GPU;
      }
      this.setPhase({ kind: 'error', problem, jobId: this.jobId });
    } finally {
      if (this.abort === ctrl) this.stopTimer();
    }
  }

  protected cancelJob() {
    this.cancel();
    setJobInUrl(null);
    this.setPhase({ kind: 'idle' });
  }

  /** Leaves an error and goes back to the settings, or to the start without a photo. */
  protected dismissError() {
    const p = this.phase();
    if (p.kind === 'error' && p.back) {
      this.setPhase(p.back);
      return;
    }
    setJobInUrl(null);
    this.setPhase({ kind: 'idle' });
  }

  protected reset() {
    this.cancel();
    setJobInUrl(null);
    this.spin.set(false);
    this.file.set(null);
    this.setPreview(null);
    this.setPhase({ kind: 'idle' });
  }

  protected formatCount(n: number) {
    return n.toLocaleString('en');
  }

  protected formatBytes(n: number) {
    if (n < 1024) return `${n} B`;
    if (n < 1024 * 1024) return `${(n / 1024).toFixed(0)} KB`;
    return `${(n / 1024 / 1024).toFixed(1)} MB`;
  }

  protected formatTime(s: number) {
    const m = Math.floor(s / 60);
    return `${m}:${String(s % 60).padStart(2, '0')}`;
  }

  private cancel() {
    this.abort?.abort();
    this.abort = undefined;
    this.stopTimer();
  }

  // Object URLs are released whenever they are replaced.
  private setPreview(url: string | null) {
    const old = this.preview();
    if (old) URL.revokeObjectURL(old);
    this.preview.set(url);
  }

  private setPhase(p: Phase) {
    const kept = (x: Phase) =>
      x.kind === 'done' ? x.modelUrl : x.kind === 'error' ? x.back?.modelUrl : undefined;
    const old = kept(this.phase());
    if (old && old !== kept(p)) URL.revokeObjectURL(old);
    this.phase.set(p);
  }

  private startTimer(start = Date.now()) {
    this.stopTimer();
    this.elapsed.set(Math.max(0, Math.round((Date.now() - start) / 1000)));
    this.timer = setInterval(() => this.elapsed.set(Math.round((Date.now() - start) / 1000)), 500);
    return start;
  }

  private stopTimer() {
    clearInterval(this.timer);
    this.timer = undefined;
  }
}

function loadPaper(): string {
  try {
    const saved = localStorage.getItem(PAPER_KEY);
    if (PAPERS.some((p) => p.name === saved)) return saved!;
  } catch {
    // storage blocked
  }
  return PAPERS[0].name;
}

function sleep(ms: number, signal: AbortSignal) {
  return new Promise<void>((resolve, reject) => {
    const t = setTimeout(resolve, ms);
    signal.addEventListener(
      'abort',
      () => {
        clearTimeout(t);
        reject(new DOMException('Aborted', 'AbortError'));
      },
      { once: true },
    );
  });
}

/** Keeps the running job's id in the address bar so a reload can resume it. */
function setJobInUrl(jobId: string | null) {
  const url = new URL(location.href);
  if (jobId) url.searchParams.set('job', jobId);
  else url.searchParams.delete('job');
  history.replaceState(history.state, '', url);
}
