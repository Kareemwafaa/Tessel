import { ComponentFixture, TestBed } from '@angular/core/testing';
import { vi } from 'vitest';
import { App } from './app';
import { ApiError, ApiService } from './api.service';

/** Lets the pending fetch promises and the change detection they cause settle. */
async function settle(fixture: ComponentFixture<App>) {
  for (let i = 0; i < 5; i++) {
    await new Promise((r) => setTimeout(r));
    await fixture.whenStable();
  }
}

function photo(type = 'image/png', size = 10) {
  return new File([new Uint8Array(size)], 'mug.png', { type });
}

describe('App', () => {
  let api: ApiService;
  let fixture: ComponentFixture<App>;
  let el: HTMLElement;
  const text = () => el.querySelector('.dock')!.textContent!.replace(/\s+/g, ' ');
  const button = (label: string) =>
    [...el.querySelectorAll<HTMLElement>('.dock button, .dock a')].find(
      (b) => b.textContent!.trim() === label,
    )!;

  async function start(online = true) {
    vi.spyOn(api, 'health').mockResolvedValue(online);
    fixture = TestBed.createComponent(App);
    el = fixture.nativeElement;
    await settle(fixture);
  }

  async function choose(file: File) {
    const input = el.querySelector<HTMLInputElement>('input[type=file]')!;
    Object.defineProperty(input, 'files', { value: [file], configurable: true });
    input.dispatchEvent(new Event('change'));
    await settle(fixture);
  }

  beforeEach(async () => {
    URL.createObjectURL = vi.fn(() => 'blob:test');
    URL.revokeObjectURL = vi.fn();
    window.matchMedia ??= vi.fn(() => ({ matches: true })) as unknown as typeof window.matchMedia;
    history.replaceState(null, '', '/');
    await TestBed.configureTestingModule({ imports: [App] }).compileComponents();
    api = TestBed.inject(ApiService);
  });

  afterEach(() => {
    fixture?.destroy();
    vi.restoreAllMocks();
  });

  it('starts with a place to drop a photo', async () => {
    await start();
    expect(el.querySelector('h1')?.textContent).toContain('Turn one photo into a 3D model');
    expect(el.querySelector('.drop')).toBeTruthy();
    expect(el.querySelector('.wall')).toBeTruthy();
  });

  it('hides the feedback button until feedback is set up', async () => {
    await start();
    expect(el.querySelector('.feedback')).toBeNull();
  });

  it('asks for a GPU link when no server answers', async () => {
    await start(false);
    expect(text()).toContain('Connect a GPU to start');
    expect(el.querySelector('.link-form input')).toBeTruthy();
    expect(button('Run on Kaggle').getAttribute('href')).toContain('kaggle.com');
  });

  it('shows settings once a photo is chosen, and Detail only for NeuS', async () => {
    await start();
    await choose(photo());
    expect(text()).toContain('mug.png');
    expect(text()).not.toContain('Detail');
    el.querySelector<HTMLInputElement>('input[value=neus]')!.click();
    await settle(fixture);
    expect(text()).toContain('Detail');
  });

  it('runs Check and redraw and shows its extra step', async () => {
    await start();
    const create = vi.spyOn(api, 'createJob').mockResolvedValue('j1');
    vi.spyOn(api, 'getJob').mockReturnValue(new Promise(() => undefined));
    await choose(photo());
    el.querySelector<HTMLInputElement>('input[value=redraw]')!.click();
    await settle(fixture);
    expect(text()).not.toContain('Detail');
    button('Make the model').click();
    await settle(fixture);
    expect(create.mock.calls[0][1]).toMatchObject({ reconstructor: 'redraw' });
    expect([...el.querySelectorAll('.steps li')].map((li) => li.textContent!.trim())).toContain(
      'Check and redraw',
    );
  });

  it('explains a wrong file type', async () => {
    await start();
    await choose(photo('application/pdf'));
    expect(text()).toContain('That file won’t work');
    expect(button('Choose a photo')).toBeTruthy();
  });

  it('does not offer to retry an earlier photo after a bad file', async () => {
    await start();
    await choose(photo());
    await choose(photo('application/pdf'));
    expect(button('Try again')).toBeUndefined();
    button('Back').click();
    await settle(fixture);
    expect(text()).toContain('mug.png');
  });

  it('runs a job through to the download', async () => {
    await start();
    vi.spyOn(api, 'createJob').mockResolvedValue('j1');
    let finish!: (v: Awaited<ReturnType<ApiService['getJob']>>) => void;
    vi.spyOn(api, 'getJob').mockReturnValue(new Promise((r) => (finish = r)));
    vi.spyOn(api, 'fetchResult').mockResolvedValue(new Blob([new Uint8Array(2048)]));
    await choose(photo());
    button('Make the model').click();
    await settle(fixture);
    expect(text()).toContain('Waiting for the GPU');
    expect(location.search).toContain('job=j1');
    finish({ status: 'succeeded' } as Awaited<ReturnType<ApiService['getJob']>>);
    await settle(fixture);
    expect(text()).toContain('2 KB');
    expect(button('Download GLB').getAttribute('download')).toBe('mug.glb');
  });

  it('keeps showing the six views while the finished file downloads', async () => {
    await start();
    vi.spyOn(api, 'createJob').mockResolvedValue('j1');
    vi.spyOn(api, 'getJob').mockResolvedValue({
      status: 'succeeded',
      viewsUrl: 'http://gpu/views',
    } as Awaited<ReturnType<ApiService['getJob']>>);
    vi.spyOn(api, 'fetchResult').mockReturnValue(new Promise(() => undefined));
    await choose(photo());
    button('Make the model').click();
    await settle(fixture);
    expect(text()).toContain('Saving the file');
    expect(el.querySelector('canvas')?.getAttribute('aria-label')).toContain('six generated views');
  });

  it('keeps the photo and offers the GPU link when the server drops', async () => {
    await start();
    vi.spyOn(api, 'createJob').mockRejectedValue(new TypeError('Failed to fetch'));
    await choose(photo());
    button('Make the model').click();
    await settle(fixture);
    expect(text()).toContain('The GPU stopped answering');
    expect(button('Change GPU link')).toBeTruthy();
    button('Change settings').click();
    await settle(fixture);
    expect(text()).toContain('mug.png');
  });

  it('says so when a resumed job no longer exists', async () => {
    history.replaceState(null, '', '/?job=old');
    vi.spyOn(api, 'getJob').mockRejectedValue(new ApiError(404, 'Job not found'));
    await start();
    expect(text()).toContain('no longer on the server');
    expect(location.search).toBe('');
  });

  type Job = Awaited<ReturnType<ApiService['getJob']>>;
  const succeeded = { status: 'succeeded' } as Job;
  const wrongFile = photo('application/pdf');

  async function finishOne() {
    vi.spyOn(api, 'createJob').mockResolvedValue('j1');
    vi.spyOn(api, 'getJob').mockResolvedValue(succeeded);
    vi.spyOn(api, 'fetchResult').mockResolvedValue(new Blob([new Uint8Array(2048)]));
    await choose(photo());
    button('Make the model').click();
    await settle(fixture);
  }

  it('follows the same job after a dropped connection instead of uploading again', async () => {
    await start();
    const create = vi.spyOn(api, 'createJob').mockResolvedValue('j1');
    const get = vi.spyOn(api, 'getJob').mockRejectedValue(new TypeError('Failed to fetch'));
    // Five checks with growing pauses take half a minute; skip the pauses.
    vi.spyOn(globalThis, 'setTimeout').mockImplementation(((fn: () => void) => {
      queueMicrotask(fn);
      return 0;
    }) as unknown as typeof setTimeout);
    await choose(photo());
    button('Make the model').click();
    await vi.waitFor(() => expect(text()).toContain('The GPU stopped answering'));
    expect(get).toHaveBeenCalledTimes(5);
    get.mockResolvedValue(succeeded);
    vi.spyOn(api, 'fetchResult').mockResolvedValue(new Blob([new Uint8Array(2048)]));
    button('Try again').click();
    await vi.waitFor(() => expect(button('Download GLB')).toBeTruthy());
    expect(create).toHaveBeenCalledTimes(1);
  });

  it('says so when there is no GPU to send the photo to', async () => {
    await start(false);
    vi.spyOn(api, 'createJob').mockRejectedValue(new TypeError('Failed to fetch'));
    await choose(photo());
    button('Make the model').click();
    await settle(fixture);
    expect(text()).toContain('No GPU connected');
  });

  it('offers to start over when the server forgot the job', async () => {
    await start();
    vi.spyOn(api, 'createJob').mockResolvedValue('j1');
    vi.spyOn(api, 'getJob').mockRejectedValue(new ApiError(404, 'Job not found.'));
    await choose(photo());
    button('Make the model').click();
    await settle(fixture);
    expect(text()).toContain('The GPU was restarted');
    expect(button('Try again')).toBeTruthy();
  });

  it('keeps the finished model when a wrong file is dropped on it', async () => {
    await start();
    await finishOne();
    await choose(wrongFile);
    await choose(wrongFile);
    expect(text()).toContain('That file won’t work');
    button('Back').click();
    await settle(fixture);
    expect(button('Download GLB')).toBeTruthy();
  });

  it('forgets the finished job once another photo is chosen', async () => {
    await start();
    await finishOne();
    expect(location.search).toContain('job=j1');
    await choose(photo());
    expect(location.search).toBe('');
  });

  it('shows how long the model took, not how long ago it was asked for', async () => {
    history.replaceState(null, '', '/?job=j1');
    const createdAt = Date.now() - 3600e3;
    vi.spyOn(api, 'getJob').mockResolvedValue({
      ...succeeded,
      createdAt,
      finishedAt: createdAt + 80e3,
    });
    vi.spyOn(api, 'fetchResult').mockResolvedValue(new Blob([new Uint8Array(2048)]));
    await start();
    expect(text()).toContain('1:20');
  });

  it('shows the Check and redraw step after a reload', async () => {
    history.replaceState(null, '', '/?job=j1');
    vi.spyOn(api, 'getJob').mockResolvedValue({ status: 'running', stage: 'redrawing' } as Job);
    await start();
    expect(text()).toContain('Checking against your photo');
  });

  it('refuses a photo the browser cannot open', async () => {
    await start();
    await choose(photo());
    const thumb = el.querySelector<HTMLImageElement>('.dock .thumb')!;
    thumb.dispatchEvent(new Event('error'));
    await settle(fixture);
    expect(text()).toContain('That photo can’t be opened');
    expect(button('Choose a photo')).toBeTruthy();
  });
});
