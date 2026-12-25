import { TestBed } from '@angular/core/testing';
import { ApiService, localDefault, normalizeApiUrl } from './api.service';

describe('normalizeApiUrl', () => {
  it('keeps http(s) URLs and drops trailing slashes', () => {
    expect(normalizeApiUrl('https://abc.trycloudflare.com/')).toBe('https://abc.trycloudflare.com');
    expect(normalizeApiUrl(' http://localhost:8000 ')).toBe('http://localhost:8000');
    expect(normalizeApiUrl('https://host.example/api/')).toBe('https://host.example/api');
  });

  it('assumes https when the scheme is missing', () => {
    expect(normalizeApiUrl('abc.trycloudflare.com')).toBe('https://abc.trycloudflare.com');
  });

  it('uses http for this computer when the scheme is missing', () => {
    expect(normalizeApiUrl('localhost:8000')).toBe('http://localhost:8000');
    expect(normalizeApiUrl('127.0.0.1:8000/')).toBe('http://127.0.0.1:8000');
    expect(normalizeApiUrl('localhost.example.com')).toBe('https://localhost.example.com');
  });

  it('takes the backend out of a pasted link to the app', () => {
    expect(
      normalizeApiUrl(
        'https://kareemwafaa.github.io/Tessel/?api=https%3A%2F%2Fabc.trycloudflare.com',
      ),
    ).toBe('https://abc.trycloudflare.com');
  });

  it('rejects empty and non-web values', () => {
    expect(normalizeApiUrl('')).toBeNull();
    expect(normalizeApiUrl(null)).toBeNull();
    expect(normalizeApiUrl('javascript:alert(1)')).toBeNull();
    expect(normalizeApiUrl('https://')).toBeNull();
  });
});

describe('ApiService.getJob', () => {
  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
  });

  it('treats a connection that hangs as a dropped one', async () => {
    vi.useFakeTimers();
    localStorage.setItem('tessel.apiUrl', 'https://gpu.example');
    TestBed.resetTestingModule();
    const api = TestBed.inject(ApiService);
    vi.spyOn(globalThis, 'fetch').mockImplementation(
      (_, init) =>
        new Promise((_, reject) =>
          init!.signal!.addEventListener('abort', () =>
            reject(new DOMException('Aborted', 'AbortError')),
          ),
        ),
    );
    const failed = expect(api.getJob('j1')).rejects.toBeInstanceOf(TypeError);
    await vi.advanceTimersByTimeAsync(20000);
    await failed;
    localStorage.clear();
  });
});

describe('ApiService backend URL', () => {
  const original = location.href;

  beforeEach(() => {
    localStorage.clear();
    TestBed.resetTestingModule();
  });

  afterEach(() => history.replaceState(null, '', original));

  it('takes ?api= from the address, remembers it and removes it from the address', () => {
    history.replaceState(null, '', '/?job=42&api=https%3A%2F%2Fdemo.trycloudflare.com%2F');
    const api = TestBed.inject(ApiService);
    expect(api.baseUrl()).toBe('https://demo.trycloudflare.com');
    expect(api.source()).toBe('custom');
    expect(localStorage.getItem('tessel.apiUrl')).toBe('https://demo.trycloudflare.com');
    expect(location.search).toBe('?job=42');
  });

  it('looks for a server on this computer only when the page comes from it', () => {
    expect(localDefault('localhost')).toBe('http://localhost:8000');
    expect(localDefault('127.0.0.1')).toBe('http://localhost:8000');
    expect(localDefault('kareemwafaa.github.io')).toBeNull();
  });

  it('asks nobody when there is no backend to ask', async () => {
    const api = TestBed.inject(ApiService);
    vi.spyOn(api, 'defaultUrl').mockResolvedValue(null);
    const fetched = vi.spyOn(globalThis, 'fetch');
    expect(await api.health()).toBe(false);
    expect(fetched).not.toHaveBeenCalled();
  });

  it('uses the URL saved in this browser', () => {
    localStorage.setItem('tessel.apiUrl', 'https://saved.example');
    expect(TestBed.inject(ApiService).baseUrl()).toBe('https://saved.example');
  });

  it('goes back to the deployment default when cleared', async () => {
    localStorage.setItem('tessel.apiUrl', 'https://saved.example');
    const api = TestBed.inject(ApiService);
    vi.spyOn(api, 'defaultUrl').mockResolvedValue('http://localhost:8000');
    await api.setBaseUrl(null);
    expect(api.baseUrl()).toBe('http://localhost:8000');
    expect(api.source()).toBe('default');
    expect(localStorage.getItem('tessel.apiUrl')).toBeNull();
  });

  it('moves a URL saved under the old Facet key to the new key', () => {
    localStorage.setItem('facet.apiUrl', 'https://old.example');
    expect(TestBed.inject(ApiService).baseUrl()).toBe('https://old.example');
    expect(localStorage.getItem('tessel.apiUrl')).toBe('https://old.example');
    expect(localStorage.getItem('facet.apiUrl')).toBeNull();
  });
});
