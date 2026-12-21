import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { ContactShadow } from './contact-shadow';
import { retry } from './retry';
import { StudioSubject, Surface } from './studio-types';

const EXAMPLE_URL = 'studio/example.glb';
const INK = 0x16181d;
/** Below this width the prints are stacked and the camera stands further back. */
const NARROW = 760;
/** Longest side of a photo once it is a texture; phone photos are far larger than needed. */
const MAX_TEXTURE = 1024;
/** A model is scaled to fit this footprint (floor diagonal) and height. */
const FOOTPRINT = 2.27;
const HEIGHT = 1.55;
/** The backend tiles the views 2 across and 3 down (Zero123++'s canvas). */
const GRID_COLS = 2;
const GRID_ROWS = 3;
/** Pause before asking for the views again when they did not arrive. */
const VIEWS_RETRY_MS = 3000;

interface Pose {
  azimuth: number;
  elevation: number;
  distance: number;
  targetY: number;
  /** How far down the frame the subject sits, as a share of the height. */
  drop: number;
}

/**
 * The three.js side of the studio. Renders only when something changed: the
 * camera moved, the subject or view switched, or the canvas was resized.
 */
export class StudioScene {
  private readonly renderer: THREE.WebGLRenderer;
  private readonly scene = new THREE.Scene();
  private readonly camera = new THREE.PerspectiveCamera(24, 1, 0.1, 100);
  private readonly controls: OrbitControls;
  private readonly key = new THREE.DirectionalLight(0xfff4e8, 2.5);
  private readonly environment: THREE.WebGLRenderTarget;
  private readonly subject = new THREE.Group();
  private readonly shadow = new ContactShadow();
  private readonly surfaces: Record<Surface, THREE.Object3D[]> = { colour: [], clay: [], mesh: [] };
  private readonly printShadow = softEllipse();

  private current: StudioSubject | null = null;
  private load?: AbortController;
  private modelHeight = 1;
  private pose: Pose = { azimuth: 0, elevation: 7, distance: 6, targetY: 0.4, drop: 0 };
  private left: Surface = 'colour';
  private wipe = 1;
  private frame = 0;
  private narrow = false;
  private width = 1;
  private height = 1;

  constructor(private readonly canvas: HTMLCanvasElement) {
    this.renderer = new THREE.WebGLRenderer({ canvas, alpha: true, antialias: true });
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    this.renderer.setClearColor(0x000000, 0);
    // Keeps the object's own colours; filmic curves would shift them.
    this.renderer.toneMapping = THREE.NeutralToneMapping;
    this.renderer.shadowMap.enabled = true;

    const pmrem = new THREE.PMREMGenerator(this.renderer);
    const room = new RoomEnvironment();
    this.environment = pmrem.fromScene(room, 0.04);
    room.dispose();
    pmrem.dispose();
    this.scene.environment = this.environment.texture;

    this.key.position.set(-2.6, 3.6, 3.2);
    this.key.castShadow = true;
    this.key.shadow.mapSize.set(2048, 2048);
    this.key.shadow.radius = 5;
    this.key.shadow.bias = -0.0006;
    this.key.shadow.normalBias = 0.012;
    Object.assign(this.key.shadow.camera, { left: -1.8, right: 1.8, top: 1.8, bottom: -1.8 });
    const fill = new THREE.DirectionalLight(0xdfeaff, 0.5);
    fill.position.set(3, 1.6, 2);
    this.scene.add(this.key, fill, this.subject);

    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enablePan = false;
    this.controls.enableDamping = true;
    this.controls.maxPolarAngle = 1.62;
    this.controls.addEventListener('change', this.invalidate);
    // OrbitControls claims every touch; give vertical swipes back to the page.
    canvas.style.touchAction = 'pan-y';
    canvas.addEventListener('dblclick', this.resetCamera);
    canvas.addEventListener('keydown', this.onKey);
  }

  /** Shows `subject`. Resolves with the triangle count for models, or null if something newer replaced it. */
  async show(subject: StudioSubject): Promise<number | null> {
    this.load?.abort();
    const load = (this.load = new AbortController());
    const stale = () => load.signal.aborted;
    let next: THREE.Object3D;
    let triangles = 0;

    if (subject.kind === 'example' || subject.kind === 'model') {
      const url = subject.kind === 'model' ? subject.url : EXAMPLE_URL;
      const gltf = await new GLTFLoader().loadAsync(url);
      if (stale()) {
        disposeTree(gltf.scene);
        return null;
      }
      this.clear();
      const built = this.buildModel(gltf.scene);
      next = built.object;
      triangles = built.triangles;
      // Results already carry some of the photo's light, so light them evenly. The levels bring a
      // surface to about 1.33x its texture, undoing the backend's ALBEDO_SCALE of 0.75.
      this.scene.environmentIntensity = subject.kind === 'model' ? 0.74 : 0.42;
      this.key.intensity = subject.kind === 'model' ? 1.13 : 2.5;
    } else {
      const photoUrl = subject.kind === 'photo' ? subject.url : subject.photo;
      const photo = photoUrl ? await loadBitmap(photoUrl, load.signal) : null;
      if (stale()) return null;
      this.clear();
      next = subject.kind === 'photo' ? this.buildPhoto(photo!) : this.buildViews(photo, null);
      if (subject.kind === 'views' && subject.grid)
        void this.fillViews(photo, subject.grid, load.signal);
    }

    this.current = subject;
    this.subject.add(next);
    this.frameSubject();
    return triangles;
  }

  /** Puts the six views in their frames, which stay blank until the views have been downloaded. */
  private async fillViews(photo: HTMLCanvasElement | null, url: string, signal: AbortSignal) {
    // The address does not change while a job runs, so nothing else would ask for it again.
    const grid = await retry(
      () => loadBitmap(url, signal),
      signal,
      VIEWS_RETRY_MS,
      (err) => console.warn('Could not load the six views, trying again.', err),
    );
    if (!grid || signal.aborted) return;
    this.clear();
    this.subject.add(this.buildViews(photo, grid));
    this.invalidate();
  }

  setSurface(left: Surface) {
    this.left = left;
    this.invalidate();
  }

  /** Left of `x` (0..1) shows the chosen surface, right of it the mesh. */
  setWipe(x: number) {
    this.wipe = x;
    this.invalidate();
  }

  setSpin(on: boolean) {
    this.controls.autoRotate = on;
    this.invalidate();
  }

  resize(width: number, height: number) {
    if (!width || !height) return;
    this.width = width;
    this.height = height;
    this.renderer.setSize(width, height, false);
    const narrow = width <= NARROW;
    const relayout = narrow !== this.narrow;
    this.narrow = narrow;
    if (relayout && this.current?.kind === 'views')
      void this.show(this.current).catch(() => undefined);
    else if (relayout || this.current?.kind === 'views') this.frameSubject();
    // Drawn now, not next frame: resizing clears the canvas and would flash.
    this.draw();
  }

  dispose() {
    this.load?.abort();
    cancelAnimationFrame(this.frame);
    this.canvas.removeEventListener('dblclick', this.resetCamera);
    this.canvas.removeEventListener('keydown', this.onKey);
    this.controls.dispose();
    this.clear();
    this.shadow.dispose();
    this.printShadow.dispose();
    this.environment.dispose();
    this.key.dispose();
    this.renderer.dispose();
  }

  // ---------- Building subjects ----------

  private buildModel(root: THREE.Object3D) {
    root.updateMatrixWorld(true);
    const box = new THREE.Box3().setFromObject(root);
    const size = box.getSize(new THREE.Vector3());
    const centre = box.getCenter(new THREE.Vector3());
    const scale = Math.min(FOOTPRINT / Math.hypot(size.x, size.z), HEIGHT / size.y);
    if (!Number.isFinite(scale)) throw new Error('The model is empty.');
    this.modelHeight = size.y * scale;

    const object = new THREE.Group();
    object.scale.setScalar(scale);
    object.position.set(-centre.x * scale, -box.min.y * scale, -centre.z * scale);
    object.add(root);

    const meshes: THREE.Mesh[] = [];
    root.traverse((o) => {
      if (o instanceof THREE.Mesh) meshes.push(o);
    });
    let triangles = 0;
    for (const m of meshes) {
      const g = m.geometry as THREE.BufferGeometry;
      triangles += (g.index ? g.index.count : g.attributes['position'].count) / 3;
    }

    const clay = new THREE.MeshStandardMaterial({ color: 0xd9d6d0, roughness: 0.9 });
    const paper = new THREE.MeshBasicMaterial({
      color: 0xffffff,
      toneMapped: false,
      polygonOffset: true,
      polygonOffsetFactor: 1.5,
      polygonOffsetUnits: 2,
    });
    // Dense meshes get fainter lines, or they would read as solid black.
    const opacity = THREE.MathUtils.clamp(
      0.7 * Math.sqrt(20000 / Math.max(triangles, 1)),
      0.18,
      0.7,
    );
    const lines = new THREE.MeshBasicMaterial({
      color: INK,
      wireframe: true,
      transparent: true,
      opacity: this.narrow ? opacity * 0.5 : opacity * 0.75,
      toneMapped: false,
    });
    for (const m of meshes) {
      const g = m.geometry as THREE.BufferGeometry;
      if (!g.attributes['normal']) g.computeVertexNormals();
      m.castShadow = m.receiveShadow = true;
      const twin = (material: THREE.Material) => {
        const t = new THREE.Mesh(g, material);
        m.add(t);
        return t;
      };
      const clayMesh = twin(clay);
      clayMesh.castShadow = clayMesh.receiveShadow = true;
      this.surfaces.clay.push(clayMesh);
      this.surfaces.mesh.push(twin(paper), twin(lines));
      // Twins are children of the mesh, so hide its material rather than the object.
      const own = new THREE.Mesh(g, m.material);
      own.castShadow = own.receiveShadow = true;
      m.add(own);
      this.surfaces.colour.push(own);
      m.material = HIDDEN;
      m.castShadow = false;
    }

    this.showSurface('colour');
    this.shadow.bake(this.renderer, object);
    const group = new THREE.Group();
    group.add(object, this.shadow.mesh);
    return { object: group, triangles };
  }

  private buildPhoto(photo: HTMLCanvasElement): THREE.Object3D {
    const print = this.print(photo, 1.88, 1.41, 0.06);
    print.rotation.y = 0.2;
    return print;
  }

  private buildViews(photo: HTMLCanvasElement | null, grid: HTMLCanvasElement | null) {
    const group = new THREE.Group();
    const radius = 4.6;
    for (let i = 0; i < GRID_COLS * GRID_ROWS; i++) {
      const cell = grid && cutCell(grid, i % GRID_COLS, Math.floor(i / GRID_COLS));
      const print = this.print(cell, 1.12, 1.12, 0.04);
      if (this.narrow) {
        print.position.set(((i % 3) - 1) * 1.32, i < 3 ? 1.34 : 0, 0);
      } else {
        const angle = THREE.MathUtils.degToRad(-40 + i * 16);
        print.position.set(Math.sin(angle) * radius, 0, 3.4 - Math.cos(angle) * radius);
        print.rotation.y = -angle;
      }
      group.add(print);
    }
    if (photo) {
      const front = this.print(photo, 0.8, 0.6, 0.03);
      front.position.set(0, this.narrow ? -0.78 : 0, this.narrow ? 0.6 : 1.5);
      group.add(front);
    }
    return group;
  }

  /** A photo print standing on the floor, fitted inside width x height. No image: an empty, see-through frame. */
  private print(image: HTMLCanvasElement | null, width: number, height: number, border: number) {
    const print = new THREE.Group();
    const scale = image ? Math.min(width / image.width, height / image.height) : 1;
    const w = image ? image.width * scale : width;
    const h = image ? image.height * scale : height;
    const plane = (pw: number, ph: number, options: THREE.MeshBasicMaterialParameters) =>
      new THREE.Mesh(
        new THREE.PlaneGeometry(pw, ph),
        new THREE.MeshBasicMaterial({ toneMapped: false, ...options }),
      );
    const outerH = h + border * 2;

    const sheet = plane(w + border * 2, outerH, image ? {} : { transparent: true, opacity: 0.38 });
    sheet.position.y = outerH / 2 + 0.005;
    print.add(sheet);
    if (image) {
      const map = new THREE.CanvasTexture(image);
      map.colorSpace = THREE.SRGBColorSpace;
      map.anisotropy = 8;
      const picture = plane(w, h, { map, transparent: true });
      picture.position.set(0, sheet.position.y, 0.004);
      print.add(picture);
    }
    const shade = plane((w + border * 2) * 1.2, 0.36, {
      map: this.printShadow,
      transparent: true,
      depthWrite: false,
    });
    shade.rotation.x = -Math.PI / 2;
    shade.position.y = 0.001;
    print.add(shade);
    return print;
  }

  private clear() {
    for (const list of Object.values(this.surfaces)) list.length = 0;
    this.shadow.mesh.removeFromParent();
    for (const child of [...this.subject.children]) {
      child.removeFromParent();
      disposeTree(child, this.printShadow);
    }
  }

  // ---------- Camera and drawing ----------

  /** Points the camera at the current subject from its starting angle. */
  private frameSubject() {
    const far = this.narrow;
    // Tall objects need the whole height; low ones sit lower, on the floor.
    const tall = THREE.MathUtils.clamp((this.modelHeight - 0.9) / (HEIGHT - 0.9), 0, 1);
    switch (this.current?.kind) {
      case 'photo':
        this.pose = {
          azimuth: 0,
          elevation: 5,
          distance: far ? 8.5 : 5.6,
          targetY: 0.62,
          drop: far ? 0.02 : 0.05,
        };
        break;
      case 'views': {
        // The row of six is about 1.9 times as wide as it is tall; step back when the canvas is squarer.
        const back = Math.max(1, (1.9 * this.height) / this.width);
        this.pose = {
          azimuth: 0,
          elevation: far ? 3 : 9,
          distance: far ? 17.5 : 9 * back,
          targetY: far ? 1 : 0.55,
          drop: far ? 0 : 0.09,
        };
        break;
      }
      default: {
        const drop = far ? -0.02 : this.height < 640 ? 0.1 : 0.15;
        this.pose = {
          azimuth: -24,
          elevation: 7,
          distance: far ? 8.6 : 5.7,
          targetY: this.modelHeight * 0.44,
          // On phones the buttons take two rows at the bottom, so a result stands higher.
          drop: far && this.current?.kind === 'model' ? -0.1 : drop * (1 - 0.8 * tall),
        };
      }
    }
    const isModel = this.current?.kind === 'model';
    // Elsewhere the wheel scrolls the page: the studio fills the first screen.
    this.controls.enableZoom = isModel;
    this.controls.enabled = isModel || this.current?.kind === 'example';
    this.controls.minDistance = this.pose.distance * 0.35;
    this.controls.maxDistance = this.pose.distance * 2;
    this.resetCamera();
  }

  private readonly resetCamera = () => {
    const { azimuth, elevation, distance, targetY } = this.pose;
    this.controls.target.set(0, targetY, 0);
    this.camera.position
      .setFromSphericalCoords(
        distance,
        THREE.MathUtils.degToRad(90 - elevation),
        THREE.MathUtils.degToRad(azimuth),
      )
      .add(this.controls.target);
    this.controls.update();
    this.invalidate();
  };

  private readonly onKey = (e: KeyboardEvent) => {
    const step = { ArrowLeft: -0.2, ArrowRight: 0.2 }[e.key];
    if (!step || !this.controls.enabled) return;
    e.preventDefault();
    const offset = this.camera.position.clone().sub(this.controls.target);
    offset.applyAxisAngle(THREE.Object3D.DEFAULT_UP, step);
    this.camera.position.copy(this.controls.target).add(offset);
    this.controls.update();
    this.invalidate();
  };

  private readonly invalidate = () => {
    this.frame ||= requestAnimationFrame(this.tick);
  };

  private readonly tick = () => {
    this.frame = 0;
    // Fires "change" (and so asks for another frame) while damping or spinning.
    this.controls.update();
    this.draw();
  };

  private draw() {
    const { renderer, camera, width: w, height: h } = this;
    camera.aspect = w / h;
    camera.setViewOffset(w, h, 0, -this.pose.drop * h, w, h);
    renderer.setViewport(0, 0, w, h);
    renderer.setScissorTest(true);
    const split = Math.round(this.wipe * w);
    if (split > 0) this.drawPart(0, split, this.left);
    if (split < w) this.drawPart(split, w - split, 'mesh');
    renderer.setScissorTest(false);
  }

  private drawPart(x: number, width: number, surface: Surface) {
    this.showSurface(surface);
    this.renderer.setScissor(x, 0, width, this.height);
    this.renderer.render(this.scene, this.camera);
  }

  private showSurface(surface: Surface) {
    for (const [name, objects] of Object.entries(this.surfaces)) {
      for (const o of objects) o.visible = name === surface;
    }
  }
}

/** Stands in for a mesh whose twins are drawn instead. */
const HIDDEN = new THREE.MeshBasicMaterial({ visible: false });

/** Draws an image into a canvas no larger than needed, with its EXIF rotation applied. */
async function loadBitmap(url: string, signal: AbortSignal): Promise<HTMLCanvasElement> {
  const res = await fetch(url, { signal });
  if (!res.ok) throw new Error(`Could not load the image (${res.status}).`);
  const bitmap = await createImageBitmap(await res.blob());
  const scale = Math.min(1, MAX_TEXTURE / Math.max(bitmap.width, bitmap.height));
  const canvas = document.createElement('canvas');
  canvas.width = Math.max(1, Math.round(bitmap.width * scale));
  canvas.height = Math.max(1, Math.round(bitmap.height * scale));
  canvas.getContext('2d')!.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
  bitmap.close();
  return canvas;
}

function cutCell(grid: HTMLCanvasElement, col: number, row: number): HTMLCanvasElement {
  const w = Math.floor(grid.width / GRID_COLS);
  const h = Math.floor(grid.height / GRID_ROWS);
  const cell = document.createElement('canvas');
  cell.width = w;
  cell.height = h;
  cell.getContext('2d')!.drawImage(grid, col * w, row * h, w, h, 0, 0, w, h);
  return cell;
}

/** Soft dark ellipse used under every print. */
function softEllipse(): THREE.CanvasTexture {
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = 128;
  const ctx = canvas.getContext('2d')!;
  const g = ctx.createRadialGradient(64, 64, 0, 64, 64, 64);
  g.addColorStop(0, 'rgb(0 0 0 / 0.6)');
  g.addColorStop(0.5, 'rgb(0 0 0 / 0.3)');
  g.addColorStop(1, 'rgb(0 0 0 / 0)');
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, 128, 128);
  return new THREE.CanvasTexture(canvas);
}

/** Frees the GPU memory of everything under `root`, except the shared `keep` texture. */
function disposeTree(root: THREE.Object3D, keep?: THREE.Texture) {
  root.traverse((o) => {
    if (!(o instanceof THREE.Mesh)) return;
    o.geometry.dispose();
    for (const m of [o.material].flat() as THREE.Material[]) {
      if (m === HIDDEN) continue;
      for (const value of Object.values(m)) {
        if (value instanceof THREE.Texture && value !== keep) value.dispose();
      }
      m.dispose();
    }
  });
}
