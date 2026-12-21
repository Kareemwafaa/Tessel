import * as THREE from 'three';
import { HorizontalBlurShader } from 'three/addons/shaders/HorizontalBlurShader.js';
import { VerticalBlurShader } from 'three/addons/shaders/VerticalBlurShader.js';

const SIZE = 3.6;
const RESOLUTION = 512;
/** Parts of the object above this height cast no contact shadow. */
const REACH = 0.9;

/**
 * A soft shadow on the floor: the object is drawn once from below as a
 * silhouette that fades with height, then blurred. It is baked per model, so it
 * costs nothing while the camera moves.
 */
export class ContactShadow {
  readonly mesh: THREE.Mesh<THREE.PlaneGeometry, THREE.MeshBasicMaterial>;
  private readonly target = new THREE.WebGLRenderTarget(RESOLUTION, RESOLUTION);
  private readonly scratch = new THREE.WebGLRenderTarget(RESOLUTION, RESOLUTION);

  constructor() {
    const plane = new THREE.PlaneGeometry(SIZE, SIZE).rotateX(-Math.PI / 2);
    const material = new THREE.MeshBasicMaterial({
      map: this.target.texture,
      transparent: true,
      depthWrite: false,
      toneMapped: false,
    });
    this.mesh = new THREE.Mesh(plane, material);
    this.mesh.position.y = 0.001;
  }

  bake(renderer: THREE.WebGLRenderer, object: THREE.Object3D) {
    const scene = new THREE.Scene();
    const parent = object.parent;
    scene.add(object);

    // Looking down with "up" along -Z lines the image up with the floor plane's UVs.
    const camera = new THREE.OrthographicCamera(-SIZE / 2, SIZE / 2, SIZE / 2, -SIZE / 2, 0, 10);
    camera.position.y = 5;
    camera.up.set(0, 0, -1);
    camera.lookAt(0, 0, 0);

    const silhouette = new THREE.ShaderMaterial({
      side: THREE.DoubleSide,
      transparent: true,
      depthTest: false,
      depthWrite: false,
      // Overlapping surfaces keep the darkest value instead of adding up.
      blending: THREE.CustomBlending,
      blendEquation: THREE.MaxEquation,
      blendSrc: THREE.OneFactor,
      blendDst: THREE.OneFactor,
      uniforms: { reach: { value: REACH } },
      vertexShader: `varying float h;
        void main() { vec4 w = modelMatrix * vec4(position, 1.0); h = w.y; gl_Position = projectionMatrix * viewMatrix * w; }`,
      fragmentShader: `varying float h; uniform float reach;
        void main() { float a = clamp(1.0 - h / reach, 0.0, 1.0); gl_FragColor = vec4(0.0, 0.0, 0.0, 0.45 + 0.5 * pow(a, 6.0)) * step(0.001, a); }`,
    });
    scene.overrideMaterial = silhouette;

    const previousTarget = renderer.getRenderTarget();
    const previousAlpha = renderer.getClearAlpha();
    renderer.setClearAlpha(0);
    renderer.setScissorTest(false);
    renderer.setRenderTarget(this.target);
    renderer.clear();
    renderer.render(scene, camera);

    const quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2));
    const quadCamera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
    const horizontal = new THREE.ShaderMaterial({
      ...HorizontalBlurShader,
      uniforms: THREE.UniformsUtils.clone(HorizontalBlurShader.uniforms),
      depthTest: false,
    });
    const vertical = new THREE.ShaderMaterial({
      ...VerticalBlurShader,
      uniforms: THREE.UniformsUtils.clone(VerticalBlurShader.uniforms),
      depthTest: false,
    });
    // blending: none, so alpha is replaced instead of composited.
    horizontal.blending = vertical.blending = THREE.NoBlending;
    for (const pixels of [6, 3, 1.5]) {
      horizontal.uniforms['h'].value = pixels / RESOLUTION;
      horizontal.uniforms['tDiffuse'].value = this.target.texture;
      quad.material = horizontal;
      renderer.setRenderTarget(this.scratch);
      renderer.render(quad, quadCamera);
      vertical.uniforms['v'].value = pixels / RESOLUTION;
      vertical.uniforms['tDiffuse'].value = this.scratch.texture;
      quad.material = vertical;
      renderer.setRenderTarget(this.target);
      renderer.render(quad, quadCamera);
    }
    renderer.setRenderTarget(previousTarget);
    renderer.setClearAlpha(previousAlpha);

    parent?.add(object);
    quad.geometry.dispose();
    for (const m of [silhouette, horizontal, vertical]) m.dispose();
  }

  dispose() {
    this.target.dispose();
    this.scratch.dispose();
    this.mesh.geometry.dispose();
    this.mesh.material.dispose();
  }
}
