import { BufferAttribute, BufferGeometry, Color, PerspectiveCamera, Points, Scene, ShaderMaterial, WebGLRenderer } from 'three';

const COLS = 150, ROWS = 46;
const VERTEX = `
uniform float uTime; uniform float uAmp; uniform float uScale; varying float vFade;
void main() {
  vec3 p = position;
  float ridge = exp(-p.x * p.x * 0.045);
  float w = sin(p.x * 1.9 + p.z * 0.8 + uTime) + 0.6 * sin(p.x * 3.7 - p.z * 1.3 - uTime * 1.4) + 0.35 * sin(p.x * 7.1 + p.z * 2.1 + uTime * 2.0);
  p.y += (0.08 + ridge) * abs(w) * uAmp;
  vec4 mv = modelViewMatrix * vec4(p, 1.0);
  gl_Position = projectionMatrix * mv;
  gl_PointSize = uScale * 26.0 / -mv.z;
  vFade = smoothstep(19.0, 5.0, -mv.z) * (0.35 + 0.65 * clamp(p.y * 0.9, 0.0, 1.0));
}`;
const FRAGMENT = `
uniform vec3 uColor; varying float vFade;
void main() {
  if (length(gl_PointCoord - 0.5) > 0.5) discard;
  gl_FragColor = vec4(uColor, vFade);
  #include <colorspace_fragment>
}`;

/** Decorative dot landscape. `getLevel()` returns 0..1 microphone level, or null for the calm idle motion. */
export function createVoiceField(host, getLevel) {
  const renderer = new WebGLRenderer({ alpha: true, antialias: false, powerPreference: 'low-power' });
  const ratio = Math.min(window.devicePixelRatio, 2);
  renderer.setPixelRatio(ratio);
  host.append(renderer.domElement);
  const camera = new PerspectiveCamera(42, 1, 0.1, 40);
  camera.position.set(0, 3.1, 9); camera.lookAt(0, 0.6, 0);
  const xyz = new Float32Array(COLS * ROWS * 3);
  for (let r = 0, i = 0; r < ROWS; r++) for (let c = 0; c < COLS; c++) {
    xyz[i++] = (c / (COLS - 1) - 0.5) * 22; xyz[i++] = 0; xyz[i++] = (r / (ROWS - 1) - 0.6) * 13;
  }
  const geometry = new BufferGeometry();
  geometry.setAttribute('position', new BufferAttribute(xyz, 3));
  const uniforms = { uTime: { value: 0 }, uAmp: { value: 0.5 }, uScale: { value: ratio }, uColor: { value: new Color() } };
  const material = new ShaderMaterial({ uniforms, vertexShader: VERTEX, fragmentShader: FRAGMENT, transparent: true, depthWrite: false });
  const points = new Points(geometry, material);
  points.frustumCulled = false;
  const scene = new Scene(); scene.add(points);

  const paint = () => uniforms.uColor.value.set(getComputedStyle(document.documentElement).getPropertyValue('--accent').trim());
  const theme = new MutationObserver(paint);
  theme.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
  paint();
  const size = () => {
    const { clientWidth: w, clientHeight: h } = host;
    if (!w || !h) return;
    renderer.setSize(w, h); camera.aspect = w / h; camera.updateProjectionMatrix(); renderer.render(scene, camera);
  };
  const resize = new ResizeObserver(size); resize.observe(host);

  let last = 0;
  const frame = now => {
    const dt = Math.min(50, now - last) / 1000; last = now;
    const level = getLevel();
    uniforms.uTime.value += dt * (level == null ? 0.35 : 0.9);
    uniforms.uAmp.value += ((level == null ? 0.5 : 0.06 + level * 1.5) - uniforms.uAmp.value) * Math.min(1, dt * 7);
    renderer.render(scene, camera);
  };
  const visible = new IntersectionObserver(([e]) => renderer.setAnimationLoop(e.isIntersecting ? frame : null));
  visible.observe(host);
  return () => {
    renderer.setAnimationLoop(null);
    theme.disconnect(); resize.disconnect(); visible.disconnect();
    geometry.dispose(); material.dispose(); renderer.dispose(); renderer.forceContextLoss(); renderer.domElement.remove();
  };
}
