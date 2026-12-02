import { BackSide, BufferAttribute, Color, EdgesGeometry, FrontSide, Group, IcosahedronGeometry, LineBasicMaterial, LineSegments, Mesh, PerspectiveCamera, Scene, ShaderMaterial, SphereGeometry, WebGLRenderer } from 'three';

const SHARD_VERTEX = `
attribute vec3 aDir; attribute float aSeed;
uniform float uTime; uniform float uBurst; varying vec3 vView; varying vec3 vLocal;
void main() {
  float kick = uBurst * (0.35 + 0.65 * abs(sin(uTime * 3.0 + aSeed * 6.2831)));
  vec4 mv = modelViewMatrix * vec4(position + aDir * kick * 0.3, 1.0);
  vView = mv.xyz; vLocal = aDir;
  gl_Position = projectionMatrix * mv;
}`;
// Flat facet normal from screen derivatives; bright rim, two highlights and a slow colour shift give the cut-glass look.
const SHARD_FRAGMENT = `
uniform vec3 uColor; uniform vec3 uTint; uniform float uAlpha; uniform float uTime; uniform float uGlow;
varying vec3 vView; varying vec3 vLocal;
void main() {
  vec3 n = normalize(cross(dFdx(vView), dFdy(vView)));
  vec3 v = normalize(-vView);
  float rim = pow(1.0 - abs(dot(n, v)), 1.8);
  float spark = pow(max(dot(reflect(-normalize(vec3(0.5, 0.9, 0.7)), n), v), 0.0), 14.0)
              + 0.6 * pow(max(dot(reflect(-normalize(vec3(-0.8, 0.2, 0.6)), n), v), 0.0), 9.0);
  float shift = 0.5 + 0.5 * sin(uTime * 0.7 + vLocal.y * 3.0 + vLocal.x * 2.0);
  vec3 c = mix(uColor, uTint, shift * 0.6) * (0.55 + 0.5 * abs(n.y) + uGlow * 0.4) + vec3(spark);
  gl_FragColor = vec4(c, clamp(uAlpha * (0.45 + rim * 0.7) + spark, 0.0, 1.0));
  #include <colorspace_fragment>
}`;
const CORE_VERTEX = `
varying vec3 vN;
void main() { vN = normalMatrix * normal; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`;
const CORE_FRAGMENT = `
uniform vec3 uColor; uniform float uGlow; varying vec3 vN;
void main() {
  gl_FragColor = vec4(uColor, pow(max(normalize(vN).z, 0.0), 2.2) * (0.25 + uGlow * 0.65));
  #include <colorspace_fragment>
}`;
// [spin speed, how far the facets open, inner glow]
const TARGET = {
  idle: () => [0.25, 0, 0.2],
  waiting: () => [1.1, 0.12, 0.5],
  recording: level => [0.5 + level * 1.6, level, 0.35 + level * 0.65],
  paused: () => [0.06, 0, 0.1],
};

/** Decorative crystal. `read()` returns { level: 0..1, mode: a key of TARGET }. */
export function createCrystalBall(host, read) {
  const renderer = new WebGLRenderer({ alpha: true, antialias: true, powerPreference: 'low-power' });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  host.append(renderer.domElement);
  const camera = new PerspectiveCamera(35, 1, 0.1, 20);
  camera.position.z = 5.6;

  const geometry = new IcosahedronGeometry(1, 1); // non-indexed: each triangle is its own shard
  const pos = geometry.attributes.position, dirs = new Float32Array(pos.count * 3), seeds = new Float32Array(pos.count);
  for (let i = 0; i < pos.count; i += 3) {
    const c = [0, 1, 2].map(k => pos.getComponent(i, k) + pos.getComponent(i + 1, k) + pos.getComponent(i + 2, k));
    const len = Math.hypot(...c);
    for (let j = i; j < i + 3; j++) { dirs.set(c.map(x => x / len), j * 3); seeds[j] = (i * 0.618) % 1; }
  }
  geometry.setAttribute('aDir', new BufferAttribute(dirs, 3));
  geometry.setAttribute('aSeed', new BufferAttribute(seeds, 1));

  const u = { uTime: { value: 0 }, uBurst: { value: 0 }, uGlow: { value: 0.2 }, uColor: { value: new Color() }, uTint: { value: new Color() } };
  const shard = (side, alpha) => new ShaderMaterial({ uniforms: { ...u, uAlpha: { value: alpha } }, vertexShader: SHARD_VERTEX, fragmentShader: SHARD_FRAGMENT, transparent: true, depthWrite: false, side });
  const coreGeometry = new SphereGeometry(0.62, 32, 24), edges = new EdgesGeometry(geometry, 1);
  const core = new Mesh(coreGeometry, new ShaderMaterial({ uniforms: u, vertexShader: CORE_VERTEX, fragmentShader: CORE_FRAGMENT, transparent: true, depthWrite: false }));
  const lines = new LineSegments(edges, new LineBasicMaterial({ transparent: true }));
  const back = new Mesh(geometry, shard(BackSide, 0.45)), front = new Mesh(geometry, shard(FrontSide, 0.5));
  const ball = new Group();
  [back, core, front, lines].forEach((part, i) => { part.renderOrder = i; ball.add(part); });
  const scene = new Scene(); scene.add(ball);

  const paint = () => {
    const css = getComputedStyle(document.documentElement), get = name => css.getPropertyValue(name).trim();
    u.uColor.value.set(get('--accent')); u.uTint.value.set(get('--blue')); lines.material.color.set(get('--accent-strong'));
  };
  const theme = new MutationObserver(paint);
  theme.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
  paint();
  const size = () => { const s = host.clientWidth; if (s) { renderer.setSize(s, s); renderer.render(scene, camera); } };
  const resize = new ResizeObserver(size); resize.observe(host);

  let last = 0, spin = 0.25;
  const frame = now => {
    const dt = Math.min(50, now - last) / 1000; last = now;
    const { level, mode } = read();
    const ease = Math.min(1, dt * 8), t = (u.uTime.value += dt);
    const [toSpin, toBurst, toGlow] = TARGET[mode](level);
    spin += (toSpin - spin) * ease;
    u.uBurst.value += (toBurst - u.uBurst.value) * ease;
    u.uGlow.value += (toGlow - u.uGlow.value) * ease;
    ball.rotation.y += dt * spin;
    ball.rotation.x = Math.sin(t * 0.35) * 0.25;
    ball.position.y = Math.sin(t * 1.1) * 0.05;
    ball.scale.setScalar(1.12 + u.uBurst.value * 0.08);
    lines.material.opacity = 0.35 * Math.max(0, 1 - u.uBurst.value * 4); // the cut lines do not follow moving shards
    renderer.render(scene, camera);
  };
  const visible = new IntersectionObserver(([e]) => renderer.setAnimationLoop(e.isIntersecting ? frame : null));
  visible.observe(host);
  return () => {
    renderer.setAnimationLoop(null);
    theme.disconnect(); resize.disconnect(); visible.disconnect();
    [geometry, coreGeometry, edges, back.material, front.material, core.material, lines.material].forEach(x => x.dispose());
    renderer.dispose(); renderer.forceContextLoss(); renderer.domElement.remove();
  };
}
