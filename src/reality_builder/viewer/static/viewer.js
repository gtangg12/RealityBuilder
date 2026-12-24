// Browser side of the world viewer (see viewer_server.py for the requests it makes).
// The map selects tiles; the 3D view shows their glTF exports in glTF axes: x east, y up, z south.
// The tiles come from a source: the accepted world at a commit ('main' is the latest), a pull
// request revision, or a worker's workspace, which the view follows live as the worker saves.
// The panel (viewer_panel.js) holds the manager chat with the pull requests, the workers and their activity.
// The camera either orbits a pivot, or moves in first person with WASD: walking on the ground
// at eye height, stopped by walls, or flying. The sky lights the scene and reflects in
// glass; the sun casts shadows around the camera; ambient occlusion and fog finish the image.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { PointerLockControls } from 'three/addons/controls/PointerLockControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { RGBELoader } from 'three/addons/loaders/RGBELoader.js';
import { Sky } from 'three/addons/objects/Sky.js';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { GTAOPass } from 'three/addons/postprocessing/GTAOPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { acceleratedRaycast, computeBoundsTree, disposeBoundsTree } from 'three-mesh-bvh';
import { setupPanel } from './viewer_panel.js';

// Bounding volume hierarchies make walking, wall checks and picking fast on large tiles.
THREE.Mesh.prototype.raycast = acceleratedRaycast;
THREE.BufferGeometry.prototype.computeBoundsTree = computeBoundsTree;
THREE.BufferGeometry.prototype.disposeBoundsTree = disposeBoundsTree;

const $ = (id) => document.getElementById(id);
const EYE_HEIGHT = 1.7;
const STEP_HEIGHT = 0.6;  // highest ledge (a curb, a stair) the walker steps onto
const WALK_SPEED = 1.8;
const RUN_SPEED = 6.0;

function setStatus(text, error = false) {
  $('status').textContent = text;
  $('status').className = error ? 'error' : '';
}

async function api(path, body) {
  const options = body === undefined ? {} : { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) };
  const response = await fetch(path, options);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || response.statusText);
  return data;
}

const world = await api('/api/world');
$('title').textContent = world.name;
const params = new URLSearchParams(location.search);
let source = params.get('worker') ? { worker: params.get('worker') } : { commit: params.get('commit') || 'main' };
const sourceKey = (s) => (s.worker ? `worker:${s.worker}` : `commit:${s.commit}`);
const sourceQuery = () => (source.worker ? `worker=${encodeURIComponent(source.worker)}` : `commit=${source.commit}`);
$('create').hidden = Boolean(source.worker);

// Map: existing tiles, the selection, and box selection with Shift-drag.
const map = L.map('map', { boxZoom: false }).setView([world.center[1], world.center[0]], 17);
L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', {
  maxZoom: 21, maxNativeZoom: 19, attribution: '&copy; OpenStreetMap contributors',
}).addTo(map);
// Existing tiles are redrawn after every move, so the selection gets its own pane above them.
map.createPane('selection').style.zIndex = 450;
const existingLayer = L.layerGroup().addTo(map);
const selectionLayer = L.layerGroup().addTo(map);
const pickedLayer = L.layerGroup().addTo(map);
const selection = new Map();  // geohash -> {geohash, bounds, exists}
const latLngBounds = (b) => [[b[1], b[0]], [b[3], b[2]]];

async function refreshTiles() {
  if (map.getZoom() < 14) {
    existingLayer.clearLayers();
    return;
  }
  const b = map.getBounds();
  const tiles = await api(`/api/tiles?bbox=${b.getWest()},${b.getSouth()},${b.getEast()},${b.getNorth()}&${sourceQuery()}`);
  existingLayer.clearLayers();
  for (const tile of tiles) {
    const edited = (tile.stats.edits || 0) > 0;
    const color = tile.access === 'readonly' ? '#7f8c8d' : edited ? '#2c6fbb' : '#56606b';
    const cost = tile.stats.cost_usd ? `, $${tile.stats.cost_usd.toFixed(2)}` : '';
    const access = tile.access ? `, ${tile.access}` : '';
    L.rectangle(latLngBounds(tile.bounds), { color, weight: 1, fillOpacity: edited ? 0.2 : 0.04 })
      .bindTooltip(`${tile.geohash}: ${tile.stats.edits || 0} edit(s)${cost}${access}`)
      .addTo(existingLayer);
  }
}

function drawSelection() {
  selectionLayer.clearLayers();
  for (const tile of selection.values()) {
    const style = tile.exists
      ? { pane: 'selection', color: '#e67e22', weight: 3, fillOpacity: 0.3, interactive: false }
      : { pane: 'selection', color: '#c0392b', weight: 3, dashArray: '5 4', fillOpacity: 0.08, interactive: false };
    L.rectangle(latLngBounds(tile.bounds), style).addTo(selectionLayer);
  }
  const missing = [...selection.values()].filter((t) => !t.exists).length;
  $('selection-info').textContent = selection.size
    ? `${selection.size} tile(s) selected${missing ? `, ${missing} not created yet` : ''}`
    : 'No tiles selected';
  $('create').disabled = missing === 0;
  $('load').disabled = selection.size === missing;
}

const cover = (west, south, east, north) => api(`/api/cover?bbox=${west},${south},${east},${north}&${sourceQuery()}`);

map.on('click', async (event) => {
  if (event.originalEvent.shiftKey) return;
  try {
    for (const tile of await cover(event.latlng.lng, event.latlng.lat, event.latlng.lng, event.latlng.lat)) {
      if (selection.has(tile.geohash)) selection.delete(tile.geohash);
      else selection.set(tile.geohash, tile);
    }
    drawSelection();
  } catch (error) {
    setStatus(error.message, true);
  }
});

// While Shift is held the map does not pan, so a drag draws the selection box instead.
document.addEventListener('keydown', (event) => { if (event.key === 'Shift') map.dragging.disable(); });
document.addEventListener('keyup', (event) => { if (event.key === 'Shift') map.dragging.enable(); });
window.addEventListener('blur', () => map.dragging.enable());
let dragStart = null;
let dragBox = null;
map.on('mousedown', (event) => {
  if (!event.originalEvent.shiftKey) return;
  dragStart = event.latlng;
  dragBox = L.rectangle([dragStart, dragStart], { pane: 'selection', color: '#e67e22', weight: 1, dashArray: '4 3', fill: false, interactive: false }).addTo(map);
});
map.on('mousemove', (event) => { if (dragStart) dragBox.setBounds(L.latLngBounds(dragStart, event.latlng)); });
map.on('mouseup', async (event) => {
  if (!dragStart) return;
  const b = L.latLngBounds(dragStart, event.latlng);
  map.removeLayer(dragBox);
  dragStart = null;
  try {
    const tiles = await cover(b.getWest(), b.getSouth(), b.getEast(), b.getNorth());
    selection.clear();
    tiles.forEach((tile) => selection.set(tile.geohash, tile));
    drawSelection();
  } catch (error) {
    setStatus(error.message, true);
  }
});
map.on('moveend', () => refreshTiles().catch((error) => setStatus(error.message, true)));
refreshTiles().catch((error) => setStatus(error.message, true));

// 3D view: renderer, sky, sun, fog and post-processing.
const canvas = $('canvas');
const renderer = new THREE.WebGLRenderer({ canvas, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
// Neutral tone mapping keeps the sky blue and material colors true. Exposure, sun and sky
// strength were matched by eye to the Cycles renders of the same tiles.
renderer.toneMapping = THREE.NeutralToneMapping;
renderer.toneMappingExposure = 0.55;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.shadowMap.autoUpdate = false;  // see updateSun
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(55, 1, 0.1, 15000);
camera.position.set(0, 400, 400);

// Toward the sun: azimuth clockwise from north and elevation, as in the render config, in glTF axes.
const elevation = THREE.MathUtils.degToRad(world.sun.elevation);
const azimuth = THREE.MathUtils.degToRad(world.sun.azimuth);
const sunDirection = new THREE.Vector3(
  Math.sin(azimuth) * Math.cos(elevation), Math.sin(elevation), -Math.cos(azimuth) * Math.cos(elevation));

function makeSky(scale, mieCoefficient) {
  const sky = new Sky();
  sky.scale.setScalar(scale);
  const uniforms = sky.material.uniforms;
  uniforms.turbidity.value = 2.5;
  uniforms.rayleigh.value = 1.2;
  uniforms.mieCoefficient.value = mieCoefficient;
  uniforms.mieDirectionalG.value = 0.8;
  uniforms.sunPosition.value.copy(sunDirection);
  return sky;
}
let sky = makeSky(10000, 0.004);
scene.add(sky);
// Image-based lighting and reflections come from a copy of the sky without the sun's disc and
// with little of the bright haze around it: the directional light already lights sunlit walls,
// with shadows. The copy fits inside the 100 m far plane of the cube camera that renders it.
const skyScene = new THREE.Scene();
const ambientSky = makeSky(50, 0.0005);
const sunDisc = 'L0 += ( vSunE * 19000.0 * Fex ) * sundisk;';
if (!ambientSky.material.fragmentShader.includes(sunDisc)) console.warn('Sky shader changed; the environment keeps the sun disc');
ambientSky.material.fragmentShader = ambientSky.material.fragmentShader.replace(sunDisc, '');
skyScene.add(ambientSky);
// The sky shader has no ground; below the horizon it shows bright blue haze, which would light
// walls from below. A disc of sunlit pavement covers the lower half instead.
const groundDisc = new THREE.Mesh(new THREE.CircleGeometry(90, 64), new THREE.MeshBasicMaterial());
groundDisc.material.color.setRGB(0.45, 0.42, 0.38);
groundDisc.rotation.x = -Math.PI / 2;
groundDisc.position.y = -1;
skyScene.add(groundDisc);
const environmentGenerator = new THREE.PMREMGenerator(renderer);
scene.environment = environmentGenerator.fromScene(skyScene).texture;
scene.environmentIntensity = 0.35;

// Linear color of the sky just above the horizon, averaged over four directions around the sun.
function horizonColor() {
  const target = new THREE.WebGLRenderTarget(1, 1, { type: THREE.FloatType });
  const view = new THREE.PerspectiveCamera(1, 1, 0.1, 100);
  const pixel = new Float32Array(4);
  const color = new THREE.Color(0, 0, 0);
  for (let k = 0; k < 4; k++) {
    const heading = azimuth + (k * Math.PI) / 2;
    view.lookAt(Math.sin(heading), Math.tan(THREE.MathUtils.degToRad(2)), -Math.cos(heading));
    renderer.setRenderTarget(target);
    renderer.render(skyScene, view);
    renderer.readRenderTargetPixels(target, 0, 0, 1, 1, pixel);
    color.r += pixel[0] / 4;
    color.g += pixel[1] / 4;
    color.b += pixel[2] / 4;
  }
  renderer.setRenderTarget(null);
  target.dispose();
  return color;
}
// Haze hides 15% of what is 1 km away and half of what is 2 km away.
scene.fog = new THREE.FogExp2(horizonColor(), 0.0004);

const sun = new THREE.DirectionalLight(0xfff0dc, 7);
sun.castShadow = true;
sun.shadow.mapSize.set(4096, 4096);
sun.shadow.bias = -0.0002;
sun.shadow.normalBias = 0.04;
scene.add(sun, sun.target);

// Ground past the loaded tiles out to the fog, half a meter below their median terrain height,
// as in Cycles renders. Its UVs are in meters, like the tiles', so it takes a copy of the tiles'
// "ground" material once one is loaded. Like the Cycles plane, it has a hole where the tiles are,
// or it would cover terrain that dips below it: the tiles' footprints, drawn first at the same
// height, mark their pixels in the stencil buffer, and the far ground skips marked pixels. A
// skirt along the edge of the hole closes the step to the terrain (see skirtGeometry).
const skipFootprints = { stencilWrite: true, stencilRef: 1, stencilFunc: THREE.NotEqualStencilFunc };
const farGroundGeometry = new THREE.PlaneGeometry(30000, 30000);
farGroundGeometry.attributes.uv.array.forEach((value, k, uv) => { uv[k] = value * 30000; });
const farGround = new THREE.Mesh(farGroundGeometry,
  new THREE.MeshStandardMaterial({ color: 0x8f8d88, roughness: 1, ...skipFootprints }));
farGround.rotation.x = -Math.PI / 2;
farGround.receiveShadow = true;
farGround.visible = false;
const footprints = new THREE.Mesh(new THREE.BufferGeometry(), new THREE.MeshBasicMaterial({
  colorWrite: false, depthWrite: false, depthTest: false, side: THREE.DoubleSide,
  stencilWrite: true, stencilRef: 1, stencilZPass: THREE.ReplaceStencilOp,
}));
footprints.renderOrder = -1;
footprints.frustumCulled = false;
const skirt = new THREE.Mesh(new THREE.BufferGeometry(), new THREE.MeshStandardMaterial({ color: 0x8f8d88, roughness: 1 }));
skirt.receiveShadow = true;
scene.add(farGround, footprints, skirt);

const composer = new EffectComposer(renderer,
  new THREE.WebGLRenderTarget(1, 1, { type: THREE.HalfFloatType, samples: 4, stencilBuffer: true }));
composer.addPass(new RenderPass(scene, camera));
const ambientOcclusion = new GTAOPass(scene, camera, 1, 1);
ambientOcclusion.updateGtaoMaterial({ radius: 1.5, distanceExponent: 2, thickness: 2, scale: 1, samples: 12 });
ambientOcclusion.blendIntensity = 0.85;
// The occlusion pass draws every mesh without stencil tests, so it leaves out the far ground and
// the footprints, which would otherwise stand in for terrain that dips below them. The sky has no corners to darken.
const overrideVisibility = ambientOcclusion.overrideVisibility.bind(ambientOcclusion);
ambientOcclusion.overrideVisibility = () => {
  overrideVisibility();
  farGround.visible = footprints.visible = sky.visible = false;
};
composer.addPass(ambientOcclusion);
composer.addPass(new OutputPass());

const tileGroup = new THREE.Group();
scene.add(tileGroup);
const highlight = new THREE.Box3Helper(new THREE.Box3(), 0xff7f0e);
highlight.visible = false;
scene.add(highlight);
const loader = new GLTFLoader();
const loaded = new Map();  // geohash -> {url, bounds, corners, object}
const materials = new Map();  // material name -> the one material every tile uses
const maxAnisotropy = renderer.capabilities.getMaxAnisotropy();
const tilesBox = new THREE.Box3();  // around the loaded tiles

// Scene code may repeat a detailed mesh thousands of times, as with the stones of a track bed, which
// Cycles renders easily and a browser does not. The viewer therefore draws a limited number of
// triangles. Objects are shown in the order of how large they look for each of their triangles, so
// that flat, distant detail is left out first. The limit follows the speed of the graphics card.
const TRIANGLE_LIMITS = [5e6, 25e6];
let triangleLimit = 15e6;
let framesSinceLimit = 0;
let lastLimit = performance.now();
let shownObjects = [];  // every object of the loaded tiles: its three.js object, bounding box and triangle count
function listObjects() {
  shownObjects = [];
  tileGroup.updateMatrixWorld();
  for (const { object: root } of loaded.values()) {
    for (const object of root.children) {
      const box = new THREE.Box3().setFromObject(object);
      let triangles = 0;
      object.traverse(({ geometry }) => { if (geometry) triangles += (geometry.index ?? geometry.attributes.position).count / 3; });
      shownObjects.push({ object, triangles, center: box.getCenter(new THREE.Vector3()), size: box.getSize(new THREE.Vector3()) });
    }
  }
  limitDetail();
  renderer.shadowMap.needsUpdate = true;
  framesSinceLimit = 0;
  lastLimit = performance.now() + 3000;  // sending new tiles to the graphics card slows the first frames down
}
function limitDetail() {
  const toward = new THREE.Vector3();
  for (const item of shownObjects) {
    const { center, size } = item;
    toward.subVectors(center, camera.position);
    const distance = Math.max(toward.length(), 0.5 * size.length(), 1);
    toward.divideScalar(distance);
    const area = Math.abs(toward.x) * size.y * size.z + Math.abs(toward.y) * size.x * size.z + Math.abs(toward.z) * size.x * size.y;
    item.worth = area / distance ** 2 / item.triangles;
  }
  shownObjects.sort((a, b) => b.worth - a.worth);
  let triangles = 0;
  for (const item of shownObjects) {
    triangles += item.triangles;
    const visible = triangles < triangleLimit;
    if (item.object.visible !== visible) renderer.shadowMap.needsUpdate = true;
    item.object.visible = visible;
  }
}
function updateDetail() {
  framesSinceLimit += 1;
  const seconds = (performance.now() - lastLimit) / 1000;
  if (seconds < 0.5) return;
  const framesPerSecond = framesSinceLimit / seconds;
  if (framesPerSecond < 25) triangleLimit = Math.max(0.8 * triangleLimit, TRIANGLE_LIMITS[0]);
  if (framesPerSecond > 40) triangleLimit = Math.min(1.1 * triangleLimit, TRIANGLE_LIMITS[1]);
  framesSinceLimit = 0;
  lastLimit = performance.now();
  limitDetail();
}
let framed = false;

function resize() {
  const { clientWidth: width, clientHeight: height } = canvas.parentElement;
  renderer.setSize(width, height, false);
  composer.setSize(width, height);
  camera.aspect = width / height;
  camera.updateProjectionMatrix();
}
new ResizeObserver(resize).observe(canvas.parentElement);

const loadedBox = () => new THREE.Box3().setFromObject(tileGroup);

// The photographed sky of the render config takes the place of the physical one when it has loaded.
// Its sun is far brighter than the rest. Pixels are cut off at SKY_LIMIT, and the light this takes
// away goes to the sun lamp, which casts shadows.
const SKY_LIMIT = 16;
async function showSkyImage(url) {
  const texture = await new RGBELoader().loadAsync(url);
  const { data, width, height } = texture.image;  // half floats, which sort like the numbers they stand for
  const limit = THREE.DataUtils.toHalfFloat(SKY_LIMIT);
  const sunlight = [0, 0, 0];
  let brightest = 0;
  for (let k = 0; k < data.length; k++) if (data[k] > data[brightest]) brightest = k;
  const sunColumn = Math.floor(brightest / 4) % width;
  for (let k = 0; k < data.length; k++) {
    if (data[k] <= limit) continue;
    const elevation = Math.PI * (0.5 - (Math.floor(k / 4 / width) + 0.5) / height);
    const solidAngle = (2 * Math.PI / width) * (Math.PI / height) * Math.cos(elevation);
    sunlight[k % 4] += (THREE.DataUtils.fromHalfFloat(data[k]) - SKY_LIMIT) * solidAngle;
    data[k] = limit;
  }
  texture.needsUpdate = true;
  sun.intensity = Math.max(...sunlight);
  sun.color.setRGB(...sunlight.map((value) => value / sun.intensity));
  const material = new THREE.MeshBasicMaterial({ map: texture, fog: false, depthWrite: false });
  const geometry = new THREE.SphereGeometry(1, 128, 64).scale(-1, 1, 1);  // seen from inside; east is the image's left edge
  const makeDome = (scale) => {
    const dome = new THREE.Mesh(geometry, material);
    dome.scale.setScalar(scale);
    dome.rotation.y = (2 * Math.PI * (sunColumn + 0.5)) / width - Math.atan2(sunDirection.z, sunDirection.x);
    return dome;
  };
  scene.remove(sky);
  sky = makeDome(10000);
  scene.add(sky);
  skyScene.remove(ambientSky);
  skyScene.add(makeDome(50));
  scene.environment = environmentGenerator.fromScene(skyScene).texture;
  scene.environmentIntensity = 1;
  scene.fog.color.copy(horizonColor());
  renderer.toneMappingExposure = 1.05;
}
if (world.sky_image) showSkyImage(world.sky_image).catch((error) => console.error('The sky image did not load:', error));

// The shadow map covers the area around what the camera looks at, and is drawn again only when that
// has moved by a tenth of its radius or the shown objects have changed. Its center moves in whole
// shadow texels along the shadow camera's axes, so shadow edges do not shimmer as the camera moves.
const shadowFocus = new THREE.Vector3();
const shadowAxes = [new THREE.Vector3().crossVectors(camera.up, sunDirection).normalize()];
shadowAxes.push(new THREE.Vector3().crossVectors(sunDirection, shadowAxes[0]));
function updateSun() {
  const radius = mode === 'orbit'
    ? THREE.MathUtils.clamp(0.9 * camera.position.distanceTo(controls.target), 60, 700)
    : 110;
  const focus = mode === 'orbit' ? controls.target : camera.position;
  const shadowCamera = sun.shadow.camera;
  if (Math.abs(shadowCamera.right / radius - 1) < 0.1 && shadowFocus.distanceTo(focus) < 0.1 * radius) return;
  shadowFocus.copy(focus);
  const texel = (2 * radius) / sun.shadow.mapSize.x;
  for (const axis of shadowAxes) {
    const offset = shadowFocus.dot(axis);
    shadowFocus.addScaledVector(axis, Math.round(offset / texel) * texel - offset);
  }
  sun.target.position.copy(shadowFocus);
  sun.position.copy(shadowFocus).addScaledVector(sunDirection, 2000);
  Object.assign(shadowCamera, { left: -radius, right: radius, bottom: -radius, top: radius, near: 1, far: 4000 });
  shadowCamera.updateProjectionMatrix();
  renderer.shadowMap.needsUpdate = true;
}

// Transparency fades everything a surface shows, but clear glass reflects as strongly as black glass.
// This undoes the fading for the reflections of smooth surfaces.
function keepReflections(shader) {
  shader.fragmentShader = shader.fragmentShader.replace('#include <opaque_fragment>', `
    outgoingLight += totalSpecular * smoothstep(0.4, 0.1, roughnessFactor) * (1.0 / max(diffuseColor.a, 0.02) - 1.0);
    #include <opaque_fragment>`);
}

// A pixel of a baked image covers a few centimeters, which looks blurred from close by. Rough
// surfaces therefore get random grain of 4 to 60 mm, each size only where the screen can show it.
function addGrain(shader) {
  shader.vertexShader = shader.vertexShader
    .replace('#include <common>', '#include <common>\nvarying vec3 vGrainPosition;')
    .replace('#include <project_vertex>', '#include <project_vertex>\nvGrainPosition = (modelMatrix * vec4(transformed, 1.0)).xyz;');
  shader.fragmentShader = shader.fragmentShader
    .replace('#include <common>', `#include <common>
      varying vec3 vGrainPosition;
      float grainHash(ivec3 cell) {
        uvec3 q = uvec3(cell) * uvec3(1597334673u, 3812015801u, 2798796415u);
        uint n = (q.x ^ q.y ^ q.z) * 1597334673u;
        return float(n ^ (n >> 16)) / 4294967295.0;
      }
      float grainNoise(vec3 p) {
        ivec3 i = ivec3(floor(p));
        vec3 f = fract(p);
        f = f * f * (3.0 - 2.0 * f);
        vec4 near = vec4(grainHash(i), grainHash(i + ivec3(1, 0, 0)), grainHash(i + ivec3(0, 1, 0)), grainHash(i + ivec3(1, 1, 0)));
        vec4 far = vec4(grainHash(i + ivec3(0, 0, 1)), grainHash(i + ivec3(1, 0, 1)), grainHash(i + ivec3(0, 1, 1)), grainHash(i + ivec3(1, 1, 1)));
        vec4 plane = mix(near, far, f.z);
        return mix(mix(plane.x, plane.y, f.x), mix(plane.z, plane.w, f.x), f.y) - 0.5;
      }`)
    .replace('#include <roughnessmap_fragment>', `#include <roughnessmap_fragment>
      float grainPixel = length(fwidth(vGrainPosition));
      float grain = 0.0;
      float size = 0.004;
      for (int k = 0; k < 4; k++) {
        grain += grainNoise(vGrainPosition / size) * (1.0 - smoothstep(0.4, 1.0, grainPixel / size));
        size *= 2.5;
      }
      diffuseColor.rgb *= 1.0 + clamp(0.7 * grain, -0.4, 0.4) * smoothstep(0.45, 0.9, roughnessFactor);`);
}

// One material per name across tiles, so the GPU holds each texture once.
function shareMaterial(material) {
  const known = materials.get(material.name);
  if (known) {
    if (known !== material) {
      for (const value of Object.values(material)) if (value && value.isTexture) value.dispose();
      material.dispose();
    }
    return known;
  }
  material.onBeforeCompile = material.transparent ? keepReflections : addGrain;
  for (const key of ['map', 'normalMap', 'roughnessMap', 'metalnessMap']) {
    if (material[key]) material[key].anisotropy = maxAnisotropy;
  }
  materials.set(material.name, material);
  return material;
}

function prepareTile(root) {
  root.traverse((object) => {
    if (!object.isMesh) return;
    object.castShadow = object.receiveShadow = true;
    object.material = Array.isArray(object.material) ? object.material.map(shareMaterial) : shareMaterial(object.material);
    if (!object.geometry.boundsTree) object.geometry.computeBoundsTree();
  });
}

function disposeTile(root) {
  root.traverse((object) => {
    if (!object.isMesh) return;
    object.geometry.disposeBoundsTree();
    object.geometry.dispose();
  });
}

// Frees the materials that no loaded tile uses: every export of a tile bakes its own images.
function disposeUnusedMaterials() {
  const used = new Set([farGround.material, skirt.material]);
  tileGroup.traverse((object) => { if (object.isMesh) [object.material].flat().forEach((material) => used.add(material)); });
  for (const [name, material] of materials) {
    if (used.has(material)) continue;
    for (const value of Object.values(material)) if (value && value.isTexture) value.dispose();
    material.dispose();
    materials.delete(name);
  }
}

// Camera modes.
const controls = new OrbitControls(camera, canvas);
controls.enableDamping = true;
controls.screenSpacePanning = false;
controls.maxPolarAngle = Math.PI * 0.495;
controls.listenToKeyEvents(window);
const pointerLock = new PointerLockControls(camera, canvas);
let mode = 'orbit';  // 'orbit', 'walk' or 'fly'
let flySpeed = 15;
let fallSpeed = 0;
const velocity = new THREE.Vector3();
const keys = new Set();
const hints = {
  orbit: 'Drag to orbit, right-drag or arrow keys to pan, scroll to zoom. Double-click to move the pivot there. '
    + 'Click an object to see its tile and ID. F: walk.',
  walk: 'Click to look around. WASD walk, Shift run, Space jump. G: fly, F: orbit, Esc: release the mouse.',
  fly: 'Click to look around. WASD fly, Space/E up, Q/C down, Shift fast, scroll: speed. G: walk, F: orbit, Esc: release the mouse.',
};

const groundRay = new THREE.Raycaster();
const wallRay = new THREE.Raycaster();
const pickRay = new THREE.Raycaster();

// Height of the first surface below (x, top, z), or null if there is none.
function surfaceBelow(x, top, z) {
  groundRay.set(new THREE.Vector3(x, top, z), new THREE.Vector3(0, -1, 0));
  const hit = groundRay.intersectObject(tileGroup, true)[0];
  return hit ? hit.point.y : null;
}

// The tiles' terrain surfaces, and the height of the first one below (x, z) or null.
function groundSurfaces() {
  const grounds = [];
  tileGroup.traverse((object) => {
    if (object.isMesh && (object.userData.name ?? object.name).endsWith(':ground')) grounds.push(object);
  });
  return grounds;
}
function terrainBelow(grounds, x, z) {
  groundRay.set(new THREE.Vector3(x, tilesBox.max.y + 10, z), new THREE.Vector3(0, -1, 0));
  const hit = groundRay.intersectObjects(grounds, false)[0];
  return hit ? hit.point.y : null;
}

// Half a meter below the median terrain height of the loaded tiles, as in Cycles renders, from a
// 9 x 9 grid of samples.
function farGroundHeight(box, grounds) {
  const heights = [];
  for (let i = 0; i < 9; i++) {
    for (let j = 0; j < 9; j++) {
      const x = THREE.MathUtils.lerp(box.min.x, box.max.x, (i + 0.5) / 9);
      const z = THREE.MathUtils.lerp(box.min.z, box.max.z, (j + 0.5) / 9);
      const height = terrainBelow(grounds, x, z);
      if (height !== null) heights.push(height);
    }
  }
  heights.sort((a, b) => a - b);
  return (heights.length ? heights[Math.floor(heights.length / 2)] : box.min.y) - 0.5;
}

// Two triangles per loaded tile at the given height, from its corners in local meters
// (x east, y north) to glTF axes.
function footprintGeometry(height) {
  const positions = [];
  for (const { corners } of loaded.values()) {
    const [a, b, c, d] = corners.map(([x, y]) => [x, height, -y]);
    positions.push(...a, ...b, ...c, ...a, ...c, ...d);
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  return geometry;
}

// The far ground's skirt, as in Cycles renders: a vertical strip along the outline of the loaded
// tiles from the terrain there to the far ground, which closes the gap between them where the
// terrain is higher or lower. The outline is the tile edges no other loaded tile shares; the
// terrain is sampled every 2 m, 5 cm inside the tile, with UVs in meters.
function skirtGeometry(height, grounds) {
  const edges = new Map();  // both corners, sorted -> [start, end, tile center]
  for (const { corners } of loaded.values()) {
    const center = corners.reduce(([sx, sy], [x, y]) => [sx + x / 4, sy + y / 4], [0, 0]);
    corners.forEach((start, k) => {
      const end = corners[(k + 1) % 4];
      const id = [start.join(), end.join()].sort().join(' ');
      if (edges.has(id)) edges.delete(id);
      else edges.set(id, [start, end, center]);
    });
  }
  const positions = [];
  const uvs = [];
  const indices = [];
  for (const [[x0, y0], [x1, y1], [cx, cy]] of edges.values()) {
    const length = Math.hypot(x1 - x0, y1 - y0);
    const steps = Math.max(1, Math.ceil(length / 2));
    for (let i = 0; i <= steps; i++) {
      const x = THREE.MathUtils.lerp(x0, x1, i / steps);
      const y = THREE.MathUtils.lerp(y0, y1, i / steps);
      const inward = 0.05 / Math.hypot(cx - x, cy - y);
      const terrain = terrainBelow(grounds, x + (cx - x) * inward, -(y + (cy - y) * inward)) ?? height;
      const [top, bottom] = [Math.max(terrain, height), Math.min(terrain, height)];
      const first = positions.length / 3;
      positions.push(x, top, -y, x, bottom, -y);
      uvs.push((length * i) / steps, top, (length * i) / steps, bottom);
      if (i > 0) indices.push(first - 2, first - 1, first, first, first - 1, first + 1);
    }
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geometry.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geometry.setIndex(indices);
  geometry.computeVertexNormals();
  return geometry;
}

function setMode(next) {
  if (next === mode) return;
  if (next === 'orbit') {
    pointerLock.unlock();
    controls.enabled = true;
    controls.target.copy(camera.position).addScaledVector(camera.getWorldDirection(new THREE.Vector3()), 30);
    controls.update();
  } else {
    controls.enabled = false;
    if (next === 'walk') {
      const ground = surfaceBelow(camera.position.x, camera.position.y, camera.position.z);
      if (ground !== null && camera.position.y > ground + 30) camera.position.y = ground + EYE_HEIGHT;
      fallSpeed = 0;
    }
  }
  mode = next;
  velocity.set(0, 0, 0);
  for (const name of ['orbit', 'walk', 'fly']) $(`mode-${name}`).classList.toggle('active', name === mode);
  $('crosshair').hidden = mode === 'orbit';
  $('controls-hint').textContent = hints[mode] + (mode === 'fly' ? ` Speed ${flySpeed.toFixed(0)} m/s.` : '');
}

document.addEventListener('keydown', (event) => {
  if (event.target.tagName === 'INPUT' || event.target.tagName === 'SELECT') return;
  keys.add(event.code);
  if (event.code === 'KeyF') mode === 'orbit' ? startWalk() : setMode('orbit');
  if (event.code === 'KeyG' && mode !== 'orbit') setMode(mode === 'walk' ? 'fly' : 'walk');
  if (mode !== 'orbit' && ['Space', 'KeyW', 'KeyA', 'KeyS', 'KeyD'].includes(event.code)) event.preventDefault();
});
document.addEventListener('keyup', (event) => keys.delete(event.code));
window.addEventListener('blur', () => keys.clear());
canvas.addEventListener('click', () => { if (mode !== 'orbit' && !pointerLock.isLocked) pointerLock.lock(); });
canvas.addEventListener('wheel', (event) => {
  if (mode !== 'fly') return;
  flySpeed = THREE.MathUtils.clamp(flySpeed * (event.deltaY < 0 ? 1.25 : 0.8), 1, 500);
  $('controls-hint').textContent = hints.fly + ` Speed ${flySpeed.toFixed(0)} m/s.`;
}, { passive: true });

// Removes the part of a horizontal step that would bring the walker within 0.35 m of a wall,
// checked at knee and chest height, so the walker slides along walls instead of stopping.
function slideAlongWalls(step) {
  for (const height of [0.5, 1.3]) {
    const length = step.length();
    if (length < 1e-6) return;
    const direction = step.clone().divideScalar(length);
    wallRay.set(new THREE.Vector3(camera.position.x, camera.position.y - EYE_HEIGHT + height, camera.position.z), direction);
    wallRay.far = length + 0.35;
    const hit = wallRay.intersectObject(tileGroup, true)[0];
    if (!hit || !hit.face) continue;
    const normal = hit.face.normal.clone().transformDirection(hit.object.matrixWorld).setY(0);
    if (normal.lengthSq() < 1e-6) continue;
    normal.normalize();
    if (normal.dot(direction) > 0) normal.negate();
    step.addScaledVector(normal, -step.dot(normal));
  }
}

function moveFirstPerson(dt) {
  const forward = camera.getWorldDirection(new THREE.Vector3());
  if (mode === 'walk') forward.setY(0).normalize();
  const right = new THREE.Vector3().crossVectors(forward, camera.up).normalize();
  const wish = new THREE.Vector3();
  if (keys.has('KeyW')) wish.add(forward);
  if (keys.has('KeyS')) wish.sub(forward);
  if (keys.has('KeyD')) wish.add(right);
  if (keys.has('KeyA')) wish.sub(right);
  if (mode === 'fly') {
    if (keys.has('Space') || keys.has('KeyE')) wish.y += 1;
    if (keys.has('KeyQ') || keys.has('KeyC')) wish.y -= 1;
  }
  const running = keys.has('ShiftLeft') || keys.has('ShiftRight');
  const speed = mode === 'walk' ? (running ? RUN_SPEED : WALK_SPEED) : flySpeed * (running ? 4 : 1);
  if (wish.lengthSq() > 0) wish.normalize().multiplyScalar(speed);
  velocity.lerp(wish, 1 - Math.exp(-10 * dt));
  const step = velocity.clone().multiplyScalar(dt);
  if (mode === 'fly') {
    camera.position.add(step);
    return;
  }
  step.y = 0;
  slideAlongWalls(step);
  camera.position.add(step);
  // Stand on the highest surface below the knees, stepping up curbs and falling off ledges.
  const ground = surfaceBelow(camera.position.x, camera.position.y - EYE_HEIGHT + STEP_HEIGHT, camera.position.z);
  if (ground === null) return;
  const standing = ground + EYE_HEIGHT;
  const onGround = camera.position.y <= standing + 0.05;
  if (onGround && keys.has('Space')) fallSpeed = 4.5;
  if (onGround && fallSpeed <= 0) {
    camera.position.y = THREE.MathUtils.lerp(camera.position.y, standing, 1 - Math.exp(-20 * dt));
    fallSpeed = 0;
  } else {
    fallSpeed -= 9.81 * dt;
    camera.position.y = Math.max(standing, camera.position.y + fallSpeed * dt);
    if (camera.position.y === standing) fallSpeed = 0;
  }
}

const clock = new THREE.Clock();
renderer.setAnimationLoop(() => {
  const dt = Math.min(clock.getDelta(), 0.05);
  if (mode === 'orbit') controls.update();
  else moveFirstPerson(dt);
  // Paint and patches lie a few millimeters above the street: the nearer the near plane, the farther they flicker.
  const near = Math.max(0.1, 0.5 * tilesBox.distanceToPoint(camera.position));
  if (camera.near !== near) {
    camera.near = near;
    camera.updateProjectionMatrix();
  }
  sky.position.copy(camera.position);
  updateSun();
  updateDetail();
  composer.render();
});

function viewTop() {
  const box = loadedBox();
  if (box.isEmpty()) return;
  setMode('orbit');
  const center = box.getCenter(new THREE.Vector3());
  const size = box.getSize(new THREE.Vector3());
  const halfHeight = 0.55 * Math.max(size.z, size.x / camera.aspect);
  controls.target.copy(center);
  camera.position.set(center.x, box.max.y + halfHeight / Math.tan(THREE.MathUtils.degToRad(camera.fov) / 2), center.z + 0.01);
  controls.update();
}

function viewOblique() {
  const box = loadedBox();
  if (box.isEmpty()) return;
  setMode('orbit');
  const center = box.getCenter(new THREE.Vector3());
  const radius = box.getSize(new THREE.Vector3()).length() / 2;
  controls.target.copy(center);
  camera.position.copy(center).add(new THREE.Vector3(-0.45 * radius, 0.6 * radius, 0.75 * radius));
  controls.update();
}

// The nearest point to (x, z) where the first surface from above lies within half a meter of the
// terrain, searched in rings 3 m apart out to 150 m, so a walk starts on foot rather than on a roof.
function footpathNear(x, z) {
  const top = loadedBox().max.y + 10;
  const grounds = groundSurfaces();
  for (let radius = 0; radius <= 150; radius += 3) {
    const count = Math.max(1, Math.round((2 * Math.PI * radius) / 3));
    for (let k = 0; k < count; k++) {
      const angle = (2 * Math.PI * k) / count;
      const px = x + radius * Math.cos(angle), pz = z + radius * Math.sin(angle);
      const surface = surfaceBelow(px, top, pz);
      const terrain = terrainBelow(grounds, px, pz);
      if (surface !== null && terrain !== null && surface - terrain < 0.5) return new THREE.Vector3(px, surface, pz);
    }
  }
  return null;
}

// Walk from the footpath nearest the orbit pivot, facing the way the camera faced.
function startWalk() {
  if (!loaded.size) return;
  if (mode === 'orbit') {
    const direction = controls.target.clone().sub(camera.position).setY(0);
    if (direction.lengthSq() < 1e-6) direction.set(0, 0, -1);
    const start = footpathNear(controls.target.x, controls.target.z) ?? controls.target.clone();
    camera.position.set(start.x, start.y + EYE_HEIGHT, start.z);
    camera.lookAt(camera.position.clone().add(direction));
  }
  setMode('walk');
}

function pick(event) {
  const rect = canvas.getBoundingClientRect();
  const pointer = new THREE.Vector2(
    ((event.clientX - rect.left) / rect.width) * 2 - 1, -((event.clientY - rect.top) / rect.height) * 2 + 1);
  pickRay.setFromCamera(pointer, camera);
  return pickRay.intersectObject(tileGroup, true)[0] ?? null;
}

// Blender object names are "<geohash>:<object id>"; three.js keeps the original glTF name in userData.name.
function namedAncestor(object) {
  for (let o = object; o && o !== tileGroup; o = o.parent) {
    const name = o.userData.name ?? o.name;
    if (name && name.includes(':')) return { object: o, name };
  }
  return null;
}

function showPicked(hit) {
  pickedLayer.clearLayers();
  const named = hit && namedAncestor(hit.object);
  if (!named) {
    $('picked').textContent = '';
    highlight.visible = false;
    return;
  }
  const [geohash, objectId] = named.name.split(/:(.*)/s);
  $('picked').textContent = `tile ${geohash}  object ${objectId}`;
  highlight.box.setFromObject(named.object);
  highlight.visible = true;
  const tile = loaded.get(geohash);
  if (tile) L.rectangle(latLngBounds(tile.bounds), { pane: 'selection', color: '#ff7f0e', weight: 4, fill: false, interactive: false }).addTo(pickedLayer);
}

let pointerDown = null;
canvas.addEventListener('pointerdown', (event) => { pointerDown = [event.clientX, event.clientY]; });
canvas.addEventListener('pointerup', (event) => {
  if (mode !== 'orbit' || event.button !== 0 || !pointerDown) return;
  if (Math.hypot(event.clientX - pointerDown[0], event.clientY - pointerDown[1]) <= 4) showPicked(pick(event));
});
canvas.addEventListener('dblclick', (event) => {
  if (mode !== 'orbit') return;
  const hit = pick(event);
  if (!hit) return;
  const delta = hit.point.clone().sub(controls.target);
  controls.target.add(delta);
  camera.position.add(delta);
  controls.update();
});

// Toolbar.
$('create').onclick = async () => {
  const missing = [...selection.values()].filter((t) => !t.exists).map((t) => t.geohash);
  setStatus(`Creating ${missing.length} tile(s): downloading map and elevation data...`);
  try {
    const result = await api('/api/create', { tiles: missing });
    await refreshSources();
    for (const tile of await cover(...selectionBox())) if (selection.has(tile.geohash)) selection.set(tile.geohash, tile);
    drawSelection();
    await refreshTiles();
    setStatus(`Created ${result.created.length} tile(s)`);
  } catch (error) {
    setStatus(error.message, true);
  }
};

// WGS84 box around the selection, for re-covering it after the source changes.
function selectionBox() {
  const bounds = [...selection.values()].map((t) => t.bounds);
  return [Math.min(...bounds.map((b) => b[0])), Math.min(...bounds.map((b) => b[1])),
    Math.max(...bounds.map((b) => b[2])), Math.max(...bounds.map((b) => b[3]))];
}

// Shows exactly these tiles of the source in 3D, selects them on the map, and records both in the page URL.
let loading = false;
async function loadTiles(tiles) {
  const started = performance.now();
  loading = true;
  setStatus(`Building ${tiles.length} tile(s) in Blender...`);
  try {
    const results = await api('/api/load', { tiles, source });
    results.forEach((r) => selection.set(r.geohash, { geohash: r.geohash, bounds: r.bounds, exists: r.exists }));
    drawSelection();
    history.replaceState(null, '', `?${sourceQuery()}&tiles=${tiles.join(',')}`);
    const shown = new Set(results.filter((r) => r.url).map((r) => r.geohash));
    for (const [geohash, entry] of loaded) {
      if (shown.has(geohash)) continue;
      tileGroup.remove(entry.object);
      disposeTile(entry.object);
      loaded.delete(geohash);
    }
    setStatus(`Downloading ${results.filter((r) => r.url).length} tile(s)...`);
    await Promise.all(results.filter((r) => r.url && loaded.get(r.geohash)?.url !== r.url).map(async (r) => {
      const gltf = await loader.loadAsync(r.url);
      prepareTile(gltf.scene);
      if (loaded.has(r.geohash)) {
        tileGroup.remove(loaded.get(r.geohash).object);
        disposeTile(loaded.get(r.geohash).object);
      }
      tileGroup.add(gltf.scene);
      loaded.set(r.geohash, { url: r.url, bounds: r.bounds, corners: r.corners, object: gltf.scene });
    }));
    disposeUnusedMaterials();
    listObjects();
    showPicked(null);
    const box = loadedBox();
    tilesBox.copy(box);
    if (!box.isEmpty()) {
      const center = box.getCenter(new THREE.Vector3());
      const grounds = groundSurfaces();
      const height = farGroundHeight(box, grounds);
      farGround.position.set(center.x, height, center.z);
      if (farGround.material.name !== 'ground' && materials.has('ground')) {
        farGround.material = Object.assign(materials.get('ground').clone(), skipFootprints);
        skirt.material = materials.get('ground');
      }
      footprints.geometry.dispose();
      footprints.geometry = footprintGeometry(height);
      skirt.geometry.dispose();
      skirt.geometry = skirtGeometry(height, grounds);
      farGround.visible = footprints.visible = true;
    }
    if (!framed) {
      viewOblique();
      framed = true;
    }
    const failed = results.filter((r) => r.errors);
    failed.forEach((r) => console.error(`scene.py of ${r.geohash} failed:\n${r.errors}`));
    const seconds = ((performance.now() - started) / 1000).toFixed(1);
    setStatus(`Loaded ${loaded.size} tile(s) in ${seconds} s`
      + (failed.length ? `; scene.py failed in ${failed.map((r) => r.geohash).join(', ')} (traceback in the browser console)` : ''),
      failed.length > 0);
  } catch (error) {
    setStatus(error.message, true);
  } finally {
    loading = false;
  }
}

$('load').onclick = () => loadTiles([...selection.values()].filter((t) => t.exists).map((t) => t.geohash));
$('clear').onclick = () => {
  selection.clear();
  drawSelection();
};
$('mode-orbit').onclick = () => setMode('orbit');
$('mode-walk').onclick = startWalk;
$('mode-fly').onclick = () => setMode('fly');
$('view-top').onclick = viewTop;
$('view-oblique').onclick = viewOblique;
$('controls-hint').textContent = hints.orbit;

$('render').onclick = async () => {
  if (!loaded.size) {
    setStatus('Load tiles before rendering', true);
    return;
  }
  const width = 1280;
  const height = 2 * Math.round(width / camera.aspect / 2);
  setStatus(`Rendering ${width}x${height} with Cycles...`);
  try {
    const result = await api('/api/render', {
      tiles: [...loaded.keys()], source, width, height, samples: Number($('samples').value),
      camera: { position: camera.position.toArray(), quaternion: camera.quaternion.toArray(), fov: camera.fov },
    });
    $('render-image').src = result.url;
    $('render-open').href = result.url;
    $('render-info').textContent = `Cycles, ${$('samples').value} samples, ${result.seconds} s`;
    $('render-panel').hidden = false;
    setStatus(`Rendered in ${result.seconds} s`);
  } catch (error) {
    setStatus(error.message, true);
  }
};
$('render-close').onclick = () => { $('render-panel').hidden = true; };

function showImage(url, info) {
  $('render-image').src = url;
  $('render-open').href = url;
  $('render-info').textContent = info;
  $('render-panel').hidden = false;
}

// Source selector: the latest accepted world, workers to follow live, open pull request revisions, and
// every accepted commit. When main moves and the view shows the latest world, the view reloads.
let head = world.head;
async function refreshSources() {
  const [info, commits, workers, pullRequests] = await Promise.all([api('/api/world'), api('/api/commits'), api('/api/workers'), api('/api/pull_requests')]);
  const select = $('source');
  const group = (label, options) => {
    const node = document.createElement('optgroup');
    node.label = label;
    options.forEach(([value, text]) => node.appendChild(new Option(text, value)));
    return node;
  };
  select.replaceChildren(new Option('Latest accepted world', 'commit:main'),
    group('Workers, live', workers.map((w) => [`worker:${w.name}`, `${w.name}${w.run?.running ? ' (running)' : ''}`])),
    group('Open pull requests', pullRequests.filter((p) => p.status !== 'merged')
      .map((p) => [`commit:${p.revisions.at(-1).commit}`, `PR #${p.id} revision ${p.revisions.length}: ${p.title}`])),
    group('Accepted commits', commits.map((c) => [`commit:${c.commit}`, `${c.commit.slice(0, 7)} ${c.date.slice(0, 10)} ${c.subject}`])));
  if (![...select.options].some((o) => o.value === sourceKey(source))) select.appendChild(new Option(sourceKey(source), sourceKey(source)));
  select.value = sourceKey(source);
  const moved = info.head !== head;
  head = info.head;
  if (moved && source.commit === 'main' && loaded.size && !loading) await loadTiles([...loaded.keys()]);
}

// Shows a source; with tiles, shows those tiles and moves the map to them, else keeps the loaded ones.
async function showSource(spec, tiles) {
  source = spec;
  lastSaved = null;
  $('create').hidden = Boolean(source.worker);
  await refreshSources();
  await refreshTiles();
  if (tiles?.length) selection.clear();
  const wanted = tiles?.length ? tiles : [...loaded.keys()];
  if (wanted.length) await loadTiles(wanted);
  else setStatus(source.worker ? `Following ${source.worker}` : `Showing ${sourceKey(source)}`);
  if (tiles?.length && loaded.size) map.fitBounds(L.latLngBounds([...loaded.values()].flatMap((t) => latLngBounds(t.bounds))));
}
$('source').onchange = () => {
  const [kind, value] = $('source').value.split(/:(.*)/s);
  showSource({ [kind]: value });
};

// Following a worker: when it saves the scene.py of a loaded tile, the tiles reload, and only the
// changed ones rebuild. lastSaved holds the loaded tiles and their save times at the previous poll.
let lastSaved = null;
function onWorkers(workers) {
  const worker = workers.find((w) => w.name === source.worker);
  if (!worker || loading || !loaded.size) return;
  const tiles = [...loaded.keys()].join(',');
  const saved = JSON.stringify([...loaded.keys()].map((t) => worker.saved[t] ?? null));
  if (lastSaved && lastSaved.tiles === tiles && lastSaved.saved !== saved) {
    setStatus(`${worker.name} saved a scene.py; rebuilding...`);
    loadTiles([...loaded.keys()]);
  }
  lastSaved = { tiles, saved };
}

setupPanel({ api, map, latLngBounds, showSource, showImage, setStatus, onWorkers,
  onWorldChanged: () => refreshSources().catch((error) => setStatus(error.message, true)) });
await refreshSources();

const linked = params.get('tiles');
if (linked) {
  const tiles = linked.split(',').filter(Boolean);
  await loadTiles(tiles);
  if (loaded.size) map.fitBounds(L.latLngBounds([...loaded.values()].flatMap((t) => latLngBounds(t.bounds))));
}
