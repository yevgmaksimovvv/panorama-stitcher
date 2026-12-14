import {setupReview} from './review-ui.js';
import {leveledView} from "./leveled-view.js";

import '@material/web/button/filled-button.js';
import '@material/web/button/outlined-button.js';

const embedded = document.getElementById('panorama-scenes');
const configuration = embedded ? JSON.parse(embedded.textContent) : await fetch('./scenes.json').then(response => {
  if (!response.ok) throw Error('Не удалось загрузить список панорам');
  return response.json();
});
const scenarios = new Map(Object.entries(configuration));
// The repaired area can be inside nominal coverage, so there may be no
// geometric hole to centre the preview on. Average directions, not longitudes.
async function focusRetouch(items) {
  const cue = items.get('shape-delta');
  if (!cue || items.get('measured')?.startView) return;
  const response = await fetch(cue.image);
  if (!response.ok) throw Error('Cannot read the contour difference map');
  const bitmap = await createImageBitmap(await response.blob());
  const canvas = document.createElement('canvas');
  canvas.width = Math.min(1024, bitmap.width);
  canvas.height = canvas.width / 2;
  const ctx = canvas.getContext('2d');
  try {
    ctx.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
  } finally { bitmap.close(); }
  const pixels = ctx.getImageData(0, 0, canvas.width, canvas.height).data;
  let x = 0, y = 0, z = 0;
  for (let j = 0; j < canvas.height; ++j) {
    const pitch = (.5 - (j + .5) / canvas.height) * Math.PI;
    const c = Math.cos(pitch);
    for (let i = 0; i < canvas.width; ++i) {
      const weight = pixels[(j * canvas.width + i) * 4] * c;
      if (!weight) continue;
      const yaw = ((i + .5) / canvas.width - .5) * 2 * Math.PI;
      x += weight * c * Math.sin(yaw);
      y += weight * Math.sin(pitch);
      z += weight * c * Math.cos(yaw);
    }
  }
  if (Math.hypot(x, y, z) < 1e-8) return;
  const rad = Math.PI / 180;
  const tilt = (cue.horizon?.pitch ?? 0) * rad, roll = (cue.horizon?.roll ?? 0) * rad;
  const up = Math.cos(tilt) * y + Math.sin(tilt) * z;
  const forward = -Math.sin(tilt) * y + Math.cos(tilt) * z;
  const right = Math.cos(roll) * x + Math.sin(roll) * up;
  const vertical = -Math.sin(roll) * x + Math.cos(roll) * up;
  const startView = {yaw: Math.atan2(right, forward) / rad,
    pitch: Math.atan2(vertical, Math.hypot(right, forward)) / rad, hfov: 95};
  for (const [id, item] of items) {
    if (items.get('measured')?.quality || ['measured', 'unknown', 'gap', 'component', 'rim', 'protected', 'shape', 'shape-protected', 'shape-delta'].includes(id))
      item.startView ??= startView;
  }
}
try {
  await focusRetouch(scenarios);
} catch (error) {
  // A missing browser decoder is not a reason to block the actual image.
  console.warn('Contour focus unavailable:', error);
}

const query = new URLSearchParams(location.search);
const requestedScene = query.get('scene');
let sceneId = scenarios.has(requestedScene) ? requestedScene : scenarios.keys().next().value;
let engine = query.get('engine') === 'marzipano' ? 'marzipano' : 'pannellum';
let tiled = query.get('tiles') === '1';
let viewer;
let marzipano;
let marzipanoScenes = new Map();
const viewport = document.getElementById('viewport');
const sceneButtons = document.getElementById('scenes');
const mode = document.getElementById('mode');
const tiles = document.getElementById('tiles');
const status = document.getElementById('status');
const sceneCredit = document.getElementById('scene-credit');
tiles.hidden = Boolean(embedded);

function dispose() {
  viewer?.destroy();
  marzipano?.destroy();
  viewer = undefined;
  marzipano = undefined;
  marzipanoScenes.clear();
  viewport.replaceChildren();
}

const quality = scenarios.get('measured')?.quality;
setupReview(quality, () => {
  dispose();
  open(sceneId);
});

// A comparative layer switch is not a change of scene. Keep the same
// camera, including field of view, in both projection engines.
function readingDirection() {
  if (!quality) return;
  if (viewer?.isLoaded()) {
    return {yaw: viewer.getYaw(), pitch: viewer.getPitch(), hfov: viewer.getHfov()};
  }
  const current = marzipanoScenes.get(sceneId)?.view();
  if (!current) return;
  const degrees = 180 / Math.PI;
  const aspect = viewport.clientWidth / viewport.clientHeight;
  return {yaw: current.yaw() * degrees, pitch: -current.pitch() * degrees,
    hfov: 2 * Math.atan(Math.tan(current.fov() / 2) * aspect) * degrees};
}

function openPannellum(id, direction) {
  dispose();
  const item = scenarios.get(id);
  const start = direction ?? item.startView ?? {};
  const config = {autoLoad: true, compass: false, mouseZoom: true,
    yaw: start.yaw ?? 0, pitch: start.pitch ?? 0, hfov: start.hfov ?? 90};
  if (item.horizon) {
    config.horizonPitch = item.horizon.pitch;
    config.horizonRoll = item.horizon.roll;
  }
  if (tiled && item.tiles) {
    const {basePath, levels, size, tileSize} = item.tiles;
    Object.assign(config, { type: 'multires', multiRes: {
      basePath, path: '/%l/%s%y_%x', extension: 'jpg',
      tileResolution: tileSize, maxLevel: levels, cubeResolution: size,
    }});
  } else {
    Object.assign(config, {type: 'equirectangular', panorama: item.image});
  }
  viewer = window.pannellum.viewer(viewport, config);
  viewer.on('load', () => { status.textContent = ''; });
  viewer.on('error', message => { status.textContent = String(message); });
}

function openMarzipano(id, direction) {
  const M = window.Marzipano;
  if (!marzipano) {
    dispose();
    marzipano = new M.Viewer(viewport);
    viewport.tabIndex = 0;
  }
  let scene = marzipanoScenes.get(id);
  if (!scene) {
    const item = scenarios.get(id);
    const tile = tiled && item.tiles;
    const source = tile
      ? new M.ImageUrlSource(index => ({url: `${tile.basePath}/${index.z + 1}/${index.face}${index.y}_${index.x}.jpg`}))
      : M.ImageUrlSource.fromString(item.image);
    const geometry = tile
      ? new M.CubeGeometry(Array.from({length: tile.levels}, (_, level) => ({
          tileSize: tile.tileSize, size: tile.tileSize * 2 ** level,
        })))
      : new M.EquirectGeometry([{width: item.width}]);
    // The usual resolution limiter can reset a 73° view to 115° on a
    // small inspection PNG. Match Pannellum's angular limits on layers.
    const limiter = quality ? M.util.compose(
      M.RectilinearView.limit.hfov(50 * Math.PI / 180, 120 * Math.PI / 180),
      M.RectilinearView.limit.pitch(-Math.PI / 2, Math.PI / 2),
    ) : M.RectilinearView.limit.traditional(item.width / 2, 115 * Math.PI / 180);
    const radians = Math.PI / 180;
    const start = direction ?? item.startView ?? {};
    const aspect = viewport.clientWidth / viewport.clientHeight;
    const fov = start.hfov != null && aspect > 0
      ? 2 * Math.atan(Math.tan(start.hfov * radians / 2) / aspect)
      : 75 * radians;
    const view = leveledView(M.RectilinearView, {
      yaw: (start.yaw ?? 0) * radians, pitch: (start.pitch ?? 0) * radians * (quality ? -1 : 1), fov,
    }, limiter, item.horizon);
    scene = marzipano.createScene({ source, geometry, view, pinFirstLevel: true });
    marzipanoScenes.set(id, scene);
  }
  if (direction) {
    const aspect = viewport.clientWidth / viewport.clientHeight;
    const rad = Math.PI / 180;
    scene.view().setParameters({yaw: direction.yaw * rad, pitch: -direction.pitch * rad,
      fov: 2 * Math.atan(Math.tan(direction.hfov * rad / 2) / aspect)});
  }
  scene.switchTo({transitionDuration: 0});
  status.textContent = '';
}

function open(id, direction = readingDirection()) {
  sceneId = id;
  status.textContent = 'Загрузка панорамы…';
  if (engine === 'pannellum') openPannellum(id, direction);
  else openMarzipano(id, direction);
  for (const button of Array.from(sceneButtons.children)) {
    const active = button.dataset.scene === id;
    if (!quality) {
      button.setAttribute('aria-pressed', String(active));
      continue;
    }
    let control = button;
    if ((button.localName === 'md-filled-tonal-button') !== active) {
      const focused = document.activeElement === button;
      control = sceneButton(button.dataset.scene, active);
      button.replaceWith(control);
      if (focused) control.focus({preventScroll: true});
    }
    control.setAttribute('aria-pressed', String(active));
    if (active) control.scrollIntoView({block: 'nearest', inline: 'nearest'});
  }
  const other = engine === 'pannellum' ? 'Marzipano' : 'Pannellum';
  mode.textContent = quality ? other : 'Открыть в ' + other;
  mode.setAttribute('aria-label', 'Открыть в ' + other);
  tiles.disabled = !scenarios.get(id).tiles;
  tiles.textContent = tiled && !tiles.disabled ? 'Один PNG' : 'Тайлы';
  const params = new URLSearchParams({scene: id, engine});
  if (tiled) params.set('tiles', '1');
  if (location.protocol !== 'file:') history.replaceState(null, '', '?' + params);
  if (sceneCredit) sceneCredit.textContent = scenarios.get(id).credit ?? '';
}

function sceneButton(id, active) {
  const control = document.createElement(active ? 'md-filled-tonal-button' : 'md-outlined-button');
  control.dataset.scene = id;
  control.textContent = scenarios.get(id).label;
  control.addEventListener('click', () => open(id));
  return control;
}

for (const id of scenarios.keys()) sceneButtons.append(sceneButton(id, quality && id === sceneId));
mode.addEventListener('click', () => {
  const direction = readingDirection();
  dispose();
  engine = engine === 'pannellum' ? 'marzipano' : 'pannellum';
  open(sceneId, direction);
});
tiles.addEventListener('click', () => {
  dispose();
  tiled = !tiled;
  open(sceneId);
});

function turn(deltaYaw, deltaPitch, factor = 1) {
  if (engine === 'pannellum' && viewer?.isLoaded()) {
    viewer.setYaw(viewer.getYaw() + deltaYaw, false);
    viewer.setPitch(Math.max(-90, Math.min(90, viewer.getPitch() + deltaPitch)), false);
    viewer.setHfov(viewer.getHfov() * factor, false);
  } else if (marzipanoScenes.has(sceneId)) {
    const view = marzipanoScenes.get(sceneId).view();
    const radians = Math.PI / 180;
    view.setParameters({
      yaw: view.yaw() + deltaYaw * radians,
      pitch: Math.max(-Math.PI / 2, Math.min(Math.PI / 2, view.pitch() + deltaPitch * radians)),
      fov: view.fov() * factor,
    });
  }
}

window.addEventListener('keydown', event => {
  if (event.defaultPrevented || (event.target !== document.body && event.target !== viewport)) return;
  const steps = {ArrowLeft: [-8, 0], ArrowRight: [8, 0], ArrowUp: [0, 8],
    ArrowDown: [0, -8], '+': [0, 0, 0.85], '-': [0, 0, 1.18]};
  if (Object.hasOwn(steps, event.key)) {
    event.preventDefault();
    turn(...steps[event.key]);
  }
});
open(sceneId);

// Expose the real viewers to the local browser acceptance test.
window.panoramaBrowserState = () => ({
  engine, scene: sceneId, tiled, pannellum: viewer,
  marzipano: marzipanoScenes.get(sceneId), marzipanoRenderer: marzipano,
});
