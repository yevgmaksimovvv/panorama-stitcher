import {leveledView} from "./leveled-view.js";

import '@material/web/button/filled-button.js';
import '@material/web/button/outlined-button.js';

const embedded = document.getElementById('panorama-scenes');
const configuration = embedded ? JSON.parse(embedded.textContent) : await fetch('./scenes.json').then(response => {
  if (!response.ok) throw Error('Не удалось загрузить список панорам');
  return response.json();
});
const scenarios = new Map(Object.entries(configuration));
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

function openPannellum(id) {
  dispose();
  const item = scenarios.get(id);
  const start = item.startView ?? {};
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
  // Multires initialization can fire 'load' before viewer() returns.
  if (config.type === 'multires' && viewer.isLoaded()) status.textContent = '';
}

function openMarzipano(id) {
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
    const limiter = M.RectilinearView.limit.traditional(item.width / 2, 115 * Math.PI / 180);
    const radians = Math.PI / 180;
    const start = item.startView ?? {};
    const aspect = viewport.clientWidth / viewport.clientHeight;
    const fov = start.hfov != null && aspect > 0
      ? 2 * Math.atan(Math.tan(start.hfov * radians / 2) / aspect)
      : 75 * radians;
    const view = leveledView(M.RectilinearView, {
      yaw: (start.yaw ?? 0) * radians, pitch: (start.pitch ?? 0) * radians, fov,
    }, limiter, item.horizon);
    scene = marzipano.createScene({ source, geometry, view, pinFirstLevel: true });
    marzipanoScenes.set(id, scene);
  }
  scene.switchTo({transitionDuration: 0});
  status.textContent = '';
}

function open(id) {
  sceneId = id;
  status.textContent = 'Загрузка панорамы…';
  if (engine === 'pannellum') openPannellum(id);
  else openMarzipano(id);
  for (const button of sceneButtons.children) {
    button.setAttribute('aria-pressed', String(button.dataset.scene === id));
  }
  mode.textContent = engine === 'pannellum' ? 'Открыть в Marzipano' : 'Открыть в Pannellum';
  tiles.disabled = !scenarios.get(id).tiles;
  tiles.textContent = tiled && !tiles.disabled ? 'Один PNG' : 'Тайлы';
  const params = new URLSearchParams({scene: id, engine});
  if (tiled) params.set('tiles', '1');
  if (location.protocol !== 'file:') history.replaceState(null, '', '?' + params);
  if (sceneCredit) sceneCredit.textContent = scenarios.get(id).credit ?? '';
}

for (const [id, item] of scenarios) {
  const button = document.createElement('md-outlined-button');
  button.dataset.scene = id;
  button.textContent = item.label;
  button.addEventListener('click', () => open(id));
  sceneButtons.append(button);
}
mode.addEventListener('click', () => {
  dispose();
  engine = engine === 'pannellum' ? 'marzipano' : 'pannellum';
  open(sceneId);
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
