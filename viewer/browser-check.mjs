import assert from 'node:assert/strict';
import {mkdir, readFile, writeFile} from 'node:fs/promises';
import {chromium} from 'playwright';

const url = process.argv[2] || 'http://127.0.0.1:48761';
const out = process.argv[3];
if (!out) throw Error('Usage: node browser-check.mjs URL OUTPUT [--result SELECTED.png]');
const result = process.argv[4] === '--result';
const expected = result ? await readFile(process.argv[5]) : undefined;
const scene = result ? 'panorama' : 'passage';
await mkdir(out, {recursive: true});
const browser = await chromium.launch({
  executablePath: process.env.PANORAMA_BROWSER,
  headless: true,
  args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader'],
}).catch(error => {
  if (result && !process.env.PANORAMA_BROWSER && error.message.includes("Executable doesn't exist")) {
    console.log('SKIP spherical_smoke: install Chromium for Playwright or set PANORAMA_BROWSER');
    process.exit(0);
  }
  throw error;
});
const observations = {browser: browser.version(), failures: [], requests: [], assets: [], failedRequests: []};

const waitForViewer = (page, engine) => page.waitForFunction(engine => {
  const state = window.panoramaBrowserState?.();
  return state?.engine === engine && (engine === 'pannellum'
    ? state.pannellum?.isLoaded()
    : state.marzipano?.visible());
}, engine);
const state = (page, engine) => page.evaluate(engine => {
  const {pannellum, marzipano} = window.panoramaBrowserState();
  if (engine === 'pannellum') {
    return {yaw: pannellum.getYaw(), pitch: pannellum.getPitch(), fov: pannellum.getHfov()};
  }
  // In Marzipano's camera coordinates positive pitch points at the down face.
  const v = marzipano.view(), degrees = 180 / Math.PI;
  return {yaw: v.yaw() * degrees, pitch: -v.pitch() * degrees, fov: v.fov() * degrees};
}, engine);
const angularDistance = (first, second) => Math.abs(((second - first + 540) % 360) - 180);

async function setPosition(page, engine, yaw, pitch, fov) {
  await page.evaluate(({engine, yaw, pitch, fov}) => {
    const {pannellum, marzipano} = window.panoramaBrowserState();
    if (engine === 'pannellum') {
      pannellum.setYaw(yaw, false);
      pannellum.setPitch(pitch, false);
      pannellum.setHfov(fov, false);
    } else {
      const rad = Math.PI / 180;
      marzipano.view().setParameters({yaw: yaw * rad, pitch: -pitch * rad, fov: fov * rad});
    }
  }, {engine, yaw, pitch, fov});
}

function record(page, scenario) {
  // A retried or cancelled tile can share its URL with a successful request.
  const tracked = new Map();
  page.on('pageerror', error => observations.failures.push({scenario, error: String(error)}));
  page.on('request', request => {
    const path = new URL(request.url()).pathname;
    if (!path.startsWith('/sphere/') && !path.startsWith('/tiles/')) return;
    const entry = {requestId: observations.requests.length + 1, scenario, path};
    tracked.set(request, entry);
    observations.requests.push(entry);
    if (scenario.endsWith('-tiles') && path.startsWith('/sphere/')) {
      observations.failures.push({scenario, unexpectedPNG: path});
    }
  });
  page.on('response', response => {
    const entry = tracked.get(response.request());
    if (entry) observations.assets.push({...entry, code: response.status()});
  });
  page.on('requestfailed', request => {
    const entry = tracked.get(request);
    if (!entry) return;
    const error = request.failure()?.errorText;
    const cancelled = error === 'net::ERR_ABORTED';
    const failure = {...entry, error, cancelled};
    observations.failedRequests.push(failure);
    // View changes may cancel a tile. A cancelled request never satisfies a required view.
    if (!cancelled || !entry.path.startsWith('/tiles/')) observations.failures.push(failure);
  });
}

async function crossMeridian(page, engine, fov = 70) {
  await setPosition(page, engine, 178, 0, fov);
  const nearMeridian = await state(page, engine);
  await page.mouse.move(620, 390);
  await page.mouse.down();
  await page.mouse.move(530, 390, {steps: 7});
  await page.mouse.up();
  await page.waitForTimeout(300);
  const crossed = await state(page, engine);
  assert(crossed.yaw < -150 || crossed.yaw > 180, engine + ': crosses +180°');
  assert(angularDistance(nearMeridian.yaw, crossed.yaw) < 55, engine + ': continuous motion');
  return {nearMeridian, crossed};
}

async function openScene(page, engine) {
  const target = result && engine === 'pannellum' ? url + '/' : url + '/?scene=' + scene + '&engine=' + engine;
  if (result) {
    const [response] = await Promise.all([
      page.waitForResponse(url + '/sphere/panorama.png'), page.goto(target),
    ]);
    assert.equal(response.status(), 200);
    assert(expected.equals(await response.body()), engine + ': browser received a different PNG');
    assert(await page.evaluate(() => document.getElementById('tiles').disabled), engine + ': undeclared tiles enabled');
  } else {
    await page.goto(target);
  }
  await waitForViewer(page, engine);
}

async function exercise(engine) {
  // A 1024px result needs a smaller viewport for Marzipano to permit wheel zoom.
  const viewport = result ? {width: 690, height: 470} : {width: 1152, height: 744};
  const page = await browser.newPage({viewport});
  record(page, engine);
  await openScene(page, engine);
  await page.waitForFunction(() => document.querySelectorAll('#viewport canvas').length > 0);
  await page.waitForTimeout(700);
  const screenshot = name => page.screenshot({path: out + '/' + engine + '-' + name + '.png'});
  await screenshot(scene);
  if (result && engine === 'marzipano') await setPosition(page, engine, 0, 0, 100);
  const start = await state(page, engine);
  await page.mouse.move(600, 390);
  await page.mouse.down();
  await page.mouse.move(450, 452, {steps: 9});
  await page.mouse.up();
  await page.waitForTimeout(250);
  const dragged = await state(page, engine);
  assert(angularDistance(start.yaw, dragged.yaw) > 5, engine + ': drag must change yaw');
  assert(Math.abs(dragged.pitch - start.pitch) > 3, engine + ': drag must change pitch');
  await page.mouse.wheel(0, -540);
  await page.waitForTimeout(450);
  const zoomed = await state(page, engine);
  assert(zoomed.fov < dragged.fov - 4, engine + ': wheel zoom ' + dragged.fov + ' → ' + zoomed.fov);
  const {nearMeridian, crossed} = await crossMeridian(page, engine);
  await screenshot('meridian');
  await setPosition(page, engine, 0, 90, 60);
  await page.waitForTimeout(350);
  const zenith = await state(page, engine);
  assert(zenith.pitch >= 82, engine + ': zenith accessible');
  await screenshot('zenith');
  await setPosition(page, engine, 0, -90, 60);
  await page.waitForTimeout(350);
  const nadir = await state(page, engine);
  assert(nadir.pitch <= -82, engine + ': nadir accessible');
  await screenshot('nadir');

  if (!result && engine === 'marzipano') {
    const tag = 'same-ref';
    await page.evaluate(tag => { window.panoramaBrowserState().marzipanoRenderer.verifiedTag = tag; }, tag);
    await page.locator('[data-scene=stowe]').click();
    await page.waitForFunction(tag => {
      const next = window.panoramaBrowserState();
      return next.scene === 'stowe' && next.marzipano.visible() && next.marzipanoRenderer.verifiedTag === tag;
    }, tag);
    await page.waitForTimeout(700);
    await screenshot('tour-stowe');
    await page.locator('[data-scene=passage]').click();
    await page.waitForFunction(() => window.panoramaBrowserState().scene === 'passage');
    observations.tour = ['passage', 'stowe', 'passage'];
  }
  observations[engine] = {start, dragged, zoomed, nearMeridian, crossed, zenith, nadir};
  await page.close();

  const touchPage = await browser.newPage({
    viewport: {width: 430, height: 840}, isMobile: true, deviceScaleFactor: 1, hasTouch: true,
  });
  record(touchPage, engine + '-touch');
  await openScene(touchPage, engine);
  const before = await state(touchPage, engine);
  const cdp = await touchPage.context().newCDPSession(touchPage);
  const point = (x, y) => ({x, y, id: 0});
  await cdp.send('Input.dispatchTouchEvent', {type: 'touchStart', touchPoints: [point(275, 450)]});
  for (let i = 1; i <= 8; i++) {
    await cdp.send('Input.dispatchTouchEvent', {type: 'touchMove', touchPoints: [point(275 - 14 * i, 450 + 7 * i)]});
  }
  await cdp.send('Input.dispatchTouchEvent', {type: 'touchEnd', touchPoints: []});
  await touchPage.waitForTimeout(350);
  const after = await state(touchPage, engine);
  observations[engine].touch = {before, after};
  assert(angularDistance(before.yaw, after.yaw) > 5, engine + ': touch drag');
  await touchPage.screenshot({path: out + '/' + engine + '-touch.png'});
  await touchPage.close();
}

async function exerciseTiles(engine) {
  const page = await browser.newPage({viewport: {width: 990, height: 650}});
  const scenario = engine + '-tiles';
  record(page, scenario);
  await page.goto(url + '/?scene=passage&tiles=1&engine=' + engine);
  await waitForViewer(page, engine);
  const assets = () => observations.assets.filter(a => a.scenario === scenario);
  const loaded = () => assets().filter(a => a.code === 200 &&
    !observations.failedRequests.some(f => f.requestId === a.requestId));
  const counts = () => Object.fromEntries([1, 2, 3].map(level => [level, new Set(loaded()
    .filter(a => a.path.startsWith('/tiles/passage/' + level + '/'))
    .map(a => a.path)).size]));
  const checks = {};
  observations[scenario] = checks;
  async function capture(name, face) {
    // Adjacent faces may have been prefetched. Require all four central tiles.
    const paths = ['1_1', '1_2', '2_1', '2_2'].map(index => '/tiles/passage/3/' + face + index + '.jpg');
    await page.waitForFunction(paths => paths.every(path =>
      performance.getEntriesByName(location.origin + path).length > 0), paths);
    for (const path of paths) {
      assert(loaded().some(a => a.path === path), scenario + ': missing ' + path);
    }
    await page.waitForTimeout(350);
    checks[name] = {view: await state(page, engine), paths};
    const suffix = name === 'zoom' ? '' : '-' + name;
    await page.screenshot({path: out + '/' + scenario + suffix + '.png'});
  }

  await page.waitForFunction(() => performance.getEntriesByType('resource').some(entry =>
    new URL(entry.name).pathname.startsWith('/tiles/passage/2/')));
  assert.equal(await page.locator('#status').textContent(), '', scenario + ': loading message still visible');
  checks.initial = counts();
  checks.start = await state(page, engine);
  await setPosition(page, engine, 5, -6, 25);
  await capture('zoom', 'f');
  assert(checks.zoom.view.fov < checks.start.fov - 4, scenario + ': zoom');
  checks.afterZoom = counts();
  checks.wrap = await crossMeridian(page, engine, 40);
  await capture('meridian', 'b');
  for (const [name, face, yaw, pitch] of [
    ['zenith', 'u', 0, 90], ['nadir', 'd', 0, -90], ['right', 'r', 90, 0], ['left', 'l', -90, 0],
  ]) {
    await setPosition(page, engine, yaw, pitch, 40);
    await capture(name, face);
    const view = checks[name].view;
    assert(Math.abs(view.pitch - pitch) <= 8, scenario + ': pitch at ' + name);
    if (!pitch) assert(angularDistance(view.yaw, yaw) < 1, scenario + ': yaw at ' + name);
  }
  checks.total = counts();
  assert(Object.values(checks.total).every(count => count > 0), scenario + ': missing tile level');
  assert(assets().every(a => a.code === 200), scenario + ': tile request failed');
  await page.close();
}

try {
  for (const engine of ['pannellum', 'marzipano']) {
    try {
      await exercise(engine);
      if (!result) await exerciseTiles(engine);
    } catch (error) {
      observations.failures.push({engine, error: String(error)});
    }
  }
  if (result) {
    observations.tiles = observations.requests.filter(a => a.path.startsWith('/tiles/'));
    assert.deepEqual(observations.tiles, [], 'The result declares no tiles');
    assert(observations.requests.every(a => a.path === '/sphere/panorama.png'));
  } else {
    assert(observations.assets.some(a => a.scenario === 'marzipano' && a.path === '/sphere/stowe.png' && a.code === 200));
    assert(observations.assets.some(a => a.scenario === 'pannellum' && a.path === '/sphere/passage.png' && a.code === 200));
    assert(observations.assets.some(a => a.scenario === 'marzipano' && a.path === '/sphere/passage.png' && a.code === 200));
  }
  assert.deepEqual(observations.failures, []);
} finally {
  await writeFile(out + '/browser.json', JSON.stringify(observations, null, 2) + '\n');
  await browser.close();
}
