import assert from 'node:assert/strict';
import {mkdir, writeFile} from 'node:fs/promises';
import {chromium} from 'playwright';

const url = process.argv[2] || 'http://127.0.0.1:48761';
const out = process.argv[3];
if (!out) throw Error('Usage: node browser-check.mjs URL OUTPUT');
await mkdir(out, {recursive: true});
const browser = await chromium.launch({
  executablePath: process.env.PANORAMA_BROWSER,
  headless: true,
  args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader'],
});
const observations = {browser: browser.version(), failures: [], assets: []};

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
  const v = marzipano.view(), degrees = 180 / Math.PI;
  return {yaw: v.yaw() * degrees, pitch: v.pitch() * degrees, fov: v.fov() * degrees};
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
      marzipano.view().setParameters({yaw: yaw * rad, pitch: pitch * rad, fov: fov * rad});
    }
  }, {engine, yaw, pitch, fov});
}

function record(page, scenario) {
  page.on('pageerror', error => observations.failures.push({scenario, error: String(error)}));
  page.on('response', response => {
    const path = new URL(response.url()).pathname;
    if (path.startsWith('/sphere/') || path.startsWith('/tiles/')) {
      observations.assets.push({scenario, path, code: response.status()});
    }
  });
}

async function exercise(engine) {
  const page = await browser.newPage({viewport: {width: 1152, height: 744}});
  record(page, engine);
  await page.goto(url + '/?scene=passage&engine=' + engine);
  await waitForViewer(page, engine);
  await page.waitForFunction(() => document.querySelectorAll('#viewport canvas').length > 0);
  await page.waitForTimeout(700);
  const screenshot = name => page.screenshot({path: out + '/' + engine + '-' + name + '.png'});
  await screenshot('passage');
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
  assert(zoomed.fov < dragged.fov - 4, engine + ': wheel zoom');
  await setPosition(page, engine, 178, 0, 70);
  const nearMeridian = await state(page, engine);
  await page.mouse.move(620, 390);
  await page.mouse.down();
  await page.mouse.move(530, 390, {steps: 7});
  await page.mouse.up();
  await page.waitForTimeout(300);
  const crossed = await state(page, engine);
  assert(crossed.yaw < -150 || crossed.yaw > 180, engine + ': crosses +180°');
  assert(angularDistance(nearMeridian.yaw, crossed.yaw) < 55, engine + ': continuous motion');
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

  if (engine === 'marzipano') {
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
  await touchPage.goto(url + '/?scene=passage&engine=' + engine);
  await waitForViewer(touchPage, engine);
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
  const requests = () => observations.assets.filter(a => a.scenario === scenario && a.code === 200);
  await page.waitForTimeout(1000);
  const initial = requests();
  await setPosition(page, engine, 5, -6, 25);
  await page.waitForTimeout(1200);
  const full = requests();
  assert(full.some(a => a.path.includes('/tiles/passage/3/')), engine + ': no full-resolution tile was loaded');
  assert(full.every(a => !a.path.startsWith('/sphere/')), engine + ': unexpectedly requested the full PNG in tiles mode');
  const count = entries => Object.fromEntries([1, 2, 3].map(level => [level,
    new Set(entries.filter(item => item.path.includes('/tiles/passage/' + level + '/')).map(item => item.path)).size,
  ]));
  observations[scenario] = {initial: count(initial), afterZoom: count(full)};
  await page.screenshot({path: out + '/' + scenario + '.png'});
  await page.close();
}

try {
  for (const engine of ['pannellum', 'marzipano']) {
    try {
      await exercise(engine);
      await exerciseTiles(engine);
    } catch (error) {
      observations.failures.push({engine, error: String(error)});
    }
  }
  assert(observations.assets.some(a => a.scenario === 'marzipano' && a.path === '/sphere/stowe.png' && a.code === 200));
  assert(observations.assets.some(a => a.scenario === 'pannellum' && a.path === '/sphere/passage.png' && a.code === 200));
  assert(observations.assets.some(a => a.scenario === 'marzipano' && a.path === '/sphere/passage.png' && a.code === 200));
  assert.deepEqual(observations.failures, []);
} finally {
  await writeFile(out + '/browser.json', JSON.stringify(observations, null, 2) + '\n');
  await browser.close();
}
