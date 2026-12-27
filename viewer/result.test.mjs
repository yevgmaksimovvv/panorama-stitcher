import assert from 'node:assert/strict';
import {spawn, spawnSync} from 'node:child_process';
import {mkdir, mkdtemp, rm, symlink, writeFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import test from 'node:test';
import {fileURLToPath} from 'node:url';
import {PNG} from 'pngjs';

const server = fileURLToPath(new URL('./serve.mjs', import.meta.url));
const view = process.env.PANORAMA_VIEW;
const raster = (rgba, width = 8, height = 4) => PNG.sync.write({
  width, height, data: Buffer.from(Array.from({length: width * height}, (_, i) => rgba(i)).flat()),
});
const image = raster(i => [i, 40, 95, 255]);
const mask = raster(i => i ? [0, 0, 0, 255] : [1, 1, 1, 255]);
const blend = raster(i => i ? [2, 2, 2, 255] : [0, 0, 0, 255]);
const transitionFile = 'observed-transition-mask.png';
const manifestFile = 'spherical-view.txt';

function binding(data) {
  if (!data) return '0 0';
  const hash = data.reduce((h, b) => ((h ^ BigInt(b)) * 0x100000001b3n) & 0xffffffffffffffffn,
    0xcbf29ce484222325n);
  return data.length + ' ' + hash;
}

async function fixture(t, {name = 'panorama', png = image, inferred, transition, version = transition ? 2 : 1,
    edit = text => text} = {}) {
  const root = await mkdtemp(join(tmpdir(), 'spherical-result-'));
  t.after(() => rm(root, {recursive: true, force: true}));
  const result = join(root, 'result');
  const put = (file, data) => writeFile(join(result, file), data);
  await mkdir(result);
  await put(name + '.png', png);
  if (inferred) await put(name + '-inferred.png', inferred);
  if (transition) await put(transitionFile, transition);
  const fields = [name, binding(png), binding(inferred)];
  if (version === 2) fields.push(binding(transition));
  await put(manifestFile, edit('panorama-spherical-view-v' + version + '\n' + fields.join(' ') + '\n'));
  return {root, result, put, name};
}

// An optional real panorama_view supplies a second verdict for each manifest.
let serial = 0;
function cli(root, accepted) {
  if (!view) return;
  const run = spawnSync(view, ['--result', root, join(root, 'view-' + serial++), '0', '0', '90', '16', '8'],
    {encoding: 'utf8'});
  if (run.error) throw run.error;
  assert.equal(run.status, accepted ? 0 : 1, run.stderr);
}

async function serve(args, inspect, error) {
  const child = spawn(process.execPath, [server, ...args, '0']);
  let stderr = '';
  child.stderr.on('data', data => { stderr += data; });
  const closed = new Promise((resolve, reject) => {
    child.once('error', reject);
    child.once('close', resolve);
  });
  const timer = setTimeout(() => child.kill(), 10000);
  try {
    let output = '';
    for await (const data of child.stdout) {
      output += data;
      const match = /port: (\d+)/.exec(output);
      if (!match) continue;
      assert(!error, 'Unexpectedly served invalid evidence');
      await inspect('http://127.0.0.1:' + match[1]);
      return;
    }
    assert(error, stderr || 'Server failed to start');
    assert.equal(await closed, 1, stderr);
    assert.match(stderr, error);
  } finally {
    clearTimeout(timer);
    child.kill();
    await closed;
  }
}

async function checkBytes(url, file, expected) {
  const head = await fetch(url + file, {method: 'HEAD'});
  assert.equal(head.status, 200);
  assert.equal(Number(head.headers.get('content-length')), expected.length);
  assert.equal((await head.arrayBuffer()).byteLength, 0);
  const response = await fetch(url + file);
  assert.equal(response.status, 200);
  assert.deepEqual(Buffer.from(await response.arrayBuffer()), expected);
}

for (const [name, version] of [['panorama', 1], ['floor-preview', 1], ['floor-preview-seam', 1],
    ['floor-preview-rim', 1], ['floor-preview-rim', 2], ['transition-preview', 2], ['floor-transition-preview', 2]]) {
  test('v' + version + ' ' + name + ' keeps the manifest snapshot after replacement', async t => {
    const {root, put} = await fixture(t, {name, inferred: name.startsWith('floor-') && mask,
      transition: version === 2 && blend});
    cli(root, true);
    await serve(['--result', root], async url => {
      const {panorama} = await (await fetch(url + '/scenes.json')).json();
      assert.equal(panorama.verification, 'panorama-spherical-view-v' + version);
      assert.equal(panorama.width, 8);
      await put(name + '.png', mask);
      cli(root, false);
      await checkBytes(url, panorama.image, image);
    });
    await serve(['--result', root], null, /Invalid byte count|differs from its manifest/);
  });
}

const oversized = Buffer.from(image);
oversized.writeUInt32BE(8002, 16);
oversized.writeUInt32BE(4001, 20);
const floor = {name: 'floor-preview', inferred: mask};
const both = {name: 'floor-transition-preview', inferred: mask, transition: blend};
for (const [title, options, error, mutate] of [
  ['unknown version', {version: 3}, /version/],
  ['unknown selection', {name: 'other'}, /selection/],
  ['trailing field', {edit: text => text.trim() + ' 0'}, /field count/],
  ['undeclared transition', {...both, version: 1}, /selection/],
  ['v2 without transition', {name: 'transition-preview', version: 2}, /declaration/],
  ['missing inference binding', {name: 'floor-preview'}, /declaration/],
  ['unexpected inference binding', {inferred: mask}, /declaration/],
  ['missing inferred PNG', floor, /ENOENT/, ({result}) => rm(join(result, 'floor-preview-inferred.png'))],
  ['missing transition PNG', both, /ENOENT/, ({result}) => rm(join(result, transitionFile))],
  ['oversized raster before decode', {png: oversized}, /dimensions/],
  ['oversized binding', {edit: s => s.replace(binding(image), '129048577 1')}, /declaration/],
  ['fingerprint overflow', {edit: s => s.replace(binding(image), image.length + ' 18446744073709551616')}, /overflow/],
  ['wrong inference fingerprint', {...floor, edit: s => s.replace(binding(mask), mask.length + ' 0')}, /differs from its manifest/],
  ['wrong byte count', {edit: s => s.replace('panorama ' + image.length, 'panorama 2')}, /byte count/],
  ['wrong fingerprint', {edit: s => s.replace(binding(image), image.length + ' 0')}, /differs from its manifest/],
  ['wrong transition fingerprint', {...both, edit: s => s.replace(binding(blend), blend.length + ' 0')}, /differs from its manifest/],
  ['wrong mask dimensions', {...floor, inferred: raster(() => [0, 0, 0, 255], 4, 2)}, /dimensions/],
  ['wrong sphere dimensions', {png: raster(() => [1, 1, 1, 255], 7)}, /dimensions/],
  ['truncated PNG', {png: image.subarray(0, -12)}, /Truncated/],
  ['colour mask', {...floor, inferred: image}, /grayscale/],
  ['transparent mask', {...both, transition: raster(() => [0, 0, 0, 128])}, /grayscale/],
  ['overlapping masks', {...both, transition: mask}, /Overlapping/],
  ['missing coverage', {...floor, png: raster(() => [0, 0, 0, 0])}, /uncovered/],
  ['invalid manifest size', {edit: text => text + ' '.repeat(1024)}, /byte count/],
  ['symlink', {}, /regular spherical asset/, async ({result, put}) => {
    await put('alias.png', image);
    await rm(join(result, 'panorama.png'));
    await symlink('alias.png', join(result, 'panorama.png'));
  }],
]) {
  test('reject ' + title, async t => {
    const data = await fixture(t, options);
    if (mutate) await mutate(data);
    cli(data.root, false);
    await serve(['--result', data.root], null, error);
  });
}

test('the optional orientation report must identify the selected image', async t => {
  const {root, put} = await fixture(t);
  await put('export-report.json', JSON.stringify({image: 'other.png'}));
  await serve(['--result', root], null, /Export report/);
  const horizon = {pitch: 5, roll: -2};
  await put('export-report.json', JSON.stringify({image: 'panorama.png', horizon}));
  await serve(['--result', root], async url => {
    assert.deepEqual((await (await fetch(url + '/scenes.json')).json()).panorama.horizon, horizon);
  });
});

test('legacy exports require an explicit unverified mode, never a manifest bypass', async t => {
  const {root, result} = await fixture(t);
  await serve(['--unverified-result', root], null, /Use --result/);
  await rm(join(result, manifestFile));
  cli(root, false);
  await serve(['--result', root], null, /Missing spherical-view.txt/);
  await serve(['--unverified-result', result], async url => {
    const {panorama} = await (await fetch(url + '/scenes.json')).json();
    assert.equal(panorama.verification, 'unverified');
    await checkBytes(url, panorama.image, image);
  });
});

test('ordinary gallery keeps its scene names and file routes', async t => {
  const {result, put} = await fixture(t);
  await put('scenes.json', JSON.stringify({test: {label: 'Test', width: 8, image: 'panorama.png'}}));
  await serve([join(result, 'scenes.json')], async url => {
    assert.deepEqual(await (await fetch(url + '/scenes.json')).json(),
      {test: {label: 'Test', width: 8, image: '/sphere/test.png'}});
    await checkBytes(url, '/sphere/test.png', image);
  });
});
