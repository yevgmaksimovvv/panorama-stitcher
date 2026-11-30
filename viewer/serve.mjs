import {createServer} from 'node:http';
import {createReadStream} from 'node:fs';
import {open, readFile, stat} from 'node:fs/promises';
import {basename, dirname, extname, join, resolve} from 'node:path';
import {fileURLToPath} from 'node:url';

const [manifest, ...args] = process.argv.slice(2);
const resultMode = manifest === '--result';
const port = (resultMode ? args[1] : args[0]) || '48761';
if (!manifest || (resultMode && !args[0])) {
  throw Error('Usage: node serve.mjs MANIFEST.json [PORT] | --result STITCH_OUTPUT [PORT]');
}
const directory = resultMode ? resolve(args[0]) : dirname(resolve(manifest));

async function readPipelineResult(root) {
  const result = basename(root) === 'result' ? root : join(root, 'result');
  let name = 'panorama';
  try {
    const lines = (await readFile(join(result, 'spherical-view.txt'), 'utf8')).trim().split('\n');
    if (!/^panorama-spherical-view-v[12]$/.test(lines[0])) throw Error('Invalid spherical view metadata');
    name = lines[1].split(' ')[0];
    if (!/^[a-z][a-z0-9-]+$/.test(name)) throw Error('Invalid spherical view raster name');
  } catch (error) {
    if (error.code !== 'ENOENT') throw error;
  }
  const image = join(result, name + '.png');
  const file = await open(image, 'r');
  const header = Buffer.alloc(24);
  try {
    const {bytesRead} = await file.read(header);
    if (bytesRead !== header.length || header.subarray(12, 16).toString() !== 'IHDR') {
      throw Error('Invalid PNG export');
    }
  } finally {
    await file.close();
  }
  const width = header.readUInt32BE(16), height = header.readUInt32BE(20);
  if (width !== 2 * height || height < 2) throw Error('Expected a 2:1 spherical PNG export');
  let horizon;
  try {
    const report = JSON.parse(await readFile(join(result, 'export-report.json'), 'utf8'));
    if (report.image !== name + '.png') throw Error('Export report does not identify the selected PNG');
    horizon = report.horizon;
  } catch (error) {
    if (error.code !== 'ENOENT') throw error;
  }
  return {panorama: {label: 'Панорама', width, image, horizon}};
}
const assets = resultMode ? await readPipelineResult(directory) : JSON.parse(await readFile(manifest, 'utf8'));
const webRoot = join(dirname(fileURLToPath(import.meta.url)), 'dist');
const contentTypes = {'.html': 'text/html; charset=utf-8', '.js': 'text/javascript',
  '.css': 'text/css', '.png': 'image/png', '.jpg': 'image/jpeg', '.json': 'application/json'};
for (const id of Object.keys(assets)) {
  if (!/^[a-z0-9-]+$/.test(id)) throw Error('Invalid scene id: ' + id);
}
function horizonConfiguration(horizon) {
  if (horizon === undefined) return {};
  if (horizon.status === 'unverified' && horizon.pitch === undefined && horizon.roll === undefined) return {};
  if (!Number.isFinite(horizon.pitch) || Math.abs(horizon.pitch) > 180 ||
      !Number.isFinite(horizon.roll) || Math.abs(horizon.roll) > 90) {
    throw Error('Invalid panorama orientation');
  }
  return {horizon: {pitch: horizon.pitch, roll: horizon.roll}};
}
const publicAssets = Object.fromEntries(Object.entries(assets).map(([id, item]) => [id, {
  label: item.label, width: item.width, image: '/sphere/' + id + '.png',
  ...horizonConfiguration(item.horizon),
  ...(item.startView && {startView: item.startView}),
  ...(item.tiles && {tiles: {basePath: '/tiles/' + id, levels: item.tiles.levels,
    size: item.tiles.size, tileSize: item.tiles.tileSize}}),
}]));

function findFile(path) {
  if (path === '/') return join(webRoot, 'index.html');
  const sphere = /^\/sphere\/([a-z0-9-]+)\.png$/.exec(path);
  if (sphere && Object.hasOwn(assets, sphere[1])) return resolve(directory, assets[sphere[1]].image);
  const tile = /^\/tiles\/([a-z0-9-]+)\/(\d+)\/([fbudlr]\d+_\d+\.jpg)$/.exec(path);
  if (tile && Object.hasOwn(assets, tile[1]) && assets[tile[1]].tiles) {
    return resolve(directory, assets[tile[1]].tiles.directory, tile[2], tile[3]);
  }
  if (/^\/[a-z0-9.-]+$/.test(path) && path !== '/..' && path !== '/.') return join(webRoot, basename(path));
  return undefined;
}

const server = createServer(async (request, response) => {
  if (request.method !== 'GET' && request.method !== 'HEAD') {
    response.writeHead(405, {Allow: 'GET, HEAD'}).end();
    return;
  }
  const path = new URL(request.url, 'http://localhost').pathname;
  if (path === '/scenes.json') {
    response.writeHead(200, {'Content-Type': 'application/json', 'Cache-Control': 'no-cache'});
    response.end(request.method === 'HEAD' ? undefined : JSON.stringify(publicAssets));
    return;
  }
  try {
    const file = findFile(path);
    if (!file) throw Error();
    const info = await stat(file);
    if (!info.isFile()) throw Error();
    response.writeHead(200, {'Content-Type': contentTypes[extname(file)] || 'application/octet-stream',
      'Content-Length': info.size, 'Cache-Control': 'no-cache'});
    if (request.method === 'HEAD') response.end();
    else createReadStream(file).on('error', () => response.destroy()).pipe(response);
  } catch {
    response.writeHead(404).end();
  }
});
server.listen(Number(port), '127.0.0.1', () => console.log(server.address()));
