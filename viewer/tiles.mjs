import {spawnSync} from 'node:child_process';
import {mkdtemp, mkdir, open, rm, writeFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join, resolve} from 'node:path';

const [view, destination, nona, tiler] = process.argv.slice(2);
if (!tiler) {
  throw Error('Usage: node tiles.mjs SPHERE.png NEW_DIRECTORY /path/to/nona /path/to/panorama_cube_tiles');
}
const sphere = resolve(view);
const output = resolve(destination);
if (/["\r\n]/.test(sphere)) throw Error('The PTO format cannot represent this PNG filename');
const png = await open(sphere, 'r');
const header = Buffer.alloc(24);
try {
  const {bytesRead} = await png.read(header);
  if (bytesRead !== 24 || header.subarray(12, 16).toString() !== 'IHDR') throw Error('Invalid sphere PNG');
} finally {
  await png.close();
}
const width = header.readUInt32BE(16), height = header.readUInt32BE(20);
if (width !== 2 * height || height < 2) throw Error('Expected a 2:1 equirectangular PNG');

const source = 'i a0 b0 c0 d0 e0 f4 h' + height + ' w' + width + ' n"' + sphere + '" r0 v360';
const faces = ['p0 y0', 'p0 y180', 'p-90 y0', 'p90 y0', 'p0 y90', 'p0 y-90'];
// Matches the cube axes used by Pannellum's multires exporter.
const pto = ['p E0 R0 f0 h2048 w2048 n"TIFF_m" u0 v90', 'm g1 i0 m2 p0.00784314',
  ...faces.map(orientation => source + ' ' + orientation), 'v', '*', ''].join('\n');
await mkdir(output);
const temporary = await mkdtemp(join(tmpdir(), 'panorama-cube-'));
const project = join(output, 'cubic.pto');
function run(executable, args, options = {}) {
  const process = spawnSync(resolve(executable), args, {stdio: "inherit", ...options});
  if (process.error) throw process.error;
  if (process.status !== 0) throw Error(executable + ' failed with code ' + process.status);
}
try {
  await writeFile(project, pto, {flag: 'wx'});
  run(nona, ["-d", "-o", join(temporary, "face"), project], {env: {...process.env, OMP_NUM_THREADS: "1"}});
  run(tiler, [temporary, output]);
} finally {
  await rm(temporary, {recursive: true, force: true});
}
