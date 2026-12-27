import {constants} from 'node:fs';
import {lstat, open, readFile} from 'node:fs/promises';
import {basename, join} from 'node:path';
import {PNG} from 'pngjs';

// Keep aligned with spherical_view_manifest.cpp and maximum_original_image_pixels.
const maxPixels = 32_000_000;
const maxBytes = 4 * maxPixels + 1024 * 1024;
const v1 = new Set(['panorama', 'floor-preview', 'floor-preview-seam', 'floor-preview-rim']);
const v2 = new Set(['transition-preview', 'floor-transition-preview', 'floor-preview-rim']);

function parseManifest(bytes) {
  if (bytes.some(value => value > 127)) throw Error('Expected ASCII spherical metadata');
  const [magic, name, ...values] = bytes.toString('latin1').trim().split(/\s+/);
  const transition = magic === 'panorama-spherical-view-v2';
  if (transition ? !v2.has(name) || values.length !== 6
      : magic !== 'panorama-spherical-view-v1' || !v1.has(name) || values.length !== 4) {
    throw Error('Invalid spherical view version, selection or field count');
  }
  const numbers = values.map(value => {
    if (!/^\d+$/.test(value)) throw Error('Invalid unsigned manifest field');
    const parsed = BigInt(value);
    if (parsed >= (1n << 64n)) throw Error('Unsigned manifest field overflow');
    return parsed;
  });
  const binding = (offset, required) => {
    const size = numbers[offset], hash = numbers[offset + 1];
    if (required ? !size || size > maxBytes : size || hash) throw Error('Invalid spherical asset declaration');
    return required ? {size: Number(size), hash} : undefined;
  };
  return {name, verification: magic, image: binding(0, true), inferred: binding(2, name.startsWith('floor-')),
    transition: transition ? binding(4, true) : undefined};
}

function fingerprint(bytes) {
  let hash = 14695981039346656037n;
  for (const byte of bytes) hash = BigInt.asUintN(64, (hash ^ BigInt(byte)) * 1099511628211n);
  return hash;
}

async function readAsset(path, limit, binding) {
  if (!(await lstat(path)).isFile()) throw Error('Expected a regular spherical asset: ' + basename(path));
  const file = await open(path, constants.O_RDONLY | constants.O_NOFOLLOW | constants.O_NONBLOCK);
  try {
    const info = await file.stat();
    if (!info.isFile() || !info.size || info.size > limit || (binding && binding.size !== info.size)) {
      throw Error('Invalid byte count for ' + basename(path));
    }
    const buffer = Buffer.alloc(info.size + 1);
    let offset = 0;
    while (offset < buffer.length) {
      const {bytesRead} = await file.read(buffer, offset, buffer.length - offset);
      if (!bytesRead) break;
      offset += bytesRead;
    }
    const bytes = buffer.subarray(0, offset);
    if (offset !== info.size || (binding && fingerprint(bytes) !== binding.hash)) {
      throw Error('Spherical asset changed or differs from its manifest: ' + basename(path));
    }
    return bytes;
  } finally {
    await file.close();
  }
}

function decode(bytes, sphere) {
  // Check dimensions before the decoder allocates its raster. Reject a second
  // IHDR that could replace these dimensions, or a truncated chunk stream.
  if (bytes.length < 45 || bytes.readUInt32BE(8) !== 13 || bytes.toString('latin1', 12, 16) !== 'IHDR') {
    throw Error('Invalid spherical PNG header');
  }
  const width = bytes.readUInt32BE(16), height = bytes.readUInt32BE(20);
  if (sphere ? width !== sphere.width || height !== sphere.height
      : height < 2 || width !== 2 * height || width * height > maxPixels) {
    throw Error('Invalid spherical PNG dimensions');
  }
  for (let i = 33; ; ) {
    if (i + 12 > bytes.length) throw Error('Truncated spherical PNG');
    const type = bytes.toString('latin1', i + 4, i + 8);
    if (type === 'IHDR') throw Error('Duplicate spherical PNG header');
    const length = bytes.readUInt32BE(i);
    i += 12 + length;
    if (type === 'IEND') {
      if (length || i !== bytes.length) throw Error('Invalid spherical PNG end');
      break;
    }
  }
  // stb_image uses the high byte for 16-bit samples.
  const sixteenBit = bytes[24] === 16;
  const {data} = PNG.sync.read(bytes, {skipRescale: sixteenBit});
  const coverage = Buffer.alloc(width * height);
  for (let i = 0; i < coverage.length; ++i) {
    const j = 4 * i, shift = sixteenBit ? 8 : 0;
    const alpha = data[j + 3] >> shift;
    if (sphere && (alpha !== 255 || (data[j] >> shift) !== (data[j + 1] >> shift) ||
        (data[j] >> shift) !== (data[j + 2] >> shift))) throw Error('Expected an opaque grayscale provenance mask');
    coverage[i] = sphere ? data[j] >> shift : alpha;
  }
  return {width, height, coverage};
}

async function selection(path, unverified) {
  if (!unverified) {
    try {
      return parseManifest(await readAsset(path, 1024));
    } catch (error) {
      if (error.code === 'ENOENT') throw Error('Missing spherical-view.txt. For legacy exports use --unverified-result.');
      throw error;
    }
  }
  // Never downgrade an existing (possibly broken) manifest.
  try {
    await lstat(path);
    throw Error('Found spherical-view.txt. Use --result to verify it.');
  } catch (error) {
    if (error.code !== 'ENOENT') throw error;
  }
  console.warn('Unverified legacy panorama.png without spherical-view.txt');
  return {name: 'panorama', verification: 'unverified'};
}

export async function readPipelineResult(root, unverified) {
  const result = basename(root) === 'result' ? root : join(root, 'result');
  const spec = await selection(join(result, 'spherical-view.txt'), unverified);
  const image = spec.name + '.png';
  const bytes = await readAsset(join(result, image), maxBytes, spec.image);
  const sphere = decode(bytes);
  const checkMask = async (name, binding) => {
    const mask = decode(await readAsset(join(result, name), maxBytes, binding), sphere);
    for (let i = 0; i < mask.coverage.length; ++i) {
      if (mask.coverage[i] > sphere.coverage[i]) throw Error('Overlapping or uncovered spherical provenance');
      if (mask.coverage[i]) sphere.coverage[i] = 0;
    }
  };
  if (spec.inferred) await checkMask(spec.name + '-inferred.png', spec.inferred);
  if (spec.transition) await checkMask('observed-transition-mask.png', spec.transition);
  let horizon;
  try {
    const report = JSON.parse(await readFile(join(result, 'export-report.json'), 'utf8'));
    if (report.image !== image) throw Error('Export report does not identify the selected PNG');
    horizon = report.horizon;
  } catch (error) {
    if (error.code !== 'ENOENT') throw error;
  }
  return {label: unverified ? 'Панорама без проверки' : 'Панорама', width: sphere.width,
    verification: spec.verification, bytes, horizon};
}
