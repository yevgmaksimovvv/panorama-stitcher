import {readFile, writeFile} from 'node:fs/promises';
import {dirname, resolve} from 'node:path';

const [manifestPath, outputPath] = process.argv.slice(2);
if (!outputPath) throw Error('Usage: node viewer/export-offline.mjs SCENES.json NEW_FILE.html');

const manifest = JSON.parse(await readFile(manifestPath, 'utf8'));
const entries = Object.entries(manifest);
if (!entries.length) throw Error('The gallery requires at least one scene');

const sceneData = Object.fromEntries(await Promise.all(entries.map(async ([id, item]) => {
  if (!/^[a-z0-9-]+$/.test(id)) throw Error('Invalid scene ID ' + id);
  const raster = await readFile(resolve(dirname(manifestPath), item.preview ?? item.image));
  const jpeg = raster[0] === 0xff && raster[1] === 0xd8;
  const png = raster.subarray(0, 8).equals(Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]));
  if (!jpeg && !png) throw Error('Expected PNG or JPEG for ' + id);
  return [id, {
    label: item.label, width: item.width, horizon: item.horizon,
    startView: item.startView, credit: jpeg ? item.credit + ' · JPEG для обзора' : item.credit,
    image: 'data:image/' + (jpeg ? 'jpeg' : 'png') + ';base64,' + raster.toString('base64'),
  }];
})));

const fromViewer = path => readFile(new URL(path, import.meta.url), 'utf8');
const [shell, pannellum, marzipano, app, pannellumCss, viewerCss] = await Promise.all([
  'index.html', 'dist/pannellum.js', 'dist/marzipano.js', 'dist/app.js',
  'dist/pannellum.css', 'viewer.css',
].map(fromViewer));
const licenses = await Promise.all([
  'dist/PANNELLUM-COPYING', 'dist/MARZIPANO-LICENSE',
  'node_modules/bowser/LICENSE', 'node_modules/gl-matrix/LICENSE.md',
  'node_modules/hammerjs/LICENSE.md', 'node_modules/minimal-event-emitter/LICENSE',
  'node_modules/@material/web/LICENSE',
  'node_modules/@lit/reactive-element/LICENSE',
  'node_modules/lit/LICENSE', 'node_modules/lit-element/LICENSE',
  'node_modules/lit-html/LICENSE', 'node_modules/tslib/LICENSE.txt',
].map(fromViewer));
const attribution = entries.every(([, scene]) => scene.license === 'https://creativecommons.org/licenses/by/4.0/')
  ? ' · <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>' : '';
const style = '.offline { grid-template-rows: auto 1fr auto; } ' +
  'footer { padding: 9px 16px; font-size: .82rem; } ' +
  'footer a { color: var(--md-sys-color-primary); } ';
for (const script of [pannellum, marzipano, app, ...licenses]) {
  if (/<\/script/i.test(script)) throw Error('Cannot inline embedded script content');
}
const html = shell
  .replace('<body>', '<body class="offline">')
  .replace(/  <link rel="stylesheet" href="\.\/pannellum\.css">/, () => '<style>' + pannellumCss + '</style>')
  .replace(/  <link rel="stylesheet" href="\.\/viewer\.css">/, () => '<style>' + viewerCss + style + '</style>')
  .replace('  <script defer src="./pannellum.js"></script>', () => '<script>' + pannellum + '</script>')
  .replace('  <script defer src="./marzipano.js"></script>', () => '<script>' + marzipano + '</script>')
  .replace('  <script type="module" src="./app.js"></script>', () => '<script type="module">' + app + '</script>')
  .replace('</body>', () => [
    '<footer><span id="scene-credit"></span>' + attribution + '</footer>',
    '<script type="application/json" id="panorama-scenes">',
    JSON.stringify(sceneData).replaceAll('<', '\\u003c'), '</script>',
    '<script type="text/plain" id="third-party-licenses">',
    licenses.join('\n\n'), '</script>', '</body>',
  ].join('\n'));
await writeFile(outputPath, html, {flag: 'wx'});
