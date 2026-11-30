import {copyFile, mkdir} from 'node:fs/promises';
import {build} from 'esbuild';

await mkdir('dist', {recursive: true});
const files = new Map([
  ['index.html', 'index.html'],
  ['viewer.css', 'viewer.css'],
  ['node_modules/pannellum/build/pannellum.js', 'pannellum.js'],
  ['node_modules/pannellum/build/pannellum.css', 'pannellum.css'],
  ['node_modules/pannellum/COPYING', 'PANNELLUM-COPYING'],
  ['node_modules/marzipano/dist/marzipano.js', 'marzipano.js'],
  ['node_modules/marzipano/dist/LICENSE.txt', 'MARZIPANO-LICENSE'],
]);
await Promise.all([...files].map(([source, destination]) => copyFile(source, 'dist/' + destination)));
await build({entryPoints: ['app.js'], bundle: true, format: 'esm', minify: true, outfile: 'dist/app.js'});
