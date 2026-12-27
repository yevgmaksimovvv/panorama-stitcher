import assert from 'node:assert/strict';
import {spawnSync} from 'node:child_process';
import {readFile, writeFile} from 'node:fs/promises';
import {join} from 'node:path';
import {fileURLToPath} from 'node:url';
import {serve} from './test-server.mjs';

const [stage, root, selected] = process.argv.slice(2);
const valid = join(root, 'valid');
const image = join(valid, 'result', selected);
if (stage === 'browser') {
  await serve(['--result', valid], async url => {
    const check = fileURLToPath(new URL('./browser-check.mjs', import.meta.url));
    const run = spawnSync(process.execPath, [check, url, root, '--result', image], {stdio: 'inherit', timeout: 120000});
    if (run.error) throw run.error;
    if (run.status === 77 && !process.env.PANORAMA_BROWSER) process.exitCode = 77;
    else assert.equal(run.status, 0, 'Browser check failed');
  }, undefined, 120000);
} else {
  await checkServer();
}

async function checkServer() {
  const log = [];
  try {
    await serve(['--result', join(root, 'bad-manifest')], null, /field count/);
    await serve(['--result', join(root, 'bad-image')], null, /Invalid byte count/);
    await serve(['--result', valid], async url => {
      async function request(path, method = 'GET') {
        const response = await fetch(url + path, {method});
        log.push({method, path, status: response.status});
        assert.equal(response.status, 200);
        return response;
      }
      const {panorama} = await (await request('/scenes.json')).json();
      assert.equal(panorama.verification, 'panorama-spherical-view-v1');
      assert.equal(panorama.image, '/sphere/panorama.png');
      assert.equal(panorama.width, 1024);
      assert(!Object.hasOwn(panorama, 'tiles'));
      const bytes = await readFile(image);
      const head = await request(panorama.image, 'HEAD');
      assert.equal(Number(head.headers.get('content-length')), bytes.length);
      assert.equal((await head.arrayBuffer()).byteLength, 0);
      const response = await request(panorama.image);
      assert.equal(response.headers.get('content-type'), 'image/png');
      assert(bytes.equals(Buffer.from(await response.arrayBuffer())), 'Server returned a different PNG');
    });
  } finally {
    await writeFile(join(root, 'http.json'), JSON.stringify(log, null, 2) + '\n');
  }
}
