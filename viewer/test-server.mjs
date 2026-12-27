import assert from 'node:assert/strict';
import {spawn} from 'node:child_process';
import {fileURLToPath} from 'node:url';

const server = fileURLToPath(new URL('./serve.mjs', import.meta.url));

export async function serve(args, inspect, error, timeout = 10000) {
  const child = spawn(process.execPath, [server, ...args, '0']);
  let stderr = '';
  child.stderr.on('data', data => { stderr += data; });
  const closed = new Promise((resolve, reject) => {
    child.once('error', reject);
    child.once('close', resolve);
  });
  const timer = setTimeout(() => child.kill(), timeout);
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
