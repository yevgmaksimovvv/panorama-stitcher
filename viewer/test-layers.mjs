import assert from 'node:assert/strict';
import {test} from 'node:test';
import {createHash} from 'node:crypto';
import {cp, mkdir, mkdtemp, copyFile, readFile, writeFile, rm} from 'node:fs/promises';
import {join, resolve} from 'node:path';
import {tmpdir} from 'node:os';
import {readLayeredRun, gapView} from './layered.mjs';

test('raster direction is rotated into the level viewer, not applied twice', () => {
  const view = gapView([{pitch_from_deg: -90, pitch_to_deg: -90, centre_yaw_deg: 0}],
    {pitch: -90, roll: 0});
  assert.ok(Math.abs(view.pitch) < 1e-8);
  assert.ok(Math.abs(Math.abs(view.yaw) - 180) < 1e-8);
  assert.equal(gapView([]), undefined);
});

const fixture = process.env.PANORAMA_LAYERED_TEST_RUN;
test('real export: measured first, hash mismatch and unrelated report rejected',
  {skip: !fixture}, async t => {
    const source = resolve(fixture), scenes = await readLayeredRun(source);
    assert.equal(Object.keys(scenes)[0], 'measured');
    const actual = await readFile(join(source, 'result/panorama.png'));
    assert.equal(actual.equals(scenes.measured.verifiedPng), true);
    for (const scene of Object.values(scenes)) {
      assert.deepEqual(scene.horizon, scenes.measured.horizon);
      assert.deepEqual(scene.startView, scenes.measured.startView);
    }
    const root = await mkdtemp(join(tmpdir(), 'pano-layers-'));
    t.after(() => rm(root, {recursive: true, force: true}));
    for (const f of ['result/export-report.json','result/panorama.png',
      'intermediate/sphere-gap/report.json', 'intermediate/result/export-report.json']) {
      const file = join(root, f);
      await mkdir(join(file, '..'), {recursive:true});
      await copyFile(join(source, f), file);
    }
    await writeFile(join(root, 'result/panorama.png'), actual.subarray(0, 24));
    await assert.rejects(readLayeredRun(root), /digest mismatch in panorama.png/);
    const file = join(root, 'result/export-report.json');
    const doc = JSON.parse(await readFile(file, 'utf8'));
    doc.source_sha256 = doc.files['panorama.png'] = createHash('sha256').update('mismatch').digest('hex');
    await writeFile(file, JSON.stringify(doc));
    await assert.rejects(readLayeredRun(root), /inconsistent observed layer/);
  });

const hypothesis = process.env.PANORAMA_LOSS_TEST_RUN;
test('loss review: distinct camera controls, affine source taps and synthetic maps are bound',
  {skip: !hypothesis}, async t => {
    const source = resolve(hypothesis);
    const layers = await readLayeredRun(source);
    assert.ok(layers.inspection && layers.affine && layers.inferred);
    const doc = JSON.parse(await readFile(join(source, 'result/export-report.json')));
    assert.equal(layers.measured.quality.percent, doc.confirmed_opaque_solid_angle_pct);
    assert.equal(layers.measured.quality.paint, doc.loss_review.synthetic_pixels);
    const dir = await mkdtemp(join(tmpdir(), 'pano-loss-'));
    t.after(() => rm(dir, {recursive:true, force:true}));
    for (const name of ['result', 'intermediate']) {
      await cp(join(source, name), join(dir, name), {recursive:true, errorOnExist:true, force:false});
    }
    const manifest = join(dir, 'result/export-report.json');
    await readLayeredRun(dir);
    const base = join(dir, 'intermediate/sphere-gap');
    const graph = JSON.parse(await readFile(join(base,'report.json'))).input.selected_pose_graph;
    const ledger = Object.keys(graph.files_under_logs).find(key=>key.endsWith('/heldout.csv'));
    assert.ok(ledger);
    for (const file of [join(dir, 'intermediate/logs', ledger), join(base,'structural-preview/affine-taps.png'),
        ...['synthetic-mask.png','method.png','layer.png','preview.png'].map(f=>join(base,'loss-preview',f))]) {
      const original = await readFile(file);
      await writeFile(file, original.subarray(0, 24));
      await assert.rejects(readLayeredRun(dir), /digest mismatch/);
      await writeFile(file, original);
    }
    for (const edit of [{observed:true},{included_in_final_composite:true},{synthetic_pixels:0}]) {
      await writeFile(manifest, JSON.stringify({...doc,loss_review:{...doc.loss_review,...edit}}));
      await assert.rejects(readLayeredRun(dir), /Layered export:/);
    }
    await writeFile(manifest, JSON.stringify(doc));
    await readLayeredRun(dir);
  });
