import {createHash} from 'node:crypto';
import {readFile, realpath} from 'node:fs/promises';
import {basename, dirname, join, relative, resolve, sep} from 'node:path';

function requireEvidence(ok, what) {
  if (!ok) throw Error('Layered export: ' + what);
}

// Transform the centre of the largest gap from raster coordinates to
// Pannellum's level coordinates. Never rotate or resample the exported PNG.
export function gapView(holes, horizon) {
  if (!holes?.length) return undefined;
  const h = holes.reduce((a, b) => a.solid_angle_pct >= b.solid_angle_pct ? a : b);
  const rad = Math.PI / 180;
  const az = h.centre_yaw_deg * rad;
  const el = (h.pitch_from_deg + h.pitch_to_deg) * rad / 2;
  const tilt = (horizon?.pitch ?? 0) * rad, roll = (horizon?.roll ?? 0) * rad;
  const x = Math.sin(az) * Math.cos(el), y = Math.sin(el), z = Math.cos(az) * Math.cos(el);
  const up = Math.cos(tilt) * y + Math.sin(tilt) * z;
  const forward = -Math.sin(tilt) * y + Math.cos(tilt) * z;
  const right = Math.cos(roll) * x + Math.sin(roll) * up;
  const vertical = -Math.sin(roll) * x + Math.cos(roll) * up;
  const yaw = Math.atan2(right, forward) / rad;
  const pitch = Math.atan2(vertical, Math.hypot(right, forward)) / rad;
  requireEvidence(Number.isFinite(yaw) && Number.isFinite(pitch), 'invalid gap direction');
  return {yaw, pitch, hfov: 95};
}

export async function readLayeredRun(directory) {
  const resolved = await realpath(directory);
  const result = basename(resolved) === 'result' ? resolved : join(resolved, 'result');
  const root = dirname(result);
  async function local(path) {
    const file = await realpath(path);
    const parts = relative(root, file).split(sep);
    requireEvidence(parts[0] === 'result' || parts[0] === 'intermediate', 'path outside run');
    return file;
  }
  async function bound(path, digest) {
    const bytes = await readFile(await local(path));
    requireEvidence(createHash('sha256').update(bytes).digest('hex') === digest,
      'digest mismatch in ' + basename(path));
    return bytes;
  }
  const doc = JSON.parse(await readFile(await local(join(result, 'export-report.json')), 'utf8'));
  requireEvidence(doc.schema === 'panorama-layered-export-v1' && doc.primary_kind === 'measured_only' &&
    doc.synthetic_is_observed === false && doc.image === 'panorama.png' &&
    doc.source_sha256 === doc.files[doc.image] && Number.isInteger(doc.height) &&
    doc.width === 2 * doc.height && doc.height > 1, 'expected a measured 2:1 raster');
  const gap = JSON.parse(await bound(resolve(result, doc.gap_report), doc.gap_report_sha256));
  const native = JSON.parse(await bound(resolve(result, doc.input_report), doc.input_report_sha256));
  requireEvidence(gap.strict_sha256 === doc.source_sha256 &&
    gap.full_sphere_decision === doc.full_sphere_decision &&
    gap.confirmed_opaque_solid_angle_pct === doc.confirmed_opaque_solid_angle_pct,
    'inconsistent observed layer or coverage');
  const spatial = native.spatial_camera_recovery;
  let hint;
  if (['inner_split_optical_restart', 'shared_centre_refit', 'equal_area_sift'].includes(spatial?.method)) {
    await bound(resolve(dirname(resolve(result, doc.input_report)), spatial.cameras), spatial.sha256);
    if (spatial.view_hint?.status === 'camera_consensus_only') hint = spatial.view_hint;
  }
  const horizon = native.horizon?.status === 'measured' ? native.horizon : hint;
  const startView = gapView(gap.holes, horizon);
  const scenes = {};
  async function add(id, label, file, digest) {
    const verifiedPng = await bound(file, digest);
    requireEvidence(verifiedPng.length >= 24 && verifiedPng.readUInt32BE(0) === 0x89504e47 &&
      verifiedPng.toString('ascii', 12, 16) === 'IHDR' &&
      verifiedPng.readUInt32BE(16) === doc.width && verifiedPng.readUInt32BE(20) === doc.height,
      'wrong image dimensions for ' + id);
    scenes[id] = {width: doc.width, image: file, label, verifiedPng, horizon, startView};
  }
  const pct = doc.confirmed_opaque_solid_angle_pct.toFixed(2).replace('.', ',');
  const note = doc.loop_closure?.ambiguous ? 'ракурс не подтверждён'
    : doc.full_sphere_decision === 'refused' ? 'неполная сфера' : 'нужна проверка';
  const viewNote = hint && horizon === hint ? ' · верх по камерам' : '';
  await add('measured', 'Фото ' + pct + '% · ' + note + viewNote, join(result, doc.image), doc.source_sha256);
  const loss = doc.loss_review;
  if (loss || gap.loss_review) {
    const graph = gap.input?.selected_pose_graph;
    const mixed = graph?.basis === 'selected_mixed_calibration_distinct_inliers';
    if (mixed) {
      requireEvidence(graph.connected === gap.input.heldout_pose_graph_connected &&
        Number.isSafeInteger(graph.distinct_inliers) && Number.isSafeInteger(graph.duplicates) &&
        Object.keys(graph.files_under_logs).length === 4, 'invalid camera control graph');
      for (const [file, hash] of Object.entries(graph.files_under_logs)) {
        requireEvidence(/^[\w-]+(?:\/[\w-]+)*\.csv$/.test(file), 'invalid control ledger name');
        await bound(join(root, 'intermediate/logs', file), hash);
      }
    }
    requireEvidence(loss && loss.status === gap.loss_review?.status &&
      loss.basis === 'synthetic_visualization_only' && loss.included_in_final_composite === false &&
      loss.show_component === gap.loss_review.show_component &&
      loss.synthetic_pixels === gap.loss_review.synthetic_pixels &&
      gap.loss_review.strict_sha256 === doc.source_sha256 && gap.loss_review.observed === false &&
      gap.loss_review.included_in_measured_raster === false,
      'inconsistent loss review');
    const g = native.geometry_review;
    const displaced = Number.isFinite(g?.displaced) ? g.displaced + (g.oblique?.displaced ?? 0) : undefined;
    scenes.measured.quality = {
      width: doc.width, height: doc.height, percent: doc.confirmed_opaque_solid_angle_pct,
      total: gap.input?.inputs, located: gap.input?.localized, pairs: graph?.supported_pairs,
      distinct: mixed ? graph.distinct_inliers : undefined, repeats: mixed ? graph.duplicates : undefined,
      direction: doc.reshoot_direction_bands?.[0],
      gaps: gap.certified_no_donor_pixels, uncertain: gap.unknown_visibility_pixels,
      missing: !!(gap.certified_no_donor_pixels || gap.unknown_visibility_pixels || gap.geometry_visible_but_no_rgb_pixels),
      paint: loss.synthetic_pixels, partial: doc.approximation?.pixels || doc.structural_preview?.synthetic_pixels || 0,
      displaced, unchecked: g?.oblique?.still_unmeasured ?? g?.unmeasured, colours: native.colour_conflicts,
      upVerified: native.horizon?.status === 'measured', upEstimated: !!hint, floor: native.clean_floor_verified === true,
      ambiguous: !!doc.loop_closure?.ambiguous || gap.input?.heldout_pose_graph_connected === false,
      refused: doc.full_sphere_decision === 'refused', reason: doc.message,
    };
    scenes.measured.label = 'Исходные фото';
    if (loss.synthetic_pixels > 0) {
      requireEvidence(loss.status === 'synthetic_review_only' && loss.observed === false &&
        loss.show_component && !scenes.measured.quality.ambiguous &&
        loss.synthetic_pixels === gap.loss_review.missing_pixels &&
        gap.loss_review.remaining_nonopaque === 0, 'unverified role of loss preview');
      const report = resolve(result, loss.report);
      const review = JSON.parse(await bound(report, loss.sha256));
      const dir = dirname(report);
      requireEvidence(review.strict_sha256 === doc.source_sha256 && review.observed === false &&
        review.synthetic_pixels === loss.synthetic_pixels && review.full_sphere_decision === doc.full_sphere_decision &&
        review.recorded_solid_angle_pct === doc.confirmed_opaque_solid_angle_pct &&
        JSON.stringify(review.files) === JSON.stringify(gap.loss_review.files), 'unbound loss review');
      for (const [field, filename] of [['preview','preview.png'], ['mask','synthetic-mask.png'],
        ['method_map','method.png'], ['layer','layer.png']]) {
        requireEvidence(resolve(result, loss[field]) === join(dir, filename),'unexpected loss asset');
        await bound(join(dir, filename), review.files[filename]);
      }
      await add('inspection', 'Дорисовка · гипотеза', join(dir, 'preview.png'), review.files['preview.png']);
      await add('inferred', 'Маска дорисовки', join(dir, 'synthetic-mask.png'), review.files['synthetic-mask.png']);
    } else {
      requireEvidence(!loss.show_component && !doc.diagnostic_only, 'refusal must not offer a whole-sphere guess');
    }
    const local = doc.approximation;
    if (local) {
      const partial = local.remaining_nonopaque_pixels > 0;
      requireEvidence(local.observed === false && local.pixels > 0 && !scenes.measured.quality.ambiguous &&
        (partial || !scenes.measured.quality.refused), 'unverified local layer');
      const file = partial ? 'partial-approximation.png' : 'approximation.png';
      requireEvidence(local.image === file && local.layer === 'inferred-layer.png' &&
        local.mask === 'synthetic-mask.png', 'unexpected local approximation');
      await bound(join(result, local.layer), doc.files[local.layer]);
      await add('approximation', partial ? 'Локальная дорисовка' : 'Приближение', join(result,file), doc.files[file]);
      await add('local-mask', 'Маска приближения', join(result,local.mask), doc.files[local.mask]);
    }
  }
  if (gap.certified_no_donor_pixels)
    await add('gap', 'Вне проекций', join(result, 'model-gap.png'), doc.files['model-gap.png']);
  if (gap.unknown_visibility_pixels)
    await add('unknown', 'Видимость не проверена', join(result, 'unknown-visibility.png'), doc.files['unknown-visibility.png']);
  if (doc.loop_closure) {
    const link = doc.loop_closure;
    const review = JSON.parse(await bound(resolve(result, link.report), link.sha256));
    requireEvidence(native.loop_closure?.sha256 === link.sha256 &&
      review.image_sha256 === doc.source_sha256 && review.selected === link.selected &&
      review.ambiguous === link.ambiguous, 'mismatched loop closure evidence');
    if (review.disagreement) {
      requireEvidence(review.ambiguous && review.disagreement.mask === 'loop-disagreement.png',
        'unexpected direction mask');
      await add('loop-disagreement', 'Расхождение ракурсов', join(dirname(resolve(result, link.report)),
        review.disagreement.mask), review.disagreement.sha256);
    }
  }
  const comp = gap.component_preview;
  if (doc.diagnostic_only) {
    const ref = doc.diagnostic_only;
    requireEvidence(ref.included_in_final_composite === false &&
      comp.strict_sha256 === doc.source_sha256 && ref.sha256 === comp.preview_sha256,
      'invalid component preview');
    await bound(resolve(dirname(resolve(result, doc.gap_report)), comp.synthetic_mask), comp.synthetic_mask_sha256);
    if (loss) requireEvidence(loss.show_component && !scenes.measured.quality.ambiguous,
      'inconsistent component eligibility');
    if (!loss || ref.sha256 !== gap.loss_review.files?.['preview.png'])
      await add('component', 'LaMa · синтетика', resolve(result, ref.image), ref.sha256);
  }
  const variants = [
    ['structural_preview', 'repeat', 'Повтор · синтетика'],
    ['optical_preview', 'rim', 'Ретушь края · синтетика'],
    ['colour_strips', 'strips', 'Цвет · приближение'],
  ];
  for (const [field, id, label] of variants) {
    const item = doc[field];
    if (!item || !(item.synthetic_pixels > 0)) continue;
    const colour = field === 'colour_strips';
    requireEvidence(colour ? item.included_in_measured_raster === false :
      item.included_in_final_composite === false && item.status === 'synthetic_review_only',
      'unexpected layer role');
    const report = resolve(result, item.report);
    const proof = JSON.parse(await bound(report, item.sha256));
    requireEvidence(proof.strict_sha256 === doc.source_sha256 &&
      proof.synthetic_pixels === item.synthetic_pixels, 'mismatched preview evidence');
    const folder = dirname(report);
    const filename = colour ? 'approximation.png' : 'preview.png';
    await bound(join(folder, 'synthetic-mask.png'), proof.files['synthetic-mask.png']);
    if (item.protected)
      await add('protected', 'Дорисовка без ретуши', join(folder, 'protected.png'), proof.files['protected.png']);
    await add(id, label, join(folder, filename), proof.files[filename]);
    if (item.affine || proof.affine) {
      requireEvidence(field === 'structural_preview' && loss && proof.affine?.status === 'synthetic_review_only' &&
        item.affine?.status === proof.affine.status && item.affine.observed === false &&
        item.affine.included_in_final_composite === false && item.affine.pixels === proof.affine.pixels &&
        item.affine.all_collars_supported === proof.affine.all_collars_supported &&
        !scenes.measured.quality.ambiguous, 'invalid affine analogy');
      for (const name of ['affine.png','affine-taps.png','affine-layer.png','affine-mask.png']){
        requireEvidence(resolve(result,item.affine[name]) === join(folder,name),'unexpected affine asset');
        await bound(join(folder,name),proof.files[name]);
      }
      const label=proof.affine.all_collars_supported ? 'ECC · гипотеза' : 'ECC · спорная граница';
      await add('affine', label, join(folder,'affine.png'),proof.files['affine.png']);
    }
    if (item.shape_preview) {
      requireEvidence(field === 'optical_preview' && proof.shape_preview?.status === 'synthetic_review_only' &&
        item.shape_preview.status === proof.shape_preview.status && item.shape_preview.observed === false &&
        item.shape_preview.included_in_final_composite === false && !doc.loop_closure?.ambiguous &&
        item.shape_preview.changed_vs_preview === proof.shape_preview.changed_vs_preview, 'invalid contour hypothesis');
      for (const name of ['shape.png', 'shape-protected.png', 'shape-layer.png', 'shape-delta.png']) {
        requireEvidence(resolve(result, item.shape_preview[name]) === join(folder, name), 'unexpected contour path');
      }
      await bound(join(folder, 'shape-layer.png'), proof.files['shape-layer.png']);
      await add('shape', 'Контур · синтетика', join(folder, 'shape.png'), proof.files['shape.png']);
      await add('shape-protected', 'Контур без ретуши', join(folder, 'shape-protected.png'), proof.files['shape-protected.png']);
      await add('shape-delta', 'Отличия от ретуши', join(folder, 'shape-delta.png'), proof.files['shape-delta.png']);
    }
  }
  if (loss) {
    // When two recipes produce the same PNG, show one layer and preserve
    // both audit records. Keep observation and uncertainty masks distinct.
    for (const id of ['repeat','component','protected','shape-protected']) {
      if (scenes[id] && scenes.inspection?.verifiedPng.equals(scenes[id].verifiedPng)) delete scenes[id];
    }
  }
  return scenes;
}
