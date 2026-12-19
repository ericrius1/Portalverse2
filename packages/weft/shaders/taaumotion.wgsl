// TAAU with a motion target (taau.ts, TaauOptions.motion): taau.wgsl's resolve, with the motion that the draws moving
// by themselves write (weft/motion) read at the texel the history is taken from. A file of its own so an app without
// a motion target is given taau.wgsl's code exactly as before.
#include "./taau.wgsl"

// (the motion target, single-sample or the scene's sample count: its first sample is read, as the depth's is)
@group(3) @binding(9) var taauMotion: texture_2d<f32>;
@group(3) @binding(10) var taauMotionMS: texture_multisampled_2d<f32>;

/** the 3×3 texel (row by row from the top left) the resolve reprojects from: the nearest surface (reversed-Z) */
fn taauNearest(z: array<f32, 9>) -> i32 {
  var best = 0.0;
  var bi = 4;
  for (var k = 0; k < 9; k++) { if (z[k] > best) { best = z[k]; bi = k; } }
  return bi;
}
/** nearest of the 4 MSAA samples at the center texel `c0` (same cache tile): vec2f(bestZ, sampleIdx) */
fn taauCenterMS(c0: vec2i, z0: f32) -> vec2f {
  var bz = z0;
  var bs = 0.0;
  let z1 = textureLoad(taauDepthMS, c0, 1); if (z1 > bz) { bz = z1; bs = 1.0; }
  let z2 = textureLoad(taauDepthMS, c0, 2); if (z2 > bz) { bz = z2; bs = 2.0; }
  let z3 = textureLoad(taauDepthMS, c0, 3); if (z3 > bz) { bz = z3; bs = 3.0; }
  return vec2f(bz, bs);
}
@compute @workgroup_size(8, 8) fn resolveObj(@builtin(global_invocation_id) id: vec3u) {
  let outDim = vec2i(textureDimensions(taauOut));
  let p = vec2i(id.xy);
  if (any(p >= outDim)) { return; }
  let inDim = vec2i(textureDimensions(taauSrc));
  let ic = taauCorner(p, outDim, inDim);
  var z: array<f32, 9>;
  for (var k = 0; k < 9; k++) { z[k] = textureLoad(taauDepth, clamp(ic + vec2i(k % 3 - 1, k / 3 - 1), vec2i(0), inDim - 1), 0); }
  let bi = taauNearest(z);
  let mt = clamp(ic + vec2i(bi % 3 - 1, bi / 3 - 1), vec2i(0), vec2i(textureDimensions(taauMotion)) - 1);
  resolveAtObj(p, outDim, inDim, z, textureLoad(taauMotion, mt, 0), 0.0, vec2f(0.0));
}
@compute @workgroup_size(8, 8) fn resolveObjMS(@builtin(global_invocation_id) id: vec3u) {
  let outDim = vec2i(textureDimensions(taauOut));
  let p = vec2i(id.xy);
  if (any(p >= outDim)) { return; }
  let inDim = vec2i(textureDimensions(taauSrc));
  let ic = taauCorner(p, outDim, inDim);
  var z: array<f32, 9>;
  for (var k = 0; k < 9; k++) { z[k] = textureLoad(taauDepthMS, clamp(ic + vec2i(k % 3 - 1, k / 3 - 1), vec2i(0), inDim - 1), 0); }
  let c0 = clamp(ic, vec2i(0), inDim - 1);
  let cs = taauCenterMS(c0, z[4]);
  z[4] = cs.x;
  let bi = taauNearest(z);
  let mt = clamp(ic + vec2i(bi % 3 - 1, bi / 3 - 1), vec2i(0), vec2i(textureDimensions(taauMotionMS)) - 1);
  let ms = select(0, i32(cs.y), bi == 4);
  resolveAtObj(p, outDim, inDim, z, textureLoad(taauMotionMS, mt, ms), 0.0, vec2f(0.0));
}
/** resolveAt, with the motion texel mv (weft/motion) read at the nearest texel round the pixel: where it's the visible
 *  surface's (its distance now the depth's), the history is taken from where that surface was and checked against the
 *  distance it had there, not the camera's guess; react the reactive mask there (0 none); sk the forward splat's verdict
 *  (resolveAt's; ignored on a moving draw's own surface, which its motion follows). Keep in step with resolveAt */
fn resolveAtObj(p: vec2i, outDim: vec2i, inDim: vec2i, zIn: array<f32, 9>, mv: vec4f, react: f32, sk: vec2f) {
  var z = zIn;
  let inF = vec2f(inDim);
  let uv = (vec2f(p) + 0.5) / vec2f(outDim);
  // (this output pixel in render pixels; a texel centred at c holds what, unjittered, is at c - J)
  let pos = uv * inF;
  let J = vec2f(T.jitter.x, -T.jitter.y);
  let ic = vec2i(floor(pos + J));
  // (each sample weighted by its distance in output pixels: when upscaling a sample lands near only some output pixels
  // a frame — those catch it, the rest keep their history until the jitter brings one near: sharp, not smeared)
  let scale = vec2f(outDim) / inF;
  let fw = max(1.0, 0.5 * (scale.x + scale.y));
  let stab = clamp(T.m.w, 0.0, 1.0);
  var sum = vec3f(0.0);
  var wsum = 0.0;
  var wsumConf = 0.0;
  // (and a wide one, by input pixels: a smooth upsample of this frame, for where the history can't be used — alone, the
  // narrow one's samples show the render's own grid)
  var sumW = vec3f(0.0);
  var wsumW = 0.0;
  var m1 = vec3f(0.0);
  var m2 = vec3f(0.0);
  var lo = vec3f(1e9);
  var hi = vec3f(-1e9);
  var m1_5 = vec3f(0.0);
  var m2_5 = vec3f(0.0);
  var lo5 = vec3f(1e9);
  var hi5 = vec3f(-1e9);
  var best = 0.0;
  var bestC = ic;
  var anySky = false;
  for (var dy = -1; dy <= 1; dy++) {
    for (var dx = -1; dx <= 1; dx++) {
      let t = clamp(ic + vec2i(dx, dy), vec2i(0), inDim - 1);
      var c = textureLoad(taauSrc, t, 0).rgb;
      if (!finite3(c)) { c = vec3f(0.0); }
      let ct = tm(max(c, vec3f(0.0)));
      let y = toYCoCg(ct);
      m1 += y; m2 += y * y;
      lo = min(lo, y); hi = max(hi, y);
      if (abs(dx) + abs(dy) <= 1) {
        m1_5 += y; m2_5 += y * y;
        lo5 = min(lo5, y); hi5 = max(hi5, y);
      }
      // Exposure-domain Karis weighting suppresses isolated sub-pixel specular fireflies while keeping uniform brightness invariant.
      let kw = select(1.0, 1.0 / (1.0 + tLuma(ct) * 0.75 * stab), stab > 0.0);
      let d = (vec2f(t) + 0.5 - J - pos) * fw;
      // (Blackman-Harris, approximated by a Gaussian)
      let w0 = exp(-2.29 * dot(d, d));
      let w = w0 * kw;
      sum += ct * w; wsum += w; wsumConf += w0;
      let dw = vec2f(t) + 0.5 - J - pos;
      let ww = exp(-2.29 * dot(dw, dw)) * kw;
      sumW += ct * ww; wsumW += ww;
      // (the nearest surface around the pixel: reversed-Z, the greatest depth — edges move with what's in front)
      let zk = z[(dy + 1) * 3 + dx + 1];
      if (zk > best) { best = zk; bestC = t; }
      anySky = anySky || zk <= 0.0;
    }
  }
  // (sharp where a sample landed near this output pixel, the smooth upsample where none did)
  let conf = clamp(wsumConf, 0.0, 1.0);
  let curW = sumW / max(wsumW, 1e-4);
  let curN = sum / max(wsum, 1e-4);
  let cur = mix(curW, curN, conf);
  let mean = m1 / 9.0;
  let sigma = sqrt(max(m2 / 9.0 - mean * mean, vec3f(0.0)));
  let mean5 = m1_5 / 5.0;
  let sigma5 = sqrt(max(m2_5 / 5.0 - mean5 * mean5, vec3f(0.0)));

  // ---- where this pixel was last frame
  let tuv = (vec2f(bestC) + 0.5) / inF;
  let ndc = vec4f(tuv.x * 2.0 - 1.0, 1.0 - tuv.y * 2.0, best, 1.0);
  let cc = T.toCur * ndc;
  let pc = T.toPrev * ndc;
  // (the depth to remember here, and the one last frame should have had: linear view distance in metres for
  // perspective — cc.w is always 1.0 there, so reconstruct 1 / dot(T.iw, ndc) and scale pc.w by it — or the
  // depth itself in orthographic; 0 the sky)
  let ortho = T.o.z > 0.5;
  let sky = best <= 0.0;
  let rawDist = select(1.0 / max(dot(T.iw, ndc), 1e-9), cc.z / max(cc.w, 1e-9), ortho);
  let dist = select(min(rawDist, 6.0e4), rawDist, ortho);
  let dNow = select(dist, 0.0, sky);
  var dWas = select(select(min(pc.w * rawDist, 6.0e4), pc.z / max(pc.w, 1e-9), ortho), 0.0, sky);
  var reset = T.jitter.z > 0.5;
  // (the reactive mask's share of this frame here (taaureactive.wgsl's entries; 0 from the others), up to T.m.z: never
  // all of it, or the jitter would flicker there)
  let rx = select(0.0, clamp(react * T.m.y, 0.0, T.m.z), react > 0.0);
  var huv = uv;
  // (a moving draw's own motion, where the surface that wrote it is the one in the depth buffer: a static draw in
  // front of it writes nothing and is reprojected by the camera. Both motion texels and history alpha store view
  // distance in metres in perspective (depth in orthographic) so disoccluded foreground/background pixels reject cleanly)
  let own = !sky && mv.w > 0.0 && abs(mv.w - rawDist) <= T.m.x * max(rawDist, 1e-4);
  if (own) {
    if (!ortho && mv.z <= 1e-6) { reset = true; }
    else {
      huv = uv - mv.xy;
      dWas = select(min(mv.z, 6.0e4), mv.z, ortho);
    }
  } else if (pc.w <= 1e-6 || cc.w <= 1e-6) { reset = true; }
  else {
    let cu = vec2f(cc.x / cc.w * 0.5 + 0.5, 0.5 - cc.y / cc.w * 0.5);
    let pu = vec2f(pc.x / pc.w * 0.5 + 0.5, 0.5 - pc.y / pc.w * 0.5);
    huv = uv - (cu - pu);
  }
  if (any(huv < vec2f(0.0)) || any(huv > vec2f(1.0))) { reset = true; }
  // (the depth the history remembers round there: kept if any of the four texels under it agrees — an edge's own
  // neighbours do — dropped if none does: what moved by itself, what was uncovered, what came in front. Also checked
  // in pure sky and on moving draws' own silhouettes against the sky so fast-moving feathers/eyes never smear or tear
  // across the sky, while static silhouettes against the sky keep skipping it to avoid thin-foliage shimmer)
  let hdim = vec2i(textureDimensions(taauHist));
  if (!reset && T.o.w > 0.0 && (!anySky || sky || own)) {
    let h0 = vec2i(floor(huv * vec2f(hdim) - 0.5));
    var agree = false;
    for (var k = 0; k < 4; k++) {
      let hd = textureLoad(taauHist, clamp(h0 + vec2i(k & 1, k >> 1), vec2i(0), hdim - 1), 0).a;
      let same = select(abs(hd - dWas) <= T.o.w * max(dWas, 1e-4), hd <= 0.0, sky);
      agree = agree || same;
    }
    if (!agree) { reset = true; }
  }
  // (the forward splat's verdict, but not on a moving draw's own surface: its motion target follows it)
  let spDrop = !reset && !own && (sk.x > 0.5 || sk.y > 0.5);
  if (spDrop) { reset = true; }
  var outT = curW;
  if (!reset) {
    let mpx = length((uv - huv) * vec2f(outDim));
    // Sub-pixel static edge / specular stability: only active when motion is tiny and non-reactive (preserves fast motion!)
    let stillK = (1.0 - smoothstep(0.15, 1.15, mpx)) * (1.0 - smoothstep(0.02, 0.20, rx));
    let hiContrast = smoothstep(0.035, 0.22, sigma.x);
    let g = T.k.y + 0.30 * stab * stillK * hiContrast;
    let blo9 = max(lo, mean - sigma * g);
    let bhi9 = min(hi, mean + sigma * g);
    let blo5 = max(lo5, mean5 - sigma5 * g);
    let bhi5 = min(hi5, mean5 + sigma5 * g);
    let bloR = mix(blo9, 0.5 * (blo9 + blo5), stab);
    let bhiR = mix(bhi9, 0.5 * (bhi9 + bhi5), stab);
    let blo = min(bloR, bhiR);
    let bhi = max(bloR, bhiR);

    var h = histCR(huv);
    if (!finite3(h)) { h = itm(cur); }
    let hy = toYCoCg(tm(h));
    let cy = toYCoCg(cur);
    let clipped = clipBox(hy, blo, bhi, cy);
    // (how far the history lay beyond the neighbourhood, in its spread: detail that changed in place — a window that
    // streamed in, a light switched on — can pass a box that spans both it and its surround; past a little, let it go)
    let beyond = max(max(blo - hy, hy - bhi), vec3f(0.0)) / max(sigma, vec3f(1e-3));
    let fadeK = smoothstep(0.1, 0.6, max(beyond.x, max(beyond.y, beyond.z)));
    // (this frame's share: the least where a sample fell right on the pixel; more where history was clipped hard —
    // something changed there — and less of it where the samples fell far from the pixel, when upscaling)
    let moved = length(clipped - hy) / max(clipped.x + 0.02, 0.02);
    // (where the history's being replaced — what's there changed — this frame's smooth upsample takes over, not its
    // sharp samples: those help only piled up over frames)
    let staticDamp = 1.0 - 0.50 * stab * stillK * hiContrast * (1.0 - smoothstep(0.25, 0.85, fadeK));
    let reject = max(clamp(moved * T.k.z * staticDamp, 0.0, 0.6), fadeK * 0.6);
    var a = T.k.x * max(conf, 0.02);
    a = mix(a, 0.5, reject);
    a *= mix(1.0, 0.68, stab * stillK * hiContrast * (1.0 - smoothstep(0.15, 0.65, fadeK)));
    // (and less history the faster it moves: every reprojection resamples it — a little softer each time)
    a = 1.0 - (1.0 - a) * exp(-mpx * 0.025);
    // (and this frame's colour where something translucent that moves by itself was drawn over the pixel — falling
    // water, spray: marks the history can't follow, since they write no depth and no motion)
    a = 1.0 - (1.0 - a) * (1.0 - rx);
    let curB = mix(curW, curN, conf * (1.0 - reject / 0.6));
    outT = mix(fromYCoCg(clipped), curB, a);
  }
  var o = itm(max(outT, vec3f(0.0)));
  if (!finite3(o)) { o = vec3f(0.0); }
  if (T.k.w > 0.5) {
    // (debug: red where the history was dropped, the motion's size in green, blue where a draw's own motion was used,
    // the reactive share in magenta, cyan where the forward splat dropped it)
    o = select(vec3f(0.0, length((uv - huv) * vec2f(outDim)) * 0.5, select(0.0, 2.0, own)), vec3f(4.0, 0.0, select(0.0, 2.0, own)), reset) + vec3f(2.0, 0.0, 2.0) * rx;
    if (spDrop) { o = vec3f(0.0, 3.0, 3.0); }
  }
  textureStore(taauOut, p, vec4f(o, dNow));
}
