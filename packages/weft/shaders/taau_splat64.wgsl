// TAAU's forward splat (taau.ts, TaauOptions / params.forwardSplat): only on a device with `atomic-vec2u-min-max`
// (kit.caps.atomic64). The resolve gathers backward: each pixel asks where its surface was last frame and checks the
// depth the history remembers there. Where a thin thing moved by itself (a bird, a leaf, a falling sheet's edge) the
// history round an uncovered pixel can still hold one texel that agrees, and the foreground smears onto what's
// behind it. So, before the resolve, last frame's history depth is carried forward instead: each render texel takes
// the history's depth at its place, puts it back in last frame's view space and through the camera's step into this
// frame's jittered pixels (matrices made in doubles on the CPU from the step alone: taau.ts), and keeps the nearest
// that lands on each of the four pixels round where it lands (so a surface coming nearer, magnified up to twice a
// frame, leaves no holes) in one 64-bit atomic max: reversed-Z depth the high word, so the nearest wins; the low word
// the same surface's depth with the history's dilation taken back off, what the uncovered test reads. The sky (and
// what's past the history's far clamp) is carried too, at infinity, as the least depth there is (the word 1): so a
// pixel nothing landed on is a hole — not known — and never read as sky. The resolve's
// entries here (resolveS…, taau.wgsl's and its siblings' with the splat read as plain words, no extension needed to
// read) then drop the history where every splat round the pixel disagrees with what's there now:
//   uncovered: each splat was nearer than the nearest surface round the pixel now (what stood in front has gone);
//   came in front: the pixel's nearest surface is nearer than each splat (it wasn't here last frame; every one of them
//   known, none a hole).
// A cross of five splats, never one alone: the history's depth is the nearest of 3×3 texels and the jitter moves by
// up to a texel a frame, so one splat can carry an edge a texel or two over; all five can't, at a static edge.
enable atomic_vec2u_min_max;
#include "./taaureactive.wgsl"

// (the same buffer twice: read as plain words by the resolve, written with the atomic max by the splat)
@group(3) @binding(12) var<storage, read> taauSplat: array<vec2u>;
@group(3) @binding(13) var<storage, read_write> taauSplatW: array<atomic<vec2u>>;

// ---------------------------------------------------------------- the splat (render size, before the resolve)
/** how near the history's surface at texel h is: 1 / view distance in perspective (0 the sky, and past the history's far
 *  clamp: its distance there isn't known), the depth itself in orthographic (reversed-Z: larger is nearer) */
fn taauSplatNear(h: vec2i, hdim: vec2i) -> f32 {
  let d = textureLoad(taauHist, clamp(h, vec2i(0), hdim - 1), 0).a;
  if (!(d > 0.0)) { return 0.0; }
  if (T.o.z > 0.5) { return d; }
  if (d >= T.sp.w) { return 0.0; }
  return 1.0 / d;
}
/** last frame's surface at uv (unjittered) and nearness n, in this frame's jittered clip space */
fn taauSplatFwd(uv: vec2f, n: f32) -> vec4f {
  let nd = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
  if (T.o.z > 0.5) {
    let v = T.fwd * vec4f(nd, n, 1.0);
    return T.fwdTo * (v / v.w);
  }
  // (a perspective ray scaled by the view distance: the camera at its origin)
  let r = (T.fwd * vec4f(nd, 1.0, 1.0)).xyz;
  return T.fwdTo * vec4f(r / n, 1.0);
}
/** last frame's sky at uv (or a surface past the far clamp), at infinity, in this frame's jittered clip space */
fn taauSplatFar(uv: vec2f) -> vec4f {
  let nd = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
  if (T.o.z > 0.5) {
    let v = T.fwd * vec4f(nd, 0.0, 1.0);
    return T.fwdTo * (v / v.w);
  }
  return T.fwdTo * vec4f((T.fwd * vec4f(nd, 1.0, 1.0)).xyz, 0.0);
}
/** keep `key` at the four render texels round where clip-space c lands (the nearest high word wins) */
fn taauSplatPut(c: vec4f, inDim: vec2i, key: vec2u) {
  if (c.w <= 1e-9) { return; }
  let q = vec2f(c.x / c.w * 0.5 + 0.5, 0.5 - c.y / c.w * 0.5) * vec2f(inDim) - 0.5;
  if (!all(abs(q) < vec2f(1.0e6))) { return; }
  let t0 = vec2i(floor(q));
  for (var k = 0; k < 4; k++) {
    let t = t0 + vec2i(k & 1, k >> 1);
    if (all(t >= vec2i(0)) && all(t < inDim)) { atomicStoreMax(&taauSplatW[u32(t.y) * u32(inDim.x) + u32(t.x)], key); }
  }
}
/** a reversed-Z depth from clip space: 0 (none) behind the eye or outside the depth range */
fn taauSplatDepth(c: vec4f) -> f32 {
  if (c.w <= 1e-9) { return 0.0; }
  let z = c.z / c.w;
  return select(0.0, z, z > 0.0 && z <= 1.0);
}
@compute @workgroup_size(8, 8) fn splat(@builtin(global_invocation_id) id: vec3u) {
  let inDim = vec2i(textureDimensions(taauSrc));
  let p = vec2i(id.xy);
  if (any(p >= inDim)) { return; }
  let hdim = vec2i(textureDimensions(taauHist));
  // (this texel's own place, so every render texel splats even where the history is smaller than the render)
  let uv = (vec2f(p) + 0.5) / vec2f(inDim);
  let h = vec2i(floor(uv * vec2f(hdim)));
  let n0 = taauSplatNear(h, hdim);
  // (the sky, or past the far clamp: known to be far, the least depth there is, and nothing to erode)
  if (n0 <= 0.0) { taauSplatPut(taauSplatFar(uv), inDim, vec2u(0u, 1u)); return; }
  let c0 = taauSplatFwd(uv, n0);
  let z0 = taauSplatDepth(c0);
  if (z0 <= 0.0) { return; }
  // (the history's depth is the nearest of the 3×3 render texels round each pixel: the farthest of the cross a render
  // texel apart takes that back off, so a gap a few texels wide — sky through leaves — stays a gap)
  let st = max(vec2i(1), vec2i(round(vec2f(hdim) / vec2f(inDim))));
  var nc = n0;
  nc = min(nc, taauSplatNear(h + vec2i(st.x, 0), hdim));
  nc = min(nc, taauSplatNear(h - vec2i(st.x, 0), hdim));
  nc = min(nc, taauSplatNear(h + vec2i(0, st.y), hdim));
  nc = min(nc, taauSplatNear(h - vec2i(0, st.y), hdim));
  let zc = select(0.0, taauSplatDepth(taauSplatFwd(uv, nc)), nc > 0.0);
  taauSplatPut(c0, inDim, vec2u(bitcast<u32>(zc), max(bitcast<u32>(z0), 2u)));
}

// ---------------------------------------------------------------- the resolve's reading of it
/** the splat at render texel i, as written: y the nearest depth's bits that landed there (0 a hole, 1 the sky or far),
 *  x its eroded depth's (0 none) */
fn taauSplatAt(i: vec2i, inDim: vec2i) -> vec2u {
  let t = clamp(i, vec2i(0), inDim - 1);
  return taauSplat[u32(t.y) * u32(inDim.x) + u32(t.x)];
}
/** the verdict round render texel ic (the resolve's corner) given the 3×3 depths there: x 1 uncovered, y 1 came in front */
fn taauSplatVerdict(ic: vec2i, inDim: vec2i, z: array<f32, 9>) -> vec2f {
  if (T.sp.x < 0.5) { return vec2f(0.0); }
  var best = 0.0;
  for (var k = 0; k < 9; k++) { best = max(best, z[k]); }
  let tol = 1.0 + T.sp.y;
  var cov = best > 0.0;
  if (cov && T.o.z < 0.5) {
    // (not past the history's far clamp: there the splat knew no distance, and wrote nothing)
    let tuv = (vec2f(clamp(ic, vec2i(0), inDim - 1)) + 0.5) / vec2f(inDim);
    let dist = 1.0 / max(dot(T.iw, vec4f(tuv.x * 2.0 - 1.0, 1.0 - tuv.y * 2.0, best, 1.0)), 1e-12);
    cov = dist > 0.0 && dist < T.sp.z;
  }
  let s0 = taauSplatAt(ic, inDim);
  let s1 = taauSplatAt(ic + vec2i(1, 0), inDim);
  let s2 = taauSplatAt(ic - vec2i(1, 0), inDim);
  let s3 = taauSplatAt(ic + vec2i(0, 1), inDim);
  let s4 = taauSplatAt(ic - vec2i(0, 1), inDim);
  // (positive floats order as their bits: the least and the most of each word, compared as depths. Uncovered: even the
  // farthest eroded splat was nearer than the nearest surface now. In front: even the nearest splat was farther than
  // it — the sky's word 1 the farthest of all — and none of them a hole, where nothing landed and nothing is known)
  let lo = min(s0, min(min(s1, s2), min(s3, s4)));
  let hi = max(s0, max(max(s1, s2), max(s3, s4)));
  let unc = bitcast<f32>(lo.x) > best * tol;
  cov = cov && lo.y > 0u && select(bitcast<f32>(hi.y), 0.0, hi.y <= 1u) * tol < best;
  return vec2f(select(0.0, 1.0, unc), select(0.0, 1.0, cov));
}

// ---------------------------------------------------------------- the resolves, with the verdict (taau.ts picks these)
fn taauLoadZ(ic: vec2i, inDim: vec2i) -> array<f32, 9> {
  var z: array<f32, 9>;
  for (var k = 0; k < 9; k++) { z[k] = textureLoad(taauDepth, clamp(ic + vec2i(k % 3 - 1, k / 3 - 1), vec2i(0), inDim - 1), 0); }
  return z;
}
fn taauLoadZMS(ic: vec2i, inDim: vec2i) -> array<f32, 9> {
  var z: array<f32, 9>;
  for (var k = 0; k < 9; k++) { z[k] = textureLoad(taauDepthMS, clamp(ic + vec2i(k % 3 - 1, k / 3 - 1), vec2i(0), inDim - 1), 0); }
  return z;
}
@compute @workgroup_size(8, 8) fn resolveS(@builtin(global_invocation_id) id: vec3u) {
  let outDim = vec2i(textureDimensions(taauOut));
  let p = vec2i(id.xy);
  if (any(p >= outDim)) { return; }
  let inDim = vec2i(textureDimensions(taauSrc));
  let ic = taauCorner(p, outDim, inDim);
  let z = taauLoadZ(ic, inDim);
  resolveAt(p, outDim, inDim, z, 0.0, taauSplatVerdict(ic, inDim, z));
}
@compute @workgroup_size(8, 8) fn resolveSMS(@builtin(global_invocation_id) id: vec3u) {
  let outDim = vec2i(textureDimensions(taauOut));
  let p = vec2i(id.xy);
  if (any(p >= outDim)) { return; }
  let inDim = vec2i(textureDimensions(taauSrc));
  let ic = taauCorner(p, outDim, inDim);
  var z = taauLoadZMS(ic, inDim);
  z[4] = taauCenterMS(clamp(ic, vec2i(0), inDim - 1), z[4]).x;
  resolveAt(p, outDim, inDim, z, 0.0, taauSplatVerdict(ic, inDim, z));
}
@compute @workgroup_size(8, 8) fn resolveSObj(@builtin(global_invocation_id) id: vec3u) {
  let outDim = vec2i(textureDimensions(taauOut));
  let p = vec2i(id.xy);
  if (any(p >= outDim)) { return; }
  let inDim = vec2i(textureDimensions(taauSrc));
  let ic = taauCorner(p, outDim, inDim);
  let z = taauLoadZ(ic, inDim);
  let bi = taauNearest(z);
  let mt = clamp(ic + vec2i(bi % 3 - 1, bi / 3 - 1), vec2i(0), vec2i(textureDimensions(taauMotion)) - 1);
  resolveAtObj(p, outDim, inDim, z, textureLoad(taauMotion, mt, 0), 0.0, taauSplatVerdict(ic, inDim, z));
}
@compute @workgroup_size(8, 8) fn resolveSObjMS(@builtin(global_invocation_id) id: vec3u) {
  let outDim = vec2i(textureDimensions(taauOut));
  let p = vec2i(id.xy);
  if (any(p >= outDim)) { return; }
  let inDim = vec2i(textureDimensions(taauSrc));
  let ic = taauCorner(p, outDim, inDim);
  var z = taauLoadZMS(ic, inDim);
  let cs = taauCenterMS(clamp(ic, vec2i(0), inDim - 1), z[4]);
  z[4] = cs.x;
  let bi = taauNearest(z);
  let mt = clamp(ic + vec2i(bi % 3 - 1, bi / 3 - 1), vec2i(0), vec2i(textureDimensions(taauMotionMS)) - 1);
  let ms = select(0, i32(cs.y), bi == 4);
  resolveAtObj(p, outDim, inDim, z, textureLoad(taauMotionMS, mt, ms), 0.0, taauSplatVerdict(ic, inDim, z));
}
@compute @workgroup_size(8, 8) fn resolveSR(@builtin(global_invocation_id) id: vec3u) {
  let outDim = vec2i(textureDimensions(taauOut));
  let p = vec2i(id.xy);
  if (any(p >= outDim)) { return; }
  let inDim = vec2i(textureDimensions(taauSrc));
  let ic = taauCorner(p, outDim, inDim);
  let z = taauLoadZ(ic, inDim);
  resolveAt(p, outDim, inDim, z, taauReactiveAt(p, outDim, inDim), taauSplatVerdict(ic, inDim, z));
}
@compute @workgroup_size(8, 8) fn resolveSRMS(@builtin(global_invocation_id) id: vec3u) {
  let outDim = vec2i(textureDimensions(taauOut));
  let p = vec2i(id.xy);
  if (any(p >= outDim)) { return; }
  let inDim = vec2i(textureDimensions(taauSrc));
  let ic = taauCorner(p, outDim, inDim);
  var z = taauLoadZMS(ic, inDim);
  z[4] = taauCenterMS(clamp(ic, vec2i(0), inDim - 1), z[4]).x;
  resolveAt(p, outDim, inDim, z, taauReactiveAt(p, outDim, inDim), taauSplatVerdict(ic, inDim, z));
}
@compute @workgroup_size(8, 8) fn resolveSObjR(@builtin(global_invocation_id) id: vec3u) {
  let outDim = vec2i(textureDimensions(taauOut));
  let p = vec2i(id.xy);
  if (any(p >= outDim)) { return; }
  let inDim = vec2i(textureDimensions(taauSrc));
  let ic = taauCorner(p, outDim, inDim);
  let z = taauLoadZ(ic, inDim);
  let bi = taauNearest(z);
  let mt = clamp(ic + vec2i(bi % 3 - 1, bi / 3 - 1), vec2i(0), vec2i(textureDimensions(taauMotion)) - 1);
  resolveAtObj(p, outDim, inDim, z, textureLoad(taauMotion, mt, 0), taauReactiveAt(p, outDim, inDim), taauSplatVerdict(ic, inDim, z));
}
@compute @workgroup_size(8, 8) fn resolveSObjRMS(@builtin(global_invocation_id) id: vec3u) {
  let outDim = vec2i(textureDimensions(taauOut));
  let p = vec2i(id.xy);
  if (any(p >= outDim)) { return; }
  let inDim = vec2i(textureDimensions(taauSrc));
  let ic = taauCorner(p, outDim, inDim);
  var z = taauLoadZMS(ic, inDim);
  let cs = taauCenterMS(clamp(ic, vec2i(0), inDim - 1), z[4]);
  z[4] = cs.x;
  let bi = taauNearest(z);
  let mt = clamp(ic + vec2i(bi % 3 - 1, bi / 3 - 1), vec2i(0), vec2i(textureDimensions(taauMotionMS)) - 1);
  let ms = select(0, i32(cs.y), bi == 4);
  resolveAtObj(p, outDim, inDim, z, textureLoad(taauMotionMS, mt, ms), taauReactiveAt(p, outDim, inDim), taauSplatVerdict(ic, inDim, z));
}
