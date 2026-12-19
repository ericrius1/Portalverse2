// TAAU with a reactive mask (taau.ts, TaauOptions.reactive): the resolves of taau.wgsl and taaumotion.wgsl, given the
// mask that translucent draws moving by themselves write (DrawOptions.reactive: their coverage, piled up 'over'). Where
// it's set the history gives way to this frame's colour (T.m.y its gain, T.m.z the most it lets in): falling water's
// marks, spray, sparks write no depth and so no motion, and a history reprojected by the camera smears them. A file of
// its own so an app without a mask is given the other files' code as it was.
#include "./taaumotion.wgsl"

// (single-sample, the render size: an MSAA scene's multisampled mask resolved into it, as its colour is)
@group(3) @binding(11) var taauReactive: texture_2d<f32>;

/** the mask round output pixel p: the most of the four render texels nearest its (jittered) position — one gather, so
 *  a pixel at a translucent thing's edge doesn't flip in and out of it with the jitter */
fn taauReactiveAt(p: vec2i, outDim: vec2i, inDim: vec2i) -> f32 {
  let inF = vec2f(inDim);
  let uv = ((vec2f(p) + 0.5) / vec2f(outDim) * inF + vec2f(T.jitter.x, -T.jitter.y)) / inF;
  let r = textureGather(0, taauReactive, samp_linear, uv);
  return max(max(r.x, r.y), max(r.z, r.w));
}

@compute @workgroup_size(8, 8) fn resolveR(@builtin(global_invocation_id) id: vec3u) {
  let outDim = vec2i(textureDimensions(taauOut));
  let p = vec2i(id.xy);
  if (any(p >= outDim)) { return; }
  let inDim = vec2i(textureDimensions(taauSrc));
  let ic = taauCorner(p, outDim, inDim);
  var z: array<f32, 9>;
  for (var k = 0; k < 9; k++) { z[k] = textureLoad(taauDepth, clamp(ic + vec2i(k % 3 - 1, k / 3 - 1), vec2i(0), inDim - 1), 0); }
  resolveAt(p, outDim, inDim, z, taauReactiveAt(p, outDim, inDim), vec2f(0.0));
}
@compute @workgroup_size(8, 8) fn resolveRMS(@builtin(global_invocation_id) id: vec3u) {
  let outDim = vec2i(textureDimensions(taauOut));
  let p = vec2i(id.xy);
  if (any(p >= outDim)) { return; }
  let inDim = vec2i(textureDimensions(taauSrc));
  let ic = taauCorner(p, outDim, inDim);
  var z: array<f32, 9>;
  for (var k = 0; k < 9; k++) { z[k] = textureLoad(taauDepthMS, clamp(ic + vec2i(k % 3 - 1, k / 3 - 1), vec2i(0), inDim - 1), 0); }
  let c0 = clamp(ic, vec2i(0), inDim - 1);
  z[4] = taauCenterMS(c0, z[4]).x;
  resolveAt(p, outDim, inDim, z, taauReactiveAt(p, outDim, inDim), vec2f(0.0));
}
@compute @workgroup_size(8, 8) fn resolveObjR(@builtin(global_invocation_id) id: vec3u) {
  let outDim = vec2i(textureDimensions(taauOut));
  let p = vec2i(id.xy);
  if (any(p >= outDim)) { return; }
  let inDim = vec2i(textureDimensions(taauSrc));
  let ic = taauCorner(p, outDim, inDim);
  var z: array<f32, 9>;
  for (var k = 0; k < 9; k++) { z[k] = textureLoad(taauDepth, clamp(ic + vec2i(k % 3 - 1, k / 3 - 1), vec2i(0), inDim - 1), 0); }
  let bi = taauNearest(z);
  let mt = clamp(ic + vec2i(bi % 3 - 1, bi / 3 - 1), vec2i(0), vec2i(textureDimensions(taauMotion)) - 1);
  resolveAtObj(p, outDim, inDim, z, textureLoad(taauMotion, mt, 0), taauReactiveAt(p, outDim, inDim), vec2f(0.0));
}
@compute @workgroup_size(8, 8) fn resolveObjRMS(@builtin(global_invocation_id) id: vec3u) {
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
  resolveAtObj(p, outDim, inDim, z, textureLoad(taauMotionMS, mt, ms), taauReactiveAt(p, outDim, inDim), vec2f(0.0));
}
