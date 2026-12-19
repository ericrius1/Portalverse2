#include "weft/frame"
#include "weft/mesh"

@group(1) @binding(0) var<storage, read> verts: array<MeshVertex>;
@group(1) @binding(1) var stoneTex: texture_2d<f32>;

struct VsOut {
  @builtin(position) pos: vec4f,
  @location(0) worldPos: vec3f,
  @location(1) normal: vec3f,
  @location(2) uv: vec2f,
  @location(3) @interpolate(flat) mat: u32,
}

const SUN_DIR = vec3f(-0.42, 0.21, -0.882);

@vertex fn vs(@builtin(vertex_index) vi: u32) -> VsOut {
  let v = verts[vi];
  let wp = meshPos(v);
  var o: VsOut;
  o.pos = clipAt(wp);
  o.worldPos = wp;
  o.normal = normalize(meshNormal(v));
  o.uv = meshUV(v);
  o.mat = v.mat;
  return o;
}

@fragment fn fs(i: VsOut) -> @location(0) vec4f {
  let wp = i.worldPos;
  let n = normalize(i.normal);
  let v = normalize(frame.camPos - wp);
  let sunDir = normalize(SUN_DIR);
  let ndl = max(dot(n, sunDir), 0.0);
  let fresnel = pow(1.0 - max(dot(n, v), 0.0), 4.0);

  // Sample the compressed KTX2 stratified sandstone detail texture.
  let tex = textureSample(stoneTex, samp_repeat, i.uv * 0.22).rgb;
  let skyFill = mix(vec3f(0.45, 0.26, 0.16), vec3f(0.32, 0.44, 0.72), n.y * 0.5 + 0.5);
  let sunCol = vec3f(2.4, 1.65, 0.96);

  var col = tex * (skyFill * 0.72 + sunCol * ndl * 0.92) + vec3f(1.2, 0.74, 0.36) * fresnel * 0.28;

  // mat 1: inlaid gilded sun-band accent along arch keystones.
  if (i.mat == 1u) {
    let pulse = 0.85 + 0.15 * sin(frame.time * 1.6 + wp.z * 0.25);
    col = mix(col, vec3f(1.75, 1.12, 0.42) * pulse, 0.82);
  }

  let dist = length(wp - frame.camPos);
  let fog = smoothstep(45.0, 185.0, dist);
  col = mix(col, vec3f(1.42, 0.86, 0.48), fog * 0.85);

  return vec4f(col, 1.0);
}
