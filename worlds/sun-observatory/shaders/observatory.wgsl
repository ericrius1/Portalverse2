#include "weft/frame"
#include "weft/mesh"

struct RingParams {
  model: mat4x4f,
  emissive: vec4f,
}

@group(1) @binding(0) var<storage, read> verts: array<MeshVertex>;
@group(1) @binding(1) var<uniform> params: RingParams;

struct VsOut {
  @builtin(position) pos: vec4f,
  @location(0) worldPos: vec3f,
  @location(1) normal: vec3f,
  @location(2) color: vec4f,
  @location(3) @interpolate(flat) mat: u32,
}

const SUN_DIR = vec3f(0.28, 0.38, -0.88);

@vertex fn vs(@builtin(vertex_index) vi: u32) -> VsOut {
  let v = verts[vi];
  let lp = vec4f(meshPos(v), 1.0);
  let wp = (params.model * lp).xyz;
  let wn = normalize((params.model * vec4f(meshNormal(v), 0.0)).xyz);
  var o: VsOut;
  o.pos = clipAt(wp);
  o.worldPos = wp;
  o.normal = wn;
  o.color = meshColor(v);
  o.mat = v.mat;
  return o;
}

@fragment fn fs(i: VsOut) -> @location(0) vec4f {
  let n = normalize(i.normal);
  let v = normalize(frame.camPos - i.worldPos);
  let l = normalize(SUN_DIR);
  let h = normalize(l + v);
  let ndl = max(dot(n, l), 0.0);
  let ndv = max(dot(n, v), 0.0);
  let fresnel = pow(1.0 - ndv, 4.0);

  let sunCol = vec3f(2.6, 1.85, 1.12);
  let skyFill = vec3f(0.32, 0.38, 0.72);
  let cloudBounce = vec3f(0.68, 0.34, 0.24);
  let hemi = mix(cloudBounce, skyFill, n.y * 0.5 + 0.5);

  var col = vec3f(0.0);
  // mat 0: veined marble, mat 1: brushed brass, mat 2: warm glowing lantern core
  if (i.mat == 0u) {
    let wp = i.worldPos;
    let vein = abs(sin(wp.x * 1.15 + sin(wp.z * 0.72) * 1.4));
    let tileX = smoothstep(0.025, 0.055, abs(fract(wp.x * 0.5 + 0.5) - 0.5));
    let tileZ = smoothstep(0.025, 0.055, abs(fract(wp.z * 0.5 + 0.5) - 0.5));
    let seam = tileX * tileZ;
    let marble = mix(vec3f(0.76, 0.70, 0.65), vec3f(0.95, 0.90, 0.84), smoothstep(0.12, 0.85, vein)) * (0.86 + 0.14 * seam);

    // Subtle inlaid brass compass ring & meridian lines on the deck top.
    var brassMask = 0.0;
    if (n.y > 0.8 && abs(wp.y) < 0.15) {
      let centerLine = 1.0 - smoothstep(0.05, 0.11, abs(wp.x));
      let sideLine = 1.0 - smoothstep(0.06, 0.12, abs(abs(wp.x) - 3.65));
      let r = length(wp.xz);
      let ringOuter = 1.0 - smoothstep(0.08, 0.17, abs(r - 4.4));
      let ringInner = 1.0 - smoothstep(0.05, 0.12, abs(r - 2.1));
      let starAngle = atan2(wp.z, wp.x);
      let star = (1.0 - smoothstep(0.03, 0.09, abs(sin(starAngle * 4.0)))) * step(0.35, r) * (1.0 - smoothstep(4.2, 4.5, r));
      brassMask = clamp(centerLine * 0.7 + sideLine + ringOuter + ringInner * 0.85 + star * 0.65, 0.0, 1.0);
    }

    let albedo = mix(marble, vec3f(0.94, 0.70, 0.26), brassMask);
    let specPow = mix(42.0, 96.0, brassMask);
    let specStr = mix(0.22, 1.35, brassMask);
    let spec = pow(max(dot(n, h), 0.0), specPow) * specStr;
    col = albedo * (hemi * 0.62 + sunCol * ndl * 0.78) + sunCol * spec + mix(vec3f(0.9, 0.6, 0.45), vec3f(1.5, 1.0, 0.45), brassMask) * fresnel * 0.22;
  } else if (i.mat == 1u) {
    let base = i.color.rgb;
    let spec = pow(max(dot(n, h), 0.0), 80.0) * 2.2;
    let rim = vec3f(1.3, 0.82, 0.36) * fresnel * 0.65;
    col = base * (hemi * 0.48 + sunCol * ndl * 0.95) + sunCol * spec + rim;
  } else {
    let pulse = 0.88 + 0.12 * sin(frame.time * 2.6 + i.worldPos.z * 0.4);
    col = params.emissive.rgb * pulse;
  }

  let dist = length(i.worldPos - frame.camPos);
  let fog = smoothstep(55.0, 195.0, dist);
  col = mix(col, vec3f(1.25, 0.62, 0.36), fog * 0.55);

  return vec4f(col, 1.0);
}
