#include "weft/frame"
#include "weft/mesh"

@group(1) @binding(0) var<storage, read> verts: array<MeshVertex>;

struct VsOut {
  @builtin(position) pos: vec4f,
  @location(0) worldPos: vec3f,
  @location(1) normal: vec3f,
}

const SUN_DIR = vec3f(-0.42, 0.21, -0.882);

fn hash21(p: vec2f) -> f32 {
  let q = fract(p * vec2f(234.34, 435.345));
  let r = q + dot(q, q + 34.23);
  return fract(r.x * r.y);
}

@vertex fn vs(@builtin(vertex_index) vi: u32) -> VsOut {
  let v = verts[vi];
  let wp = meshPos(v);
  var o: VsOut;
  o.pos = clipAt(wp);
  o.worldPos = wp;
  o.normal = normalize(meshNormal(v));
  return o;
}

@fragment fn fs(i: VsOut) -> @location(0) vec4f {
  let wp = i.worldPos;
  let v = normalize(frame.camPos - wp);
  let sunDir = normalize(SUN_DIR);

  // Subtle wind-driven sand ripples perturbed into the surface normal.
  let rippleCoord = wp.x * 3.1 + wp.z * 1.4 + sin(wp.z * 0.65) * 1.6 + frame.time * 0.12;
  let ripple = sin(rippleCoord);
  let rippleD = cos(rippleCoord) * 0.085;
  let n = normalize(i.normal + vec3f(rippleD, 0.0, rippleD * 0.45));

  let ndl = max(dot(n, sunDir), 0.0);
  let wrap = max((dot(n, sunDir) + 0.25) / 1.25, 0.0);
  let h = normalize(sunDir + v);

  // Warm sunlit golden sand vs cool rose-violet slip-face shadow.
  let litSand = vec3f(0.95, 0.68, 0.36);
  let shadeSand = vec3f(0.32, 0.22, 0.24);
  let crestTint = mix(litSand, vec3f(1.08, 0.80, 0.48), ripple * 0.12 + 0.12);
  var col = mix(shadeSand, crestTint, smoothstep(0.0, 0.9, wrap)) * (0.45 + 1.05 * ndl + 0.35 * max(n.y, 0.0));

  // Fine drifting quartz glints catching the low sun.
  let cell = floor(wp.xz * 7.5);
  let rnd = hash21(cell);
  let sparkle = pow(max(dot(n, h), 0.0), 42.0) * smoothstep(0.965, 0.998, rnd);
  col += vec3f(2.4, 1.9, 1.15) * sparkle * (0.6 + 0.4 * sin(frame.time * 3.5 + rnd * 40.0));

  // Low shimmering wind veil near the ground.
  let dist = length(wp - frame.camPos);
  let blow = smoothstep(0.0, 1.0, sin(wp.x * 0.18 + wp.z * 0.09 - frame.time * 1.4)) * exp(-max(wp.y + 4.0, 0.0) * 0.06);
  col += vec3f(0.28, 0.18, 0.09) * blow * 0.22;

  // Distance desert dust haze seamlessly meeting the golden horizon.
  let fog = smoothstep(45.0, 185.0, dist);
  col = mix(col, vec3f(1.42, 0.86, 0.48), fog * 0.92);

  return vec4f(col, 1.0);
}
