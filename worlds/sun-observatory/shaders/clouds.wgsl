#include "weft/frame"
#include "weft/mesh"

@group(1) @binding(0) var<storage, read> verts: array<MeshVertex>;

struct VsOut {
  @builtin(position) pos: vec4f,
  @location(0) worldPos: vec3f,
  @location(1) billow: f32,
}

fn waveHeight(xz: vec2f, t: f32) -> f32 {
  let p = xz * 0.034;
  let w1 = sin(p.x * 1.4 + t * 0.18) * cos(p.y * 1.25 - t * 0.14);
  let w2 = sin(p.x * 2.6 - p.y * 2.2 + t * 0.24) * 0.5;
  let w3 = cos(p.x * 4.8 + p.y * 4.1 - t * 0.30) * 0.25;
  return w1 * 2.6 + w2 * 1.8 + w3 * 1.0;
}

@vertex fn vs(@builtin(vertex_index) vi: u32) -> VsOut {
  let v = verts[vi];
  var p = meshPos(v);
  let h = waveHeight(p.xz, frame.time);
  p.y += h;
  var o: VsOut;
  o.pos = clipAt(p);
  o.worldPos = p;
  o.billow = clamp((h + 4.4) / 8.8, 0.0, 1.0);
  return o;
}

@fragment fn fs(i: VsOut) -> @location(0) vec4f {
  let p = i.worldPos.xz * 0.055;
  let t = frame.time;
  let fine = sin(p.x * 3.8 + p.y * 2.1 + t * 0.35) * cos(p.x * 1.9 - p.y * 3.6 - t * 0.22);
  let b = clamp(i.billow + fine * 0.12, 0.0, 1.0);

  let shadowCol = vec3f(0.24, 0.13, 0.30);
  let plumCol = vec3f(0.58, 0.26, 0.38);
  let roseCol = vec3f(1.05, 0.48, 0.42);
  let goldCol = vec3f(1.75, 1.08, 0.52);
  let crestCol = vec3f(2.4, 1.85, 1.15);

  var col = mix(shadowCol, plumCol, smoothstep(0.08, 0.36, b));
  col = mix(col, roseCol, smoothstep(0.32, 0.62, b));
  col = mix(col, goldCol, smoothstep(0.56, 0.84, b));
  col = mix(col, crestCol, pow(b, 4.0) * 0.6);

  // Subtle sun-forward silver lining across cloud tops.
  let viewDir = normalize(i.worldPos - frame.camPos);
  let sunDir = normalize(vec3f(0.28, 0.22, -0.935));
  let forward = pow(max(dot(viewDir, sunDir), 0.0), 4.0);
  col += vec3f(1.2, 0.72, 0.36) * forward * smoothstep(0.45, 0.95, b) * 0.55;

  // Atmospheric distance blend into the warm horizon.
  let dist = length(i.worldPos.xz);
  let fog = smoothstep(48.0, 210.0, dist);
  let horizonCol = vec3f(1.38, 0.64, 0.34);
  col = mix(col, horizonCol, fog * 0.85);

  return vec4f(col, 1.0);
}
