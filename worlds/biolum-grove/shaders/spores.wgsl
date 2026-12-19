#include "weft/frame"

struct SporeSeed {
  origin: vec4f, // xyz: anchor, w: radius
  phase: vec4f,  // x: phase, y: speed, z: size, w: hueMix
}

@group(1) @binding(0) var<storage, read> seeds: array<SporeSeed>;

struct VsOut {
  @builtin(position) pos: vec4f,
  @location(0) quadUv: vec2f,
  @location(1) tint: vec3f,
  @location(2) flicker: f32,
}

@vertex fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VsOut {
  let s = seeds[ii];
  let t = frame.time * s.phase.y + s.phase.x;
  let center = s.origin.xyz + vec3f(
    sin(t * 0.9) * s.origin.w,
    sin(t * 1.3 + s.phase.x) * 1.4 + 0.4 * cos(t * 0.5),
    cos(t * 0.7) * s.origin.w,
  );

  // Two-triangle billboard facing the camera.
  let corners = array<vec2f, 6>(
    vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0),
    vec2f(-1.0, -1.0), vec2f(1.0, 1.0), vec2f(-1.0, 1.0),
  );
  let c = corners[vi];
  let sz = s.phase.z;
  let wp = center + frame.camRight * (c.x * sz) + frame.camUp * (c.y * sz);

  var o: VsOut;
  o.pos = clipAt(wp);
  o.quadUv = c;
  o.tint = mix(vec3f(0.18, 1.65, 1.05), vec3f(0.28, 1.20, 1.85), s.phase.w);
  o.flicker = 0.45 + 0.55 * sin(frame.time * 2.8 + s.phase.x * 5.0);
  return o;
}

@fragment fn fs(i: VsOut) -> @location(0) vec4f {
  let r2 = dot(i.quadUv, i.quadUv);
  if (r2 > 1.0) {
    discard;
  }
  let glow = pow(1.0 - r2, 2.5) * i.flicker;
  return vec4f(i.tint * glow * 1.2, glow);
}
