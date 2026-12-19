// The portals every room shares: a carved stone-and-bronze arch with an accent-coloured energy edge, and an aperture
// that shows the live view of the room beyond (or a slow swirl in the accent colour while there is none).
#include "weft/frame"
#include "weft/mesh"

struct PortalUniforms {
  model: mat4x4f,
  // rgb: accent colour (linear); a: 1 when `liveTex` holds this frame's view through the portal
  accent: vec4f,
  // x: opening radius, y: opening centre height, z: per-portal phase, w: energy strength
  params: vec4f,
}

@group(1) @binding(0) var<storage, read> verts: array<MeshVertex>;
@group(1) @binding(1) var<uniform> portal: PortalUniforms;
@group(1) @binding(2) var liveTex: texture_2d<f32>;

struct PortalOut {
  @builtin(position) pos: vec4f,
  @location(0) world: vec3f,
  @location(1) normal: vec3f,
  @location(2) color: vec4f,
  @location(3) local: vec3f,
  @location(4) @interpolate(flat) mat: u32,
}

@vertex fn vs_portal(@builtin(vertex_index) vi: u32) -> PortalOut {
  let v = verts[vi];
  let lp = meshPos(v);
  let wp = (portal.model * vec4f(lp, 1.0)).xyz;
  var o: PortalOut;
  o.pos = clipAt(wp);
  o.world = wp;
  o.normal = normalize((portal.model * vec4f(meshNormal(v), 0.0)).xyz);
  o.color = meshColor(v);
  o.local = lp;
  o.mat = v.mat;
  return o;
}

fn hash12(p: vec2f) -> f32 {
  let h = dot(p, vec2f(127.1, 311.7));
  return fract(sin(h) * 43758.5453);
}

// polar position in the opening: x = radius fraction (1 at the rim), y = angle
fn openingPolar(local: vec3f) -> vec2f {
  let d = local.xy - vec2f(0.0, portal.params.y);
  return vec2f(length(d) / max(portal.params.x, 1e-3), atan2(d.y, d.x));
}

// the arch: mat 0 carved stone, mat 1 bronze trim, mat 2 the energy edge round the opening
@fragment fn fs_ring(i: PortalOut) -> @location(0) vec4f {
  let n = normalize(i.normal);
  let toEye = frame.camPos - i.world;
  let v = toEye / max(length(toEye), 1e-4);
  let accent = portal.accent.rgb;
  let t = frame.time;
  let polar = openingPolar(i.local);

  let sun = normalize(vec3f(0.35, 0.82, 0.45));
  let diffuse = max(dot(n, sun), 0.0);
  let sky = 0.5 + 0.5 * n.y;
  let ambient = mix(vec3f(0.10, 0.09, 0.08), vec3f(0.30, 0.32, 0.36), sky);
  let base = i.color.rgb;
  let fresnel = pow(1.0 - clamp(abs(dot(n, v)), 0.0, 1.0), 3.0);
  var col = base * (ambient + diffuse * vec3f(1.0, 0.95, 0.86) * 1.15);

  if (i.mat == 1u) {
    // bronze: a tight highlight and a little of the accent caught in its edges
    let h = normalize(sun + v);
    let spec = pow(max(dot(n, h), 0.0), 48.0);
    col += vec3f(1.0, 0.85, 0.6) * spec * 1.6 + accent * fresnel * 0.35;
  } else if (i.mat == 2u) {
    // energy edge: bands running round the opening, brightest where it's seen edge-on
    let band = 0.5 + 0.5 * sin(polar.y * 7.0 - t * 2.4 + portal.params.z);
    let flicker = 0.85 + 0.15 * sin(t * 9.0 + polar.y * 23.0 + portal.params.z * 3.0);
    let glow = (0.9 + 1.6 * band * band) * flicker * portal.params.w;
    col = col * 0.25 + accent * glow * (1.0 + fresnel * 2.0);
  } else {
    // stone: a faint grain, and the accent where it grazes the surface
    let grain = hash12(floor(i.local.xy * 24.0) + floor(i.local.z * 24.0)) * 0.08 - 0.04;
    col = col * (1.0 + grain) + accent * fresnel * 0.18 * portal.params.w;
  }
  return vec4f(col, 1.0);
}

// the aperture: mat 0 the opening itself, mat 1 the well behind it (it covers the view while the camera's near plane
// cuts the opening, the frame before it walks through)
@fragment fn fs_aperture(i: PortalOut) -> @location(0) vec4f {
  let accent = portal.accent.rgb;
  let t = frame.time;
  let polar = openingPolar(i.local);
  let r = clamp(polar.x, 0.0, 1.0);
  let rim = select(0.0, smoothstep(0.78, 1.0, r), i.mat == 0u);
  let uv = i.pos.xy * frame.invRes;

  var col: vec3f;
  if (portal.accent.a > 0.5) {
    // a slight ripple toward the rim
    let wob = vec2f(cos(polar.y), sin(polar.y)) * rim * rim * 0.006 * sin(t * 3.0 + polar.y * 5.0);
    col = textureSampleLevel(liveTex, samp_linear, clamp(uv + wob, vec2f(0.0), vec2f(1.0)), 0.0).rgb;
  } else {
    let swirl = sin(polar.y * 5.0 + r * 9.0 - t * 1.7 + portal.params.z);
    let swirl2 = sin(polar.y * 3.0 - r * 6.0 + t * 1.1 + portal.params.z * 2.0);
    let core = exp(-r * r * 3.0);
    col = accent * (0.18 + 0.35 * (0.5 + 0.5 * swirl) * (0.6 + 0.4 * swirl2)) + mix(accent, vec3f(1.0), 0.6) * core * 0.35;
  }
  let pulse = 0.75 + 0.25 * sin(polar.y * 12.0 + t * 3.0 + portal.params.z);
  col += accent * rim * rim * pulse * 2.2 * portal.params.w;
  return vec4f(col, 1.0);
}
