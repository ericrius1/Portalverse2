#include "weft/frame"
#include "weft/mesh"

struct GroveParams {
  playerPos: vec4f,
}

@group(1) @binding(0) var<storage, read> verts: array<MeshVertex>;
@group(1) @binding(1) var<uniform> params: GroveParams;

struct VsOut {
  @builtin(position) pos: vec4f,
  @location(0) worldPos: vec3f,
  @location(1) normal: vec3f,
  @location(2) color: vec4f,
  @location(3) @interpolate(flat) mat: u32,
}

@vertex fn vs(@builtin(vertex_index) vi: u32) -> VsOut {
  let v = verts[vi];
  let wp = meshPos(v);
  var o: VsOut;
  o.pos = clipAt(wp);
  o.worldPos = wp;
  o.normal = normalize(meshNormal(v));
  o.color = meshColor(v);
  o.mat = v.mat;
  return o;
}

@fragment fn fs(i: VsOut) -> @location(0) vec4f {
  let wp = i.worldPos;
  let n = normalize(i.normal);
  let v = normalize(frame.camPos - wp);
  let moonDir = normalize(vec3f(-0.3, 0.85, -0.4));
  let ndl = max(dot(n, moonDir), 0.0);
  let ndv = max(dot(n, v), 0.0);
  let fresnel = pow(1.0 - ndv, 3.0);

  let dPlayer = length(wp.xz - params.playerPos.xz);
  let playerGlow = params.playerPos.w * exp(-dPlayer * dPlayer * 0.025);

  var col = vec3f(0.0);

  // mat 0: mossy forest floor + stone path + flowing mycelial veins
  if (i.mat == 0u) {
    let p = wp.xz;
    let mossNoise = sin(p.x * 0.35 + p.y * 0.28) * cos(p.x * -0.22 + p.y * 0.41);
    let stoneGrain = sin(p.x * 1.4 - p.y * 0.95) * 0.5 + 0.5;
    let pathMask = 1.0 - smoothstep(2.7, 4.3, abs(p.x));
    let edgeRibbon = smoothstep(2.4, 3.7, abs(p.x)) * (1.0 - smoothstep(4.2, 6.8, abs(p.x)));

    let mossBase = mix(vec3f(0.015, 0.045, 0.040), vec3f(0.025, 0.085, 0.065), mossNoise * 0.5 + 0.5);
    let stoneBase = mix(vec3f(0.045, 0.065, 0.072), vec3f(0.075, 0.105, 0.115), stoneGrain);
    let base = mix(mossBase, stoneBase, pathMask);

    let veinWave = sin(p.y * 0.42 - frame.time * 1.15 + sin(p.x * 0.95) * 1.35);
    let veinSharp = pow(clamp(1.0 - abs(veinWave), 0.0, 1.0), 6.0);
    let pulse = 0.68 + 0.32 * sin(p.y * 0.18 - frame.time * 1.6);
    let glowTint = mix(vec3f(0.08, 1.05, 0.68), vec3f(0.14, 0.85, 1.25), stoneGrain);
    let fade = 1.0 - smoothstep(24.0, 72.0, length(p));
    let veins = glowTint * veinSharp * (edgeRibbon * 1.15 + 0.14) * pulse * fade * (1.0 + playerGlow * 1.1);

    col = base * (0.55 + ndl * 0.6) + veins;
  }
  // mat 1: fluted redwood bark
  else if (i.mat == 1u) {
    let angle = atan2(n.z, n.x);
    let furrow = 0.5 + 0.5 * sin(angle * 11.0 + sin(wp.y * 0.45) * 1.2);
    let bark = mix(vec3f(0.055, 0.028, 0.020), vec3f(0.14, 0.068, 0.042), furrow);
    let rootGlow = exp(-max(wp.y, 0.0) * 0.32) * (0.45 + 0.55 * sin(frame.time * 0.9 + wp.z * 0.25));
    let rim = vec3f(0.08, 0.68, 0.56) * fresnel * 0.45;
    let mossLichen = vec3f(0.06, 0.55, 0.38) * rootGlow * (0.3 + playerGlow * 0.4) * (1.0 - furrow * 0.5);
    col = bark * (0.42 + ndl * 0.9) + rim + mossLichen;
  }
  // mat 2: deep redwood canopy foliage
  else if (i.mat == 2u) {
    let shade = 0.55 + 0.45 * clamp(n.y, 0.0, 1.0);
    let auroraCatch = vec3f(0.08, 0.55, 0.42) * fresnel * 0.6;
    col = i.color.rgb * shade * (0.5 + ndl * 0.8) + auroraCatch;
  }
  // mat 3: reactive bioluminescent mushroom caps
  else {
    let pulse = 0.78 + 0.22 * sin(frame.time * 2.1 + wp.z * 0.6 + wp.x * 0.9);
    let boost = 1.15 + playerGlow * 2.6;
    let rim = 0.45 + 0.95 * fresnel;
    col = i.color.rgb * pulse * boost * rim;
  }

  // Nocturnal teal mist blending distant trunks into the horizon.
  let dist = length(wp - frame.camPos);
  let fog = 1.0 - exp(-dist * dist * 0.00018);
  col = mix(col, vec3f(0.02, 0.075, 0.078), clamp(fog, 0.0, 0.88));

  return vec4f(col, 1.0);
}
