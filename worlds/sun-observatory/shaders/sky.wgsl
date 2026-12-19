#include "weft/frame"
#include "weft/fullscreen"

const SUN_DIR = vec3f(0.28, 0.22, -0.935);

fn hash21(p: vec2f) -> f32 {
  let q = fract(p * vec2f(123.34, 456.21));
  let r = q + dot(q, q + 45.32);
  return fract(r.x * r.y);
}

fn valueNoise(p: vec2f) -> f32 {
  let i = floor(p);
  let f = fract(p);
  let u = f * f * (3.0 - 2.0 * f);
  let a = hash21(i);
  let b = hash21(i + vec2f(1.0, 0.0));
  let c = hash21(i + vec2f(0.0, 1.0));
  let d = hash21(i + vec2f(1.0, 1.0));
  return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

@fragment fn fs(i: FullscreenOut) -> @location(0) vec4f {
  let d = viewRay(i.uv);
  let sunDir = normalize(SUN_DIR);
  let h = clamp(d.y * 0.5 + 0.5, 0.0, 1.0);
  let up = clamp(d.y, 0.0, 1.0);

  let nadirCol = vec3f(0.26, 0.14, 0.28);
  let horizonCol = vec3f(1.55, 0.72, 0.34);
  let roseCol = vec3f(0.86, 0.36, 0.42);
  let twilightCol = vec3f(0.14, 0.18, 0.42);
  let zenithCol = vec3f(0.03, 0.05, 0.18);

  var col = mix(nadirCol, horizonCol, smoothstep(0.32, 0.50, h));
  col = mix(col, roseCol, smoothstep(0.02, 0.20, up));
  col = mix(col, twilightCol, smoothstep(0.16, 0.52, up));
  col = mix(col, zenithCol, smoothstep(0.45, 0.92, up));

  // Warm atmospheric horizon glow toward the sun azimuth.
  let sunDot = max(dot(d, sunDir), 0.0);
  let band = exp(-abs(d.y) * 9.0);
  col += vec3f(1.4, 0.62, 0.22) * band * (0.32 + 0.9 * pow(sunDot, 3.0));

  // Sun halo and HDR solar disc.
  let mie = pow(sunDot, 12.0) * 0.7 + pow(sunDot, 96.0) * 2.2;
  let disc = smoothstep(0.9982, 0.9994, dot(d, sunDir));
  col += vec3f(1.0, 0.80, 0.46) * mie;
  col += vec3f(7.5, 5.2, 2.8) * disc;

  // High cirrus wisps drifting softly across the sunset dome.
  if (d.y > 0.03) {
    let cuv = d.xz / (d.y + 0.22) * 1.4 + vec2f(frame.time * 0.012, -frame.time * 0.008);
    let w1 = valueNoise(cuv * 1.6);
    let w2 = valueNoise(cuv * 3.7 + vec2f(5.2, 1.3));
    let wisp = smoothstep(0.56, 0.86, w1 * 0.68 + w2 * 0.32) * smoothstep(0.03, 0.28, d.y) * (1.0 - smoothstep(0.65, 0.95, d.y));
    let wispLit = mix(vec3f(0.95, 0.50, 0.45), vec3f(1.9, 1.25, 0.72), pow(sunDot, 2.0));
    col = mix(col, wispLit, wisp * 0.42);
  }

  // Faint twilight stars near the zenith.
  if (d.y > 0.30) {
    let cell = floor(d.xz / max(d.y, 0.15) * 95.0);
    let rnd = hash21(cell);
    let twinkle = 0.65 + 0.35 * sin(frame.time * 2.4 + rnd * 60.0);
    let star = step(0.9965, rnd) * smoothstep(0.30, 0.72, d.y) * twinkle;
    col += vec3f(0.9, 0.95, 1.2) * star * 1.2;
  }

  return vec4f(max(col, vec3f(0.0)), 1.0);
}
