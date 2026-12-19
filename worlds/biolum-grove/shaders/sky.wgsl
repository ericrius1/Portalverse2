#include "weft/frame"
#include "weft/fullscreen"

fn hash21(p: vec2f) -> f32 {
  let q = fract(p * vec2f(127.1, 311.7));
  let r = q + dot(q, q + 34.5);
  return fract(r.x * r.y);
}

fn auroraCurtain(d: vec3f, phase: f32, colA: vec3f, colB: vec3f, speed: f32) -> vec3f {
  if (d.y <= 0.04) {
    return vec3f(0.0);
  }
  let p = d.xz / (d.y + 0.35);
  let wave = sin(p.x * 2.2 + p.y * 0.9 + frame.time * speed + phase)
           + 0.45 * sin(p.x * 4.5 - p.y * 1.4 - frame.time * speed * 1.3 + phase * 1.7)
           + 0.25 * cos(p.y * 3.1 + frame.time * speed * 0.7);
  let ribbon = exp(-abs(wave) * 3.4);
  let rays = 0.6 + 0.4 * sin(p.x * 16.0 + frame.time * 0.9 + phase * 3.0);
  let vertFade = smoothstep(0.06, 0.26, d.y) * (1.0 - smoothstep(0.55, 0.92, d.y));
  let tint = mix(colA, colB, smoothstep(-1.0, 1.0, sin(p.x * 1.5 + phase)));
  return tint * ribbon * rays * vertFade;
}

@fragment fn fs(i: FullscreenOut) -> @location(0) vec4f {
  let d = viewRay(i.uv);
  let up = clamp(d.y, 0.0, 1.0);

  let horizon = vec3f(0.025, 0.065, 0.075);
  let mid = vec3f(0.015, 0.032, 0.065);
  let zenith = vec3f(0.008, 0.012, 0.032);

  var col = mix(horizon, mid, smoothstep(0.0, 0.35, up));
  col = mix(col, zenith, smoothstep(0.28, 0.88, up));

  // Crisp nocturnal starfield.
  if (d.y > 0.08) {
    let cell = floor(d.xz / max(d.y, 0.12) * 110.0);
    let rnd = hash21(cell);
    let twinkle = 0.7 + 0.3 * sin(frame.time * 2.2 + rnd * 90.0);
    let star = step(0.9945, rnd) * smoothstep(0.08, 0.35, d.y) * twinkle;
    col += mix(vec3f(0.75, 0.92, 1.25), vec3f(0.8, 1.25, 1.05), fract(rnd * 17.3)) * star * 1.4;
  }

  // Two shimmering emerald/cyan/violet aurora curtains across the canopy.
  col += auroraCurtain(d, 0.4, vec3f(0.10, 1.05, 0.62), vec3f(0.12, 0.72, 1.15), 0.24) * 0.95;
  col += auroraCurtain(d, 2.7, vec3f(0.18, 0.88, 0.76), vec3f(0.46, 0.28, 0.95), -0.18) * 0.7;

  // Soft forest mist glow along the horizon.
  let mist = exp(-abs(d.y) * 10.0);
  col += vec3f(0.03, 0.16, 0.13) * mist;

  return vec4f(max(col, vec3f(0.0)), 1.0);
}
