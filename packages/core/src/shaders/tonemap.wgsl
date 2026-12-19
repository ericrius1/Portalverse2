// The last pass: the linear HDR scene to the canvas, through an ACES filmic curve, dithered against banding.
#include "weft/frame"
#include "weft/fullscreen"
#include "weft/output"

override P3: bool = false;

@group(1) @binding(0) var mainColor: texture_2d<f32>;

// Narkowicz's fit of the ACES filmic curve
fn acesFilm(x: vec3f) -> vec3f {
  let a = 2.51;
  let b = 0.03;
  let c = 2.43;
  let d = 0.59;
  let e = 0.14;
  return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3f(0.0), vec3f(1.0));
}

fn ign(p: vec2f) -> f32 {
  return fract(52.9829189 * fract(dot(p, vec2f(0.06711056, 0.00583715))));
}

@fragment fn fs_tonemap(i: FullscreenOut) -> @location(0) vec4f {
  let hdr = textureSampleLevel(mainColor, samp_linear, i.uv, 0.0).rgb;
  let mapped = acesFilm(max(hdr, vec3f(0.0)));
  let encoded = canvasEncode(mapped, P3);
  // (half a step of 8-bit noise: smooth skies without bands)
  let dither = (ign(i.pos.xy) - 0.5) / 255.0;
  return vec4f(encoded + vec3f(dither), 1.0);
}
