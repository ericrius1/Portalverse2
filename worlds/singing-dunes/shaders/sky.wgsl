#include "weft/frame"
#include "weft/fullscreen"

const SUN_DIR = vec3f(-0.42, 0.21, -0.882);

@fragment fn fs(i: FullscreenOut) -> @location(0) vec4f {
  let d = viewRay(i.uv);
  let sunDir = normalize(SUN_DIR);
  let up = clamp(d.y, 0.0, 1.0);

  let nadir = vec3f(0.55, 0.34, 0.20);
  let horizon = vec3f(1.52, 0.92, 0.52);
  let midSky = vec3f(0.46, 0.62, 0.92);
  let zenith = vec3f(0.11, 0.24, 0.58);

  var col = mix(nadir, horizon, smoothstep(-0.18, 0.03, d.y));
  col = mix(col, midSky, smoothstep(0.03, 0.34, up));
  col = mix(col, zenith, smoothstep(0.28, 0.92, up));

  // Low-sun atmospheric scattering & glowing dust band.
  let sunDot = max(dot(d, sunDir), 0.0);
  let dustBand = exp(-abs(d.y) * 8.5);
  col += vec3f(1.25, 0.72, 0.35) * dustBand * (0.28 + 0.85 * pow(sunDot, 2.5));

  let halo = pow(sunDot, 16.0) * 0.75 + pow(sunDot, 128.0) * 2.5;
  let disc = smoothstep(0.9985, 0.9995, dot(d, sunDir));
  col += vec3f(1.0, 0.84, 0.52) * halo;
  col += vec3f(8.5, 6.4, 3.6) * disc;

  return vec4f(max(col, vec3f(0.0)), 1.0);
}
