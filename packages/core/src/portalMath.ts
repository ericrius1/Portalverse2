// Portal maths, free of the DOM and the GPU: the pose a portal carries you to, when you have walked through one, when
// one is worth drawing, and the oblique reversed-Z projection that clips a portal's view at its doorway.
//
// Conventions (the same as weft's Camera): yaw 0 looks down -Z, positive yaw turns left (counter-clockwise seen from
// above), pitch up is positive. Matrices are column-major Float32Array(16). Reversed-Z with an infinite far plane:
// depth 1 at the near plane, 0 at infinity, and WebGPU keeps 0 <= z_clip <= w_clip.
import { PORTAL_CENTER_Y } from './layout';

export type Vec3 = readonly [number, number, number] | readonly number[];

/** A portal's place: the floor point at the centre of its opening, and the yaw its inward side faces. */
export interface PortalPose {
  readonly position: Vec3;
  readonly yaw: number;
}

/** The direction a yaw looks along on the ground plane: for a portal, into its room. */
export function portalForward(yaw: number): [number, number, number] {
  return [-Math.sin(yaw), 0, -Math.cos(yaw)];
}

/** The portal's right-hand side, seen from inside the room looking at it from behind (same as the camera's right). */
export function portalRight(yaw: number): [number, number, number] {
  return [Math.cos(yaw), 0, -Math.sin(yaw)];
}

/** Rotate a vector about +Y by `angle` (the same sense as a yaw increase). */
export function rotateY(v: Vec3, angle: number): [number, number, number] {
  const c = Math.cos(angle), s = Math.sin(angle);
  return [v[0] * c + v[2] * s, v[1], -v[0] * s + v[2] * c];
}

/** The yaw change walking through `src` and coming out of `dst`. */
export function portalDeltaYaw(src: PortalPose, dst: PortalPose): number {
  return dst.yaw - (src.yaw + Math.PI);
}

/** Carry a pose through a portal: what stands `d` in front of `src` stands `d` behind `dst`, turned to match, so that
 *  walking into `src` comes out of `dst` walking into its room. */
export function transformAcrossPortal(pos: Vec3, yaw: number, src: PortalPose, dst: PortalPose) {
  const deltaYaw = portalDeltaYaw(src, dst);
  const rel = rotateY([pos[0] - src.position[0], pos[1] - src.position[1], pos[2] - src.position[2]], deltaYaw);
  const position: [number, number, number] = [rel[0] + dst.position[0], rel[1] + dst.position[1], rel[2] + dst.position[2]];
  return { position, yaw: yaw + deltaYaw, deltaYaw };
}

/** The view matrix weft's Camera makes for a pose (roll 0). */
export function viewMatrixFromPose(position: Vec3, yaw: number, pitch: number, out: Float32Array = new Float32Array(16)): Float32Array {
  const cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
  const fx = -sy * cp, fy = sp, fz = -cy * cp;
  const rx = cy, ry = 0, rz = -sy;
  const ux = ry * fz - rz * fy, uy = rz * fx - rx * fz, uz = rx * fy - ry * fx;
  const px = position[0], py = position[1], pz = position[2];
  out[0] = rx; out[1] = ux; out[2] = -fx; out[3] = 0;
  out[4] = ry; out[5] = uy; out[6] = -fy; out[7] = 0;
  out[8] = rz; out[9] = uz; out[10] = -fz; out[11] = 0;
  out[12] = -(rx * px + ry * py + rz * pz);
  out[13] = -(ux * px + uy * py + uz * pz);
  out[14] = fx * px + fy * py + fz * pz;
  out[15] = 1;
  return out;
}

/** Infinite reversed-Z perspective (the same as weft's perspectiveReversed). */
export function perspectiveReversedZ(fovY: number, aspect: number, near: number, out: Float32Array = new Float32Array(16)): Float32Array {
  const f = 1 / Math.tan(fovY / 2);
  out.fill(0);
  out[0] = f / aspect;
  out[5] = f;
  out[11] = -1;
  out[14] = near;
  return out;
}

/** Below this, the far corner barely reaches the kept side: the oblique plane would be degenerate. */
const GRAZING = 1e-4;
/** How far past the frustum's corners the oblique far corner q is taken. */
const CORNER_MARGIN = 1.01;

/**
 * An infinite reversed-Z projection whose near plane is the portal's doorway, so a portal's view never shows what
 * stands between the virtual eye and the destination portal.
 *
 * `planeNormalWorld` points into the destination room, the half-space kept. In clip space, with C the plane in view
 * space (C·p = 0 on it, C·p > 0 on the kept side), row 2 becomes `row3 - C / (C·q)`, where q is the frustum's corner
 * direction at infinity reaching furthest into the kept side. Then:
 *   - points on the plane get z_ndc = 1 (z_clip = w_clip),
 *   - points on the eye's side of the plane get z_ndc > 1 and are clipped (WebGPU keeps z <= w),
 *   - points on the kept side get z_ndc in (0, 1), out to infinity (0 only at q, taken a hair outside the frustum):
 *     the sky is never clipped.
 * Only row 2 changes, so x_ndc and y_ndc are those of the plain projection.
 *
 * Falls back to the plain projection when the eye is not behind the plane by more than `near`, or when no direction
 * in the frustum reaches the kept side at infinity (the doorway is out of view or seen edge-on).
 */
export function buildObliqueReversedZProjection(
  fovY: number,
  aspect: number,
  near: number,
  viewMatrix: ArrayLike<number>,
  planePointWorld: Vec3,
  planeNormalWorld: Vec3,
  out: Float32Array = new Float32Array(16),
): Float32Array {
  perspectiveReversedZ(fovY, aspect, near, out);
  const v = viewMatrix;
  const nwx = planeNormalWorld[0], nwy = planeNormalWorld[1], nwz = planeNormalWorld[2];
  const nl = Math.hypot(nwx, nwy, nwz);
  if (!(nl > 0)) return out;
  // (the view is rigid: its upper 3×3 carries normals as it carries directions)
  const nx = (v[0] * nwx + v[4] * nwy + v[8] * nwz) / nl;
  const ny = (v[1] * nwx + v[5] * nwy + v[9] * nwz) / nl;
  const nz = (v[2] * nwx + v[6] * nwy + v[10] * nwz) / nl;
  const p = planePointWorld;
  const px = v[0] * p[0] + v[4] * p[1] + v[8] * p[2] + v[12];
  const py = v[1] * p[0] + v[5] * p[1] + v[9] * p[2] + v[13];
  const pz = v[2] * p[0] + v[6] * p[1] + v[10] * p[2] + v[14];
  const d = -(nx * px + ny * py + nz * pz);
  // the eye (the view-space origin) gives C·eye = d: behind the doorway, on the side clipped away, d < 0
  const eyeBehind = -d;
  if (!(eyeBehind > near)) return out;
  // (q a hair outside the frustum's corner: the corner itself then lands just above 0, not on it, so float32 rounding
  // never pushes the sky there below 0 and clips it)
  const tanX = CORNER_MARGIN / out[0], tanY = CORNER_MARGIN / out[5];
  // q = (±tanX, ±tanY, -1, 0): row3·q = 1
  const cq = (nx >= 0 ? nx : -nx) * tanX + (ny >= 0 ? ny : -ny) * tanY - nz;
  if (!(cq > GRAZING)) return out;
  const k = 1 / cq;
  out[2] = -k * nx;
  out[6] = -k * ny;
  out[10] = -1 - k * nz;
  out[14] = -k * d;
  return out;
}

/** Whether a step from `prevPos` to `nextPos` (feet) went through the portal's opening from its inward side. */
export function detectPortalCrossing(prevPos: Vec3, nextPos: Vec3, portal: PortalPose, radius: number, centerY: number): boolean {
  const f = portalForward(portal.yaw), o = portal.position;
  const s0 = (prevPos[0] - o[0]) * f[0] + (prevPos[2] - o[2]) * f[2];
  const s1 = (nextPos[0] - o[0]) * f[0] + (nextPos[2] - o[2]) * f[2];
  if (!(s0 > 0 && s1 <= 0)) return false;
  // (where the step meets the doorway's plane: a fast step is judged where it went through, not where it ended)
  const t = s0 / (s0 - s1);
  const cx = prevPos[0] + (nextPos[0] - prevPos[0]) * t;
  const cy = prevPos[1] + (nextPos[1] - prevPos[1]) * t;
  const cz = prevPos[2] + (nextPos[2] - prevPos[2]) * t;
  const r = portalRight(portal.yaw);
  const localX = (cx - o[0]) * r[0] + (cz - o[2]) * r[2];
  const feetY = cy - o[1];
  if (feetY < -0.4 || feetY > centerY + radius) return false;
  return Math.hypot(localX, Math.max(0, feetY + 1.0 - centerY)) < radius - 0.1;
}

/** Whether a portal is worth drawing from this eye: the eye is in front of it, and it is not behind the camera. */
export function isPortalVisible(eyePos: Vec3, camFwd: Vec3, portal: PortalPose, centerY = PORTAL_CENTER_Y, radius = 2.4): boolean {
  const f = portalForward(portal.yaw), o = portal.position;
  const side = (eyePos[0] - o[0]) * f[0] + (eyePos[1] - o[1]) * f[1] + (eyePos[2] - o[2]) * f[2];
  if (!(side > 0.05)) return false;
  const dx = o[0] - eyePos[0], dy = o[1] + centerY - eyePos[1], dz = o[2] - eyePos[2];
  const dl = Math.hypot(dx, dy, dz);
  // (close up the opening fills the view wherever the camera points)
  if (dl < radius * 1.25) return true;
  return (dx * camFwd[0] + dy * camFwd[1] + dz * camFwd[2]) / dl > -0.2;
}
