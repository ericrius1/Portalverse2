// A camera is just numbers: position + orientation + projection. Each kit View owns one and writes it into the
// group-0 Frame uniform at the start of every run. Reversed-Z, infinite far plane by default.
import { type V3, type M4, mat4, mat4Mul, mat4Invert, perspectiveReversed, perspectiveReversedFar, orthoReversed, norm, sub, frustumPlanes } from './math';

export interface CameraSnapshot {
  position: V3; yaw: number; pitch: number; roll: number; fovY: number; near: number; far: number;
  ortho: { halfWidth: number; halfHeight: number } | null;
  jitter: [number, number]; shift: [number, number]; viewOverride: M4 | null; projOverride: M4 | null;
  view: M4; proj: M4; viewProj: M4; invViewProj: M4; invProj: M4; invView: M4;
  prevViewProj: M4; viewRel: M4; viewProjRel: M4; invViewProjRel: M4; prevViewProjRel: M4;
  camLo: V3; jitterNdc: [number, number, number, number]; prevRot: M4; prevPos: V3;
  planes: Float32Array; forward: V3; right: V3; up: V3; aspect: number; first: boolean; cuts: number; seams: number;
}

export class Camera {
  position: V3 = [0, 2, 5];
  /** radians: yaw 0 looks down -z, positive yaw turns left (counter-clockwise seen from above); pitch up is positive */
  yaw = 0;
  pitch = 0;
  roll = 0;
  fovY = (60 * Math.PI) / 180;
  near = 0.05;
  /** Infinity = infinite reversed-Z perspective */
  far = Infinity;
  /** orthographic half extents (shadow maps, 2D); when set the camera is orthographic */
  ortho: { halfWidth: number; halfHeight: number } | null = null;
  /** sub-pixel projection offset in pixels (TAA) */
  jitter: [number, number] = [0, 0];
  /** lens shift in normalised device units (x right, y up; 1 = half the frame): an off-axis frustum, the view's axis
   *  kept where it points while the frame slides across the image plane (tiles of a larger frame, a rising front).
   *  Unlike `jitter` it's the camera's own and nothing per-frame resets it. */
  shift: [number, number] = [0, 0];
  /** set to a matrix to bypass yaw/pitch/roll (e.g. light views) */
  viewOverride: M4 | null = null;
  /** set to a reversed-Z projection matrix to bypass fov/aspect/near/far/jitter/shift (e.g. oblique portal clipping) */
  projOverride: M4 | null = null;

  readonly view = mat4();
  readonly proj = mat4();
  readonly viewProj = mat4();
  readonly invViewProj = mat4();
  readonly invProj = mat4();
  readonly invView = mat4();
  readonly prevViewProj = mat4();
  /** camera-relative matrices: the same view with the eye at the origin, for positions given as `p − position` (the
   *  difference taken in doubles on the CPU, or as `(p − camPos) − camLo` on the GPU: shaders/frame.wgsl `fromEye`). Only
   *  differences reach the GPU, so a draw is as sharp a thousand kilometres from the world's origin as beside it. */
  readonly viewRel = mat4();
  readonly viewProjRel = mat4();
  readonly invViewProjRel = mat4();
  /** last frame's viewProj taken about this frame's eye (motion vectors for camera-relative positions) */
  readonly prevViewProjRel = mat4();
  /** what float32 loses of `position`: position − fround(position), per axis (Frame.camPos + Frame.camLo is the eye to
   *  a float's precision of the lost part: under a nanometre at 1,000 km). With `viewOverride` the eye is read back from
   *  that matrix's inverse, a Float32Array: camLo is then what float32 loses of a position already rounded to float32,
   *  0, and the eye is only as good as the matrix (a shadow camera 1,000 km out: 6 cm). Give such a camera a `position`
   *  in doubles and a rotation-only override instead when it must be exact far from the origin */
  readonly camLo: V3 = [0, 0, 0];
  /** the jitter as the projection carries it, in NDC (x right, y up: what `jitter` adds to a point's ndc): this frame's
   *  in xy, last frame's in zw (motion vectors: a point's ndc now minus xy, last frame's minus zw, is where it is without
   *  either frame's jitter; shaders/motion.wgsl). The same as xy after a cut or on the first frame */
  readonly jitterNdc: [number, number, number, number] = [0, 0, 0, 0];
  private prevRot = mat4();
  private prevPos: V3 = [0, 0, 0];
  readonly planes = new Float32Array(24);
  forward: V3 = [0, 0, -1];
  right: V3 = [1, 0, 0];
  up: V3 = [0, 1, 0];
  aspect = 1;
  private first = true;

  /** point the camera from `eye` at `target` (sets position, yaw, pitch; keeps roll) */
  lookAt(eye: ArrayLike<number>, target: ArrayLike<number>) {
    this.position = [eye[0], eye[1], eye[2]];
    const d = norm(sub(target, eye));
    this.yaw = Math.atan2(-d[0], -d[2]);
    this.pitch = Math.asin(Math.max(-1, Math.min(1, d[1])));
    return this;
  }

  /** recompute matrices for a viewport (width, height in pixels) */
  update(width: number, height: number) {
    this.aspect = width / Math.max(1, height);
    // (last frame's matrices, before this frame's overwrite them; its eye is prevPos, kept at the end of the last update)
    if (!this.first) { this.prevViewProj.set(this.viewProj); this.prevRot.set(this.viewProjRel); this.jitterNdc[2] = this.jitterNdc[0]; this.jitterNdc[3] = this.jitterNdc[1]; }
    this.jitterNdc[0] = (this.jitter[0] * 2) / width; this.jitterNdc[1] = (this.jitter[1] * 2) / height;
    if (this.first) { this.jitterNdc[2] = this.jitterNdc[0]; this.jitterNdc[3] = this.jitterNdc[1]; }
    if (this.viewOverride) {
      this.view.set(this.viewOverride);
      mat4Invert(this.view, this.invView);
      const iv = this.invView;
      const rl = Math.sqrt(iv[0] * iv[0] + iv[1] * iv[1] + iv[2] * iv[2]) || 1;
      this.right[0] = iv[0] / rl; this.right[1] = iv[1] / rl; this.right[2] = iv[2] / rl;
      const ul = Math.sqrt(iv[4] * iv[4] + iv[5] * iv[5] + iv[6] * iv[6]) || 1;
      this.up[0] = iv[4] / ul; this.up[1] = iv[5] / ul; this.up[2] = iv[6] / ul;
      const fl = Math.sqrt(iv[8] * iv[8] + iv[9] * iv[9] + iv[10] * iv[10]) || 1;
      this.forward[0] = -iv[8] / fl; this.forward[1] = -iv[9] / fl; this.forward[2] = -iv[10] / fl;
      this.position = [iv[12], iv[13], iv[14]];
    } else {
      const cy = Math.cos(this.yaw), sy = Math.sin(this.yaw), cp = Math.cos(this.pitch), sp = Math.sin(this.pitch);
      const fx = -sy * cp, fy = sp, fz = -cy * cp;
      let rx = cy, ry = 0, rz = -sy;
      let ux = ry * fz - rz * fy, uy = rz * fx - rx * fz, uz = rx * fy - ry * fx;
      if (this.roll) {
        const c = Math.cos(this.roll), s = Math.sin(this.roll);
        const r2x = rx * c + ux * s, r2y = ry * c + uy * s, r2z = rz * c + uz * s;
        ux = r2y * fz - r2z * fy; uy = r2z * fx - r2x * fz; uz = r2x * fy - r2y * fx;
        rx = r2x; ry = r2y; rz = r2z;
      }
      this.forward[0] = fx; this.forward[1] = fy; this.forward[2] = fz;
      this.right[0] = rx; this.right[1] = ry; this.right[2] = rz;
      this.up[0] = ux; this.up[1] = uy; this.up[2] = uz;
      const p = this.position, px = p[0], py = p[1], pz = p[2];
      const v = this.view;
      v[0] = rx; v[1] = ux; v[2] = -fx; v[3] = 0;
      v[4] = ry; v[5] = uy; v[6] = -fy; v[7] = 0;
      v[8] = rz; v[9] = uz; v[10] = -fz; v[11] = 0;
      v[12] = -(rx * px + ry * py + rz * pz);
      v[13] = -(ux * px + uy * py + uz * pz);
      v[14] = fx * px + fy * py + fz * pz;
      v[15] = 1;
      const iv = this.invView;
      iv[0] = rx; iv[1] = ry; iv[2] = rz; iv[3] = 0;
      iv[4] = ux; iv[5] = uy; iv[6] = uz; iv[7] = 0;
      iv[8] = -fx; iv[9] = -fy; iv[10] = -fz; iv[11] = 0;
      iv[12] = px; iv[13] = py; iv[14] = pz; iv[15] = 1;
    }
    if (this.projOverride) {
      this.proj.set(this.projOverride);
    } else {
      if (this.ortho) {
        const { halfWidth: w, halfHeight: h } = this.ortho;
        orthoReversed(-w, w, -h, h, this.near, this.far === Infinity ? 1e4 : this.far, this.proj);
      } else if (this.far === Infinity) {
        perspectiveReversed(this.fovY, this.aspect, this.near, this.proj);
      } else {
        perspectiveReversedFar(this.fovY, this.aspect, this.near, this.far, this.proj);
      }
      if (this.jitter[0] || this.jitter[1] || this.shift[0] || this.shift[1]) {
        // a shift of the whole projection (ndc x += jx): written into the z column for perspective (clip x += jx * w,
        // w = -z), into the translation for orthographic; the TAA's sub-pixel jitter and the lens shift add
        const jx = (this.jitter[0] * 2) / width + this.shift[0], jy = (this.jitter[1] * 2) / height + this.shift[1];
        if (this.ortho) { this.proj[12] += jx; this.proj[13] += jy; }
        else { this.proj[8] -= jx; this.proj[9] -= jy; }
      }
    }
    mat4Mul(this.proj, this.view, this.viewProj);
    mat4Invert(this.viewProj, this.invViewProj);
    mat4Invert(this.proj, this.invProj);
    frustumPlanes(this.viewProj, this.planes);
    // (camera-relative: the view's rotation alone. A lookAt's translation is −R·eye and nothing else, and an override's
    // eye is read back from its inverse just above, so zeroing it leaves the rotation exact)
    this.viewRel.set(this.view); this.viewRel[12] = this.viewRel[13] = this.viewRel[14] = 0;
    mat4Mul(this.proj, this.viewRel, this.viewProjRel);
    mat4Invert(this.viewProjRel, this.invViewProjRel);
    const p = this.position;
    this.camLo[0] = p[0] - Math.fround(p[0]);
    this.camLo[1] = p[1] - Math.fround(p[1]);
    this.camLo[2] = p[2] - Math.fround(p[2]);
    if (this.first) {
      this.prevViewProj.set(this.viewProj);
      this.prevRot.set(this.viewProjRel);
      this.prevPos[0] = p[0]; this.prevPos[1] = p[1]; this.prevPos[2] = p[2];
      this.first = false;
    }
    // last frame's rotation-only matrix times a translation by (this eye − last eye), the difference in doubles: a
    // point at r from this eye is at r + (eye − lastEye) from the last one, so prevViewProjRel · r = prevViewProj · p
    const m = this.prevRot, o = this.prevViewProjRel, d0 = p[0] - this.prevPos[0], d1 = p[1] - this.prevPos[1], d2 = p[2] - this.prevPos[2];
    o.set(m);
    for (let r = 0; r < 4; r++) o[12 + r] = m[12 + r] + (m[r] * d0 + m[4 + r] * d1 + m[8 + r] * d2);
    // (this eye is the next update's last eye)
    this.prevPos[0] = p[0]; this.prevPos[1] = p[1]; this.prevPos[2] = p[2];
  }

  /** forget motion history (after a cut, so motion vectors don't smear; a Taau drops its history too) */
  cut() { this.first = true; this.cuts++; }
  /** floating-origin pure translation shift: carry prevPos by the same offset as position so prevViewProjRel stays exact */
  shiftOrigin(dx: number, dy: number, dz: number) { this.prevPos[0] += dx; this.prevPos[1] += dy; this.prevPos[2] += dz; }
  /** save full camera pose and temporal history so a temporary offscreen view can be restored bit-for-bit */
  snapshot(): CameraSnapshot {
    return {
      position: [this.position[0], this.position[1], this.position[2]],
      yaw: this.yaw, pitch: this.pitch, roll: this.roll, fovY: this.fovY, near: this.near, far: this.far,
      ortho: this.ortho ? { ...this.ortho } : null,
      jitter: [this.jitter[0], this.jitter[1]],
      shift: [this.shift[0], this.shift[1]],
      viewOverride: this.viewOverride ? new Float32Array(this.viewOverride) : null,
      projOverride: this.projOverride ? new Float32Array(this.projOverride) : null,
      view: new Float32Array(this.view), proj: new Float32Array(this.proj),
      viewProj: new Float32Array(this.viewProj), invViewProj: new Float32Array(this.invViewProj),
      invProj: new Float32Array(this.invProj), invView: new Float32Array(this.invView),
      prevViewProj: new Float32Array(this.prevViewProj), viewRel: new Float32Array(this.viewRel),
      viewProjRel: new Float32Array(this.viewProjRel), invViewProjRel: new Float32Array(this.invViewProjRel),
      prevViewProjRel: new Float32Array(this.prevViewProjRel),
      camLo: [this.camLo[0], this.camLo[1], this.camLo[2]],
      jitterNdc: [this.jitterNdc[0], this.jitterNdc[1], this.jitterNdc[2], this.jitterNdc[3]],
      prevRot: new Float32Array(this.prevRot),
      prevPos: [this.prevPos[0], this.prevPos[1], this.prevPos[2]],
      planes: new Float32Array(this.planes),
      forward: [this.forward[0], this.forward[1], this.forward[2]],
      right: [this.right[0], this.right[1], this.right[2]],
      up: [this.up[0], this.up[1], this.up[2]],
      aspect: this.aspect, first: this.first, cuts: this.cuts, seams: this.seams,
    };
  }
  /** restore a snapshot taken by `snapshot()` without perturbing motion vectors or temporal history */
  restore(s: CameraSnapshot) {
    this.position = [s.position[0], s.position[1], s.position[2]];
    this.yaw = s.yaw; this.pitch = s.pitch; this.roll = s.roll; this.fovY = s.fovY; this.near = s.near; this.far = s.far;
    this.ortho = s.ortho ? { ...s.ortho } : null;
    this.jitter = [s.jitter[0], s.jitter[1]];
    this.shift = [s.shift[0], s.shift[1]];
    this.viewOverride = s.viewOverride ? new Float32Array(s.viewOverride) : null;
    this.projOverride = s.projOverride ? new Float32Array(s.projOverride) : null;
    this.view.set(s.view); this.proj.set(s.proj); this.viewProj.set(s.viewProj);
    this.invViewProj.set(s.invViewProj); this.invProj.set(s.invProj); this.invView.set(s.invView);
    this.prevViewProj.set(s.prevViewProj); this.viewRel.set(s.viewRel); this.viewProjRel.set(s.viewProjRel);
    this.invViewProjRel.set(s.invViewProjRel); this.prevViewProjRel.set(s.prevViewProjRel);
    this.camLo[0] = s.camLo[0]; this.camLo[1] = s.camLo[1]; this.camLo[2] = s.camLo[2];
    this.jitterNdc[0] = s.jitterNdc[0]; this.jitterNdc[1] = s.jitterNdc[1];
    this.jitterNdc[2] = s.jitterNdc[2]; this.jitterNdc[3] = s.jitterNdc[3];
    this.prevRot.set(s.prevRot);
    this.prevPos[0] = s.prevPos[0]; this.prevPos[1] = s.prevPos[1]; this.prevPos[2] = s.prevPos[2];
    this.planes.set(s.planes);
    this.forward = [s.forward[0], s.forward[1], s.forward[2]];
    this.right = [s.right[0], s.right[1], s.right[2]];
    this.up = [s.up[0], s.up[1], s.up[2]];
    this.aspect = s.aspect; this.first = s.first; this.cuts = s.cuts; this.seams = s.seams;
  }
  /** how many times it's been cut (temporal filters watch this) */
  cuts = 0;
  /** the picture changed all at once while the camera itself moved on smoothly (the eye through a water's surface: the
   *  air's view to the water's in a frame): temporal filters start their history over, as on a cut, but its motion is
   *  kept (unlike cut(), last frame's matrices still hold) */
  seam() { this.seams++; }
  /** how many seams there have been (temporal filters watch this) */
  seams = 0;

  /** sphere-in-frustum test using the last update's planes */
  sees(c: ArrayLike<number>, r: number) {
    const p = this.planes, cx = c[0], cy = c[1], cz = c[2], nr = -r;
    return !(p[0] * cx + p[1] * cy + p[2] * cz + p[3] < nr)
      && !(p[4] * cx + p[5] * cy + p[6] * cz + p[7] < nr)
      && !(p[8] * cx + p[9] * cy + p[10] * cz + p[11] < nr)
      && !(p[12] * cx + p[13] * cy + p[14] * cz + p[15] < nr)
      && !(p[16] * cx + p[17] * cy + p[18] * cz + p[19] < nr)
      && !(p[20] * cx + p[21] * cy + p[22] * cz + p[23] < nr);
  }

  /** world-space ray through a pixel (for picking) */
  ray(px: number, py: number, width: number, height: number) {
    const x = (px / width) * 2 - 1, y = 1 - (py / height) * 2;
    const m = this.invViewProj;
    const tp = (z: number): V3 => {
      const w = m[3] * x + m[7] * y + m[11] * z + m[15];
      return [(m[0] * x + m[4] * y + m[8] * z + m[12]) / w, (m[1] * x + m[5] * y + m[9] * z + m[13]) / w, (m[2] * x + m[6] * y + m[10] * z + m[14]) / w];
    };
    const a = tp(1), b = tp(0.001);
    return { origin: a, dir: norm(sub(b, a)) };
  }
}
