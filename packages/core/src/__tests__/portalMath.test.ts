import { describe, expect, it } from 'vitest';
import { Camera } from '../../../weft/src/camera';
import { ENTRANCE_Z, EXIT_Z, PORTAL_CENTER_Y, PORTAL_RADIUS } from '../layout';
import {
  buildObliqueReversedZProjection, detectPortalCrossing, isPortalVisible, perspectiveReversedZ, portalDeltaYaw, portalForward,
  portalRight, rotateY, transformAcrossPortal, viewMatrixFromPose,
} from '../portalMath';

const entrance = { position: [0, 0, ENTRANCE_Z] as [number, number, number], yaw: 0 };
const exit = { position: [0, 0, EXIT_Z] as [number, number, number], yaw: Math.PI };

const wrap = (a: number) => Math.atan2(Math.sin(a), Math.cos(a));
const expectVec = (a: ArrayLike<number>, b: ArrayLike<number>, digits = 9) => {
  expect(a.length).toBe(b.length);
  for (let i = 0; i < b.length; i++) expect(a[i]).toBeCloseTo(b[i], digits);
};
const expectAngle = (a: number, b: number) => expect(wrap(a - b)).toBeCloseTo(0, 9);

/** clip = P · V · (p, w) in doubles */
function clipOf(P: ArrayLike<number>, V: ArrayLike<number>, p: readonly number[], w = 1) {
  const v = [0, 0, 0, 0];
  for (let r = 0; r < 4; r++) v[r] = V[r] * p[0] + V[4 + r] * p[1] + V[8 + r] * p[2] + V[12 + r] * w;
  const c = [0, 0, 0, 0];
  for (let r = 0; r < 4; r++) c[r] = P[r] * v[0] + P[4 + r] * v[1] + P[8 + r] * v[2] + P[12 + r] * v[3];
  return { x: c[0], y: c[1], z: c[2], w: c[3] };
}
const ndc = (c: { x: number; y: number; z: number; w: number }) => ({ x: c.x / c.w, y: c.y / c.w, z: c.z / c.w });
/** what WebGPU keeps: -w <= x, y <= w and 0 <= z <= w */
const kept = (c: { x: number; y: number; z: number; w: number }) =>
  c.w > 0 && Math.abs(c.x) <= c.w && Math.abs(c.y) <= c.w && c.z >= 0 && c.z <= c.w;

describe('portalForward / portalRight', () => {
  it('points into the room', () => {
    expectVec(portalForward(0), [0, 0, -1]);
    expectVec(portalForward(Math.PI), [0, 0, 1]);
    expectVec(portalForward(Math.PI / 2), [-1, 0, 0]);
  });
  it('right is the forward turned clockwise seen from above', () => {
    for (const yaw of [0, 0.7, Math.PI, -2.1]) {
      const f = portalForward(yaw), r = portalRight(yaw);
      expect(f[0] * r[0] + f[2] * r[2]).toBeCloseTo(0, 12);
      // forward × right = down (right-handed, y up)
      expect(f[2] * r[0] - f[0] * r[2]).toBeCloseTo(-1, 12);
    }
  });
  it('rotateY turns a yaw forward into the forward of yaw + angle', () => {
    for (const yaw of [0, 1, -2.5]) for (const a of [0.3, Math.PI / 2, -1.2]) expectVec(rotateY(portalForward(yaw), a), portalForward(yaw + a));
  });
});

describe('transformAcrossPortal', () => {
  it('carries a step through an exit onto the next entrance, still walking -Z', () => {
    const t = transformAcrossPortal([0.5, 0.2, EXIT_Z - 0.05], Math.PI * 0.1, exit, entrance);
    expectVec(t.position, [0.5, 0.2, ENTRANCE_Z - 0.05]);
    expectAngle(t.yaw, Math.PI * 0.1);
  });
  it('carries a step back through an entrance onto the previous exit', () => {
    const t = transformAcrossPortal([-1, 0, ENTRANCE_Z + 0.1], Math.PI, entrance, exit);
    expectVec(t.position, [-1, 0, EXIT_Z + 0.1]);
    expectAngle(t.yaw, Math.PI);
  });
  it('turns through a portal at 90 degrees', () => {
    // a side portal at x = 10 whose room lies toward -X; out of it into a room's entrance-like doorway at z = 50
    const src = { position: [10, 0, 0] as [number, number, number], yaw: Math.PI / 2 };
    const dst = { position: [0, 0, 50] as [number, number, number], yaw: 0 };
    const t = transformAcrossPortal([10.2, 0, 0.3], -Math.PI / 2, src, dst);
    expectVec(t.position, [0.3, 0, 49.8]);
    // walking +X (yaw -π/2) comes out walking -Z (yaw 0)
    expectAngle(t.yaw, 0);
    expectAngle(t.deltaYaw, portalDeltaYaw(src, dst));
  });
  it('puts what stands in front of the source behind the destination', () => {
    const src = { position: [3, 1, -4] as [number, number, number], yaw: 0.8 };
    const dst = { position: [-20, 5, 7] as [number, number, number], yaw: -2.2 };
    const p = [3 + portalForward(0.8)[0] * 2, 1.5, -4 + portalForward(0.8)[2] * 2];
    const t = transformAcrossPortal(p, 0, src, dst);
    const f = portalForward(dst.yaw);
    const side = (t.position[0] - dst.position[0]) * f[0] + (t.position[2] - dst.position[2]) * f[2];
    expect(side).toBeCloseTo(-2, 9);
    expect(t.position[1]).toBeCloseTo(5.5, 9);
  });
  it('a round trip comes back where it started', () => {
    const src = { position: [3, 0, -4] as [number, number, number], yaw: 0.8 };
    const dst = { position: [-20, 2, 7] as [number, number, number], yaw: -2.2 };
    const there = transformAcrossPortal([4, 1.68, -3], 0.4, src, dst);
    const back = transformAcrossPortal(there.position, there.yaw, dst, src);
    expectVec(back.position, [4, 1.68, -3]);
    expectAngle(back.yaw, 0.4);
  });
  it('turns velocity the way it turns the view', () => {
    const src = { position: [0, 0, 0] as [number, number, number], yaw: 1.1 };
    const dst = { position: [5, 0, 5] as [number, number, number], yaw: -0.4 };
    const t = transformAcrossPortal([0, 0, 0], 0.3, src, dst);
    expectVec(rotateY(portalForward(0.3), t.deltaYaw), portalForward(t.yaw));
  });
});

describe('viewMatrixFromPose', () => {
  it("matches weft's Camera", () => {
    const cam = new Camera();
    for (const [pos, yaw, pitch] of [[[0, 1.68, 30], 0, 0], [[4, 2, -7], 1.3, -0.4], [[-9, 0.5, 100], -2.7, 1.1]] as const) {
      cam.position = [pos[0], pos[1], pos[2]];
      cam.yaw = yaw;
      cam.pitch = pitch;
      cam.update(1600, 900);
      expectVec(viewMatrixFromPose(pos, yaw, pitch), cam.view, 5);
    }
  });
  it("is what Camera.projOverride carries into the camera's projection", () => {
    const cam = new Camera();
    const view = viewMatrixFromPose([0.3, 1.7, 40], 0.05, 0.1);
    const P = buildObliqueReversedZProjection(1.2, 16 / 9, 0.05, view, [0, 0, ENTRANCE_Z], portalForward(0));
    cam.position = [0.3, 1.7, 40]; cam.yaw = 0.05; cam.pitch = 0.1; cam.projOverride = P;
    cam.update(1600, 900);
    expectVec(cam.proj, P, 6);
  });
});

describe('buildObliqueReversedZProjection', () => {
  const fov = (70 * Math.PI) / 180, aspect = 16 / 9, near = 0.05;
  const planePoint = [0, 0, ENTRANCE_Z] as const;
  const planeNormal = portalForward(0); // into the destination room: -Z
  const eye = [0.4, 1.68, ENTRANCE_Z + 3.2] as const;
  const V = viewMatrixFromPose(eye, 0.12, -0.08);
  const P = buildObliqueReversedZProjection(fov, aspect, near, V, planePoint, planeNormal);
  const plain = perspectiveReversedZ(fov, aspect, near);

  it('changes only row 2 of the plain projection', () => {
    for (let i = 0; i < 16; i++) {
      if (i % 4 === 2) continue;
      expect(P[i]).toBe(plain[i]);
    }
    expect([P[2], P[6], P[10], P[14]]).not.toEqual([plain[2], plain[6], plain[10], plain[14]]);
  });

  it('puts the doorway plane at z_ndc = 1', () => {
    for (const [x, y] of [[0, 0], [0, 2.55], [1.5, 3], [-2, 0.5], [6, 8], [-12, -3]]) {
      const c = clipOf(P, V, [x, y, ENTRANCE_Z]);
      expect(c.w).toBeGreaterThan(0);
      expect(ndc(c).z).toBeCloseTo(1, 5);
    }
  });

  it("clips everything between the eye and the doorway", () => {
    for (const z of [ENTRANCE_Z + 0.02, ENTRANCE_Z + 0.5, ENTRANCE_Z + 1.5, ENTRANCE_Z + 3.1]) {
      for (const [x, y] of [[0.4, 1.68], [0, 0.5], [1, 2.5]]) {
        const c = clipOf(P, V, [x, y, z]);
        if (c.w <= 0) continue;
        expect(c.z).toBeGreaterThan(c.w);
        expect(kept(c)).toBe(false);
      }
    }
  });

  it('keeps everything beyond the doorway in [0, 1), out to great distances', () => {
    const pts: [number, number, number][] = [
      [0, 1.5, ENTRANCE_Z - 0.01], [0, 1.5, ENTRANCE_Z - 1], [1, 2, 0], [-3, 0.2, -30], [5, 20, -500], [-40, 60, -5000], [0, 1, -1e6], [100, 400, -1e7],
    ];
    for (const p of pts) {
      const c = clipOf(P, V, p);
      expect(c.w).toBeGreaterThan(0);
      const z = ndc(c).z;
      expect(z).toBeGreaterThanOrEqual(0);
      expect(z).toBeLessThan(1);
    }
  });

  it('never clips the sky: directions at infinity inside the frustum keep 0 <= z <= w', () => {
    const tanY = Math.tan(fov / 2), tanX = tanY * aspect;
    for (let i = 0; i <= 8; i++) {
      for (let j = 0; j <= 8; j++) {
        // a view-space direction through the frustum, taken back to world space by the view's rotation
        const dv = [(i / 4 - 1) * tanX, (j / 4 - 1) * tanY, -1];
        const dw = [V[0] * dv[0] + V[1] * dv[1] + V[2] * dv[2], V[4] * dv[0] + V[5] * dv[1] + V[6] * dv[2], V[8] * dv[0] + V[9] * dv[1] + V[10] * dv[2]];
        if (dw[0] * planeNormal[0] + dw[1] * planeNormal[1] + dw[2] * planeNormal[2] <= 0) continue;
        const c = clipOf(P, V, dw, 0);
        expect(c.z).toBeGreaterThanOrEqual(-1e-9);
        expect(c.z).toBeLessThanOrEqual(c.w + 1e-9);
      }
    }
  });

  it('leaves x_ndc and y_ndc exactly as the plain projection has them', () => {
    for (const p of [[1, 2, 0], [-3, 0.5, -40], [0.7, 1.9, ENTRANCE_Z - 0.3], [10, -2, -300]]) {
      const a = ndc(clipOf(P, V, p)), b = ndc(clipOf(plain, V, p));
      expect(a.x).toBeCloseTo(b.x, 12);
      expect(a.y).toBeCloseTo(b.y, 12);
    }
  });

  it('works for a side portal seen from a turned, pitched eye', () => {
    const dst = { position: [12, 3, -8] as [number, number, number], yaw: 2.1 };
    const n = portalForward(dst.yaw);
    const e: [number, number, number] = [dst.position[0] - n[0] * 4 + 0.6, dst.position[1] + 1.4, dst.position[2] - n[2] * 4 - 0.3];
    const yaw = dst.yaw + 0.2;
    const V2 = viewMatrixFromPose(e, yaw, 0.25);
    const P2 = buildObliqueReversedZProjection(fov, aspect, near, V2, dst.position, n);
    expect(Array.from(P2)).not.toEqual(Array.from(perspectiveReversedZ(fov, aspect, near)));
    const along = (s: number, x: number, y: number): [number, number, number] => {
      const r = portalRight(dst.yaw);
      return [dst.position[0] + n[0] * s + r[0] * x, dst.position[1] + y, dst.position[2] + n[2] * s + r[2] * x];
    };
    expect(ndc(clipOf(P2, V2, along(0, 0.5, 2))).z).toBeCloseTo(1, 5);
    const behind = clipOf(P2, V2, along(-1, 0.4, 1.5));
    expect(behind.z).toBeGreaterThan(behind.w);
    for (const s of [0.1, 3, 50, 4000]) {
      const z = ndc(clipOf(P2, V2, along(s, 0.2, 2))).z;
      expect(z).toBeGreaterThanOrEqual(0);
      expect(z).toBeLessThan(1);
    }
  });

  it('clips a live view the way the engine builds it', () => {
    // the player stands in a room, 5 m from its exit, looking at it; the view is drawn in the next room
    const playerEye: [number, number, number] = [0.6, 1.68, EXIT_Z + 5];
    const t = transformAcrossPortal(playerEye, 0.1, exit, entrance);
    const V3 = viewMatrixFromPose(t.position, t.yaw, 0);
    const P3 = buildObliqueReversedZProjection(fov, aspect, near, V3, entrance.position, portalForward(entrance.yaw));
    // the next room's arch and anything behind its entrance are cut away; its interior is kept
    const behindEntrance = clipOf(P3, V3, [0, 1.5, ENTRANCE_Z + 1]);
    expect(behindEntrance.z).toBeGreaterThan(behindEntrance.w);
    expect(kept(clipOf(P3, V3, [0, 1.5, 0]))).toBe(true);
  });

  describe('falls back to the plain projection', () => {
    it('when the eye is on the kept side of the doorway', () => {
      const V2 = viewMatrixFromPose([0, 1.68, ENTRANCE_Z - 2], 0, 0);
      expect(Array.from(buildObliqueReversedZProjection(fov, aspect, near, V2, planePoint, planeNormal))).toEqual(Array.from(plain));
    });
    it('when the eye is within the near distance of the doorway', () => {
      const V2 = viewMatrixFromPose([0, 1.68, ENTRANCE_Z + near * 0.5], 0, 0);
      expect(Array.from(buildObliqueReversedZProjection(fov, aspect, near, V2, planePoint, planeNormal))).toEqual(Array.from(plain));
    });
    it('when the doorway is behind the camera', () => {
      const V2 = viewMatrixFromPose([0, 1.68, ENTRANCE_Z + 3], Math.PI, 0);
      expect(Array.from(buildObliqueReversedZProjection(fov, aspect, near, V2, planePoint, planeNormal))).toEqual(Array.from(plain));
    });
    it('when the plane is degenerate', () => {
      expect(Array.from(buildObliqueReversedZProjection(fov, aspect, near, V, planePoint, [0, 0, 0]))).toEqual(Array.from(plain));
    });
  });
});

describe('detectPortalCrossing', () => {
  const R = PORTAL_RADIUS, CY = PORTAL_CENTER_Y;
  it('sees a walk out through the exit', () => {
    expect(detectPortalCrossing([0, 0, EXIT_Z + 0.2], [0, 0, EXIT_Z - 0.2], exit, R, CY)).toBe(true);
  });
  it('ignores walking in from behind', () => {
    expect(detectPortalCrossing([0, 0, EXIT_Z - 0.2], [0, 0, EXIT_Z + 0.2], exit, R, CY)).toBe(false);
  });
  it('ignores steps that stay on one side', () => {
    expect(detectPortalCrossing([0, 0, EXIT_Z + 1], [0, 0, EXIT_Z + 0.5], exit, R, CY)).toBe(false);
    expect(detectPortalCrossing([0, 0, EXIT_Z], [0, 0, EXIT_Z - 0.5], exit, R, CY)).toBe(false);
  });
  it('counts a step that ends on the plane', () => {
    expect(detectPortalCrossing([0, 0, EXIT_Z + 0.3], [0, 0, EXIT_Z], exit, R, CY)).toBe(true);
  });
  it('only through the opening', () => {
    expect(detectPortalCrossing([2.2, 0, EXIT_Z + 0.2], [2.2, 0, EXIT_Z - 0.2], exit, R, CY)).toBe(true);
    expect(detectPortalCrossing([2.4, 0, EXIT_Z + 0.2], [2.4, 0, EXIT_Z - 0.2], exit, R, CY)).toBe(false);
    expect(detectPortalCrossing([-3, 0, EXIT_Z + 0.2], [-3, 0, EXIT_Z - 0.2], exit, R, CY)).toBe(false);
  });
  it('follows the round top of the opening', () => {
    expect(detectPortalCrossing([0, 3, EXIT_Z + 0.2], [0, 3, EXIT_Z - 0.2], exit, R, CY)).toBe(true);
    expect(detectPortalCrossing([1.8, 3.5, EXIT_Z + 0.2], [1.8, 3.5, EXIT_Z - 0.2], exit, R, CY)).toBe(false);
    expect(detectPortalCrossing([0, 5.5, EXIT_Z + 0.2], [0, 5.5, EXIT_Z - 0.2], exit, R, CY)).toBe(false);
    expect(detectPortalCrossing([0, -1, EXIT_Z + 0.2], [0, -1, EXIT_Z - 0.2], exit, R, CY)).toBe(false);
  });
  it('judges a fast step where it meets the plane', () => {
    expect(detectPortalCrossing([0, 0, EXIT_Z + 1.5], [0, 0, EXIT_Z - 1.5], exit, R, CY)).toBe(true);
    // crosses the plane inside the opening though it ends outside the arch's width
    expect(detectPortalCrossing([0, 0, EXIT_Z + 0.5], [4, 0, EXIT_Z - 0.5], exit, R, CY)).toBe(true);
    expect(detectPortalCrossing([-6, 0, EXIT_Z + 0.5], [0, 0, EXIT_Z - 0.5], exit, R, CY)).toBe(false);
  });
  it('works for a raised, turned side portal', () => {
    const side = { position: [10, 4, 2] as [number, number, number], yaw: Math.PI / 2 };
    // its room lies toward -X: walking +X goes out through it
    expect(detectPortalCrossing([9.8, 4, 2.5], [10.2, 4, 2.5], side, R, CY)).toBe(true);
    expect(detectPortalCrossing([9.8, 4, 5.5], [10.2, 4, 5.5], side, R, CY)).toBe(false);
    expect(detectPortalCrossing([9.8, 0, 2.5], [10.2, 0, 2.5], side, R, CY)).toBe(false);
  });
});

describe('isPortalVisible', () => {
  it('sees a portal ahead of the eye', () => {
    expect(isPortalVisible([0, 1.68, EXIT_Z + 20], [0, 0, -1], exit)).toBe(true);
  });
  it('not from behind it', () => {
    expect(isPortalVisible([0, 1.68, EXIT_Z - 5], [0, 0, 1], exit)).toBe(false);
    expect(isPortalVisible([0, 1.68, EXIT_Z + 0.02], [0, 0, -1], exit)).toBe(false);
  });
  it('not while looking away from it', () => {
    expect(isPortalVisible([0, 1.68, EXIT_Z + 20], [0, 0, 1], exit)).toBe(false);
  });
  it('sees a portal off to the side within the margin', () => {
    expect(isPortalVisible([8, 1.68, EXIT_Z + 20], [-1, 0, 0], exit)).toBe(true);
  });
  it('close up, whichever way the camera points', () => {
    expect(isPortalVisible([0, 1.68, EXIT_Z + 0.6], [0, -1, 0], exit)).toBe(true);
  });
});
