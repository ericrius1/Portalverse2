// Shared deterministic terrain heightfield & monolith layout for Singing Dunes.

export interface MonolithPillar {
  x: number;
  z: number;
  w: number;
  d: number;
  h: number;
}

export const PORTAL_ENTRANCE_Z = 36.25;
export const PORTAL_EXIT_Z = -36.25;

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = Math.max(0, Math.min(1, (x - edge0) / (edge1 - edge0)));
  return t * t * (3 - 2 * t);
}

/**
 * Sharp-crested dune ridge shaping: `1 - |sin(x)|^1.35` produces sweeping slip-face crests
 * instead of plain rounded sine hills.
 */
function ridgeWave(phase: number): number {
  return 1 - Math.pow(Math.abs(Math.sin(phase)), 1.35);
}

/** Raw dune height before portal-playa flattening. */
function rawDuneHeight(x: number, z: number): number {
  const r1 = ridgeWave(x * 0.048 + z * 0.019 + Math.sin(z * 0.031) * 0.7) * 5.8;
  const r2 = ridgeWave(-x * 0.026 + z * 0.062 + 1.1) * 3.2;
  const swell = Math.sin(x * 0.018 - z * 0.021) * 2.4;
  // Distant framing mega-dunes beyond the central erg.
  const farDist = Math.hypot(x, z);
  const rim = smoothstep(55, 160, farDist) * (7.5 + ridgeWave(x * 0.022 + z * 0.017) * 14.0);
  return r1 + r2 + swell - 4.1 + rim;
}

/**
 * Analytical terrain height at (x, z), guaranteed flat at Y = 0 around both portals
 * (entrance Z = +36.25, exit Z = -36.25) and smoothly walkable along the central avenue.
 */
export function duneHeight(x: number, z: number): number {
  const dEntrance = Math.hypot(x, z - PORTAL_ENTRANCE_Z);
  const dExit = Math.hypot(x, z - PORTAL_EXIT_Z);
  const portalMask =
    smoothstep(5.5, 18.0, dEntrance) * smoothstep(5.5, 18.0, dExit);

  // Gently flatten the central corridor so walking between portals stays effortless.
  const corridor = Math.abs(z) < 42 ? smoothstep(2.6, 13.5, Math.abs(x)) : 1.0;
  const blend = portalMask * (0.28 + 0.72 * corridor);

  return rawDuneHeight(x, z) * blend;
}

/** Sandstone monolith pillars framing the desert walk (strictly outside |X| >= 6.4). */
export const MONOLITH_PILLARS: readonly MonolithPillar[] = [
  { x: -7.8, z: 18, w: 2.0, d: 2.0, h: 10.5 },
  { x: 7.8, z: 18, w: 2.0, d: 2.0, h: 10.5 },
  { x: -8.6, z: 0, w: 2.4, d: 2.4, h: 13.5 },
  { x: 8.6, z: 0, w: 2.4, d: 2.4, h: 13.5 },
  { x: -7.8, z: -18, w: 2.0, d: 2.0, h: 10.5 },
  { x: 7.8, z: -18, w: 2.0, d: 2.0, h: 10.5 },
];
