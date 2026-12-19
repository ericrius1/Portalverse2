import { describe, expect, it, vi } from 'vitest';
import { DEFAULT_WALK_BOUNDS, EYE_HEIGHT } from '../layout';
import {
  FLY_BOOST_SPEED, FLY_SPEED, GRAVITY, JUMP_SPEED, NO_INPUT, PLAYER_HEIGHT, PLAYER_RADIUS, PlayerController, SPRINT_SPEED, WALK_SPEED,
  type PlayerEnv, type PlayerInput,
} from '../player';
import { NO_GROUND, type RoomCollider } from '../types';

const DT = 1 / 60;
const input = (o: Partial<PlayerInput> = {}): PlayerInput => ({ ...NO_INPUT, ...o });

function run(p: PlayerController, seconds: number, inp: Partial<PlayerInput> = {}, env: PlayerEnv = {}) {
  const n = Math.round(seconds / DT);
  let fell = false;
  for (let i = 0; i < n; i++) fell = p.step(DT, input(inp), env).fell || fell;
  return fell;
}

/** a player standing on flat ground at the origin, facing -Z */
function standing(env: PlayerEnv = {}) {
  const p = new PlayerController([0, 0, 0], 0, 0);
  p.step(DT, NO_INPUT, env);
  return p;
}

const horizontalSpeed = (p: PlayerController) => Math.hypot(p.velocity[0], p.velocity[2]);

describe('walking', () => {
  it('lands on flat ground and stays there', () => {
    const p = standing();
    expect(p.grounded).toBe(true);
    run(p, 1);
    expect(p.position).toEqual([0, 0, 0]);
  });

  it('walks forward (-Z at yaw 0) at walking speed', () => {
    const p = standing();
    run(p, 2, { moveZ: 1 });
    expect(p.velocity[2]).toBeCloseTo(-WALK_SPEED, 2);
    expect(p.position[0]).toBeCloseTo(0, 9);
    expect(p.position[2]).toBeLessThan(-WALK_SPEED * 1.7);
    expect(p.position[1]).toBe(0);
  });

  it('sprints with Shift', () => {
    const p = standing();
    run(p, 2, { moveZ: 1, sprint: true });
    expect(horizontalSpeed(p)).toBeCloseTo(SPRINT_SPEED, 2);
  });

  it('strafes right and turns with the yaw', () => {
    const a = standing();
    run(a, 1, { moveX: 1 });
    expect(a.position[0]).toBeGreaterThan(5);
    const b = standing();
    b.yaw = Math.PI / 2;
    run(b, 1, { moveZ: 1 });
    expect(b.position[0]).toBeLessThan(-5);
    expect(Math.abs(b.position[2])).toBeLessThan(1e-6);
  });

  it("doesn't go faster diagonally", () => {
    const p = standing();
    run(p, 2, { moveX: 1, moveZ: 1 });
    expect(horizontalSpeed(p)).toBeCloseTo(WALK_SPEED, 2);
  });

  it('stops when the keys are let go', () => {
    const p = standing();
    run(p, 1, { moveZ: 1 });
    run(p, 1);
    expect(horizontalSpeed(p)).toBeLessThan(0.01);
  });
});

describe('jumping and gravity', () => {
  it('jumps to about v²/2g and lands again', () => {
    const p = standing();
    p.step(DT, input({ jump: true }));
    expect(p.grounded).toBe(false);
    let peak = 0;
    for (let i = 0; i < 120; i++) {
      p.step(DT, NO_INPUT);
      peak = Math.max(peak, p.position[1]);
    }
    expect(peak).toBeGreaterThan((JUMP_SPEED * JUMP_SPEED) / (2 * GRAVITY) * 0.93);
    expect(peak).toBeLessThan((JUMP_SPEED * JUMP_SPEED) / (2 * GRAVITY) * 1.03);
    expect(p.grounded).toBe(true);
    expect(p.position[1]).toBe(0);
  });

  it("can't jump in mid-air", () => {
    const p = new PlayerController([0, 10, 0]);
    p.step(DT, input({ jump: true }));
    expect(p.velocity[1]).toBeLessThan(0);
  });

  it('falls under gravity onto the ground', () => {
    const p = new PlayerController([0, 10, 0]);
    let t = 0;
    while (!p.grounded && t < 5) { p.step(DT, NO_INPUT); t += DT; }
    expect(t).toBeGreaterThan(Math.sqrt((2 * 10) / GRAVITY) - 0.05);
    expect(t).toBeLessThan(Math.sqrt((2 * 10) / GRAVITY) + 0.1);
    expect(p.position[1]).toBe(0);
  });
});

describe('terrain', () => {
  it('walks up a slope on the ground', () => {
    const env: PlayerEnv = { terrainHeight: (x) => Math.max(0, x * 0.2) };
    const p = standing(env);
    p.yaw = -Math.PI / 2; // facing +X
    run(p, 1.5, { moveZ: 1 }, env);
    expect(p.position[0]).toBeGreaterThan(8);
    expect(p.position[1]).toBeCloseTo(p.position[0] * 0.2, 9);
    expect(p.grounded).toBe(true);
  });

  it('walks down a slope without bouncing into the air', () => {
    const env: PlayerEnv = { terrainHeight: (x) => -x * 0.3 };
    const p = standing(env);
    p.yaw = -Math.PI / 2;
    for (let i = 0; i < 90; i++) {
      p.step(DT, input({ moveZ: 1 }), env);
      expect(p.grounded).toBe(true);
    }
    expect(p.position[1]).toBeCloseTo(-p.position[0] * 0.3, 9);
  });

  it('passes the current feet height to the terrain function', () => {
    const terrainHeight = vi.fn(() => 0);
    const p = new PlayerController([1, 3, 2]);
    p.step(DT, NO_INPUT, { terrainHeight });
    expect(terrainHeight).toHaveBeenCalledWith(expect.any(Number), expect.any(Number), 3);
  });

  it('falls where there is NO_GROUND and reports dropping below the bounds', () => {
    const env: PlayerEnv = { terrainHeight: (x) => (x > 2 ? NO_GROUND : 0) };
    const p = standing(env);
    p.yaw = -Math.PI / 2;
    run(p, 0.6, { moveZ: 1 }, env);
    expect(p.grounded).toBe(false);
    const fell = run(p, 4, {}, env);
    expect(fell).toBe(true);
    expect(p.position[1]).toBeLessThan(DEFAULT_WALK_BOUNDS.minY);
  });

  it('respects a room with its own minY', () => {
    const env: PlayerEnv = { terrainHeight: () => NO_GROUND, walkBounds: { ...DEFAULT_WALK_BOUNDS, minY: -2 } };
    const p = new PlayerController([0, 0, 0]);
    expect(run(p, 1, {}, env)).toBe(true);
  });
});

describe('flight', () => {
  it('toggles, and stays off where the room forbids it', () => {
    const p = standing();
    expect(p.toggleFlight(true)).toBe(true);
    expect(p.flying).toBe(true);
    expect(p.toggleFlight(true)).toBe(false);
    expect(p.toggleFlight(false)).toBe(false);
    expect(p.flying).toBe(false);
  });

  it('lands when the room stops allowing it', () => {
    const p = standing();
    p.toggleFlight(true);
    p.step(DT, NO_INPUT, { allowFlight: false });
    expect(p.flying).toBe(false);
  });

  it('ascends with Space or E and descends with C or Q, never below the ground', () => {
    const p = standing();
    p.toggleFlight();
    run(p, 1, { jump: true });
    expect(p.position[1]).toBeGreaterThan(FLY_SPEED * 0.6);
    const h = p.position[1];
    run(p, 0.5, { ascend: true });
    expect(p.position[1]).toBeGreaterThan(h + FLY_SPEED * 0.4);
    run(p, 5, { descend: true });
    expect(p.position[1]).toBe(0);
    expect(p.flying).toBe(true);
  });

  it('hovers without gravity', () => {
    const p = new PlayerController([0, 20, 0]);
    p.toggleFlight();
    run(p, 2);
    expect(p.position[1]).toBeCloseTo(20, 6);
  });

  it('flies at 12 m/s and boosts to 28 m/s with Shift', () => {
    const p = new PlayerController([0, 20, 0]);
    p.toggleFlight();
    run(p, 2, { moveZ: 1 });
    expect(horizontalSpeed(p)).toBeCloseTo(FLY_SPEED, 1);
    run(p, 2, { moveZ: 1, sprint: true });
    expect(horizontalSpeed(p)).toBeCloseTo(FLY_BOOST_SPEED, 1);
  });

  it('stops at the ceiling of the walk bounds', () => {
    const p = new PlayerController([0, 0, 0]);
    p.toggleFlight();
    const env: PlayerEnv = { walkBounds: { ...DEFAULT_WALK_BOUNDS, maxY: 6 } };
    run(p, 3, { ascend: true }, env);
    expect(p.position[1]).toBe(6);
  });
});

describe('colliders and bounds', () => {
  /** a wall along x = 1: nothing may come within the player's radius of it */
  const wall: RoomCollider = { move: (_from, to, radius) => [Math.min(to[0], 1 - radius), to[2]] };

  it('asks the collider with the player radius and height', () => {
    const move = vi.fn<RoomCollider['move']>((_f, to) => [to[0], to[2]]);
    const p = standing();
    p.step(DT, input({ moveZ: 1 }), { collider: { move } });
    expect(move).toHaveBeenCalled();
    const [from, to, radius, height] = move.mock.calls[0];
    expect(from).toEqual([0, 0, 0]);
    expect(to[2]).toBeLessThan(0);
    expect(radius).toBe(PLAYER_RADIUS);
    expect(height).toBe(PLAYER_HEIGHT);
  });

  it('slides along a wall', () => {
    const env: PlayerEnv = { collider: wall };
    const p = standing(env);
    p.yaw = -Math.PI / 4; // forward is +X and -Z at once
    run(p, 2, { moveZ: 1 }, env);
    expect(p.position[0]).toBeCloseTo(1 - PLAYER_RADIUS, 9);
    expect(p.position[2]).toBeLessThan(-5);
    // the push into the wall is gone; the slide along it remains
    expect(Math.abs(p.velocity[0])).toBeLessThan(1e-6);
  });

  it('stays inside the walk bounds', () => {
    const env: PlayerEnv = { walkBounds: { ...DEFAULT_WALK_BOUNDS, maxX: 5, minZ: -3 } };
    const p = standing(env);
    p.yaw = -Math.PI / 4;
    run(p, 3, { moveZ: 1, sprint: true }, env);
    expect(p.position[0]).toBe(5);
    expect(p.position[2]).toBe(-3);
  });

  it('defaults to 95 m around the middle', () => {
    const p = new PlayerController([90, 0, 0]);
    p.yaw = -Math.PI / 2;
    run(p, 3, { moveZ: 1, sprint: true });
    expect(p.position[0]).toBe(95);
  });
});

describe('looking, snapshots and teleports', () => {
  it('turns right with positive look yaw and clamps pitch', () => {
    const p = standing();
    p.step(DT, input({ lookYaw: 0.5, lookPitch: -0.3 }));
    expect(p.yaw).toBeCloseTo(-0.5, 12);
    expect(p.pitch).toBeCloseTo(0.3, 12);
    p.step(DT, input({ lookPitch: -10 }));
    expect(p.pitch).toBeLessThan(Math.PI / 2);
    expect(p.pitch).toBeGreaterThan(Math.PI / 2 - 0.02);
  });

  it('snapshots the eye above the feet', () => {
    const p = new PlayerController([1, 2, 3], 0.4, 0.1);
    const s = p.snapshot();
    expect(s.position).toEqual([1, 2, 3]);
    expect(s.eye).toEqual([1, 2 + EYE_HEIGHT, 3]);
    expect(s.yaw).toBe(0.4);
    expect(s.pitch).toBe(0.1);
    expect(s.flying).toBe(false);
  });

  it('teleports standing still', () => {
    const p = standing();
    run(p, 1, { moveZ: 1 });
    p.teleport([5, 1, 5], 1, 0.2);
    expect(p.position).toEqual([5, 1, 5]);
    expect(p.velocity).toEqual([0, 0, 0]);
    expect(p.yaw).toBe(1);
    expect(p.pitch).toBe(0.2);
  });

  it('carries momentum through a portal, turned with it', () => {
    const p = standing();
    run(p, 1, { moveZ: 1 });
    const speed = horizontalSpeed(p);
    p.carry([0, 0, 30], p.yaw + Math.PI / 2, Math.PI / 2);
    expect(horizontalSpeed(p)).toBeCloseTo(speed, 9);
    // walking -Z turned a quarter left walks -X
    expect(p.velocity[0]).toBeCloseTo(-speed, 6);
  });
});
