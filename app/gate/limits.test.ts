import { describe, expect, it } from 'vitest';
import budgets from '../../scripts/room-budgets.json';
import { addCounts, trianglesOf, zeroCounts } from './counter';
import { evaluateRoom, type RoomMeasurement, type RuntimeLimits } from './limits';

const limits = budgets.runtime as RuntimeLimits;

const clean = (): RoomMeasurement => ({
  drawCalls: 6, indirectDraws: 0, triangles: 20000, renderPasses: 1, computePasses: 0, gpuMemoryBytes: 1 << 20,
  loadMs: 60, longestTaskMs: 0, frameCpuMs: 0.2, gpuMs: null, remountOk: true, errors: [],
  leaked: { textures: 0, buffers: 0, uniformBuffers: 0, pipelines: 0, bytes: 0 },
});

describe('room-budgets.json runtime limits', () => {
  it('has every runtime limit, each a positive number', () => {
    for (const key of ['drawCalls', 'triangles', 'gpuMemoryBytes', 'loadMs', 'longestTaskMs', 'frameCpuMs'] as const) {
      expect(typeof limits[key]).toBe('number');
      expect(limits[key]).toBeGreaterThan(0);
    }
  });
});

describe('evaluateRoom', () => {
  it('passes a room within every limit', () => {
    const v = evaluateRoom(clean(), limits);
    expect(v.ok).toBe(true);
    expect(v.checks.every((c) => c.ok)).toBe(true);
  });

  it('passes a room exactly at its limits', () => {
    const m = { ...clean(), drawCalls: limits.drawCalls, triangles: limits.triangles, gpuMemoryBytes: limits.gpuMemoryBytes };
    expect(evaluateRoom(m, limits).ok).toBe(true);
  });

  it.each([
    ['Draw calls per frame', { drawCalls: limits.drawCalls + 1 }],
    ['Triangles per frame', { triangles: limits.triangles + 1 }],
    ['GPU memory', { gpuMemoryBytes: limits.gpuMemoryBytes + 1 }],
    ['Load time', { loadMs: limits.loadMs + 1 }],
    ['Longest main-thread block', { longestTaskMs: limits.longestTaskMs + 1 }],
    ['CPU per frame', { frameCpuMs: limits.frameCpuMs + 0.01 }],
    ['Loads again after unload', { remountOk: false }],
    ['Errors', { errors: ['mount: boom'] }],
  ] as const)('fails "%s" alone when it is over', (name, change) => {
    const v = evaluateRoom({ ...clean(), ...change } as RoomMeasurement, limits);
    expect(v.ok).toBe(false);
    expect(v.checks.filter((c) => !c.ok).map((c) => c.name)).toEqual([name]);
  });

  it('names what a room left behind after unloading', () => {
    const m = clean();
    m.leaked = { textures: 1, buffers: 2, uniformBuffers: 0, pipelines: 0, bytes: 3 * 1048576 };
    const check = evaluateRoom(m, limits).checks.find((c) => c.name === 'Left behind after unload')!;
    expect(check.ok).toBe(false);
    expect(check.value).toBe('1 textures, 2 buffers, 3.0 MiB');
  });

  it('marks indirect draws, whose triangles it cannot count', () => {
    const check = evaluateRoom({ ...clean(), indirectDraws: 2 }, limits).checks.find((c) => c.name === 'Triangles per frame')!;
    expect(check.value).toContain('indirect');
  });
});

describe('counter', () => {
  it('counts triangles by topology and instances', () => {
    expect(trianglesOf('triangle-list', 36, 1)).toBe(12);
    expect(trianglesOf('triangle-list', 3, 1000)).toBe(1000);
    expect(trianglesOf('triangle-strip', 4, 2)).toBe(4);
    expect(trianglesOf('triangle-strip', 1, 5)).toBe(0);
    expect(trianglesOf('line-list', 100, 1)).toBe(0);
    expect(trianglesOf('point-list', 100, 1)).toBe(0);
  });

  it('adds counts together', () => {
    const a = zeroCounts();
    addCounts(a, { renderPasses: 1, computePasses: 2, dispatches: 3, drawCalls: 4, indirectDraws: 5, triangles: 6 });
    addCounts(a, { renderPasses: 1, computePasses: 0, dispatches: 0, drawCalls: 1, indirectDraws: 0, triangles: 10 });
    expect(a).toEqual({ renderPasses: 2, computePasses: 2, dispatches: 3, drawCalls: 5, indirectDraws: 5, triangles: 16 });
  });
});
