import { describe, expect, it, vi } from 'vitest';
import type { Kit, Ref } from '@portalverse/weft';
import { defineRoom, seededRandom } from '../defineRoom';
import { DEFAULT_WALK_BOUNDS } from '../layout';
import { RoomLifecycleHost, type RoomHostOptions } from '../roomHost';
import type { PlayerSnapshot, RoomContext, RoomManifest, RoomRenderView } from '../types';

const manifest: RoomManifest = {
  id: 'test-room', name: 'Test Room', author: 'Tester', description: '', accentColor: '#abcdef', kind: 'local',
  spawns: { default: { position: [0, 0, 34.5], yaw: 0 } },
};
const player: PlayerSnapshot = {
  position: [0, 0, 30], eye: [0, 1.68, 30], yaw: 0, pitch: 0, velocity: [0, 0, 0], grounded: true, flying: false,
};
const view: RoomRenderView = { mode: 'main', width: 800, height: 600, time: 1, dt: 1 / 60 };

function host(mode: 'active' | 'preview' = 'preview', o: Partial<RoomHostOptions> = {}) {
  const errors: [unknown, string][] = [];
  const h = new RoomLifecycleHost({
    manifest,
    kit: {} as Kit,
    target: { color: {} as Ref, depth: {} as Ref },
    getPlayer: () => player,
    onError: (err, where) => errors.push([err, where]),
    breathe: async () => {},
    ...o,
  }, mode);
  return { h, errors };
}

const tick = () => new Promise<void>((r) => setTimeout(r, 0));

/** a room that logs its lifecycle */
function loggingRoom(log: string[], extra?: (ctx: RoomContext) => void | Promise<void>) {
  return defineRoom('test-room', {
    async mount(ctx) {
      log.push(`mount:${ctx.mode}`);
      ctx.onActivate(() => { log.push('activate'); return () => log.push('deactivate'); });
      ctx.onDispose(() => log.push('dispose:1'));
      ctx.onDispose(() => log.push('dispose:2'));
      await extra?.(ctx);
      log.push('mounted');
    },
  });
}

describe('mount → active ⇄ preview → dispose', () => {
  it('activates after mounting when active, and undoes it before disposing (last registered first)', async () => {
    const log: string[] = [];
    const { h, errors } = host('active');
    await h.mount(loggingRoom(log));
    expect(h.state).toBe('mounted');
    expect(log).toEqual(['mount:active', 'mounted', 'activate']);
    h.setMode('preview');
    expect(log.slice(3)).toEqual(['deactivate']);
    h.setMode('active');
    expect(log.slice(4)).toEqual(['activate']);
    h.dispose();
    expect(log.slice(5)).toEqual(['deactivate', 'dispose:2', 'dispose:1']);
    expect(h.state).toBe('disposed');
    expect(errors).toEqual([]);
  });

  it("doesn't activate a preview until it becomes active", async () => {
    const log: string[] = [];
    const { h } = host('preview');
    await h.mount(loggingRoom(log));
    expect(log).toEqual(['mount:preview', 'mounted']);
    h.setMode('preview');
    expect(log).toEqual(['mount:preview', 'mounted']);
    h.dispose();
    expect(log).toEqual(['mount:preview', 'mounted', 'dispose:2', 'dispose:1']);
  });

  it('activates once the mount finishes when made active while mounting', async () => {
    const log: string[] = [];
    let release!: () => void;
    const gate = new Promise<void>((r) => { release = r; });
    const { h } = host('preview');
    const done = h.mount(loggingRoom(log, () => gate));
    await tick();
    h.setMode('active');
    expect(log).toEqual(['mount:preview']);
    release();
    await done;
    expect(log).toEqual(['mount:preview', 'mounted', 'activate']);
  });

  it('accepts a module still loading', async () => {
    const log: string[] = [];
    const { h } = host('active');
    await h.mount(Promise.resolve(loggingRoom(log)));
    expect(h.ready).toBe(true);
    expect(log).toContain('activate');
  });

  it('lets go of everything when disposed mid-mount, without activating', async () => {
    const log: string[] = [];
    let release!: () => void;
    const gate = new Promise<void>((r) => { release = r; });
    const { h } = host('active');
    const done = h.mount(loggingRoom(log, async (ctx) => {
      await gate;
      ctx.onDispose(() => log.push('dispose:late'));
    }));
    await tick();
    h.dispose();
    expect(log).toEqual(['mount:active']);
    release();
    await done;
    expect(log).toEqual(['mount:active', 'mounted', 'dispose:late', 'dispose:2', 'dispose:1']);
    expect(h.state).toBe('disposed');
    expect(h.render(view)).toEqual([]);
  });

  it('mounts only once', async () => {
    const mount = vi.fn();
    const { h } = host();
    const room = defineRoom('test-room', { mount });
    const a = h.mount(room), b = h.mount(room);
    expect(a).toBe(b);
    await a;
    expect(mount).toHaveBeenCalledTimes(1);
  });
});

describe('the context', () => {
  it('has the player only while active', async () => {
    let ctx!: RoomContext;
    const { h } = host('preview');
    await h.mount(defineRoom('test-room', { mount(c) { ctx = c; } }));
    expect(ctx.mode).toBe('preview');
    expect(ctx.player).toBeNull();
    h.setMode('active');
    expect(ctx.mode).toBe('active');
    expect(ctx.player).toBe(player);
    h.setMode('preview');
    expect(ctx.player).toBeNull();
    h.setMode('active');
    h.dispose();
    expect(ctx.player).toBeNull();
  });

  it('exposes the id, manifest, kit, targets and breathe', async () => {
    const breathe = vi.fn(async () => {});
    const kit = { marker: true } as unknown as Kit;
    const target = { color: { label: 'c' } as unknown as Ref, depth: { label: 'd' } as unknown as Ref };
    let ctx!: RoomContext;
    const { h } = host('preview', { breathe, kit, target });
    await h.mount(defineRoom('test-room', { async mount(c) { ctx = c; await c.breathe(); } }));
    expect(ctx.id).toBe('test-room');
    expect(ctx.manifest).toBe(manifest);
    expect(ctx.kit).toBe(kit);
    expect(ctx.target).toBe(target);
    expect(breathe).toHaveBeenCalledTimes(1);
  });

  it('keeps terrain, collider and merged walk bounds', async () => {
    const terrain = (x: number) => x;
    const collider = { move: (_f: readonly number[], t: readonly number[]): [number, number] => [t[0], t[2]] };
    const { h } = host();
    await h.mount(defineRoom('test-room', {
      mount(ctx) {
        ctx.setTerrainHeight(terrain);
        ctx.setCollider(collider);
        ctx.setWalkBounds({ maxX: 200, minY: -5 });
      },
    }));
    expect(h.terrainHeight).toBe(terrain);
    expect(h.collider).toBe(collider);
    expect(h.walkBounds).toEqual({ ...DEFAULT_WALK_BOUNDS, maxX: 200, minY: -5 });
  });

  it('renders through setRender, and updates only once mounted', async () => {
    const updates: [number, number][] = [];
    const entries = [{ label: 'pass', encode() {} }];
    const render = vi.fn(() => entries);
    const { h } = host();
    h.update(0.1, 1);
    expect(h.render(view)).toEqual([]);
    await h.mount(defineRoom('test-room', {
      mount(ctx) {
        ctx.setRender(render);
        ctx.onUpdate((dt, elapsed) => updates.push([dt, elapsed]));
      },
    }));
    h.update(0.016, 2.5);
    expect(updates).toEqual([[0.016, 2.5]]);
    expect(h.render(view)).toBe(entries);
    expect(render).toHaveBeenCalledWith(view);
    h.dispose();
    h.update(0.016, 3);
    expect(updates.length).toBe(1);
    expect(h.render(view)).toEqual([]);
  });

  it('runs an activation registered after the room is already active', async () => {
    let ctx!: RoomContext;
    const { h } = host('active');
    await h.mount(defineRoom('test-room', { mount(c) { ctx = c; } }));
    const undo = vi.fn();
    const act = vi.fn(() => undo);
    ctx.onActivate(act);
    expect(act).toHaveBeenCalledTimes(1);
    h.setMode('preview');
    expect(undo).toHaveBeenCalledTimes(1);
  });

  it('ignores registrations after dispose, but still runs a late onDispose', async () => {
    let ctx!: RoomContext;
    const { h } = host('active');
    await h.mount(defineRoom('test-room', { mount(c) { ctx = c; } }));
    h.dispose();
    const late = vi.fn();
    ctx.onDispose(late);
    expect(late).toHaveBeenCalledTimes(1);
    const act = vi.fn();
    ctx.onActivate(act);
    ctx.setRender(() => [{ label: 'x', encode() {} }]);
    expect(act).not.toHaveBeenCalled();
    expect(h.render(view)).toEqual([]);
  });
});

describe('errors', () => {
  it('a failing mount reports, lets go of what it made and draws nothing', async () => {
    const log: string[] = [];
    const { h, errors } = host('active');
    await h.mount(defineRoom('test-room', {
      mount(ctx) {
        ctx.onDispose(() => log.push('dispose'));
        ctx.onActivate(() => { log.push('activate'); });
        ctx.setRender(() => [{ label: 'x', encode() {} }]);
        throw new Error('boom');
      },
    }));
    expect(h.state).toBe('failed');
    expect(errors.map(([, w]) => w)).toEqual(['mount']);
    expect((h.error as Error).message).toBe('boom');
    expect(log).toEqual(['dispose']);
    expect(h.render(view)).toEqual([]);
    h.dispose();
    expect(log).toEqual(['dispose']);
  });

  it('a module without a room fails cleanly', async () => {
    const { h, errors } = host();
    await h.mount(Promise.resolve(undefined as never));
    expect(h.state).toBe('failed');
    expect(errors.length).toBe(1);
  });

  it('one throwing callback never stops the others', async () => {
    const log: string[] = [];
    const { h, errors } = host('active');
    await h.mount(defineRoom('test-room', {
      mount(ctx) {
        ctx.onActivate(() => { throw new Error('activate'); });
        ctx.onActivate(() => { log.push('activate:ok'); return () => { throw new Error('cleanup'); }; });
        ctx.onActivate(() => () => log.push('cleanup:ok'));
        ctx.onDispose(() => log.push('dispose:ok'));
        ctx.onDispose(() => { throw new Error('dispose'); });
      },
    }));
    expect(log).toEqual(['activate:ok']);
    h.dispose();
    expect(log).toEqual(['activate:ok', 'cleanup:ok', 'dispose:ok']);
    expect(errors.map(([, w]) => w)).toEqual(['onActivate', 'onActivate cleanup', 'onDispose']);
  });

  it('a throwing update is reported once and dropped; the rest keep running', async () => {
    const good = vi.fn();
    const { h, errors } = host();
    await h.mount(defineRoom('test-room', {
      mount(ctx) {
        ctx.onUpdate(() => { throw new Error('update'); });
        ctx.onUpdate(good);
      },
    }));
    for (let i = 0; i < 3; i++) h.update(0.016, i);
    expect(good).toHaveBeenCalledTimes(3);
    expect(errors.map(([, w]) => w)).toEqual(['onUpdate']);
  });

  it('a throwing render draws nothing and is reported once', async () => {
    const { h, errors } = host();
    await h.mount(defineRoom('test-room', { mount(ctx) { ctx.setRender(() => { throw new Error('render'); }); } }));
    expect(h.render(view)).toEqual([]);
    expect(h.render(view)).toEqual([]);
    expect(errors.map(([, w]) => w)).toEqual(['render']);
  });
});

describe('defineRoom and seededRandom', () => {
  it('defineRoom checks its arguments and keeps the id', () => {
    expect(() => defineRoom('', { mount() {} })).toThrow();
    expect(() => defineRoom('x', {} as never)).toThrow();
    expect(defineRoom('x', { mount() {} }).id).toBe('x');
  });

  it('seededRandom is deterministic and in [0, 1)', () => {
    const a = seededRandom(42), b = seededRandom(42), c = seededRandom(43);
    const xs = Array.from({ length: 1000 }, () => a());
    expect(Array.from({ length: 1000 }, () => b())).toEqual(xs);
    expect(c()).not.toBe(xs[0]);
    expect(Math.min(...xs)).toBeGreaterThanOrEqual(0);
    expect(Math.max(...xs)).toBeLessThan(1);
    const mean = xs.reduce((s, x) => s + x, 0) / xs.length;
    expect(mean).toBeGreaterThan(0.45);
    expect(mean).toBeLessThan(0.55);
  });
});
