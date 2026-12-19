import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { ENTRANCE_Z, EXIT_Z } from '../layout';
import {
  buildPortalGraph, ENTRANCE_ID, EXIT_ID, loopNeighbors, MAX_SIDE_PORTALS, neighborWindow, RegistryError, registryIssues, validateRegistry,
} from '../registry';
import type { Registry, RoomManifest, SidePortalSpec } from '../types';

function room(id: string, extra: Partial<RoomManifest> = {}): RoomManifest {
  return {
    id, name: `Room ${id}`, author: 'Tester', description: '', accentColor: `#${id.length}0${id.length}0${id.length}0`, kind: 'local',
    spawns: { default: { position: [0, 0, 34.5], yaw: 0 } }, ...extra,
  };
}
const registryOf = (...worlds: RoomManifest[]): Registry => ({ version: 1, defaultWorldId: worlds[0].id, worlds });
const portal = (g: ReturnType<typeof buildPortalGraph>, roomId: string, id: string) => g.portals.get(roomId)!.find((p) => p.id === id)!;

describe('the promenade loop', () => {
  it('one room loops onto itself', () => {
    const g = buildPortalGraph(registryOf(room('solo')));
    const exit = portal(g, 'solo', EXIT_ID), entrance = portal(g, 'solo', ENTRANCE_ID);
    expect(exit.targetWorldId).toBe('solo');
    expect(exit.targetPortalId).toBe(ENTRANCE_ID);
    expect(entrance.targetWorldId).toBe('solo');
    expect(entrance.targetPortalId).toBe(EXIT_ID);
    expect([...neighborWindow(g, 'solo')]).toEqual(['solo']);
    expect(loopNeighbors(g, 'solo')).toEqual({ prev: 'solo', next: 'solo' });
  });

  it('two rooms lead into each other both ways', () => {
    const g = buildPortalGraph(registryOf(room('a'), room('b')));
    expect(portal(g, 'a', EXIT_ID).targetWorldId).toBe('b');
    expect(portal(g, 'a', ENTRANCE_ID).targetWorldId).toBe('b');
    expect(portal(g, 'b', EXIT_ID).targetWorldId).toBe('a');
    expect(portal(g, 'b', ENTRANCE_ID).targetWorldId).toBe('a');
    expect(neighborWindow(g, 'a')).toEqual(new Set(['a', 'b']));
  });

  it('links each exit to the next entrance, round the circle', () => {
    const g = buildPortalGraph(registryOf(room('a'), room('b'), room('c'), room('d')));
    const order = ['a', 'b', 'c', 'd'];
    order.forEach((id, i) => {
      const next = order[(i + 1) % 4], prev = order[(i + 3) % 4];
      const exit = portal(g, id, EXIT_ID), entrance = portal(g, id, ENTRANCE_ID);
      expect(exit.position).toEqual([0, 0, EXIT_Z]);
      expect(exit.yaw).toBe(Math.PI);
      expect(exit.targetWorldId).toBe(next);
      expect(exit.targetPortalId).toBe(ENTRANCE_ID);
      expect(exit.targetPosition).toEqual([0, 0, ENTRANCE_Z]);
      expect(exit.targetYaw).toBe(0);
      expect(exit.color).toBe(g.rooms.get(next)!.accentColor);
      expect(entrance.position).toEqual([0, 0, ENTRANCE_Z]);
      expect(entrance.yaw).toBe(0);
      expect(entrance.targetWorldId).toBe(prev);
      expect(entrance.targetPortalId).toBe(EXIT_ID);
      expect(entrance.targetPosition).toEqual([0, 0, EXIT_Z]);
      expect(entrance.targetYaw).toBe(Math.PI);
    });
    expect(neighborWindow(g, 'b')).toEqual(new Set(['a', 'b', 'c']));
    expect(neighborWindow(g, 'a')).toEqual(new Set(['d', 'a', 'b']));
    expect(loopNeighbors(g, 'd')).toEqual({ prev: 'c', next: 'a' });
  });

  it('keeps registry order as the loop order', () => {
    const g = buildPortalGraph(registryOf(room('z'), room('m'), room('a')));
    expect(g.order).toEqual(['z', 'm', 'a']);
  });
});

describe('side portals', () => {
  const side = (o: Partial<SidePortalSpec> & Pick<SidePortalSpec, 'id' | 'targetWorldId'>): SidePortalSpec =>
    ({ label: `To ${o.targetWorldId}`, position: [10, 0, 0], yaw: Math.PI / 2, ...o });

  it('leads to a named spawn', () => {
    const reg = registryOf(
      room('a', { portals: [side({ id: 'to-c', targetWorldId: 'c', targetSpawnId: 'balcony', color: '#ff00ff' })] }),
      room('b'),
      room('c', { spawns: { default: { position: [0, 0, 34.5], yaw: 0 }, balcony: { position: [5, 12, -3], yaw: 1.2 } } }),
      room('d'),
    );
    const g = buildPortalGraph(validateRegistry(reg));
    const p = portal(g, 'a', 'to-c');
    expect(p.targetPortalId).toBe('spawn:balcony');
    expect(p.targetPosition).toEqual([5, 12, -3]);
    expect(p.targetYaw).toBe(1.2);
    expect(p.color).toBe('#ff00ff');
    expect(g.portals.get('a')!.map((e) => e.id)).toEqual([ENTRANCE_ID, EXIT_ID, 'to-c']);
    // the side portal's room joins the window
    expect(neighborWindow(g, 'a')).toEqual(new Set(['a', 'b', 'c', 'd']));
  });

  it("comes out of the target's portal back, when it has one", () => {
    const reg = registryOf(
      room('a', { portals: [side({ id: 'to-c', targetWorldId: 'c' })] }),
      room('b'),
      room('c', { portals: [side({ id: 'to-a', targetWorldId: 'a', position: [-7, 2, 4], yaw: -1 })] }),
    );
    const g = buildPortalGraph(validateRegistry(reg));
    const p = portal(g, 'a', 'to-c');
    expect(p.targetPortalId).toBe('to-a');
    expect(p.targetPosition).toEqual([-7, 2, 4]);
    expect(p.targetYaw).toBe(-1);
    expect(p.color).toBe(g.rooms.get('c')!.accentColor);
    expect(portal(g, 'c', 'to-a').targetPortalId).toBe('to-c');
  });

  it("otherwise comes out of the target's entrance", () => {
    const g = buildPortalGraph(validateRegistry(registryOf(room('a', { portals: [side({ id: 'to-c', targetWorldId: 'c' })] }), room('b'), room('c'))));
    const p = portal(g, 'a', 'to-c');
    expect(p.targetPortalId).toBe(ENTRANCE_ID);
    expect(p.targetPosition).toEqual([0, 0, ENTRANCE_Z]);
    expect(p.targetYaw).toBe(0);
  });

  it('may lead to the room it stands in', () => {
    expect(() => validateRegistry(registryOf(room('a', { portals: [side({ id: 'loop', targetWorldId: 'a' })] })))).not.toThrow();
  });
});

describe('validation', () => {
  const issuesOf = (r: unknown) => registryIssues(r).join('\n');
  const tooMany = Array.from({ length: MAX_SIDE_PORTALS + 1 }, (_, i) => ({ id: `p${i}`, label: '', position: [0, 0, 0], yaw: 0, targetWorldId: 'a' }));
  const cases: [string, unknown, string][] = [
    ['not an object', 42, 'must be an object'],
    ['wrong version', { ...registryOf(room('a')), version: 2 }, 'version'],
    ['no worlds', { version: 1, defaultWorldId: 'a', worlds: [] }, 'non-empty'],
    ['duplicate ids', registryOf(room('a'), room('a')), 'duplicate id'],
    ['unknown default', { ...registryOf(room('a')), defaultWorldId: 'zzz' }, 'defaultWorldId'],
    ['not local', registryOf({ ...room('a'), kind: 'remote' as 'local' }), 'kind'],
    ['bad id', registryOf(room('Bad Id')), 'lowercase'],
    ['no default spawn', registryOf(room('a', { spawns: { other: { position: [0, 0, 0], yaw: 0 } } })), 'must include "default"'],
    ['bad spawn', registryOf(room('a', { spawns: { default: { position: [0, 0] as never, yaw: 0 } } })), 'spawns.default.position'],
    ['too many side portals', registryOf(room('a', { portals: tooMany as never })), `at most ${MAX_SIDE_PORTALS}`],
    ['duplicate portal ids', registryOf(room('a', { portals: [
      { id: 'x', label: '', position: [0, 0, 0], yaw: 0, targetWorldId: 'a' },
      { id: 'x', label: '', position: [1, 0, 0], yaw: 0, targetWorldId: 'a' },
    ] })), 'duplicate portal id'],
    ['reserved portal id', registryOf(room('a', { portals: [{ id: 'exit', label: '', position: [0, 0, 0], yaw: 0, targetWorldId: 'a' }] })), 'reserved'],
    ['unknown portal target', registryOf(room('a', { portals: [{ id: 'x', label: '', position: [0, 0, 0], yaw: 0, targetWorldId: 'nowhere' }] })), 'not a room'],
    ['unknown target spawn', registryOf(room('a', { portals: [{ id: 'x', label: '', position: [0, 0, 0], yaw: 0, targetWorldId: 'a', targetSpawnId: 'roof' }] })), 'not a spawn'],
    ['bad portal pose', registryOf(room('a', { portals: [{ id: 'x', label: '', position: [0, Number.NaN, 0], yaw: 0, targetWorldId: 'a' }] })), 'position'],
  ];
  for (const [name, reg, needle] of cases) {
    it(`rejects ${name}`, () => {
      expect(issuesOf(reg)).toContain(needle);
      expect(() => validateRegistry(reg)).toThrow(RegistryError);
    });
  }

  it('reports every problem at once', () => {
    const err = (() => { try { validateRegistry({ version: 3, defaultWorldId: 'q', worlds: [room('a'), room('a')] }); } catch (e) { return e; } })();
    expect(err).toBeInstanceOf(RegistryError);
    expect((err as RegistryError).issues.length).toBeGreaterThanOrEqual(3);
  });

  it('accepts a minimal registry', () => {
    expect(registryIssues(registryOf(room('a')))).toEqual([]);
  });
});

describe("the repository's registry.json", () => {
  const raw = JSON.parse(readFileSync(resolve(__dirname, '../../../../registry.json'), 'utf8')) as unknown;

  it('is valid', () => {
    expect(registryIssues(raw)).toEqual([]);
  });

  it('links every room into one loop', () => {
    const reg = validateRegistry(raw);
    const g = buildPortalGraph(reg);
    // walking out of every exit visits every room once before coming back
    const seen: string[] = [];
    let at = reg.worlds[0].id;
    for (let i = 0; i < reg.worlds.length; i++) {
      seen.push(at);
      at = portal(g, at, EXIT_ID).targetWorldId;
    }
    expect(at).toBe(reg.worlds[0].id);
    expect(new Set(seen).size).toBe(reg.worlds.length);
    for (const w of reg.worlds) {
      expect(g.portals.get(w.id)!.length).toBe(2 + (w.portals?.length ?? 0));
      expect(neighborWindow(g, w.id).has(w.id)).toBe(true);
    }
  });
});
