// The registry: validation, the circular promenade (each room's exit opens onto the next room's entrance), side
// portals, and which rooms to keep mounted around the player.
import { ENTRANCE_Z, EXIT_Z } from './layout';
import type { PortalEndpoint, Registry, RoomManifest, SidePortalSpec, SpawnSpec } from './types';

export const ENTRANCE_ID = 'entrance';
export const EXIT_ID = 'exit';
export const MAX_SIDE_PORTALS = 5;
/** Room ids: lowercase letters, digits and dashes (they are folder names and URL parameters). */
export const ROOM_ID_PATTERN = /^[a-z0-9][a-z0-9-]*$/;

/** The entrance's pose in every room: at +Z, facing -Z into the room. */
export const ENTRANCE_POSE = { position: [0, 0, ENTRANCE_Z] as [number, number, number], yaw: 0 };
/** The exit's pose in every room: at -Z, its inward side facing +Z into the room. */
export const EXIT_POSE = { position: [0, 0, EXIT_Z] as [number, number, number], yaw: Math.PI };

export class RegistryError extends Error {
  constructor(readonly issues: string[]) {
    super(`Invalid registry:\n  - ${issues.join('\n  - ')}`);
    this.name = 'RegistryError';
  }
}

const isObj = (v: unknown): v is Record<string, unknown> => !!v && typeof v === 'object' && !Array.isArray(v);
const isNum = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v);
const isStr = (v: unknown): v is string => typeof v === 'string' && v.length > 0;
const isVec3 = (v: unknown): v is [number, number, number] => Array.isArray(v) && v.length === 3 && v.every(isNum);

function spawnIssues(where: string, s: unknown): string[] {
  if (!isObj(s)) return [`${where}: must be an object`];
  const out: string[] = [];
  if (!isVec3(s.position)) out.push(`${where}.position: must be three finite numbers`);
  if (!isNum(s.yaw)) out.push(`${where}.yaw: must be a finite number`);
  if (s.pitch !== undefined && !isNum(s.pitch)) out.push(`${where}.pitch: must be a finite number when given`);
  return out;
}

/** Every problem with a registry, as readable lines (empty when it is valid). */
export function registryIssues(input: unknown): string[] {
  if (!isObj(input)) return ['registry: must be an object'];
  const out: string[] = [];
  if (input.version !== 1) out.push(`version: must be 1 (got ${JSON.stringify(input.version)})`);
  const worlds = input.worlds;
  if (!Array.isArray(worlds) || worlds.length === 0) {
    out.push('worlds: must be a non-empty array');
    return out;
  }
  const ids = new Set<string>();
  const spawnsById = new Map<string, Set<string>>();
  worlds.forEach((w, i) => {
    if (isObj(w) && isStr(w.id)) {
      if (ids.has(w.id)) out.push(`worlds[${i}].id: duplicate id "${w.id}"`);
      ids.add(w.id);
      if (isObj(w.spawns)) spawnsById.set(w.id, new Set(Object.keys(w.spawns)));
    }
  });
  worlds.forEach((w, i) => {
    const at = `worlds[${i}]`;
    if (!isObj(w)) { out.push(`${at}: must be an object`); return; }
    const name = isStr(w.id) ? `${at} ("${w.id}")` : at;
    if (!isStr(w.id)) out.push(`${at}.id: must be a non-empty string`);
    else if (!ROOM_ID_PATTERN.test(w.id)) out.push(`${name}.id: use lowercase letters, digits and dashes`);
    for (const k of ['name', 'author', 'description', 'accentColor'] as const) {
      if (typeof w[k] !== 'string') out.push(`${name}.${k}: must be a string`);
    }
    if (w.kind !== 'local') out.push(`${name}.kind: must be "local" (got ${JSON.stringify(w.kind)})`);
    if (w.allowFlight !== undefined && typeof w.allowFlight !== 'boolean') out.push(`${name}.allowFlight: must be a boolean when given`);
    if (!isObj(w.spawns)) out.push(`${name}.spawns: must be an object`);
    else {
      if (!('default' in w.spawns)) out.push(`${name}.spawns: must include "default"`);
      for (const [k, s] of Object.entries(w.spawns)) out.push(...spawnIssues(`${name}.spawns.${k}`, s));
    }
    if (w.portals !== undefined) {
      if (!Array.isArray(w.portals)) { out.push(`${name}.portals: must be an array when given`); return; }
      if (w.portals.length > MAX_SIDE_PORTALS) out.push(`${name}.portals: at most ${MAX_SIDE_PORTALS} side portals (has ${w.portals.length})`);
      const pids = new Set<string>();
      w.portals.forEach((p, j) => {
        const pat = `${name}.portals[${j}]`;
        if (!isObj(p)) { out.push(`${pat}: must be an object`); return; }
        if (!isStr(p.id) || !ROOM_ID_PATTERN.test(p.id)) out.push(`${pat}.id: must be lowercase letters, digits and dashes`);
        else if (p.id === ENTRANCE_ID || p.id === EXIT_ID) out.push(`${pat}.id: "${p.id}" is reserved`);
        else if (pids.has(p.id)) out.push(`${pat}.id: duplicate portal id "${p.id}"`);
        else pids.add(p.id);
        if (typeof p.label !== 'string') out.push(`${pat}.label: must be a string`);
        if (!isVec3(p.position)) out.push(`${pat}.position: must be three finite numbers`);
        if (!isNum(p.yaw)) out.push(`${pat}.yaw: must be a finite number`);
        if (p.color !== undefined && typeof p.color !== 'string') out.push(`${pat}.color: must be a string when given`);
        if (!isStr(p.targetWorldId) || !ids.has(p.targetWorldId)) out.push(`${pat}.targetWorldId: "${String(p.targetWorldId)}" is not a room in the registry`);
        else if (p.targetSpawnId !== undefined) {
          if (!isStr(p.targetSpawnId)) out.push(`${pat}.targetSpawnId: must be a non-empty string when given`);
          else if (!spawnsById.get(p.targetWorldId)?.has(p.targetSpawnId)) out.push(`${pat}.targetSpawnId: "${p.targetSpawnId}" is not a spawn of "${p.targetWorldId}"`);
        }
      });
    }
  });
  if (!isStr(input.defaultWorldId) || !ids.has(input.defaultWorldId)) out.push(`defaultWorldId: "${String(input.defaultWorldId)}" is not a room in the registry`);
  return out;
}

/** The registry, checked: throws a RegistryError listing every problem. */
export function validateRegistry(input: unknown): Registry {
  const issues = registryIssues(input);
  if (issues.length) throw new RegistryError(issues);
  return input as Registry;
}

export interface PortalGraph {
  /** Room ids in promenade order. */
  readonly order: readonly string[];
  readonly rooms: ReadonlyMap<string, RoomManifest>;
  /** Each room's portals: entrance, exit, then its side portals. */
  readonly portals: ReadonlyMap<string, readonly PortalEndpoint[]>;
}

const copy3 = (v: readonly number[]): [number, number, number] => [v[0], v[1], v[2]];

/** Where a side portal leads: a named spawn, else the target room's portal back, else its entrance. */
function sideTarget(registry: Registry, from: RoomManifest, p: SidePortalSpec) {
  const target = registry.worlds.find((w) => w.id === p.targetWorldId)!;
  if (p.targetSpawnId) {
    const s: SpawnSpec = target.spawns[p.targetSpawnId];
    return { portalId: `spawn:${p.targetSpawnId}`, position: copy3(s.position), yaw: s.yaw };
  }
  const back = target.portals?.find((q) => q.targetWorldId === from.id);
  if (back) return { portalId: back.id, position: copy3(back.position), yaw: back.yaw };
  return { portalId: ENTRANCE_ID, position: copy3(ENTRANCE_POSE.position), yaw: ENTRANCE_POSE.yaw };
}

/** Link the promenade loop and resolve side portals. The registry must be valid (validateRegistry). */
export function buildPortalGraph(registry: Registry): PortalGraph {
  const worlds = registry.worlds, n = worlds.length;
  const rooms = new Map<string, RoomManifest>();
  for (const w of worlds) rooms.set(w.id, w);
  const portals = new Map<string, PortalEndpoint[]>();
  worlds.forEach((w, i) => {
    // (one room: both portals lead back into itself, exit onto entrance)
    const prev = worlds[(i - 1 + n) % n], next = worlds[(i + 1) % n];
    const list: PortalEndpoint[] = [
      {
        id: ENTRANCE_ID, label: prev.name, position: copy3(ENTRANCE_POSE.position), yaw: ENTRANCE_POSE.yaw,
        targetWorldId: prev.id, targetPortalId: EXIT_ID, targetPosition: copy3(EXIT_POSE.position), targetYaw: EXIT_POSE.yaw,
        color: prev.accentColor,
      },
      {
        id: EXIT_ID, label: next.name, position: copy3(EXIT_POSE.position), yaw: EXIT_POSE.yaw,
        targetWorldId: next.id, targetPortalId: ENTRANCE_ID, targetPosition: copy3(ENTRANCE_POSE.position), targetYaw: ENTRANCE_POSE.yaw,
        color: next.accentColor,
      },
    ];
    for (const p of w.portals ?? []) {
      const t = sideTarget(registry, w, p);
      list.push({
        id: p.id, label: p.label, position: copy3(p.position), yaw: p.yaw,
        targetWorldId: p.targetWorldId, targetPortalId: t.portalId, targetPosition: t.position, targetYaw: t.yaw,
        color: p.color ?? rooms.get(p.targetWorldId)!.accentColor,
      });
    }
    portals.set(w.id, list);
  });
  return { order: worlds.map((w) => w.id), rooms, portals };
}

/** The rooms before and after `worldId` in the loop (itself, with one room). */
export function loopNeighbors(graph: PortalGraph, worldId: string): { prev: string; next: string } {
  const i = graph.order.indexOf(worldId);
  if (i < 0) throw new Error(`Unknown room "${worldId}"`);
  const n = graph.order.length;
  return { prev: graph.order[(i - 1 + n) % n], next: graph.order[(i + 1) % n] };
}

/** The rooms to keep mounted while the player is in `activeId`: it, its loop neighbours, and its side portals'
 *  targets (each once). */
export function neighborWindow(graph: PortalGraph, activeId: string): Set<string> {
  const out = new Set<string>([activeId]);
  for (const p of graph.portals.get(activeId) ?? []) out.add(p.targetWorldId);
  const { prev, next } = loopNeighbors(graph, activeId);
  out.add(prev);
  out.add(next);
  return out;
}
