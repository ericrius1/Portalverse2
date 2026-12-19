// The room contract: what a room module exports, what the engine hands it, and the registry that lists rooms.
import type { Kit, Ref, RunEntry } from '@portalverse/weft';

/** What a terrain height function returns where there is nothing to stand on. */
export const NO_GROUND = Number.NEGATIVE_INFINITY;

/** `'active'`: the room the player is in. `'preview'`: mounted so it can be seen through a portal. */
export type RoomMode = 'active' | 'preview';

/** A named place a player can be put in a room (feet position, yaw in radians; yaw 0 looks down -Z). */
export interface SpawnSpec {
  position: [number, number, number];
  yaw: number;
  pitch?: number;
}

/** An extra portal standing in a room that leads to another room. */
export interface SidePortalSpec {
  id: string;
  label: string;
  /** Floor point at the centre of the portal's opening. */
  position: [number, number, number];
  /** Yaw of the portal's inward-facing side (the side players walk up to it from). */
  yaw: number;
  targetWorldId: string;
  /** A spawn in the target room to come out at. Omitted: the target's matching portal back, else its entrance. */
  targetSpawnId?: string;
  color?: string;
}

export interface RoomManifest {
  id: string;
  name: string;
  author: string;
  description: string;
  accentColor: string;
  kind: 'local';
  allowFlight?: boolean;
  spawns: Record<string, SpawnSpec>;
  portals?: SidePortalSpec[];
}

export interface Registry {
  version: 1;
  defaultWorldId: string;
  worlds: RoomManifest[];
}

/** One portal in a room, resolved: where it stands and where it leads. */
export interface PortalEndpoint {
  id: string;
  label: string;
  position: [number, number, number];
  /** Yaw of the portal's inward side: `portalForward(yaw)` points into the room. */
  yaw: number;
  targetWorldId: string;
  targetPortalId: string;
  /** The pose the portal maps onto in the target room (a portal there, or a spawn standing in for one). */
  targetPosition: [number, number, number];
  targetYaw: number;
  color: string;
}

export interface PlayerSnapshot {
  /** Feet. */
  position: readonly [number, number, number];
  eye: readonly [number, number, number];
  yaw: number;
  pitch: number;
  velocity: readonly [number, number, number];
  grounded: boolean;
  flying: boolean;
}

export interface RoomRenderView {
  /** `'main'`: the player's own view. `'portal'`: seen through a portal from a neighbouring room. */
  mode: 'main' | 'portal';
  width: number;
  height: number;
  time: number;
  dt: number;
}

/** Ground height under (x, z). `fromY` is the player's current feet height (for rooms with several floors).
 *  Return `NO_GROUND` where there is nothing to stand on (only rooms that allow falling should). */
export type TerrainHeightFn = (x: number, z: number, fromY?: number) => number;

export interface RoomCollider {
  /** Push a step from `from` to `to` (feet positions) out of anything solid. Returns the allowed [x, z]. */
  move(from: readonly [number, number, number], to: readonly [number, number, number], radius: number, height: number): [number, number];
}

export interface WalkBounds {
  minX: number;
  maxX: number;
  minZ: number;
  maxZ: number;
  minY: number;
  maxY: number;
}

export interface RoomContext {
  readonly id: string;
  readonly manifest: RoomManifest;
  /** Changes between `'preview'` and `'active'` as the player moves; read it when you need it. */
  readonly mode: RoomMode;
  readonly kit: Kit;
  /** Where the room draws: an `rgba16float` colour and a `depth32float` depth target (reversed-Z: clear depth to 0,
   *  test `greater-equal`). They resolve to the main view or a portal's view, whichever is being drawn. */
  readonly target: { readonly color: Ref; readonly depth: Ref };
  /** The player, while the room is active; `null` in preview. */
  readonly player: PlayerSnapshot | null;
  /** The passes that draw the room, in order. Called once per view each frame. */
  setRender(fn: (view: RoomRenderView) => readonly RunEntry[]): void;
  onUpdate(fn: (dt: number, elapsed: number) => void): void;
  /** Runs each time the room becomes active; return a function to undo it when the room stops being active. */
  onActivate(fn: () => void | (() => void)): void;
  onDispose(fn: () => void): void;
  setTerrainHeight(fn: TerrainHeightFn): void;
  setCollider(collider: RoomCollider): void;
  setWalkBounds(bounds: Partial<WalkBounds>): void;
  /** Yield to the frame if this mount has worked for more than a few milliseconds since it last yielded. */
  breathe(): Promise<void>;
}

export interface RoomDefinition {
  readonly id: string;
  mount(ctx: RoomContext): void | Promise<void>;
}

export interface RoomModule {
  default: RoomDefinition;
}

export type RoomLoader = (worldId: string) => Promise<RoomModule>;

export interface PortalEngineOptions {
  canvas: HTMLCanvasElement;
  registry: Registry;
  loadRoom: RoomLoader;
  initialWorldId?: string;
  onWorldChange?: (manifest: RoomManifest) => void;
  onError?: (err: unknown) => void;
}
