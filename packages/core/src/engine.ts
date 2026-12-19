// The portal engine: one weft kit shared by every room, the player, the rooms kept mounted around them, live views
// through the nearest portals, and walking (or warping) from room to room.
import { createKit, Ref, type Kit, type RenderPass, type RunEntry, type Texture } from '@portalverse/weft';
import tonemapShader from './shaders/tonemap.wgsl';
import { PORTAL_CENTER_Y, PORTAL_RADIUS } from './layout';
import { PlayerController, type PlayerEnv } from './player';
import { PortalRenderer, type PortalInstance } from './portalRenderer';
import {
  buildObliqueReversedZProjection, detectPortalCrossing, isPortalVisible, portalForward, transformAcrossPortal, viewMatrixFromPose,
} from './portalMath';
import { buildPortalGraph, loopNeighbors, neighborWindow, validateRegistry, type PortalGraph } from './registry';
import { RoomLifecycleHost } from './roomHost';
import type { PlayerSnapshot, PortalEndpoint, PortalEngineOptions, Registry, RoomManifest } from './types';

/** Vertical field of view of the player's camera. */
export const FOV_Y = (70 * Math.PI) / 180;
export const NEAR = 0.05;
/** Live portal views drawn per frame (the nearest visible portals get them; the rest show their idle swirl). */
export const LIVE_PORTAL_SLOTS = 2;
/** A room that leaves the window is let go this long after (a quick walk back doesn't load it again). */
const EVICT_DELAY_MS = 4000;
/** How long a player waits at a doorway for the room beyond to load before being let go. */
const DOORWAY_WAIT_MS = 10000;
/** Delay before retrying a room whose load or mount failed. */
const FAILED_RETRY_MS = 3000;

interface Slot { color: Texture; depth: Texture }
interface PendingCrossing { endpoint: PortalEndpoint; position: [number, number, number]; deltaYaw: number; since: number }

const now = () => performance.now();

export class PortalEngine {
  /** Start the engine: check the registry, open WebGPU, mount the first room and wait for its pipelines. */
  static async create(options: PortalEngineOptions): Promise<PortalEngine> {
    const registry = validateRegistry(options.registry);
    const graph = buildPortalGraph(registry);
    const first = options.initialWorldId && graph.rooms.has(options.initialWorldId) ? options.initialWorldId : registry.defaultWorldId;
    const kit = await createKit(options.canvas, { portable: true, maxPixelRatio: 2, warmPipelines: 64 });
    const engine = new PortalEngine(kit, options, registry, graph, first);
    try {
      await engine.start();
    } catch (err) {
      engine.dispose();
      throw err;
    }
    return engine;
  }

  readonly kit: Kit;
  private readonly registry: Registry;
  private readonly graph: PortalGraph;
  private readonly controller = new PlayerController();
  private readonly rooms = new Map<string, RoomLifecycleHost>();
  private readonly evictAt = new Map<string, number>();
  private readonly failedAt = new Map<string, number>();
  private readonly pinned = new Set<string>();
  private readonly mainColor: Texture;
  private readonly mainDepth: Texture;
  private readonly slots: Slot[] = [];
  private activeColor: Texture;
  private activeDepth: Texture;
  private readonly colorRef: Ref<Texture>;
  private readonly depthRef: Ref<Texture>;
  private readonly portals: PortalRenderer;
  private readonly tonemap: RenderPass;
  private readonly clearPass: RenderPass;
  private activeId: string;
  private entryPose: { position: [number, number, number]; yaw: number; pitch: number };
  private snap: PlayerSnapshot;
  private pending: PendingCrossing | null = null;
  private windowToken = 0;
  private warpToken = 0;
  private disposed = false;
  private readonly tmpView = new Float32Array(16);
  private readonly tmpProj = new Float32Array(16);
  private readonly runList: RunEntry[] = [];
  private readonly instances: PortalInstance[] = [];

  private constructor(kit: Kit, private readonly options: PortalEngineOptions, registry: Registry, graph: PortalGraph, firstId: string) {
    this.kit = kit;
    this.registry = registry;
    this.graph = graph;
    this.activeId = firstId;

    // (every target a room can be handed exists before any room mounts, so its passes are made for the right formats)
    this.mainColor = kit.texture({ label: 'main.color', format: 'rgba16float', size: 'render', usage: ['render', 'sample'] });
    this.mainDepth = kit.texture({ label: 'main.depth', format: 'depth32float', size: 'render', usage: ['render', 'sample'] });
    for (let i = 0; i < LIVE_PORTAL_SLOTS; i++) {
      this.slots.push({
        color: kit.texture({ label: `portalView${i}.color`, format: 'rgba16float', size: 'render', scale: 0.75, usage: ['render', 'sample'] }),
        depth: kit.texture({ label: `portalView${i}.depth`, format: 'depth32float', size: 'render', scale: 0.75, usage: ['render', 'sample'] }),
      });
    }
    this.activeColor = this.mainColor;
    this.activeDepth = this.mainDepth;
    this.colorRef = new Ref(() => this.activeColor, 'room.target.color');
    this.depthRef = new Ref(() => this.activeDepth, 'room.target.depth');

    this.clearPass = kit.pass({ label: 'room.empty', color: [{ target: this.colorRef, clear: [0.02, 0.02, 0.03, 1] }], depth: { target: this.depthRef, clear: 0 } });
    this.portals = new PortalRenderer(kit, this.colorRef, this.depthRef);
    this.tonemap = kit.pass({ label: 'tonemap', color: [{ target: 'screen', clear: [0, 0, 0, 1] }] });
    this.tonemap.fullscreen(tonemapShader, {
      bind: { mainColor: this.mainColor },
      constants: { P3: kit.hdr.colorSpace === 'display-p3' ? 1 : 0 },
    });

    const cam = kit.camera;
    cam.fovY = FOV_Y;
    cam.near = NEAR;
    cam.far = Infinity;

    const spawn = graph.rooms.get(firstId)!.spawns.default;
    this.controller.teleport(spawn.position, spawn.yaw, spawn.pitch ?? 0);
    this.entryPose = { position: [...spawn.position], yaw: spawn.yaw, pitch: spawn.pitch ?? 0 };
    this.snap = this.controller.snapshot();
    this.controller.onToggleFlight = () => { this.toggleFlight(); };
    this.controller.attach(options.canvas);
  }

  // ------------------------------------------------------------ public

  get currentWorld(): RoomManifest { return this.graph.rooms.get(this.activeId)!; }
  get worlds(): readonly RoomManifest[] { return this.registry.worlds; }
  get player(): PlayerSnapshot { return this.snap; }
  /** The resolved portals of the room the player is in. */
  get currentPortals(): readonly PortalEndpoint[] { return this.graph.portals.get(this.activeId) ?? []; }

  /** Flip flight on or off (only where the room allows it). Returns whether the player now flies. */
  toggleFlight(): boolean {
    if (this.disposed) return this.snap.flying;
    const flying = this.controller.toggleFlight(this.currentWorld.allowFlight !== false);
    this.snap = this.controller.snapshot();
    return flying;
  }

  /** Go straight to a room's spawn (default: 'default'), loading it first if it isn't mounted. */
  async warpTo(worldId: string, spawnId = 'default'): Promise<void> {
    if (this.disposed) return;
    const manifest = this.graph.rooms.get(worldId);
    if (!manifest) { this.report(new Error(`Unknown room "${worldId}"`)); return; }
    const spawn = manifest.spawns[spawnId] ?? manifest.spawns.default;
    const token = ++this.warpToken;
    this.pending = null;
    this.pinned.add(worldId);
    try {
      let host = this.ensureRoom(worldId);
      await host.mounted;
      if (host.state === 'disposed' && !this.disposed && token === this.warpToken) {
        host = this.ensureRoom(worldId);
        await host.mounted;
      }
      if (this.disposed || token !== this.warpToken) return;
      this.controller.teleport(spawn.position, spawn.yaw, spawn.pitch ?? 0);
      this.controller.setFlying(this.controller.flying, manifest.allowFlight !== false);
      this.snap = this.controller.snapshot();
      if (worldId !== this.activeId) this.setActive(worldId);
      else { this.recordEntry(); this.kit.camera.cut(); }
    } finally {
      this.pinned.delete(worldId);
    }
  }

  /** Stop the engine for good: rooms disposed, listeners removed, GPU resources freed. */
  dispose() {
    if (this.disposed) return;
    this.disposed = true;
    this.kit.manual = true;
    this.controller.onToggleFlight = null;
    this.controller.detach();
    this.pending = null;
    for (const host of this.rooms.values()) host.dispose();
    this.rooms.clear();
    this.evictAt.clear();
    this.failedAt.clear();
    this.portals.dispose();
    this.tonemap.dispose();
    this.clearPass.dispose();
    this.kit.release(this.mainColor, this.mainDepth, ...this.slots.flatMap((s) => [s.color, s.depth]));
    try { this.kit.device.destroy(); } catch { /* already gone */ }
  }

  // ------------------------------------------------------------ rooms

  private async start() {
    const host = this.ensureRoom(this.activeId, 'active');
    await host.mounted;
    if (this.disposed) return;
    // (everything declared so far compiles before the first frame: no hitch as the first room appears)
    const ready = await this.kit.ready();
    if (ready.failed) for (const e of ready.errors) this.report(new Error(`pipeline ${e.label}: ${e.message}`));
    if (this.disposed) return;
    this.kit.loop(() => this.frame());
    void this.loadWindow();
  }

  private ensureRoom(id: string, mode: 'active' | 'preview' = id === this.activeId ? 'active' : 'preview'): RoomLifecycleHost {
    this.evictAt.delete(id);
    const existing = this.rooms.get(id);
    if (existing && existing.state !== 'disposed') {
      if (existing.state === 'failed') {
        const failedTime = this.failedAt.get(id) ?? 0;
        if (now() - failedTime < FAILED_RETRY_MS) return existing;
        this.rooms.delete(id);
        this.failedAt.delete(id);
        existing.dispose();
      } else {
        return existing;
      }
    }
    const manifest = this.graph.rooms.get(id);
    if (!manifest) throw new Error(`Unknown room "${id}"`);
    const host = new RoomLifecycleHost({
      manifest,
      kit: this.kit,
      target: { color: this.colorRef, depth: this.depthRef },
      getPlayer: () => this.snap,
      onError: (err, where) => this.report(err, `room "${id}" ${where}`),
    }, mode);
    this.rooms.set(id, host);
    void host.mount(Promise.resolve().then(() => this.options.loadRoom(id)).then((m) => m.default)).then(() => {
      if (this.rooms.get(id) !== host) return;
      if (host.state === 'failed') this.failedAt.set(id, now());
      else this.failedAt.delete(id);
    });
    return host;
  }

  /** Mount what the window around the active room wants (next first, then previous, then side portal targets) and
   *  schedule what it no longer wants to be let go. */
  private async loadWindow() {
    const token = ++this.windowToken;
    const active = this.activeId;
    const want = neighborWindow(this.graph, active);
    for (const [id] of this.rooms) {
      if (!want.has(id) && !this.evictAt.has(id)) this.evictAt.set(id, now() + EVICT_DELAY_MS);
    }
    const { prev, next } = loopNeighbors(this.graph, active);
    const order = [...new Set([next, prev, ...want])];
    for (const id of order) {
      if (this.disposed || token !== this.windowToken) return;
      this.evictAt.delete(id);
      const existing = this.rooms.get(id);
      if (existing && existing.state !== 'disposed' && existing.state !== 'failed') continue;
      if (existing && existing.state === 'failed' && now() - (this.failedAt.get(id) ?? 0) < FAILED_RETRY_MS) continue;
      await this.ensureRoom(id).mounted;
    }
  }

  private evictStale() {
    if (!this.evictAt.size) return;
    const t = now();
    const want = neighborWindow(this.graph, this.activeId);
    for (const [id, at] of this.evictAt) {
      if (t < at) continue;
      this.evictAt.delete(id);
      if (want.has(id) || id === this.activeId || this.pinned.has(id) || this.pending?.endpoint.targetWorldId === id) continue;
      const host = this.rooms.get(id);
      this.rooms.delete(id);
      host?.dispose();
    }
  }

  private setActive(id: string) {
    const before = this.rooms.get(this.activeId);
    if (id !== this.activeId) before?.setMode('preview');
    this.activeId = id;
    this.ensureRoom(id, 'active').setMode('active');
    this.controller.setFlying(this.controller.flying, this.currentWorld.allowFlight !== false);
    this.recordEntry();
    this.kit.camera.cut();
    void this.loadWindow();
    try { this.options.onWorldChange?.(this.currentWorld); } catch (err) { this.report(err); }
  }

  private recordEntry() {
    const p = this.controller.position;
    this.entryPose = { position: [p[0], p[1], p[2]], yaw: this.controller.yaw, pitch: this.controller.pitch };
  }

  // ------------------------------------------------------------ frame

  private frame() {
    if (this.disposed) return;
    const kit = this.kit;
    const active = this.rooms.get(this.activeId);
    this.stepPlayer(kit.dt, active);
    this.snap = this.controller.snapshot();
    for (const host of this.rooms.values()) host.update(kit.dt, kit.time);
    this.evictStale();
    this.render();
  }

  private stepPlayer(dt: number, active: RoomLifecycleHost | undefined) {
    const c = this.controller;
    const input = c.readInput();
    if (this.pending) {
      // waiting at a doorway for the room beyond: look around, don't walk
      c.look(input);
      this.resolvePending();
      return;
    }
    const prev: [number, number, number] = [c.position[0], c.position[1], c.position[2]];
    const env: PlayerEnv = {
      terrainHeight: active?.terrainHeight ?? null,
      collider: active?.collider ?? null,
      walkBounds: active?.walkBounds,
      allowFlight: this.currentWorld.allowFlight !== false,
    };
    const { fell } = c.step(dt, input, env);
    if (fell) {
      c.teleport(this.entryPose.position, this.entryPose.yaw, this.entryPose.pitch);
      return;
    }
    this.checkCrossings(prev);
  }

  private checkCrossings(prev: [number, number, number]) {
    const c = this.controller;
    for (const ep of this.currentPortals) {
      if (!detectPortalCrossing(prev, c.position, ep, PORTAL_RADIUS, PORTAL_CENTER_Y)) continue;
      const t = transformAcrossPortal(c.position, c.yaw, ep, { position: ep.targetPosition, yaw: ep.targetYaw });
      const dst = this.rooms.get(ep.targetWorldId);
      if (dst && dst.ready) {
        c.carry(t.position, t.yaw, t.deltaYaw);
        if (ep.targetWorldId !== this.activeId) this.setActive(ep.targetWorldId);
        else { this.recordEntry(); this.kit.camera.cut(); }
      } else {
        // the room beyond is still loading (or retrying after a failure): hold at the doorway
        this.ensureRoom(ep.targetWorldId);
        this.pending = { endpoint: ep, position: t.position, deltaYaw: t.deltaYaw, since: now() };
        c.position = prev;
        c.velocity = [0, Math.min(0, c.velocity[1]), 0];
      }
      return;
    }
  }

  private resolvePending() {
    const p = this.pending!;
    const dst = this.rooms.get(p.endpoint.targetWorldId);
    if (dst && dst.ready) {
      this.pending = null;
      const c = this.controller;
      c.carry(p.position, c.yaw + p.deltaYaw, p.deltaYaw);
      this.setActive(p.endpoint.targetWorldId);
    } else if (dst && dst.state === 'failed') {
      // Failed destination: release the hold and leave the player in the current room while backoff retries.
      this.pending = null;
      this.ensureRoom(p.endpoint.targetWorldId);
    } else if (!dst || dst.state === 'disposed' || now() - p.since > DOORWAY_WAIT_MS) {
      this.pending = null;
    }
  }

  private render() {
    const kit = this.kit, cam = kit.camera, snap = this.snap;
    const eye = snap.eye, w = kit.size.render[0], h = kit.size.render[1];
    const portals = this.currentPortals;
    const live = this.pickLivePortals(portals);
    const views: { endpoint: PortalEndpoint; texture: Texture }[] = [];

    if (live.length) {
      const saved = cam.snapshot();
      try {
        for (let i = 0; i < live.length; i++) {
          const ep = live[i], slot = this.slots[i];
          if (this.renderPortalView(ep, slot, eye, snap.yaw, snap.pitch)) views.push({ endpoint: ep, texture: slot.color });
        }
      } finally {
        cam.restore(saved);
        kit.mainView.size = null;
        this.activeColor = this.mainColor;
        this.activeDepth = this.mainDepth;
      }
    }

    cam.position = [eye[0], eye[1], eye[2]];
    cam.yaw = snap.yaw;
    cam.pitch = snap.pitch;
    cam.roll = 0;
    cam.fovY = FOV_Y;
    cam.near = NEAR;
    cam.projOverride = null;
    kit.mainView.update(true);

    const inst = this.instances;
    inst.length = 0;
    for (const ep of portals) inst.push({ endpoint: ep, live: views.find((v) => v.endpoint === ep)?.texture ?? null });
    this.portals.set(inst);

    const active = this.rooms.get(this.activeId);
    const entries = active ? active.render({ mode: 'main', width: w, height: h, time: kit.time, dt: kit.dt }) : [];
    const list = this.runList;
    list.length = 0;
    if (!entries.length) list.push(this.clearPass);
    for (let i = 0; i < entries.length; i++) list.push(entries[i]);
    list.push(this.portals.pass, this.tonemap);
    kit.run(list);
    list.length = 0;
  }

  /** The nearest portals worth a live view this frame: in front of the eye, in view, their room ready. */
  private pickLivePortals(portals: readonly PortalEndpoint[]): PortalEndpoint[] {
    const s = this.snap, eye = s.eye;
    const cp = Math.cos(s.pitch);
    const fwd: [number, number, number] = [-Math.sin(s.yaw) * cp, Math.sin(s.pitch), -Math.cos(s.yaw) * cp];
    const aspect = this.kit.size.render[0] / Math.max(1, this.kit.size.render[1]);
    const halfDiag = Math.atan(Math.tan(FOV_Y / 2) * Math.sqrt(1 + aspect * aspect));
    const found: { ep: PortalEndpoint; d: number }[] = [];
    for (const ep of portals) {
      const dst = this.rooms.get(ep.targetWorldId);
      if (!dst?.ready || !isPortalVisible(eye, fwd, ep, PORTAL_CENTER_Y, PORTAL_RADIUS)) continue;
      const dx = ep.position[0] - eye[0], dy = ep.position[1] + PORTAL_CENTER_Y - eye[1], dz = ep.position[2] - eye[2];
      const d = Math.hypot(dx, dy, dz);
      const reach = PORTAL_RADIUS + 1.2;
      if (d > reach) {
        const cos = (dx * fwd[0] + dy * fwd[1] + dz * fwd[2]) / d;
        const angle = Math.acos(Math.max(-1, Math.min(1, cos)));
        if (angle > halfDiag + Math.asin(Math.min(1, reach / d))) continue;
      }
      found.push({ ep, d });
    }
    found.sort((a, b) => a.d - b.d);
    return found.slice(0, LIVE_PORTAL_SLOTS).map((f) => f.ep);
  }

  /** Draw the room beyond `ep` into `slot`, seen from the eye carried through the portal, clipped at its doorway. */
  private renderPortalView(ep: PortalEndpoint, slot: Slot, eye: readonly number[], yaw: number, pitch: number): boolean {
    const kit = this.kit, cam = kit.camera;
    const dst = this.rooms.get(ep.targetWorldId);
    const sw = slot.color.width, sh = slot.color.height;
    if (!dst?.ready || sw <= 0 || sh <= 0) return false;
    const target = { position: ep.targetPosition, yaw: ep.targetYaw };
    const t = transformAcrossPortal(eye, yaw, ep, target);
    cam.position = t.position;
    cam.yaw = t.yaw;
    cam.pitch = pitch;
    cam.roll = 0;
    cam.fovY = FOV_Y;
    cam.near = NEAR;
    const view = viewMatrixFromPose(t.position, t.yaw, pitch, this.tmpView);
    cam.projOverride = buildObliqueReversedZProjection(FOV_Y, sw / sh, NEAR, view, ep.targetPosition, portalForward(ep.targetYaw), this.tmpProj);
    this.activeColor = slot.color;
    this.activeDepth = slot.depth;
    kit.mainView.size = [sw, sh];
    kit.mainView.update(true);
    const entries = dst.render({ mode: 'portal', width: sw, height: sh, time: kit.time, dt: kit.dt });
    if (!entries.length) return false;
    // the room's own arches (idle: no views within views), all but the one being looked through
    const inst = this.instances;
    inst.length = 0;
    for (const e of this.graph.portals.get(ep.targetWorldId) ?? []) {
      if (Math.hypot(e.position[0] - target.position[0], e.position[1] - target.position[1], e.position[2] - target.position[2]) < 0.05) continue;
      inst.push({ endpoint: e, live: null });
    }
    this.portals.set(inst);
    const list = this.runList;
    list.length = 0;
    for (let i = 0; i < entries.length; i++) list.push(entries[i]);
    list.push(this.portals.pass);
    kit.run(list);
    list.length = 0;
    return true;
  }

  private report(err: unknown, where?: string) {
    const e = where && err instanceof Error ? Object.assign(new Error(`${where}: ${err.message}`), { cause: err }) : err;
    if (this.options.onError) {
      try { this.options.onError(e); } catch { /* the handler's own failure */ }
    } else {
      console.error('[portalverse]', e);
    }
  }
}
