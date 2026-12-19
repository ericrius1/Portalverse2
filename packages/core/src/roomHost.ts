// One mounted room: its context, its callbacks, and its lifecycle (mount → active ⇄ preview → disposed). Free of the
// GPU, so the ordering rules are tested on their own.
import type { Kit, Ref, RunEntry } from '@portalverse/weft';
import { breathe as defaultBreathe } from './defineRoom';
import { DEFAULT_WALK_BOUNDS } from './layout';
import type {
  PlayerSnapshot, RoomCollider, RoomContext, RoomDefinition, RoomManifest, RoomMode, RoomRenderView, TerrainHeightFn, WalkBounds,
} from './types';

export type RoomHostState = 'idle' | 'mounting' | 'mounted' | 'failed' | 'disposed';

export interface RoomHostOptions {
  manifest: RoomManifest;
  kit: Kit;
  target: { readonly color: Ref; readonly depth: Ref };
  /** The live player (asked only while the room is active). */
  getPlayer: () => PlayerSnapshot | null;
  /** A room's own error: reported, and the room carries on where it can. */
  onError?: (err: unknown, where: string) => void;
  breathe?: () => Promise<void>;
}

type RenderFn = (view: RoomRenderView) => readonly RunEntry[];
const EMPTY: readonly RunEntry[] = Object.freeze([]);

export class RoomLifecycleHost {
  readonly id: string;
  readonly manifest: RoomManifest;
  readonly ctx: RoomContext;
  private state_: RoomHostState = 'idle';
  private mode_: RoomMode;
  private activated = false;
  private renderFn: RenderFn | null = null;
  private updates: ((dt: number, elapsed: number) => void)[] = [];
  private activators: (() => void | (() => void))[] = [];
  private activeCleanups: (() => void)[] = [];
  private disposers: (() => void)[] = [];
  private renderFailed = false;
  private mountPending = false;
  terrainHeight: TerrainHeightFn | null = null;
  collider: RoomCollider | null = null;
  walkBounds: WalkBounds = { ...DEFAULT_WALK_BOUNDS };
  /** Settles when mounting has finished (resolves even if the room failed: see `state`). */
  mounted: Promise<void> = Promise.resolve();
  /** The error the room's mount threw, if it failed. */
  error: unknown = null;

  constructor(private readonly opts: RoomHostOptions, mode: RoomMode = 'preview') {
    this.id = opts.manifest.id;
    this.manifest = opts.manifest;
    this.mode_ = mode;
    const host = this;
    const live = () => host.state_ !== 'disposed';
    this.ctx = Object.freeze({
      id: this.id,
      manifest: this.manifest,
      get mode() { return host.mode_; },
      kit: opts.kit,
      target: opts.target,
      get player() { return host.mode_ === 'active' && live() ? opts.getPlayer() : null; },
      setRender(fn: RenderFn) { if (live()) { host.renderFn = fn; host.renderFailed = false; } },
      onUpdate(fn: (dt: number, elapsed: number) => void) { if (live()) host.updates.push(fn); },
      onActivate(fn: () => void | (() => void)) {
        if (!live()) return;
        host.activators.push(fn);
        // (asked for after the room was already made active: it runs now, as it would have then)
        if (host.activated) host.runActivator(fn);
      },
      onDispose(fn: () => void) {
        // (disposed while still mounting: kept, and run as the mount finishes; after that, run at once)
        if (live() || host.mountPending) host.disposers.push(fn);
        else host.safe(fn, 'onDispose');
      },
      setTerrainHeight(fn: TerrainHeightFn) { if (live()) host.terrainHeight = fn; },
      setCollider(collider: RoomCollider) { if (live()) host.collider = collider; },
      setWalkBounds(bounds: Partial<WalkBounds>) {
        if (!live()) return;
        const b = { ...host.walkBounds };
        for (const k of ['minX', 'maxX', 'minZ', 'maxZ', 'minY', 'maxY'] as const) {
          const v = bounds[k];
          if (typeof v === 'number' && !Number.isNaN(v)) b[k] = v;
        }
        host.walkBounds = b;
      },
      breathe: opts.breathe ?? (() => defaultBreathe()),
    });
  }

  get state() { return this.state_; }
  get mode() { return this.mode_; }
  /** Mounted and drawing. */
  get ready() { return this.state_ === 'mounted'; }
  get isActive() { return this.activated; }

  /** Mount the room. Safe to call once; later calls return the same promise. */
  mount(def: RoomDefinition | Promise<RoomDefinition>): Promise<void> {
    if (this.state_ !== 'idle') return this.mounted;
    this.state_ = 'mounting';
    this.mountPending = true;
    this.mounted = (async () => {
      try {
        const room = await def;
        if (this.state_ === 'disposed') return;
        if (!room || typeof room.mount !== 'function') throw new Error(`Room "${this.id}" has no default export from defineRoom(...)`);
        if (room.id !== this.id) console.warn(`[portalverse] room module for "${this.id}" calls itself "${room.id}"`);
        await room.mount(this.ctx);
      } catch (err) {
        this.error = err;
        this.report(err, 'mount');
        if (this.state_ !== 'disposed') this.state_ = 'failed';
      } finally {
        this.mountPending = false;
      }
      if (this.state_ === 'mounting') {
        this.state_ = 'mounted';
        if (this.mode_ === 'active') this.activate();
        return;
      }
      // (failed, or disposed while mounting: whatever the mount made is let go now)
      this.runDisposers();
    })();
    return this.mounted;
  }

  /** Make the room active (the player is in it) or a preview (seen through a portal). */
  setMode(mode: RoomMode) {
    if (this.state_ === 'disposed' || mode === this.mode_) return;
    this.mode_ = mode;
    if (this.state_ !== 'mounted') return;
    if (mode === 'active') this.activate();
    else this.deactivate();
  }

  update(dt: number, elapsed: number) {
    if (this.state_ !== 'mounted') return;
    const list = this.updates;
    for (let i = 0; i < list.length; i++) {
      const fn = list[i];
      try { fn(dt, elapsed); } catch (err) {
        // (an update that throws is dropped, so one bad callback reports once rather than every frame)
        this.report(err, 'onUpdate');
        list.splice(i--, 1);
      }
    }
  }

  render(view: RoomRenderView): readonly RunEntry[] {
    if (this.state_ !== 'mounted' || !this.renderFn) return EMPTY;
    try {
      return this.renderFn(view) ?? EMPTY;
    } catch (err) {
      if (!this.renderFailed) this.report(err, 'render');
      this.renderFailed = true;
      return EMPTY;
    }
  }

  /** Let the room go: undo its activation, then run its onDispose callbacks (last registered first). */
  dispose() {
    if (this.state_ === 'disposed') return;
    const wasMounting = this.state_ === 'mounting';
    this.deactivate();
    this.state_ = 'disposed';
    this.renderFn = null;
    this.updates = [];
    this.activators = [];
    // (still mounting: its disposers run when the mount finishes, so nothing it makes after this point leaks)
    if (!wasMounting) this.runDisposers();
  }

  private activate() {
    if (this.activated) return;
    this.activated = true;
    for (const fn of [...this.activators]) this.runActivator(fn);
  }

  private runActivator(fn: () => void | (() => void)) {
    try {
      const undo = fn();
      if (typeof undo === 'function') this.activeCleanups.push(undo);
    } catch (err) { this.report(err, 'onActivate'); }
  }

  private deactivate() {
    if (!this.activated) return;
    this.activated = false;
    const list = this.activeCleanups.splice(0);
    for (let i = list.length - 1; i >= 0; i--) this.safe(list[i], 'onActivate cleanup');
  }

  private runDisposers() {
    const list = this.disposers.splice(0);
    for (let i = list.length - 1; i >= 0; i--) this.safe(list[i], 'onDispose');
  }

  private safe(fn: () => void, where: string) {
    try { fn(); } catch (err) { this.report(err, where); }
  }

  private report(err: unknown, where: string) {
    if (this.opts.onError) this.opts.onError(err, where);
    else console.error(`[portalverse] room "${this.id}" ${where}:`, err);
  }
}
