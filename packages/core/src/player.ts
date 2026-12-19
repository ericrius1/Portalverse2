// First-person controller. The physics is a pure `step(dt, input, env)` (tested without a DOM); `attach(canvas)` feeds
// it from the keyboard, pointer lock and pointer drags.
import { DEFAULT_WALK_BOUNDS, EYE_HEIGHT } from './layout';
import { rotateY } from './portalMath';
import type { PlayerSnapshot, RoomCollider, TerrainHeightFn, WalkBounds } from './types';

export const WALK_SPEED = 8.2;
export const SPRINT_SPEED = 14.5;
export const FLY_SPEED = 12;
export const FLY_BOOST_SPEED = 28;
export const GRAVITY = 22;
export const JUMP_SPEED = 8.4;
export const PLAYER_RADIUS = 0.4;
export const PLAYER_HEIGHT = 1.8;
/** How far below the feet the ground may drop and still be walked down onto rather than fallen from. */
export const STEP_DOWN = 0.45;
const PITCH_LIMIT = Math.PI / 2 - 0.01;
const LOOK_SENSITIVITY = 0.0022;
const DRAG_SENSITIVITY = 0.0045;

/** One frame's intent. `moveX` strafes right, `moveZ` walks forward (each -1..1). Look deltas are radians. */
export interface PlayerInput {
  moveX: number;
  moveZ: number;
  sprint: boolean;
  /** Space: jump when walking, ascend when flying. */
  jump: boolean;
  ascend: boolean;
  descend: boolean;
  lookYaw: number;
  lookPitch: number;
}

export const NO_INPUT: Readonly<PlayerInput> = Object.freeze({
  moveX: 0, moveZ: 0, sprint: false, jump: false, ascend: false, descend: false, lookYaw: 0, lookPitch: 0,
});

/** The room the player is walking in. */
export interface PlayerEnv {
  terrainHeight?: TerrainHeightFn | null;
  collider?: RoomCollider | null;
  walkBounds?: WalkBounds;
  allowFlight?: boolean;
}

export interface StepResult {
  /** The player dropped below the room's `walkBounds.minY` (the engine puts them back where they came in). */
  fell: boolean;
}

const approach = (from: number, to: number, rate: number, dt: number) => to + (from - to) * Math.exp(-rate * dt);

export class PlayerController {
  position: [number, number, number] = [0, 0, 0];
  velocity: [number, number, number] = [0, 0, 0];
  yaw = 0;
  pitch = 0;
  grounded = false;
  flying = false;

  // ---- input state (from attach)
  private keys = new Set<string>();
  private lookYaw = 0;
  private lookPitch = 0;
  private canvas: HTMLCanvasElement | null = null;
  private detachFns: (() => void)[] = [];
  private dragging: { id: number; x: number; y: number } | null = null;
  /** Called when F toggles flight from the keyboard (the engine supplies whether the room allows it). */
  onToggleFlight: (() => void) | null = null;

  constructor(position?: readonly number[], yaw = 0, pitch = 0) {
    if (position) this.position = [position[0], position[1], position[2]];
    this.yaw = yaw;
    this.pitch = pitch;
  }

  /** Put the player somewhere, standing still. */
  teleport(pos: readonly number[], yaw: number, pitch?: number) {
    this.position = [pos[0], pos[1], pos[2]];
    this.yaw = yaw;
    if (pitch !== undefined) this.pitch = Math.max(-PITCH_LIMIT, Math.min(PITCH_LIMIT, pitch));
    this.velocity = [0, 0, 0];
    this.grounded = false;
  }

  /** Carry the player through a portal: new pose, momentum turned by `deltaYaw` so they keep walking the same way. */
  carry(pos: readonly number[], yaw: number, deltaYaw: number) {
    this.position = [pos[0], pos[1], pos[2]];
    this.yaw = yaw;
    this.velocity = rotateY(this.velocity, deltaYaw);
  }

  /** Flip flight on or off (stays off where flight isn't allowed). Returns whether the player now flies. */
  toggleFlight(allowFlight = true): boolean {
    return this.setFlying(!this.flying, allowFlight);
  }

  setFlying(on: boolean, allowFlight = true): boolean {
    const next = on && allowFlight;
    if (next !== this.flying) {
      this.flying = next;
      this.velocity[1] = 0;
      if (next) this.grounded = false;
    }
    return this.flying;
  }

  get eye(): [number, number, number] {
    return [this.position[0], this.position[1] + EYE_HEIGHT, this.position[2]];
  }

  snapshot(): PlayerSnapshot {
    return {
      position: [this.position[0], this.position[1], this.position[2]],
      eye: this.eye,
      yaw: this.yaw,
      pitch: this.pitch,
      velocity: [this.velocity[0], this.velocity[1], this.velocity[2]],
      grounded: this.grounded,
      flying: this.flying,
    };
  }

  /** Turn the view by the input's look deltas (pitch kept short of straight up and down). */
  look(input: Pick<PlayerInput, 'lookYaw' | 'lookPitch'>) {
    this.yaw -= input.lookYaw;
    this.pitch = Math.max(-PITCH_LIMIT, Math.min(PITCH_LIMIT, this.pitch - input.lookPitch));
  }

  /** Advance the physics one frame. */
  step(dt: number, input: Readonly<PlayerInput>, env: PlayerEnv = {}): StepResult {
    dt = Math.max(0, Math.min(dt, 1 / 15));
    const bounds = env.walkBounds ?? DEFAULT_WALK_BOUNDS;
    if (this.flying && env.allowFlight === false) this.setFlying(false);

    this.look(input);

    // wish direction on the ground plane
    let mx = input.moveX, mz = input.moveZ;
    const ml = Math.hypot(mx, mz);
    if (ml > 1) { mx /= ml; mz /= ml; }
    const sy = Math.sin(this.yaw), cy = Math.cos(this.yaw);
    // forward (-sin, -cos), right (cos, -sin)
    const wx = -sy * mz + cy * mx, wz = -cy * mz - sy * mx;
    const v = this.velocity;

    if (this.flying) {
      const speed = input.sprint ? FLY_BOOST_SPEED : FLY_SPEED;
      const up = (input.jump || input.ascend ? 1 : 0) - (input.descend ? 1 : 0);
      v[0] = approach(v[0], wx * speed, 8, dt);
      v[2] = approach(v[2], wz * speed, 8, dt);
      v[1] = approach(v[1], up * speed, 8, dt);
    } else {
      const speed = input.sprint ? SPRINT_SPEED : WALK_SPEED;
      const rate = this.grounded ? 14 : 2.5;
      v[0] = approach(v[0], wx * speed, rate, dt);
      v[2] = approach(v[2], wz * speed, rate, dt);
      if (this.grounded && input.jump) {
        v[1] = JUMP_SPEED;
        this.grounded = false;
      }
    }

    const from: [number, number, number] = [this.position[0], this.position[1], this.position[2]];
    // (vertically, the mean of the velocity before and after gravity: exact for a constant pull, so a jump peaks at
    // v²/2g whatever the frame rate)
    let vyMean = v[1];
    if (!this.flying && !this.grounded) {
      const vy0 = v[1];
      v[1] -= GRAVITY * dt;
      vyMean = 0.5 * (vy0 + v[1]);
    }
    let x = from[0] + v[0] * dt, y = from[1] + vyMean * dt, z = from[2] + v[2] * dt;

    if (env.collider) {
      const r = env.collider.move(from, [x, y, z], PLAYER_RADIUS, PLAYER_HEIGHT);
      if (Number.isFinite(r[0]) && Number.isFinite(r[1])) { x = r[0]; z = r[1]; }
    }
    x = Math.max(bounds.minX, Math.min(bounds.maxX, x));
    z = Math.max(bounds.minZ, Math.min(bounds.maxZ, z));
    // (velocity into a wall or a bound is lost, so the player slides along it instead of pressing on)
    if (dt > 0) { v[0] = (x - from[0]) / dt; v[2] = (z - from[2]) / dt; }
    if (y > bounds.maxY) { y = bounds.maxY; if (v[1] > 0) v[1] = 0; }

    const ground = env.terrainHeight ? env.terrainHeight(x, z, from[1]) : 0;
    const hasGround = Number.isFinite(ground);
    if (this.flying) {
      if (hasGround && y < ground) { y = ground; if (v[1] < 0) v[1] = 0; }
      this.grounded = false;
    } else if (hasGround && y <= ground) {
      y = ground;
      if (v[1] < 0) v[1] = 0;
      this.grounded = true;
    } else if (hasGround && this.grounded && v[1] <= 0 && y - ground <= STEP_DOWN) {
      // walking down a slope or a step: stay on it
      y = ground;
      v[1] = 0;
    } else {
      this.grounded = false;
    }
    this.position = [x, y, z];
    return { fell: y < bounds.minY };
  }

  // ------------------------------------------------------------ DOM input

  /** The intent from the keyboard and pointer since the last call (look deltas are consumed). */
  readInput(): PlayerInput {
    const k = this.keys;
    const has = (...codes: string[]) => codes.some((c) => k.has(c));
    const input: PlayerInput = {
      moveX: (has('KeyD', 'ArrowRight') ? 1 : 0) - (has('KeyA', 'ArrowLeft') ? 1 : 0),
      moveZ: (has('KeyW', 'ArrowUp') ? 1 : 0) - (has('KeyS', 'ArrowDown') ? 1 : 0),
      sprint: has('ShiftLeft', 'ShiftRight'),
      jump: has('Space'),
      ascend: has('KeyE'),
      descend: has('KeyC', 'KeyQ'),
      lookYaw: this.lookYaw,
      lookPitch: this.lookPitch,
    };
    this.lookYaw = 0;
    this.lookPitch = 0;
    return input;
  }

  /** Listen to the keyboard and pointer: click the canvas to lock the pointer (Escape unlocks), or drag to look. */
  attach(canvas: HTMLCanvasElement) {
    this.detach();
    this.canvas = canvas;
    const on = <K extends string>(target: EventTarget, type: K, fn: (e: never) => void, opts?: AddEventListenerOptions) => {
      const h = fn as unknown as EventListener;
      target.addEventListener(type, h, opts);
      this.detachFns.push(() => target.removeEventListener(type, h, opts));
    };
    const typing = (e: Event) => {
      const t = e.target as HTMLElement | null;
      return !!t && (t instanceof HTMLInputElement || t instanceof HTMLTextAreaElement || t instanceof HTMLSelectElement || t.isContentEditable);
    };
    const locked = () => document.pointerLockElement === canvas;

    on(window, 'keydown', (e: KeyboardEvent) => {
      if (typing(e) || e.metaKey || e.ctrlKey || e.altKey) return;
      if (e.code === 'KeyF') {
        if (!e.repeat) this.onToggleFlight?.();
        return;
      }
      this.keys.add(e.code);
      if (e.code === 'Space' || e.code.startsWith('Arrow')) e.preventDefault();
    });
    on(window, 'keyup', (e: KeyboardEvent) => { this.keys.delete(e.code); });
    on(window, 'blur', () => { this.keys.clear(); this.dragging = null; });
    on(document, 'visibilitychange', () => { if (document.hidden) this.keys.clear(); });

    on(canvas, 'pointerdown', (e: PointerEvent) => {
      if (locked()) return;
      if (e.pointerType === 'mouse' && e.button === 0 && typeof canvas.requestPointerLock === 'function') {
        try {
          const r = canvas.requestPointerLock() as unknown;
          if (r && typeof (r as Promise<void>).catch === 'function') (r as Promise<void>).catch(() => {});
        } catch { /* pointer lock refused: drag to look instead */ }
      }
      this.dragging = { id: e.pointerId, x: e.clientX, y: e.clientY };
      try { canvas.setPointerCapture(e.pointerId); } catch { /* not capturable */ }
    });
    on(canvas, 'pointermove', (e: PointerEvent) => {
      if (locked()) {
        this.lookYaw += (e.movementX || 0) * LOOK_SENSITIVITY;
        this.lookPitch += (e.movementY || 0) * LOOK_SENSITIVITY;
        return;
      }
      const d = this.dragging;
      if (!d || d.id !== e.pointerId) return;
      this.lookYaw += (e.clientX - d.x) * DRAG_SENSITIVITY;
      this.lookPitch += (e.clientY - d.y) * DRAG_SENSITIVITY;
      d.x = e.clientX;
      d.y = e.clientY;
    });
    const endDrag = (e: PointerEvent) => {
      if (this.dragging?.id === e.pointerId) this.dragging = null;
    };
    on(canvas, 'pointerup', endDrag);
    on(canvas, 'pointercancel', endDrag);
    on(document, 'pointerlockchange', () => { this.dragging = null; });
    if (!canvas.style.touchAction) canvas.style.touchAction = 'none';
  }

  /** Stop listening (and release the pointer if it is locked to this canvas). */
  detach() {
    for (const fn of this.detachFns.splice(0)) fn();
    if (this.canvas && typeof document !== 'undefined' && document.pointerLockElement === this.canvas) document.exitPointerLock();
    this.canvas = null;
    this.keys.clear();
    this.dragging = null;
    this.lookYaw = 0;
    this.lookPitch = 0;
  }
}
