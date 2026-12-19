// Helpers for room authors: defineRoom, a seeded random, and breathe() for splitting long setup into small pieces.
import type { RoomContext, RoomDefinition } from './types';

export { NO_GROUND } from './types';

/** Declare a room. `id` must match the room's folder and its `registry.json` entry. */
export function defineRoom(id: string, spec: { mount(ctx: RoomContext): void | Promise<void> }): RoomDefinition {
  if (!id || typeof id !== 'string') throw new Error('defineRoom: id must be a non-empty string');
  if (!spec || typeof spec.mount !== 'function') throw new Error(`defineRoom('${id}'): spec.mount must be a function`);
  const mount = spec.mount.bind(spec);
  return Object.freeze({ id, mount });
}

/** A deterministic random in [0, 1) (mulberry32): the same seed gives the same sequence on every machine. */
export function seededRandom(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const now = () => (typeof performance !== 'undefined' ? performance.now() : Date.now());
let lastYield = now();

function yieldOnce(): Promise<void> {
  return new Promise((resolve) => {
    let done = false;
    const finish = () => {
      if (done) return;
      done = true;
      resolve();
    };
    // (a hidden tab never runs animation frames: the timeout makes sure setup still finishes there)
    if (typeof requestAnimationFrame === 'function') requestAnimationFrame(() => setTimeout(finish, 0));
    setTimeout(finish, 50);
  });
}

/** Yield to the browser if more than `budgetMs` (default 6) have passed since the last yield; otherwise resolve at
 *  once. Call it often inside long setup loops: it only pauses when the work has run long enough to stutter a frame. */
export async function breathe(budgetMs = 6): Promise<void> {
  if (now() - lastYield < budgetMs) return;
  await yieldOnce();
  lastYield = now();
}
