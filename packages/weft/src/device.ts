// What the page is running on, and a guard against a load that crashed.
//
//   gpuName()    the GPU's name as the browser gives it (Chrome names the Apple chip or the card through ANGLE)
//   isAppleGpu() an Apple GPU, a Mac's: a tile GPU, where MSAA writes the multisampled depth out every
//                frame (two to four times the frame) — start it without
//
// The load guard: a load marks itself
// unsettled as it starts (begin) and clears the mark once it has run long enough (settle); one that crashed the tab,
// the GPU or the machine never does, and the next load steps a profile down the ladder, kept in this browser as the
// heaviest auto may choose (cap). A GPU lost while the page is shown does the same (failed). A choice by hand isn't
// overruled: reset() forgets the cap.
//
//   const guard = new LoadGuard({ guard: 'game.loadGuard', safe: 'game.safeProfile' }, ['rtx', 'm5', 'm1pro', 'm1air']);
//   const run = byHand ?? guard.choose(detected);
//   guard.begin(run);
//   …the world built, the loop running…
//   guard.settle(() => kit.frameIndex);
//   kit.device.lost.then((i) => { if (i.reason !== 'destroyed') guard.failed(); });

let gpuNameCache: string | null = null;
/** the GPU's name ('' where the browser won't say), asked of a throwaway WebGL context once */
export function gpuName(): string {
  if (gpuNameCache !== null) return gpuNameCache;
  gpuNameCache = '';
  if (typeof document === 'undefined') return gpuNameCache;
  try {
    const gl = document.createElement('canvas').getContext('webgl');
    if (!gl) return gpuNameCache;
    const ext = gl.getExtension('WEBGL_debug_renderer_info');
    gpuNameCache = ext ? String(gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) ?? '') : String(gl.getParameter(gl.RENDERER) ?? '');
    gl.getExtension('WEBGL_lose_context')?.loseContext();
  } catch { /* unnamed */ }
  return gpuNameCache;
}

export function isAppleGpu(name = gpuName()): boolean {
  if (/Apple/.test(name)) return true;
  if (typeof navigator === 'undefined') return false;
  return /Macintosh/.test(navigator.userAgent) && !/Intel|AMD|NVIDIA|Radeon/i.test(name);
}

/** a load guard's two keys in localStorage: the mark a load holds while unsettled, and the heaviest step auto may
 *  choose */
export interface LoadGuardKeys { guard: string; safe: string }

export class LoadGuard<P extends string = string> {
  /** the heaviest step auto may choose in this browser (null: no limit) — after a load that crashed */
  cap: P | null;
  /** the step the last load ran at, if it never settled (it crashed, or the machine did) */
  readonly crashed: P | null;
  private running: P | null = null;
  private timer: ReturnType<typeof setInterval> | null = null;
  private visOff: (() => void) | null = null;
  /** `ladder`: the steps auto may choose, heaviest first (a step not on it — a phone's own — is never stepped down) */
  constructor(readonly keys: LoadGuardKeys, readonly ladder: readonly P[]) {
    const was = this.read(keys.guard);
    this.crashed = this.valid(was) ? was : null;
    const s = this.read(keys.safe);
    this.cap = this.valid(s) ? s : null;
    if (this.crashed) this.lower(this.below(this.crashed));
    if (typeof addEventListener !== 'undefined') {
      const clean = () => this.write(keys.guard, null);
      addEventListener('pagehide', clean);
      addEventListener('beforeunload', clean);
    }
  }
  /** one step lighter than `p` on the ladder (null at its foot, or off it) */
  below(p: P): P | null {
    const i = this.ladder.indexOf(p);
    return i >= 0 && i < this.ladder.length - 1 ? this.ladder[i + 1] : null;
  }
  /** the lighter of two steps (either null: the other) */
  lighter(a: P | null, b: P | null): P | null {
    if (!a) return b;
    if (!b) return a;
    return this.ladder.indexOf(a) >= this.ladder.indexOf(b) ? a : b;
  }
  /** what auto runs: `detected`, no heavier than the cap (a step off the ladder as it is) */
  choose(detected: P): P {
    return this.ladder.includes(detected) ? (this.lighter(detected, this.cap) as P) : detected;
  }
  /** the cap lowered to `p` (if it's lighter than the cap) — the governor's last step: lighter from the next load on */
  lower(p: P | null): boolean {
    const now = this.lighter(this.cap, p);
    if (now === this.cap) return false;
    this.cap = now;
    this.write(this.keys.safe, now);
    return true;
  }
  /** this load runs `step`: marked unsettled until settle() clears it */
  begin(step: P) {
    this.running = step;
    this.write(this.keys.guard, step);
  }
  /** cleared once the page has shown `seconds` of frames (counted a second at a time, only while visible and only if
   *  frameIndex moved); also clears on tab-hide once at least one second of live frames has rendered so closing Chrome
   *  from a background tab never falsely counts as a GPU crash */
  settle(frameIndex: () => number, seconds = 20) {
    if (this.timer) clearInterval(this.timer);
    if (this.visOff) { this.visOff(); this.visOff = null; }
    let ran = 0, frame = frameIndex();
    const finish = () => {
      if (this.timer) { clearInterval(this.timer); this.timer = null; }
      if (this.visOff) { this.visOff(); this.visOff = null; }
      this.write(this.keys.guard, null);
    };
    if (typeof document !== 'undefined') {
      const onVis = () => { if (document.visibilityState === 'hidden' && ran >= 1) finish(); };
      document.addEventListener('visibilitychange', onVis);
      this.visOff = () => document.removeEventListener('visibilitychange', onVis);
    }
    this.timer = setInterval(() => {
      const shown = typeof document === 'undefined' || document.visibilityState === 'visible';
      if (shown && frameIndex() > frame) ran++;
      frame = frameIndex();
      if (ran >= seconds) finish();
    }, 1000);
  }
  /** the GPU failed while the page was shown: the next load a step lighter than this one */
  failed() {
    if (this.running) this.lower(this.below(this.running));
    this.clear();
  }
  /** mark this load cleanly settled/exited (e.g. on an intentional desktop app quit before settle() elapses) */
  clear() {
    if (this.timer) { clearInterval(this.timer); this.timer = null; }
    if (this.visOff) { this.visOff(); this.visOff = null; }
    this.write(this.keys.guard, null);
  }
  /** forget the cap (a profile chosen by hand) */
  reset() {
    this.cap = null;
    this.write(this.keys.safe, null);
  }
  private valid(v: string | null): v is P { return !!v && (this.ladder as readonly string[]).includes(v); }
  private read(k: string): string | null { try { return localStorage.getItem(k); } catch { return null; } }
  private write(k: string, v: string | null) {
    try { if (v === null) localStorage.removeItem(k); else localStorage.setItem(k, v); } catch { /* no guard */ }
  }
}
