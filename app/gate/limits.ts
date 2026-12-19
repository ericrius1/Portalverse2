// The Room Gate's verdict: a room's measurements held against the runtime limits in scripts/room-budgets.json.
// Pure, so it is unit tested on its own (limits.test.ts).

export interface RuntimeLimits {
  /** Draw calls the room records in one frame of its own view. */
  drawCalls: number;
  /** Triangles the room draws in one frame of its own view. */
  triangles: number;
  /** GPU memory (textures and buffers) the room holds while mounted. */
  gpuMemoryBytes: number;
  /** From starting to load the room's code to its shaders compiled and ready to draw. */
  loadMs: number;
  /** The longest the room blocks the page's main thread at once while it loads (a stutter for the player). */
  longestTaskMs: number;
  /** The room's own CPU time per frame: its update, its render callback, and recording its draws. */
  frameCpuMs: number;
}

/** What one walk through a room measured (the most it reached over every pose and frame). */
export interface RoomMeasurement {
  drawCalls: number;
  indirectDraws: number;
  triangles: number;
  renderPasses: number;
  computePasses: number;
  gpuMemoryBytes: number;
  loadMs: number;
  /** 0: no task of 50 ms or more (the browser reports none shorter) */
  longestTaskMs: number;
  frameCpuMs: number;
  /** GPU time of the room's passes per frame, where the GPU can time itself (null on a software adapter) */
  gpuMs: number | null;
  /** What was still held after the room was unloaded, compared with before it loaded (each count 0 when clean). */
  leaked: { textures: number; buffers: number; uniformBuffers: number; pipelines: number; bytes: number };
  /** Mounted, drawn and unloaded a second time without trouble (rooms are remounted as players come back). */
  remountOk: boolean;
  /** Errors the room threw, and WebGPU validation errors while it was loaded. */
  errors: string[];
}

export interface GateCheck {
  name: string;
  value: string;
  limit: string;
  ok: boolean;
}

const mib = (n: number) => `${(n / 1048576).toFixed(1)} MiB`;
const ms = (n: number) => `${Math.round(n)} ms`;
const count = (n: number) => n.toLocaleString('en-US');

/** Hold one room's measurements against the limits. */
export function evaluateRoom(m: RoomMeasurement, limits: RuntimeLimits): { ok: boolean; checks: GateCheck[] } {
  const leakParts = Object.entries(m.leaked)
    .filter(([, n]) => n > 0)
    .map(([k, n]) => (k === 'bytes' ? mib(n) : `${n} ${k}`));
  const checks: GateCheck[] = [
    {
      name: 'Draw calls per frame',
      value: count(m.drawCalls) + (m.indirectDraws ? ` (${m.indirectDraws} indirect)` : ''),
      limit: `≤ ${count(limits.drawCalls)}`,
      ok: m.drawCalls <= limits.drawCalls,
    },
    {
      name: 'Triangles per frame',
      value: count(m.triangles) + (m.indirectDraws ? ' + indirect' : ''),
      limit: `≤ ${count(limits.triangles)}`,
      ok: m.triangles <= limits.triangles,
    },
    { name: 'GPU memory', value: mib(m.gpuMemoryBytes), limit: `≤ ${mib(limits.gpuMemoryBytes)}`, ok: m.gpuMemoryBytes <= limits.gpuMemoryBytes },
    { name: 'Load time', value: ms(m.loadMs), limit: `≤ ${ms(limits.loadMs)}`, ok: m.loadMs <= limits.loadMs },
    {
      name: 'Longest main-thread block',
      value: m.longestTaskMs > 0 ? ms(m.longestTaskMs) : '< 50 ms',
      limit: `≤ ${ms(limits.longestTaskMs)}`,
      ok: m.longestTaskMs <= limits.longestTaskMs,
    },
    { name: 'CPU per frame', value: `${m.frameCpuMs.toFixed(2)} ms`, limit: `≤ ${limits.frameCpuMs} ms`, ok: m.frameCpuMs <= limits.frameCpuMs },
    { name: 'Left behind after unload', value: leakParts.length ? leakParts.join(', ') : 'nothing', limit: 'nothing', ok: leakParts.length === 0 },
    { name: 'Loads again after unload', value: m.remountOk ? 'yes' : 'no', limit: 'yes', ok: m.remountOk },
    { name: 'Errors', value: m.errors.length ? m.errors.join(' · ') : 'none', limit: 'none', ok: m.errors.length === 0 },
  ];
  return { ok: checks.every((c) => c.ok), checks };
}
