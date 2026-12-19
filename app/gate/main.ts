// The Room Gate page (gate.html): loads each room on its own, walks a camera through it, and measures what it really
// costs — the draws and triangles it sends to the GPU, the memory it holds, how long it takes to load and how long it
// blocks the page, its CPU time per frame — then unloads it, checks that it left nothing behind, and loads it once
// more. `pnpm run gate` drives this page in headless Chrome; open /gate.html (or /gate.html?room=<id>) to see it.
import {
  FOV_Y, NEAR, PlayerController, RoomLifecycleHost, validateRegistry,
  type PlayerSnapshot, type RoomManifest, type RoomModule,
} from '@portalverse/core';
import { createKit, Ref, type Kit, type RunEntry, type Texture } from '@portalverse/weft';
import tonemapShader from '../../packages/core/src/shaders/tonemap.wgsl';
import registryJson from '../../registry.json';
import budgets from '../../scripts/room-budgets.json';
import { countDuring, installCounter, liveGpu } from './counter';
import { evaluateRoom, type GateCheck, type RoomMeasurement, type RuntimeLimits } from './limits';

export interface GateRoomResult {
  id: string;
  name: string;
  ok: boolean;
  checks: GateCheck[];
  measurement: RoomMeasurement;
}

export interface GateState {
  /** unavailable: this browser has no WebGPU (nothing measured). error: the gate itself failed. */
  status: 'running' | 'done' | 'unavailable' | 'error';
  reason?: string;
  adapter?: { description: string; software: boolean; gpuTimed: boolean };
  limits: RuntimeLimits;
  rooms: GateRoomResult[];
}

/** Where the camera stands in each room (feet on the room's ground): arriving, in the middle, near the exit looking
 *  back, and across the room from one side. */
const POSES = [
  { x: 0, z: 34.5, yaw: 0, pitch: 0.05 },
  { x: 0, z: 0, yaw: 0, pitch: 0 },
  { x: 0, z: -30, yaw: Math.PI, pitch: 0.05 },
  { x: 6, z: 8, yaw: Math.PI / 2, pitch: 0.15 },
];
const FRAMES_PER_POSE = 12;

const limits = budgets.runtime as RuntimeLimits;
const registry = validateRegistry(registryJson);
const roomModules = import.meta.glob<RoomModule>('../../worlds/*/index.ts');
const state: GateState = { status: 'running', limits, rooms: [] };
(window as unknown as { __gate: GateState }).__gate = state;

const statusEl = document.getElementById('status')!;
const reportEl = document.getElementById('report')!;
const nextFrame = () => new Promise<void>((resolve) => {
  let done = false;
  const go = () => { if (!done) { done = true; resolve(); } };
  requestAnimationFrame(go);
  setTimeout(go, 50);
});
const message = (err: unknown) => (err instanceof Error ? err.message : String(err));

// (long tasks: the browser reports main-thread tasks of 50 ms or more)
const longTasks: PerformanceEntry[] = [];
let longTaskObserver: PerformanceObserver | null = null;
try {
  longTaskObserver = new PerformanceObserver((list) => { longTasks.push(...list.getEntries()); });
  longTaskObserver.observe({ type: 'longtask', buffered: false });
} catch { /* not supported: the longest block reads as under 50 ms */ }
/** every long task so far, including those the browser hasn't delivered to the observer yet */
const takeLongTasks = () => {
  if (longTaskObserver) longTasks.push(...longTaskObserver.takeRecords());
  return longTasks.splice(0);
};

function held(kit: Kit) {
  return {
    textures: kit.textures.size,
    buffers: kit.buffers.size,
    uniformBuffers: kit.uniformBuffers.size,
    pipelines: kit.pipelines.length,
    bytes: kit.memory().total,
    rawBuffers: liveGpu.buffers.size,
    rawTextures: liveGpu.textures.size,
  };
}
type Held = ReturnType<typeof held>;

function leakedSince(before: Held, after: Held): RoomMeasurement['leaked'] {
  const pos = (n: number) => Math.max(0, n);
  return {
    // (GPU textures and buffers made outside the kit — a room's own raw WebGPU calls — count too)
    textures: pos(Math.max(after.textures - before.textures, after.rawTextures - before.rawTextures)),
    buffers: pos(Math.max(after.buffers - before.buffers, after.rawBuffers - before.rawBuffers - (after.uniformBuffers - before.uniformBuffers))),
    uniformBuffers: pos(after.uniformBuffers - before.uniformBuffers),
    pipelines: pos(after.pipelines - before.pipelines),
    bytes: pos(after.bytes - before.bytes),
  };
}

function render() {
  const rows = state.rooms.map((r) => {
    const checks = r.checks.map((c) =>
      `<tr><td>${esc(c.name)}</td><td class="${c.ok ? 'ok' : 'fail'}">${esc(c.value)}</td><td class="muted">${esc(c.limit)}</td></tr>`).join('');
    const gpu = r.measurement.gpuMs === null ? '' : `<tr><td>GPU time (640×360, info)</td><td>${r.measurement.gpuMs.toFixed(3)} ms</td><td class="muted">—</td></tr>`;
    return `<h2 class="${r.ok ? 'ok' : 'fail'}" style="font-size:16px">${r.ok ? '✓' : '✗'} ${esc(r.name)} <span class="muted">(${esc(r.id)})</span></h2>
      <table><tr><th>Check</th><th>Measured</th><th>Limit</th></tr>${checks}${gpu}</table>`;
  });
  reportEl.innerHTML = rows.join('');
}
function esc(s: string) {
  return s.replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]!);
}

async function main() {
  installCounter();
  const canvas = document.getElementById('canvas') as HTMLCanvasElement;
  let kit: Kit;
  try {
    kit = await createKit(canvas, { portable: true, maxPixelRatio: 1 });
  } catch (err) {
    state.status = 'unavailable';
    state.reason = message(err);
    statusEl.textContent = `WebGPU is not available here: ${state.reason}`;
    return;
  }

  const info = kit.adapter.info as GPUAdapterInfo & { isFallbackAdapter?: boolean };
  const description = [info.vendor, info.architecture, info.description].filter(Boolean).join(' ') || 'unknown adapter';
  const software = !!info.isFallbackAdapter || /swiftshader|llvmpipe|software/i.test(description);
  const gpuTimed = !software && kit.profiler.available;
  state.adapter = { description, software, gpuTimed };
  kit.manual = true;
  kit.profiler.force = gpuTimed;

  // the same targets the engine hands rooms: an rgba16float colour and a reversed-Z depth32float depth
  const color = kit.texture({ label: 'gate.color', format: 'rgba16float', size: 'render', usage: ['render', 'sample'] });
  const depth = kit.texture({ label: 'gate.depth', format: 'depth32float', size: 'render', usage: ['render', 'sample'] });
  const target = { color: new Ref<Texture>(() => color, 'room.target.color'), depth: new Ref<Texture>(() => depth, 'room.target.depth') };
  const tonemap = kit.pass({ label: 'gate.tonemap', color: [{ target: 'screen', clear: [0, 0, 0, 1] }] });
  tonemap.fullscreen(tonemapShader, { bind: { mainColor: color }, constants: { P3: kit.hdr.colorSpace === 'display-p3' ? 1 : 0 } });
  const cam = kit.camera;
  cam.fovY = FOV_Y;
  cam.near = NEAR;
  cam.far = Infinity;

  let gpuErrors: string[] | null = null;
  kit.device.addEventListener('uncapturederror', (e) => { gpuErrors?.push(`WebGPU: ${(e as GPUUncapturedErrorEvent).error.message}`); });
  let frameFn: (() => void) | null = null;
  kit.loop(() => frameFn?.());
  /** step one frame by hand, then wait for the GPU to finish it */
  const step = async (fn: () => void) => {
    frameFn = fn;
    try { kit.step(1 / 60); } finally { frameFn = null; }
    await kit.device.queue.onSubmittedWorkDone();
    await nextFrame();
  };
  const settle = async () => { for (let i = 0; i < 4; i++) await step(() => kit.run([tonemap])); };
  await kit.ready();
  await settle();

  const only = new URLSearchParams(location.search).get('room');
  const manifests = registry.worlds.filter((w) => !only || w.id === only);
  if (!manifests.length) {
    state.status = 'error';
    state.reason = `no room "${only}" in registry.json`;
    statusEl.textContent = state.reason;
    return;
  }

  for (const manifest of manifests) {
    statusEl.textContent = `Checking ${manifest.name}… (${state.rooms.length + 1} of ${manifests.length}) on ${description}`;
    const errors: string[] = [];
    gpuErrors = errors;
    const m = await gateRoom(manifest, errors);
    gpuErrors = null;
    const verdict = evaluateRoom(m, limits);
    state.rooms.push({ id: manifest.id, name: manifest.name, ok: verdict.ok, checks: verdict.checks, measurement: m });
    render();
  }
  const failed = state.rooms.filter((r) => !r.ok).length;
  statusEl.textContent = `${failed ? `${failed} of ${state.rooms.length} rooms over their limits` : `All ${state.rooms.length} rooms pass`} · ${description}${software ? ' (software GPU: GPU time not measured)' : ''}`;
  state.status = 'done';

  /** Load one room, walk it, unload it, load it again: everything the verdict needs. */
  async function gateRoom(manifest: RoomManifest, errors: string[]): Promise<RoomMeasurement> {
    const m: RoomMeasurement = {
      drawCalls: 0, indirectDraws: 0, triangles: 0, renderPasses: 0, computePasses: 0, gpuMemoryBytes: 0, loadMs: 0,
      longestTaskMs: 0, frameCpuMs: 0, gpuMs: null, remountOk: false, errors,
      leaked: { textures: 0, buffers: 0, uniformBuffers: 0, pipelines: 0, bytes: 0 },
    };
    const loader = roomModules[`../../worlds/${manifest.id}/index.ts`];
    if (!loader) { errors.push(`no worlds/${manifest.id}/index.ts`); return m; }
    const before = held(kit);
    const controller = new PlayerController();
    let snap: PlayerSnapshot = controller.snapshot();
    const makeHost = () => new RoomLifecycleHost({
      manifest, kit, target,
      getPlayer: () => snap,
      onError: (err, where) => errors.push(`${where}: ${message(err)}`),
    }, 'active');

    // --- load: the room's code, its mount, its shaders compiled
    const t0 = performance.now();
    let host: RoomLifecycleHost;
    try {
      const mod = await loader();
      host = makeHost();
      await host.mount(mod.default);
      const ready = await kit.ready();
      if (ready.failed) for (const e of ready.errors) errors.push(`shader ${e.label}: ${e.message}`);
    } catch (err) {
      errors.push(`load: ${message(err)}`);
      return m;
    }
    const t1 = performance.now();
    m.loadMs = t1 - t0;
    // (only blocks that start while the room loads are its own: one already running when it began is the page's)
    await nextFrame();
    m.longestTaskMs = Math.max(0, ...takeLongTasks().filter((t) => t.startTime >= t0 && t.startTime < t1).map((t) => t.duration));
    if (host.state !== 'mounted') return m;
    m.gpuMemoryBytes = Math.max(0, kit.memory().total - before.bytes);

    // --- walk it: the most it draws in any frame, and its CPU time per frame
    const labels = new Set<string>();
    let cpuTotal = 0, cpuFrames = 0, gpuTotal = 0, gpuFrames = 0, seenSerial = kit.profiler.serial;
    /** the newest frame the GPU has timed, read once: the room's passes' time in it */
    const readGpu = () => {
      if (!gpuTimed || kit.profiler.serial === seenSerial) return;
      seenSerial = kit.profiler.serial;
      let sum = 0, any = false;
      for (const l of labels) {
        const t = kit.profiler.lastMs.get(l);
        if (t !== undefined) { sum += t; any = true; }
      }
      if (any) { gpuTotal += sum; gpuFrames++; }
    };
    const walk = async (h: RoomLifecycleHost, frames: number, measure: boolean) => {
      for (const pose of POSES) {
        const ground = h.terrainHeight?.(pose.x, pose.z, 0);
        controller.teleport([pose.x, Number.isFinite(ground) ? ground! : 0, pose.z], pose.yaw, pose.pitch);
        snap = controller.snapshot();
        kit.camera.cut();
        for (let f = 0; f < frames; f++) {
          await step(() => {
            const eye = snap.eye;
            cam.position = [eye[0], eye[1], eye[2]];
            cam.yaw = snap.yaw;
            cam.pitch = snap.pitch;
            cam.roll = 0;
            cam.projOverride = null;
            kit.mainView.update(true);
            const t = performance.now();
            h.update(kit.dt, kit.time);
            const entries: readonly RunEntry[] = h.render({ mode: 'main', width: kit.size.render[0], height: kit.size.render[1], time: kit.time, dt: kit.dt });
            const counts = countDuring(() => kit.run(entries));
            const cpu = performance.now() - t;
            kit.run([tonemap]);
            if (!measure) return;
            for (const e of entries) if (e && 'label' in e) labels.add(e.label);
            if (f > 0) { cpuTotal += cpu; cpuFrames++; }
            m.drawCalls = Math.max(m.drawCalls, counts.drawCalls);
            m.indirectDraws = Math.max(m.indirectDraws, counts.indirectDraws);
            m.triangles = Math.max(m.triangles, counts.triangles);
            m.renderPasses = Math.max(m.renderPasses, counts.renderPasses);
            m.computePasses = Math.max(m.computePasses, counts.computePasses);
          });
          if (measure && f > 2) readGpu();
        }
      }
    };
    await walk(host, FRAMES_PER_POSE, true);
    m.frameCpuMs = cpuFrames ? cpuTotal / cpuFrames : 0;
    if (gpuFrames) m.gpuMs = gpuTotal / gpuFrames;

    // --- unload, and check it let go of everything
    host.dispose();
    await settle();
    const afterFirst = held(kit);

    // --- load it again (players come back), walk it briefly, unload it again
    const errorsBefore = errors.length;
    try {
      const again = makeHost();
      await again.mount((await loader()).default);
      await kit.ready();
      await walk(again, 2, false);
      m.remountOk = again.state === 'mounted' && errors.length === errorsBefore;
      again.dispose();
    } catch (err) {
      errors.push(`second load: ${message(err)}`);
    }
    await settle();
    const afterSecond = held(kit);
    const a = leakedSince(before, afterFirst), b = leakedSince(before, afterSecond);
    for (const k of Object.keys(a) as (keyof typeof a)[]) m.leaked[k] = Math.max(a[k], b[k]);
    return m;
  }
}

main().catch((err) => {
  state.status = 'error';
  state.reason = `gate crashed: ${message(err)}`;
  statusEl.textContent = state.reason;
  console.error(err);
});
