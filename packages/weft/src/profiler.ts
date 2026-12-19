// Per-pass GPU timestamps ('timestamp-query', on every device weft runs on). Active while the overlay is open or when an app
// forces it (dynamic resolution). On Apple's tile-based GPUs per-pass numbers describe the pass structure more than
// its cost — the frame total is trustworthy; compare passes by switching them off (the overlay's checkboxes).
// The overlay reads the smoothed numbers; a performance test reads each completed frame's raw ones (lastFrameMs,
// lastMs), counting them by `serial`.
import type { Kit } from './kit';
import { BUF, MAP } from './gpuconst';

const PAIRS = 256;

export class Profiler {
  /** keep timing even with the overlay closed (e.g. for dynamic resolution) */
  force = false;
  /** ms per pass label, smoothed: only passes seen in the last `stale` frames read back (one run while loading, or
   *  switched off, isn't shown as a current cost) */
  readonly ms = new Map<string, number>();
  /** frames read back a pass may go unseen before it leaves `ms` */
  stale = 60;
  /** whole-frame GPU time (first pass start → last pass end), smoothed */
  frameMs = 0;
  /** the newest completed frame's GPU time, raw */
  lastFrameMs = 0;
  /** sum of our own passes' durations in the frame (excludes inter-pass GPU contention from other processes), smoothed */
  passSumMs = 0;
  /** the newest completed frame's sum of our own passes' durations, raw */
  lastPassSumMs = 0;
  /** the newest completed frame's ms per pass label, raw */
  lastMs = new Map<string, number>();
  /** bumped with each completed frame's raw numbers (a frame read back is counted once) */
  serial = 0;
  /** whether the device's timestamps add up: a frame's GPU time can't stay far past the time between its frames, and
   *  some devices give frames of seconds at 12 a second — when most of the first frames read back that way it's false
   *  for good, and what steers by it (AutoResolution) paces by the frames' intervals instead */
  trusted = true;
  /** the time between frames (ms, smoothed), by the clock: what a frame's GPU time is held against */
  wallMs = 0;
  /** timed passes this frame (since its beginFrame) that ran untimed, past the 256 a frame has room for: their time
   *  is in none of the numbers, the frame's totals included. Warned of once */
  dropped = 0;
  /** Query batches with a span longer than the entire submission-to-readback interval. */
  rejected = 0;
  private lastBegin = 0;
  private judged = 0;
  private implausible = 0;
  private qs: GPUQuerySet | null = null;
  private resolveBuf: GPUBuffer | null = null;
  private readBuf: GPUBuffer | null = null;
  private next = 0;
  private resolved = 0;
  private copied = 0;
  private labels: string[] = [];
  private pending = false;
  private on = false;
  private inFrame = false;
  // (frames read back, and the last one each pass was in)
  private reads = 0;
  private seen = new Map<string, number>();

  readonly available: boolean;
  constructor(private kit: Kit) { this.available = kit.features.has('timestamp-query'); }
  get active() { return this.available && (this.force || this.kit.overlay.open); }

  beginFrame() {
    const now = performance.now();
    if (this.lastBegin) { const d = now - this.lastBegin; if (d < 1000) this.wallMs = this.wallMs ? this.wallMs * 0.9 + d * 0.1 : d; }
    this.lastBegin = now;
    // (timing again after a while off: what it had is old)
    if (this.active && !this.on) { this.ms.clear(); this.seen.clear(); }
    this.on = this.active;
    this.inFrame = true;
    this.dropped = 0;
    this.next = 0;
    this.resolved = 0;
    this.copied = 0;
    this.labels = [];
    if (this.on && !this.qs) {
      const d = this.kit.device;
      this.qs = d.createQuerySet({ type: 'timestamp', count: PAIRS * 2 });
      this.resolveBuf = d.createBuffer({ label: 'weft.ts.resolve', size: PAIRS * 16, usage: BUF.QUERY_RESOLVE | BUF.COPY_SRC });
      this.readBuf = d.createBuffer({ label: 'weft.ts.read', size: PAIRS * 16, usage: BUF.MAP_READ | BUF.COPY_DST });
    }
  }

  writes(label: string): GPURenderPassTimestampWrites | undefined {
    // Async loading jobs can issue hundreds of kit.run calls between frames.
    // They must not append queries to a frame already handed to the readback.
    if (!this.inFrame || !this.on || !this.qs) return undefined;
    if (this.next + 2 > PAIRS * 2) {
      // (no room left: the pass runs, untimed)
      if (!this.dropped++) this.kit.warnOnce('profiler-full', `a frame ran more than ${PAIRS} timed passes: those past ${PAIRS} ('${label}' the first) aren't timed, and the frame's GPU time leaves them out (profiler.dropped)`);
      return undefined;
    }
    const i = this.next;
    this.next += 2;
    this.labels.push(label);
    return { querySet: this.qs, beginningOfPassWriteIndex: i, endOfPassWriteIndex: i + 1 };
  }

  /** resolve what this run wrote (and fold the readback copy into the same encoder/submit whenever readBuf is idle) */
  resolve(cbs: GPUCommandBuffer[], sharedEnc?: GPUCommandEncoder | null) {
    if (!this.on || !this.qs || this.next === this.resolved) return;
    const enc = sharedEnc ?? this.kit.device.createCommandEncoder({ label: 'weft.ts' });
    // (a resolve's destination offset must be a multiple of 256 bytes, i.e. 32 queries: a second kit.run in a frame
    // starts mid-block, so resolve from the block's start — re-resolving a few written queries is harmless)
    const start = Math.floor(this.resolved / 32) * 32;
    enc.resolveQuerySet(this.qs, start, this.next - start, this.resolveBuf!, start * 8);
    if (!this.pending) {
      const copyStart = this.copied < start ? 0 : start;
      enc.copyBufferToBuffer(this.resolveBuf!, copyStart * 8, this.readBuf!, copyStart * 8, (this.next - copyStart) * 8);
      this.copied = this.next;
    }
    this.resolved = this.next;
    if (!sharedEnc) cbs.push(enc.finish());
  }

  endFrame() {
    this.inFrame = false;
    if (!this.on || !this.qs || this.pending || this.resolved === 0) return;
    const n = this.resolved, began = this.lastBegin;
    const labels = this.labels.slice();
    if (this.copied < n) {
      const enc = this.kit.device.createCommandEncoder({ label: 'weft.ts.copy' });
      enc.copyBufferToBuffer(this.resolveBuf!, 0, this.readBuf!, 0, n * 8);
      this.kit.queue.submit([enc.finish()]);
    }
    this.pending = true;
    const rb = this.readBuf!;
    rb.mapAsync(MAP.READ, 0, n * 8).then(() => {
      const t = new BigUint64Array(rb.getMappedRange(0, n * 8).slice(0));
      rb.unmap();
      this.pending = false;
      let first = Infinity, last = 0, passSum = 0;
      const frame = new Map<string, number>();
      for (let p = 0; p < labels.length; p++) {
        const a = Number(t[p * 2]), b = Number(t[p * 2 + 1]);
        if (!a || !b || b < a) continue;
        const ms = (b - a) / 1e6;
        if (ms > 1000) continue;
        frame.set(labels[p], (frame.get(labels[p]) ?? 0) + ms);
        passSum += ms;
        first = Math.min(first, a);
        last = Math.max(last, b);
      }
      if (last > first) {
        const span = (last - first) / 1e6;
        this.judge(span);
        // Some Chromium drivers occasionally mix old queries into a fresh
        // batch. A 6 s span returned 15 ms after beginFrame cannot be a stall.
        // Keep genuine long frames and keep invalid results out of auto-res.
        if (span > 200 && span > (performance.now() - began) * 1.1 + 5) {
          this.rejected++;
          return;
        }
      }
      this.lastMs = frame;
      const r = ++this.reads;
      for (const [k, v] of frame) { this.ms.set(k, (this.ms.get(k) ?? v) * 0.9 + v * 0.1); this.seen.set(k, r); }
      for (const k of this.ms.keys()) if (r - (this.seen.get(k) ?? 0) > this.stale) { this.ms.delete(k); this.seen.delete(k); }
      if (last > first) {
        const total = (last - first) / 1e6;
        this.lastFrameMs = total;
        this.lastPassSumMs = passSum;
        this.serial++;
        this.frameMs = this.frameMs ? this.frameMs * 0.9 + total * 0.1 : total;
        this.passSumMs = this.passSumMs ? this.passSumMs * 0.9 + passSum * 0.1 : passSum;
      }
    }).catch(() => { this.pending = false; });
  }

  /** a frame's GPU time against the clock: over 200 ms and four times the frames' own interval is no GPU's time; of
   *  every 60 judged, more than half like that and the timestamps aren't trusted */
  private judge(total: number) {
    if (!this.trusted || !this.wallMs) return;
    if (this.judged >= 60) this.judged = this.implausible = 0;
    this.judged++;
    if (total > Math.max(200, 4 * this.wallMs)) this.implausible++;
    if (this.judged >= 20 && this.implausible > this.judged / 2) {
      this.trusted = false;
      console.warn(`[weft] the GPU's timestamps don't add up here (frames of ${Math.round(total)} ms, ${Math.round(this.wallMs)} ms apart): not trusted`);
    }
  }
}
