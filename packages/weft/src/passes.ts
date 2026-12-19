// The units of work. A Compute is one dispatch; a RenderPass is one set of attachments with an ordered list of
// Draws (and DrawBundles: static draws baked once, bundle.ts). Every pipeline is created (async) the moment its
// compute / draw is declared, so `await kit.ready()` behind a loading screen means nothing compiles mid-game — unless
// an app sets a compile scheduler (kit.compiler), which then says when each compiles. A hot shader edit rebuilds just
// the pipelines made from it.
//
// Draws and computes whose pipelines would be the same (the same shader version, entry points, constants, layout,
// targets, blend, depth, primitive and vertex layouts; labels aside) share one compile and one GPU pipeline
// (kit.pipelineCache): a character's near and far meshes, each in classic and drawn styles, a fill run once per level,
// compile once. Each draw keeps its own record (kit.pipelines), label and errors.
import type { Kit, View } from './kit';
import type { Shader } from './shader';
import { Binder, BindError, forgetBindings, type Bindable, type SharedGroup } from './binder';
import { Ref, deref, Texture, TexView, StorageBuffer, RunAction, isDepthFormat, rawUid } from './resources';
import { derivedWithOutputs, plainEntryName, shaderWithOutputs, type ExtraOutput } from './mrt-optout';

type Num = number | (() => number);
type Nums = number[] | (() => number[]);
const val = (x: Num | undefined, d: number) => (x === undefined ? d : typeof x === 'function' ? x() : x);
const vals = (x: Nums) => (typeof x === 'function' ? x() : x);
const on = (e: boolean | (() => boolean) | undefined) => (e === undefined ? true : typeof e === 'function' ? e() : e);

export type BindOf<S> = S extends Shader<object, infer B> ? Partial<Record<B, Bindable>> : Record<string, Bindable>;

export interface RunItem {
  label: string;
  enabled?: boolean | (() => boolean);
  encode(enc: GPUCommandEncoder, ts?: GPUComputePassTimestampWrites | GPURenderPassTimestampWrites): void;
  /** true for passes that can carry timestamp writes */
  timed?: boolean;
}

/** a raw step: anything you'd do with the command encoder yourself (copies, clears, other libraries) */
export class RawItem implements RunItem {
  enabled = true;
  constructor(readonly fn: (enc: GPUCommandEncoder) => void, readonly label = 'raw') {}
  encode(enc: GPUCommandEncoder) { this.fn(enc); }
}

// ---------------------------------------------------------------- pipelines
export type AnyPipelineRecord = PipelineRecord<GPURenderPipeline | GPUComputePipeline>;
type AnyPipeline = GPURenderPipeline | GPUComputePipeline;

/** An app's compile scheduler (kit.compiler), to pace pipeline compiles (for example, running 8 compiles side by side): weft asks it
 *  when each record may compile. While it `holding`, a record built is `deferred` (kit.ready() doesn't wait for it);
 *  one needed before it compiled — its draw encoded, or its pipeline read — is made on the spot by `now`. Records
 *  sharing a compile are each asked for while it hasn't landed, and the first ask it lets through starts the one
 *  compile (asked only for the first, a compile it held back for that one — a mirror's view, not in the first frame —
 *  kept a twin the first frame waits on waiting too, and the load never finished); one made on the spot is made for
 *  all of them. */
export interface Compiler {
  readonly holding: boolean;
  /** when `rec` may compile: call start() (which asks the GPU) when it may, and settle with its result. `asked`
   *  says whether the GPU has nothing more to be asked for it — its compile made on the spot meanwhile, or already
   *  started by a record sharing it: start() then only hands that one's result on, so a scheduler needn't spend a turn
   *  on it */
  compile(rec: AnyPipelineRecord, start: () => Promise<unknown>, asked?: () => boolean): Promise<unknown>;
  /** `rec` is needed now: make it on the spot (rec.makeNow with kit.moduleNow) */
  now(rec: AnyPipelineRecord): void;
}

type PipelineDesc = GPURenderPipelineDescriptor | GPUComputePipelineDescriptor;
/** (a descriptor's module, filled in once the module is made) */
const NO_MODULE = null as unknown as GPUShaderModule;

/** a value as text, every object's keys sorted and undefined left out (as JSON does): the same descriptor gives the same
 *  text however its objects were spelled. Anything but plain data (a GPU object) is written as its identity. */
export function stableKey(v: unknown): string {
  if (v === undefined || v === null) return 'null';
  if (typeof v === 'number') return Number.isFinite(v) ? String(v) : `"${v}"`;
  if (typeof v !== 'object') return JSON.stringify(typeof v === 'string' || typeof v === 'boolean' ? v : String(v));
  if (Array.isArray(v)) return `[${v.map(stableKey).join(',')}]`;
  const proto = Object.getPrototypeOf(v);
  if (proto !== Object.prototype && proto !== null) return `"#${rawUid(v)}"`;
  const o = v as Record<string, unknown>;
  return `{${Object.keys(o).filter((k) => o[k] !== undefined).sort().map((k) => `${JSON.stringify(k)}:${stableKey(o[k])}`).join(',')}}`;
}

/** what tells one pipeline from another: its descriptor with the label left out, the layout as the description of its
 *  bind group layouts (Binder.layoutKey: equal descriptions are the same layouts, kit.bindGroupLayout) and each stage's
 *  module as the shader and version it's made from */
export function pipelineKey(desc: PipelineDesc, layout: string, module: string) {
  const d: Record<string, unknown> = { ...desc, label: undefined, layout };
  for (const s of ['vertex', 'fragment', 'compute']) if (d[s]) d[s] = { ...(d[s] as object), module };
  return stableKey(d);
}
const shaderTag = (s: Shader) => `${s.id}@${s.version}#${rawUid(s)}`;

/** a pipeline from a descriptor and its module: asynchronously, or on the spot */
function makePipeline(kit: Kit, desc: PipelineDesc, module: GPUShaderModule, async: boolean): AnyPipeline | Promise<AnyPipeline> {
  const d: Record<string, unknown> = { ...desc }, dev = kit.device;
  for (const s of ['vertex', 'fragment', 'compute']) if (d[s]) d[s] = { ...(d[s] as object), module };
  if ('compute' in desc) return async ? dev.createComputePipelineAsync(d as unknown as GPUComputePipelineDescriptor) : dev.createComputePipeline(d as unknown as GPUComputePipelineDescriptor);
  return async ? dev.createRenderPipelineAsync(d as unknown as GPURenderPipelineDescriptor) : dev.createRenderPipeline(d as unknown as GPURenderPipelineDescriptor);
}

export type DrawTags = Record<string, string | number | boolean>;

/** One GPU pipeline and its compile, shared by every record whose descriptor is the same (kit.pipelineCache, by
 *  pipelineKey). When its last record lets it go, a compiled current-version pipeline moves into `kit.warmPipelines`
 *  (bounded LRU) so revisiting a place reuses it with 0 ms compile; stale or failed ones leave at once. */
export class SharedPipeline {
  pipeline: AnyPipeline | null = null;
  error: string | null = null;
  /** its compile's ms, from its module made to the pipeline made */
  ms = 0;
  /** shader version this compile was built from, and lean code length as a weight proxy */
  readonly shaderVersion: number;
  readonly weight: number;
  /** the records using it */
  readonly users = new Set<AnyPipelineRecord>();
  /** settles once its pipeline is made (compiled, or made on the spot by a compile scheduler) or its compile fails */
  readonly done: Promise<AnyPipeline>;
  /** its compile, started by the first of its records' asks let through (nothing once it's landed) */
  start: () => Promise<AnyPipeline> = () => Promise.reject(new Error('no compile'));
  /** start() has been called: the GPU has been asked for it (calling it again asks nothing more) */
  asked = false;
  private settle!: { ok: (p: AnyPipeline) => void; fail: (e: unknown) => void };
  constructor(readonly key: string, readonly shader: Shader) {
    this.shaderVersion = shader.version;
    this.weight = shader.code.length;
    this.done = new Promise<AnyPipeline>((ok, fail) => { this.settle = { ok, fail }; });
    this.done.catch(() => {});
  }
  /** its pipeline is made: every record using it has it (a later one, a compile finishing after one was made on the
   *  spot, is let go) */
  land(p: AnyPipeline) {
    if (this.pipeline) return;
    this.pipeline = p;
    this.settle.ok(p);
    for (const u of this.users) u.pipeline = p;
  }
  failed(e: unknown) {
    if (this.pipeline) return;
    this.error = (e as Error)?.message ?? String(e);
    this.settle.fail(e);
  }
}

export class PipelineRecord<P extends GPURenderPipeline | GPUComputePipeline> {
  /** the pipeline as it is (read `pipeline`, which a compile scheduler may make on the spot) */
  _pipe: P | null = null;
  pending: Promise<void> | null = null;
  error: string | null = null;
  /** ms from declared (or rebuilt) to its pipeline made: its own compile, or its wait for the one it shares */
  ms = 0;
  builds = 0;
  /** times its draw or compute came up in a run with no pipeline to run with (still compiling, or failed) and so did
   *  nothing; with kit.debug the first is warned of */
  skipped = 0;
  /** waiting for kit.compiler to say when (kit.ready() doesn't wait for it) */
  deferred = false;
  /** drawn only while this says so (a scheduler holding a feature back until all of it has compiled) */
  gate: (() => boolean) | null = null;
  /** called when its pipeline changes (a compile landing, a hot reload), or fails with none to go on with */
  changed: (() => void) | null = null;
  /** the compile it uses, shared with every record of the same descriptor */
  entry: SharedPipeline | null = null;
  /** optional structured tags, owner and phase metadata (for schedulers and draw filtering without label regexes) */
  readonly tags?: DrawTags;
  readonly owner?: string;
  readonly phase?: string;
  // (its builds counted: a build overtaken by a newer one, or by dispose, lets go; `joined`, the build that joined entry;
  // `started`, the compile it started last)
  private serial = 0;
  private overtaken: (() => void) | null = null;
  private joined = 0;
  private started: SharedPipeline | null = null;
  /** `describe`: its descriptor now (modules left out); `layoutKey`: its layout's description (Binder.layoutKey) */
  constructor(readonly kit: Kit, readonly label: string, public shader: Shader, readonly describe: () => PipelineDesc,
    readonly layoutKey: () => string, meta?: { tags?: DrawTags; owner?: string; phase?: string }) {
    this.tags = meta?.tags;
    this.owner = meta?.owner;
    this.phase = meta?.phase;
    kit.pipelines.push(this.self);
  }
  private get self() { return this as unknown as AnyPipelineRecord; }
  get pipeline(): P | null {
    if (!this._pipe && this.deferred && this.kit.compiler) this.kit.compiler.now(this.self);
    return this._pipe;
  }
  set pipeline(p: P | null) {
    if (p === this._pipe) return;
    this._pipe = p;
    this.changed?.();
    // (made on the spot by a compile scheduler: the records sharing its compile have it too)
    if (p && this.entry && !this.entry.pipeline && this.joined === this.serial) this.entry.land(p);
  }
  /** whether its pipeline is one another record compiled (it shares that one's compile) */
  get shared() { return !!this.entry && this.entry !== this.started; }
  /** its pipeline from `module`, compiled asynchronously */
  make(module: GPUShaderModule) { return makePipeline(this.kit, this.describe(), module, true) as Promise<P>; }
  /** its pipeline from `module`, on the spot (a compile scheduler's `now`) */
  makeNow(module: GPUShaderModule) { return makePipeline(this.kit, this.describe(), module, false) as P; }
  /** wait for its pipeline (see kit.ready) */
  ready() { return this.kit.ready(this.self); }
  /** its draw or compute had no pipeline to run with: counted, and with kit.debug the first time is said */
  skip() {
    if (this.skipped++ || !this.kit.debug) return;
    this.kit.warnOnce(`skip:${this.label}`, this.error
      ? `${this.label}: skipped, its pipeline failed: ${this.error.split('\n')[0]}`
      : `${this.label}: run before its pipeline was ready, so it did nothing that time (a one-off pass: await kit.ready(items) first)`);
  }

  build() {
    const t0 = performance.now(), b = ++this.serial;
    const pipeBefore = this._pipe;
    // (the build this one overtakes lets go now, its compile or not: kit.ready() mustn't wait for a pipeline no one
    // will draw with — a quick stand-in overtaken by its full build already made, say)
    this.overtaken?.();
    let overtaken!: () => void;
    const over = new Promise<null>((r) => { overtaken = () => r(null); });
    this.overtaken = overtaken;
    // (one built while the scheduler holds is deferred at once: kit.ready() mustn't wait for it, and its shader
    // module isn't even created until its compile actually starts — skipping unused Tint parses for parked sites;
    // a rebuild of an already-live pipeline stays non-deferred so selective schedulers don't park the hot-swap)
    const holding = !!this.kit.compiler?.holding;
    if (holding && !pipeBefore) this.deferred = true;
    const p = (async () => {
      try {
        const module = holding ? (await Promise.resolve(), null) : await this.kit.module(this.shader);
        if (b !== this.serial) return;
        const madeNow = this._pipe && this._pipe !== pipeBefore ? this._pipe : null;
        const e = this.join(module, madeNow);
        const pipe = (e.pipeline ?? await Promise.race([e.done, over])) as P | null;
        if (b !== this.serial || !pipe) return;
        this.pipeline = pipe;
        this.error = null;
        this.ms = performance.now() - t0;
        this.builds++;
        this.kit.clearError(this.label);
      } catch (e) {
        if (b !== this.serial) return;
        this.error = (e as Error).message ?? String(e);
        this.kit.report('pipeline', this.label, this.error);
        void (this.kit as { diagnoseShader?: (s: Shader) => Promise<void> }).diagnoseShader?.(this.shader);
      }
      // (failed with no pipeline to go on with: what it's baked into records again, a fallback's calls in its place)
      if (this.error && !this._pipe && b === this.serial) this.changed?.();
    })();
    this.pending = p.finally(() => { if (this.pending === wrapped) this.pending = null; });
    const wrapped = this.pending;
    return this.pending;
  }
  /** compile its pipeline as it will be once the kit's overrides are also `next` (undefined: cleared), beside the one it
   *  draws with and without drawing with it: a later kit.setOverride to them finds this compile under way or done, and
   *  the record swaps to it as soon as it's in (kit.prepareOverride). Asks the GPU at once, past the compile scheduler.
   *  Resolves with the pipeline */
  prepare(next: Readonly<Record<string, number | undefined>>): Promise<P> {
    const kit = this.kit, o = kit.overrides, was = new Map<string, number | undefined>();
    for (const k of Object.keys(next)) { was.set(k, o.get(k)); const v = next[k]; if (v === undefined) o.delete(k); else o.set(k, v); }
    let desc: PipelineDesc;
    try { desc = this.describe(); }
    finally { for (const [k, v] of was) { if (v === undefined) o.delete(k); else o.set(k, v); } }
    const key = pipelineKey(desc, this.layoutKey(), shaderTag(this.shader));
    let e = kit.pipelineCache.get(key);
    if (!e) {
      const warm = kit.takeWarmPipeline?.(key);
      if (warm) kit.pipelineCache.set(key, e = warm);
    }
    if (!e) {
      const made = e = new SharedPipeline(key, this.shader);
      kit.pipelineCache.set(key, made);
      let p: Promise<AnyPipeline> | null = null;
      made.start = () => (made.asked = true) && (p ??= kit.module(this.shader).then((m) => makePipeline(kit, desc, m, true) as Promise<AnyPipeline>));
      made.start().then((pipe) => made.land(pipe), (err) => {
        made.failed(err);
        if (kit.pipelineCache.get(key) === made) kit.pipelineCache.delete(key);
        kit.releaseModuleIfUnused?.(made.shader);
      });
    }
    return e.done as Promise<P>;
  }
  /** the compile of its descriptor as it is now: the one made or under way for the same key, a warm cached one, or a new one */
  private join(module: GPUShaderModule | null, madeNow: P | null = null): SharedPipeline {
    const kit = this.kit, desc = this.describe();
    const key = pipelineKey(desc, this.layoutKey(), shaderTag(this.shader));
    let e = kit.pipelineCache.get(key);
    if (!e) {
      const warm = kit.takeWarmPipeline?.(key);
      if (warm) {
        kit.pipelineCache.set(key, warm);
        e = warm;
      }
    }
    if (!e || e !== this.entry) {
      this.leave();
      if (!e) {
        const made = this.started = e = new SharedPipeline(key, this.shader);
        kit.pipelineCache.set(key, made);
        if (madeNow) {
          made.land(madeNow);
        } else {
          let p: Promise<AnyPipeline> | null = null;
          const compileWith = (m: GPUShaderModule): Promise<AnyPipeline> => {
            if (made.pipeline) return Promise.resolve(made.pipeline);
            return (makePipeline(kit, desc, m, true) as Promise<AnyPipeline>).catch((err) => {
              // Retry once on transient compiler-service failures (e.g. Metal XPC_ERROR_CONNECTION_INTERRUPTED). A
              // GPUPipelineError says which with its `reason`: 'internal' may pass on a second try, 'validation' never
              // will. The message is matched only for the compiler service's own words, so an invalid shader whose
              // message merely contains "internal" (a name, say) fails at once.
              const msg = String((err as Error)?.message ?? err);
              if ((err as { reason?: string })?.reason !== 'internal' && !/XPC|CONNECTION_INTERRUPTED|compiler service/i.test(msg)) throw err;
              return new Promise<AnyPipeline>((ok, fail) => {
                setTimeout(() => {
                  (makePipeline(kit, desc, m, true) as Promise<AnyPipeline>).then(ok, fail);
                }, 250);
              });
            });
          };
          made.start = () => (made.asked = true) && (p ??= made.pipeline
            ? Promise.resolve(made.pipeline)
            : module
              ? compileWith(module)
              : this.shader.version !== made.shaderVersion
                ? Promise.reject(new Error(`shader ${this.shader.id} changed before compile started`))
                : kit.module(this.shader).then(compileWith));
          this.ask(made);
        }
      } else if (!e.pipeline) {
        if (madeNow) e.land(madeNow);
        else if (kit.compiler) this.ask(e);
      }
      e.users.add(this.self);
      this.entry = e;
    }
    this.joined = this.serial;
    return e;
  }
  /** ask for its compile (through the compile scheduler, if there's one): whichever ask is let through first starts it */
  private ask(e: SharedPipeline) {
    const kit = this.kit, c = kit.compiler, t0 = performance.now();
    new Promise((r) => r(c ? c.compile(this.self, e.start, () => e.asked || !!e.pipeline) : e.start())).then(
      (pipe) => { if (!e.pipeline) e.ms = performance.now() - t0; e.land(pipe as AnyPipeline); },
      (err) => {
        e.failed(err);
        if (kit.pipelineCache.get(e.key) === e) kit.pipelineCache.delete(e.key);
        kit.releaseModuleIfUnused?.(e.shader);
      });
  }
  /** let go of its compile (the last record using it retires it to the warm LRU cache, or drops it if uncompiled/stale) */
  private leave() {
    const e = this.entry;
    if (!e) return;
    e.users.delete(this.self);
    if (!e.users.size && this.kit.pipelineCache.get(e.key) === e) {
      this.kit.pipelineCache.delete(e.key);
      this.kit.retirePipeline?.(e);
    }
    this.entry = null;
  }
  /** forget it: it leaves kit.pipelines (kit.ready() and the overlay stop counting it) and lets go of its compile */
  dispose() {
    const list = this.kit.pipelines, i = list.indexOf(this.self);
    if (i >= 0) list.splice(i, 1);
    this.serial++;
    this.overtaken?.();
    this.leave();
    this.changed = null;
    // (its failure goes with it: kit.errors and the overlay showed a draw that's no longer there — unless another
    // record of the same label has failed too, and the error is as much that one's)
    if (this.error) {
      const label = this.label;
      this.error = null;
      if (!list.some((p) => p.label === label && p.error)) this.kit.clearError(label);
    }
  }
}

/** what kit.ready() waits for: passes, computes, draws, bundles, pipeline records and lists of them (a run list:
 *  what has no pipeline in it is passed over) */
export type Waitable = RunItem | RunAction | PassItem | AnyPipelineRecord | null | undefined | false | readonly Waitable[];

/** the pipeline records of passes (their draws and bundles), computes, draws, bundles, run items made of passes (a
 *  MipChain) and lists of them, once each */
export function pipelinesOf(items: readonly Waitable[], out = new Set<AnyPipelineRecord>()): AnyPipelineRecord[] {
  for (const it of items) {
    if (!it || typeof it !== 'object') continue;
    if (Array.isArray(it)) pipelinesOf(it, out);
    else if (it instanceof PipelineRecord) out.add(it as AnyPipelineRecord);
    else if ('pipe' in it && it.pipe instanceof PipelineRecord) {
      out.add(it.pipe as AnyPipelineRecord);
      if ('backPipe' in it && it.backPipe instanceof PipelineRecord) out.add(it.backPipe as AnyPipelineRecord);
    }
    else if ('draws' in it && Array.isArray(it.draws)) pipelinesOf(it.draws as PassItem[], out);
    // (a run item made of passes of its own: a MipChain's)
    else if ('passes' in it && Array.isArray((it as { passes: unknown }).passes)) pipelinesOf((it as { passes: Waitable[] }).passes, out);
  }
  return [...out];
}

/** wait till none of `records()` is compiling, asking again after each wait (up to 20 times) for those declared or
 *  rebuilt meanwhile; those a compile scheduler holds back (deferred) aren't waited for */
export async function settle(records: () => AnyPipelineRecord[]) {
  for (let i = 0; i < 20; i++) {
    const pend = records().filter((p) => !p.deferred).map((p) => p.pending).filter(Boolean);
    if (!pend.length) break;
    await Promise.allSettled(pend);
  }
  const all = records();
  const errors: { label: string; message: string }[] = [];
  for (const p of all) if (p.error) errors.push({ label: p.label, message: p.error });
  return { pipelines: all.length, distinct: new Set(all.map((p) => p.entry ?? p)).size, failed: errors.length, errors };
}

function pickEntry(shader: Shader, stage: 'vertex' | 'fragment' | 'compute', name: string | undefined, label: string) {
  const list = shader.reflect.entries.filter((e) => e.stage === stage);
  if (name) {
    if (!list.some((e) => e.name === name)) throw new BindError(`${label}: ${shader.id} has no ${stage} entry '${name}' (has: ${list.map((e) => e.name).join(', ') || 'none'})`);
    return name;
  }
  if (list.length === 1) return list[0].name;
  if (!list.length) throw new BindError(`${label}: ${shader.id} has no ${stage} entry point`);
  // several: the conventional name wins (vs / fs / main), anything else must be named
  const conventional = stage === 'vertex' ? 'vs' : stage === 'fragment' ? 'fs' : 'main';
  if (list.some((e) => e.name === conventional)) return conventional;
  throw new BindError(`${label}: ${shader.id} has several ${stage} entries (${list.map((e) => e.name).join(', ')}): pick one`);
}

/** the override a fragment shader may declare to learn whether its draw's alpha to coverage is on (1) or not (0) */
const A2C = 'ALPHA_TO_COVERAGE';
/** the override plugin/wgsl.ts injects into instanced vertex shaders for automatic static-instance coplanar tie-breaking */
const INST_BIAS = 'WEFT_INST_BIAS';
/** an override weft/frame's clipRelFacing reads: a vertex entry that reaches it recesses its own back faces */
const BACK_RECESS = 'WEFT_BACK_RECESS';
function constantsFor(shader: Shader, entry: string, constants?: Record<string, number>, kitOverrides?: ReadonlyMap<string, number>) {
  const e = shader.reflect.entries.find((x) => x.name === entry);
  let out: Record<string, number> | undefined;
  if (constants) {
    for (const [k, v] of Object.entries(constants)) {
      if (!(k in shader.reflect.overrides)) throw new BindError(`${shader.id}: no override named '${k}'`);
      if (e?.overrides.includes(k)) (out ??= {})[k] = v;
    }
  }
  if (kitOverrides && kitOverrides.size && e?.overrides.length) {
    for (const k of e.overrides) {
      if (constants && k in constants) continue;
      const v = kitOverrides.get(k);
      if (v !== undefined) (out ??= {})[k] = v;
    }
  }
  // (none this entry reads: as if none were given, so it's the same pipeline as one given none)
  return out;
}

// ---------------------------------------------------------------- compute
export interface ComputeOptions<S extends Shader = Shader> {
  label?: string;
  entry?: string;
  bind?: BindOf<S>;
  constants?: Record<string, number>;
  /** workgroup counts, or `threads` (divided by the shader's @workgroup_size, rounded up) */
  workgroups?: Nums;
  threads?: Nums;
  indirect?: { buffer: StorageBuffer | GPUBuffer | Ref; offset?: number };
  view?: View;
  shared?: Record<number, Record<string, unknown>>;
  enabled?: boolean | (() => boolean);
  /** structured metadata for compile schedulers and frame routing (replaces label regexes) */
  tags?: DrawTags;
  owner?: string;
  phase?: string;
}

export class Compute<S extends Shader = Shader> implements RunItem {
  readonly label: string;
  readonly timed = true;
  readonly tags?: DrawTags;
  readonly owner?: string;
  readonly phase?: string;
  enabled: boolean | (() => boolean);
  binder: Binder;
  pipe: PipelineRecord<GPUComputePipeline>;
  private entry: string;
  private unsub: () => void;
  constructor(private kit: Kit, readonly shader: S, readonly opts: ComputeOptions<S>) {
    this.label = opts.label ?? shader.label;
    this.tags = opts.tags;
    this.owner = opts.owner;
    this.phase = opts.phase;
    this.enabled = opts.enabled ?? true;
    this.entry = pickEntry(shader, 'compute', opts.entry, this.label);
    // (a shader with draws too is compiled once, as the module its draws share: sharedShader)
    this.binder = new Binder(kit, sharedShader(shader), [this.entry], { ...(opts.bind ?? {}) } as Record<string, unknown>, this.label);
    const desc = (): GPUComputePipelineDescriptor => ({
      label: this.label, layout: this.binder.layout,
      compute: { module: NO_MODULE, entryPoint: this.entry, constants: constantsFor(shader, this.entry, opts.constants, kit.overrides) },
    });
    this.pipe = new PipelineRecord(kit, this.label, sharedShader(shader), desc, () => this.binder.layoutKey, { tags: opts.tags, owner: opts.owner, phase: opts.phase });
    this.pipe.build();
    this.unsub = shader.onChange(() => this.rebuild());
  }
  /** wait for its pipeline alone (see kit.ready) */
  ready() { return this.kit.ready(this); }
  /** recompute bindings + pipeline (hot reload) */
  rebuild() {
    try {
      this.wgSize = null;
      this.entry = pickEntry(this.shader, 'compute', this.opts.entry, this.label);
      this.binder.shader = this.pipe.shader = sharedShader(this.shader);
      this.binder.entries = [this.entry];
      this.binder.build();
      this.pipe.build();
    } catch (e) { this.kit.report('bind', this.label, (e as Error).message); }
  }
  set(name: keyof NonNullable<ComputeOptions<S>['bind']> & string, value: Bindable) { this.binder.set(name, value); return this; }
  /** its entry's @workgroup_size (looked up when it's declared and when its shader changes, not every frame) */
  get workgroupSize() { return (this.wgSize ??= this.shader.reflect.entries.find((e) => e.name === this.entry)?.workgroupSize ?? [1, 1, 1]); }
  private wgSize: number[] | null = null;
  /** encode this dispatch into an already-open compute pass (used by `ComputeBatch` to avoid pass-boundary overhead) */
  encodeInto(pass: GPUComputePassEncoder): boolean {
    if (!on(this.enabled)) return false;
    const o = this.opts;
    let x = 1, y = 1, z = 1;
    if (!o.indirect) {
      if (o.threads) {
        const t = vals(o.threads), s = this.workgroupSize;
        x = Math.ceil(t[0] / s[0]); y = Math.ceil((t[1] ?? 1) / s[1]); z = Math.ceil((t[2] ?? 1) / s[2]);
      } else if (o.workgroups) {
        const w = vals(o.workgroups);
        x = w[0]; y = w[1] ?? 1; z = w[2] ?? 1;
      }
      // (zero-work before reading `pipeline`: a compile scheduler makes a deferred pipeline on the spot when it's read)
      if (x <= 0 || y <= 0 || z <= 0) return false;
    }
    const p = this.pipe.pipeline;
    if (!p) { this.pipe.skip(); return false; }
    if (this.pipe.gate && !this.pipe.gate()) return false;
    pass.setPipeline(p);
    this.binder.apply(pass, this.opts.view ?? this.kit.mainView, this.opts.shared);
    if (o.indirect) {
      const b = deref(o.indirect.buffer);
      pass.dispatchWorkgroupsIndirect(b instanceof StorageBuffer ? b.gpu : (b as GPUBuffer), o.indirect.offset ?? 0);
    } else {
      pass.dispatchWorkgroups(x, y, z);
    }
    return true;
  }
  encode(enc: GPUCommandEncoder, ts?: GPUComputePassTimestampWrites) {
    const o = this.opts;
    let x = 1, y = 1, z = 1;
    if (!o.indirect) {
      if (o.threads) {
        const t = vals(o.threads), s = this.workgroupSize;
        x = Math.ceil(t[0] / s[0]); y = Math.ceil((t[1] ?? 1) / s[1]); z = Math.ceil((t[2] ?? 1) / s[2]);
      } else if (o.workgroups) {
        const w = vals(o.workgroups);
        x = w[0]; y = w[1] ?? 1; z = w[2] ?? 1;
      }
      // (zero-work before reading `pipeline`: a compile scheduler makes a deferred pipeline on the spot when it's read)
      if (x <= 0 || y <= 0 || z <= 0) return;
    }
    const p = this.pipe.pipeline;
    if (!p) { this.pipe.skip(); return; }
    if (this.pipe.gate && !this.pipe.gate()) return;
    const pass = enc.beginComputePass({ label: this.label, timestampWrites: ts });
    pass.setPipeline(p);
    this.binder.apply(pass, this.opts.view ?? this.kit.mainView, this.opts.shared);
    if (o.indirect) {
      const b = deref(o.indirect.buffer);
      pass.dispatchWorkgroupsIndirect(b instanceof StorageBuffer ? b.gpu : (b as GPUBuffer), o.indirect.offset ?? 0);
    } else {
      pass.dispatchWorkgroups(x, y, z);
    }
    pass.end();
  }
  /** stop it for good: no more hot rebuilds, and its pipeline leaves the kit */
  dispose() { this.unsub(); this.pipe.dispose(); }
}

export interface ComputeBatchOptions {
  label?: string;
  enabled?: boolean | (() => boolean);
  /** optional dynamic schedule invoked each encode: call `dispatch(compute)` in any loop/order inside one compute pass */
  schedule?: (dispatch: (c: Compute<any>) => void) => void;
}

/** A batch of Compute dispatches encoded inside ONE GPUComputePassEncoder (and one profiler timestamp slot).
 *  `passes` lists every distinct Compute owned/referenced by the batch so `kit.ready(batch)` waits on all of them;
 *  pass `schedule` when the same computes repeat in a dynamic iteration loop (e.g. iterative physics/GNN solvers). */
export class ComputeBatch implements RunItem {
  readonly label: string;
  readonly timed = true;
  enabled: boolean | (() => boolean);
  readonly passes: readonly Compute<any>[];
  private readonly schedule?: (dispatch: (c: Compute<any>) => void) => void;

  constructor(private readonly kit: Kit, computes: readonly Compute<any>[], opts: ComputeBatchOptions = {}) {
    this.passes = computes;
    this.label = opts.label ?? 'compute.batch';
    this.enabled = opts.enabled ?? true;
    this.schedule = opts.schedule;
  }

  /** wait for every distinct compute pipeline in this batch */
  ready() { return this.kit.ready(this); }

  encode(enc: GPUCommandEncoder, ts?: GPUComputePassTimestampWrites) {
    if (!on(this.enabled)) return;
    // Skip opening a pass if any required pipeline isn't compiled yet (iterative solvers must not run half-compiled)
    for (let i = 0; i < this.passes.length; i++) {
      const c = this.passes[i];
      if (!c.pipe.pipeline) { c.pipe.skip(); return; }
    }
    const pass = enc.beginComputePass({ label: this.label, timestampWrites: ts });
    if (this.schedule) {
      this.schedule((c) => { c.encodeInto(pass); });
    } else {
      for (let i = 0; i < this.passes.length; i++) this.passes[i].encodeInto(pass);
    }
    pass.end();
  }

  dispose() {
    for (let i = 0; i < this.passes.length; i++) this.passes[i].dispose();
  }
}

// ---------------------------------------------------------------- render passes
export type Target = Texture | TexView | Ref | 'screen';
export interface ColorAttachment {
  target: Target;
  /** clear colour, or false to load what's there */
  clear?: GPUColor | false;
  /** multisample resolve target */
  resolve?: Target;
  store?: boolean;
  /** this attachment is the TAAU's reactive mask (TaauOptions.reactive: r8unorm, or a multisampled stand-in resolved
   *  into it, as the colour is). It must be the pass's last colour attachment, and it isn't counted in
   *  `pass.formats().colors` (given there as `reactive`), so a draw that picks its shader by the number of colour
   *  targets picks as it did without. Only the draws given `reactive` write it, at whatever location it has */
  reactive?: boolean;
}
export interface DepthAttachment { target: Texture | TexView | Ref; clear?: number | false; store?: boolean; readOnly?: boolean }
export interface RenderPassOptions {
  label?: string;
  color?: ColorAttachment[];
  depth?: DepthAttachment;
  view?: View;
  /** swap some shared-group values for this pass only: { 1: { shadowTex: dummy } } */
  shared?: Record<number, Record<string, unknown>>;
  viewport?: Nums;
  enabled?: boolean | (() => boolean);
  /** draw another pass's draws (and its bundles' draws, one by one) from this pass's view, into its own targets — a
   *  probe's cube faces, a second camera — instead of draws of its own. The two passes' targets must have the same
   *  formats and samples (the draws' pipelines are made for the source's). */
  replay?: RenderPass;
  /** (with replay) which of the source's draws to draw: what moves (a dragon, creatures) left out of a probe's capture */
  replayFilter?: (d: Draw) => boolean;
  /** optional ordered draw phases (e.g. ['opaque', 'alpha', 'water', 'translucent', 'skim']). When set, draws and
   *  bundles insert into their declared phase in registration order instead of appending to the end of `draws`. */
  phases?: readonly string[];
  /** automatic subtle per-shader hardware depth bias for opaque triangle draws in this pass, preventing inter-draw
   *  coplanar z-fighting with zero extra pipelines and zero GPU cost. Default true for passes with both colour and
   *  writable depth attachments; ignored for depth-only (shadow) and read-only depth passes. */
  autoDepthBias?: boolean;
}

/** what a draw's calls go into: a render pass, a render bundle (bundle.ts), or a recorder of the calls */
export interface DrawEncoder {
  setPipeline(pipeline: GPURenderPipeline): void;
  setBindGroup(index: number, bindGroup: GPUBindGroup): void;
  setVertexBuffer(slot: number, buffer: GPUBuffer, offset?: number): void;
  setIndexBuffer(buffer: GPUBuffer, format: GPUIndexFormat, offset?: number): void;
  draw(count: number, instances?: number, first?: number, firstInstance?: number): void;
  drawIndexed(count: number, instances?: number, first?: number, baseVertex?: number, firstInstance?: number): void;
  drawIndirect(buffer: GPUBuffer, offset: number): void;
  drawIndexedIndirect(buffer: GPUBuffer, offset: number): void;
}
type TrackedEncoder = DrawEncoder & {
  __weftPipeline?: GPURenderPipeline | null;
  __weftVbBuf?: (GPUBuffer | undefined)[];
  __weftVbOff?: number[];
  __weftIbBuf?: GPUBuffer | null;
  __weftIbFmt?: GPUIndexFormat;
  __weftIbOff?: number;
};
/** forget the pipeline, vertex/index buffers and groups a pass has set (after a bundle or code outside weft changed them) */
export function forgetPassState(enc: DrawEncoder) {
  const t = enc as TrackedEncoder;
  t.__weftPipeline = null;
  t.__weftIbBuf = null;
  const vb = t.__weftVbBuf;
  if (vb) for (let i = 0; i < vb.length; i++) vb[i] = undefined;
  forgetBindings(enc);
}

export type BlendMode = 'opaque' | 'alpha' | 'premultiplied' | 'add' | 'add-alpha' | 'multiply' | 'max' | GPUBlendState;
const BLEND: Record<string, GPUBlendState | undefined> = {
  opaque: undefined,
  alpha: { color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha' }, alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' } },
  premultiplied: { color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' }, alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' } },
  add: { color: { srcFactor: 'one', dstFactor: 'one' }, alpha: { srcFactor: 'one', dstFactor: 'one' } },
  'add-alpha': { color: { srcFactor: 'src-alpha', dstFactor: 'one' }, alpha: { srcFactor: 'zero', dstFactor: 'one' } },
  multiply: { color: { srcFactor: 'dst', dstFactor: 'zero' }, alpha: { srcFactor: 'zero', dstFactor: 'one' } },
  max: { color: { srcFactor: 'one', dstFactor: 'one', operation: 'max' }, alpha: { srcFactor: 'one', dstFactor: 'one', operation: 'max' } },
};
const blendOf = (b: BlendMode | undefined) => (b === undefined ? undefined : typeof b === 'string' ? BLEND[b] : b);

export type DepthLayer = number | 'terrain' | 'base' | 'detail' | 'decal' | 'overlay';
const DEPTH_LAYERS: Record<string, number> = { terrain: -1, base: 0, detail: 1, decal: 2, overlay: 3 };
const biasSlots = new WeakMap<object, { map: Map<string, number>; next: number }>();
function shaderBiasSlot(kit: Kit, key: string): number {
  let state = biasSlots.get(kit);
  if (!state) biasSlots.set(kit, (state = { map: new Map(), next: 0 }));
  let slot = state.map.get(key);
  if (slot === undefined) {
    slot = 1 + (state.next++ & 31);
    state.map.set(key, slot);
  }
  return slot;
}
function isOpaqueBlend(b: BlendMode | BlendMode[] | undefined): boolean {
  if (b === undefined || b === 'opaque') return true;
  if (Array.isArray(b)) return b.every((x) => x === undefined || x === 'opaque');
  return false;
}
function isMirroredView(v: View | undefined): boolean {
  const m = v?.camera?.view;
  if (!m) return false;
  return m[0] * (m[5] * m[10] - m[6] * m[9]) - m[4] * (m[1] * m[10] - m[2] * m[9]) + m[8] * (m[1] * m[6] - m[2] * m[5]) < 0;
}
const VIEWPORT_BASE_MAX_D = 1 - 4e-5;
const VIEWPORT_SLOT_STEP = 4e-6;

export interface DrawOptions<S extends Shader = Shader> {
  label?: string;
  vertex?: string;
  /** fragment entry; null for a depth-only draw */
  fragment?: string | null;
  bind?: BindOf<S>;
  constants?: Record<string, number>;
  topology?: GPUPrimitiveTopology;
  cull?: GPUCullMode;
  frontFace?: GPUFrontFace;
  blend?: BlendMode | BlendMode[];
  writeMask?: number | number[];
  depthWrite?: boolean;
  depthCompare?: GPUCompareFunction;
  /** reversed-Z: positive bias pulls toward the camera */
  depthBias?: number;
  depthBiasSlopeScale?: number;
  depthBiasClamp?: number;
  /** semantic depth layer for reversed-Z coplanar tie-breaking ('terrain' < 'base' < 'detail' < 'decal' < 'overlay',
   *  or an integer: < 0 = unbiased reference, 0 = base, > 0 = higher layers). Ignored when `depthBias` is set explicitly. */
  depthLayer?: DepthLayer;
  /** when `cull: 'none'` is used on an opaque triangle draw in a color+depth pass with `autoDepthBias`, weft
   *  automatically draws front faces (`cull: 'back'`) ahead of back faces (`cull: 'front'`, lower non-negative bias)
   *  so touching solids never z-fight and hidden interior back faces are Early-Z rejected. It costs a second pipeline
   *  (a `.back` twin) and the draw's vertices shaded twice, so set false for thin geometry — cards, blades, leaves,
   *  billboards, ribbons — whose back faces are only their fronts seen from behind. Off by default for an
   *  `alphaToCoverage` draw (cut-out cards), and for a draw whose vertex entry recesses its own back faces (weft/frame
   *  clipAtFacing / clipRelFacing: one pipeline does what the twin did); `true` keeps it there. */
  backFaceBias?: boolean;
  /** automatic Fibonacci per-instance reversed-Z micro-bias for static non-indirect instanced opaque triangle draws
   *  whose vertex shader uses `@builtin(instance_index)`. Set false to opt out (e.g. CPU-compacted dynamic instances). */
  instanceBias?: boolean;
  unclippedDepth?: boolean;
  /** alpha to coverage (a multisampled pass only: on a one-sample pass it's drawn without). A fragment shader that
   *  declares `override ALPHA_TO_COVERAGE: bool` is told whether it's on, so it can cut out by alpha (discard) where
   *  it isn't */
  alphaToCoverage?: boolean;
  /** a translucent thing that moves by itself (falling water, spray, sparks, a flame): its coverage — its colour's alpha
   *  at @location(0), times this (0..1, 1 the alpha as it is) — is written over the pass's reactive attachment
   *  (ColorAttachment.reactive; blended 'over', 1 − Π(1 − a), whatever the draw's own blend), so the TAAU lets this
   *  frame's colour in there instead of a history it can't reproject (it writes no depth, so no motion). The shader is
   *  wrapped for it as it is for the G-buffer's opt-out; a pass without a reactive attachment draws it as it is. Keep
   *  it to things that do move: a static translucent draw keeps its anti-aliasing better without */
  reactive?: number;
  count?: Num;
  instances?: Num;
  first?: Num;
  firstInstance?: Num;
  baseVertex?: Num;
  indices?: { buffer: StorageBuffer | GPUBuffer | Ref; format?: GPUIndexFormat; offset?: number };
  /** the draw's arguments read from a buffer (the GPU's: a cull's) at `offset`; `count` such draws (default 1),
   *  `stride` bytes apart (default 20 indexed, 16 not): a multi-draw, each draw's arguments its own — a cull's one draw
   *  per piece, those it culled with no instances. With `count` it's still one Draw (one pipeline, one bind, one
   *  record in a bundle), however many pieces */
  indirect?: { buffer: StorageBuffer | GPUBuffer | Ref; offset?: Num; count?: Num; stride?: number };
  vertexBuffers?: { layout: GPUVertexBufferLayout; buffer: StorageBuffer | GPUBuffer | Ref; offset?: number }[];
  enabled?: boolean | (() => boolean);
  /** issue the draw calls yourself (after the pipeline and bind groups are set) */
  encode?: (pass: GPURenderPassEncoder, draw: Draw<S>) => void;
  /** a draw to draw in this one's place while this one's pipeline has failed to compile (a plainer shader of the same
   *  thing, in place of a hole). Declare it in the same pass (the same bundle, for a bundled draw) with `enabled:
   *  false`, so it never draws by itself: it's drawn when this one would be (this one's `enabled`, with its own counts
   *  and bindings), and only then. Its pipeline compiles when it's declared, like any draw's. */
  fallback?: Draw<any>;
  /** structured metadata for compile schedulers, draw filtering and phased RenderPasses */
  tags?: DrawTags;
  owner?: string;
  phase?: string;
  /** tie-breaker within a RenderPass phase (lower draws first; default 0) */
  order?: number;
}

const gpuBuf = (b: unknown) => { const v = deref(b); return v instanceof StorageBuffer ? v.gpu : (v as GPUBuffer); };

/** the G-buffer's zero at 2 (mrt-optout): its tag is the one derived module a shader's draws share */
const ZERO2: ExtraOutput[] = [{ loc: 2 }];
/** the module a shader's draws share (its G-buffer-wrapped copy, which keeps every other entry as it is): its computes
 *  use it too, so a file with both is one module */
function sharedShader<S extends Shader>(shader: S): S {
  return shader.reflect.entries.some((e) => e.stage === 'fragment') ? derivedWithOutputs(shader, ZERO2).shader : shader;
}

export class Draw<S extends Shader = Shader> {
  /** (a compile scheduler checks this: weft's records support deferral) */
  static scheduled = true;
  readonly label: string;
  readonly tags?: DrawTags;
  readonly owner?: string;
  readonly phase?: string;
  readonly order: number;
  binder: Binder;
  pipe: PipelineRecord<GPURenderPipeline>;
  /** secondary back-face pipeline (`cull: 'front'`, lower non-negative depth bias) created for opaque `cull: 'none'` draws */
  backPipe: PipelineRecord<GPURenderPipeline> | null = null;
  private vs!: string;
  private fs!: string | null;
  private effShader!: Shader;
  /** the fragment entry's name in effShader (its plain twin where the shared module wraps it but this draw mustn't) */
  private effFs: string | null = null;
  private unsub: () => void;
  private on_: boolean | (() => boolean);
  /** `bundle`: the DrawBundle it's baked into (pass.bundle().draw makes these) */
  constructor(private kit: Kit, readonly pass: RenderPass, readonly shader: S, readonly opts: DrawOptions<S>, readonly bundle: DrawBundle | null = null) {
    this.label = opts.label ?? shader.label;
    this.tags = opts.tags;
    this.owner = opts.owner;
    this.phase = opts.phase;
    this.order = opts.order ?? 0;
    if (bundle && opts.encode) throw new BindError(`${this.label}: a bundled draw can't issue its own calls (encode)`);
    this.on_ = opts.enabled ?? true;
    this.pickEntries();
    this.effShader = this.resolveEffShader();
    this.binder = new Binder(kit, this.effShader, this.effFs ? [this.vs, this.effFs] : [this.vs], { ...(opts.bind ?? {}) } as Record<string, unknown>, this.label);
    const meta = { tags: opts.tags, owner: opts.owner, phase: opts.phase };
    const split = this.wantsBackBias();
    this.pipe = new PipelineRecord(kit, this.label, this.effShader, () => this.descriptor(split ? 'back' : undefined), () => this.binder.layoutKey, meta);
    this.pipe.changed = () => this.bundle?.invalidate();
    this.pipe.build();
    if (split) {
      this.backPipe = new PipelineRecord(kit, `${this.label}.back`, this.effShader, () => this.descriptor('front'), () => this.binder.layoutKey, meta);
      this.backPipe.changed = () => this.bundle?.invalidate();
      this.backPipe.build();
    }
    this.unsub = shader.onChange(() => this.rebuild());
  }
  /** wait for its pipeline(s) alone (see kit.ready) */
  ready() { return this.kit.ready(this as unknown as Draw); }
  /** drawn or not (a function is asked each frame) */
  get enabled() { return this.on_; }
  set enabled(v: boolean | (() => boolean)) {
    if (v === this.on_) return;
    this.on_ = v;
    this.bundle?.invalidate();
  }
  /** internal: whether this draw participates in same-pipeline per-draw viewport maxDepth tiering */
  get viewportTierEligible(): boolean {
    const o = this.opts;
    if (o.encode || o.depthBias !== undefined || o.depthBiasSlopeScale !== undefined || o.depthBiasClamp !== undefined) return false;
    if (o.depthLayer !== undefined) {
      const layer = typeof o.depthLayer === 'number' ? o.depthLayer : (DEPTH_LAYERS[o.depthLayer] ?? 0);
      if (layer < 0) return false;
    }
    const topo = o.topology ?? 'triangle-list';
    if (topo !== 'triangle-list' && topo !== 'triangle-strip') return false;
    const cmp = o.depthCompare ?? 'greater-equal';
    if (cmp !== 'greater-equal' && cmp !== 'greater') return false;
    if (this.fs === null || (o.depthWrite ?? true) === false || !isOpaqueBlend(o.blend)) return false;
    return true;
  }
  private wantsBackBias(): boolean {
    const o = this.opts;
    if (o.cull !== 'none' || o.backFaceBias === false || o.encode || this.pass.opts.autoDepthBias === false) return false;
    // (an alpha-to-coverage draw is cut-out cards — leaves, blades, petals, sheer cloth: a card's back is its own front
    // seen from behind, never a solid's hidden face tying with another's front, so the split buys nothing and costs a
    // second pipeline and every vertex shaded twice. `backFaceBias: true` keeps it)
    if (o.alphaToCoverage && o.backFaceBias !== true) return false;
    // (a vertex entry that recesses its own back faces (weft/frame clipAtFacing, clipRelFacing) gets what the twin is
    // for from one pipeline: no twin, unless `backFaceBias: true` asks for it)
    if (o.backFaceBias !== true && this.effShader.reflect.entries.find((e) => e.name === this.vs)?.overrides.includes(BACK_RECESS)) return false;
    if (o.depthBias !== undefined || o.depthBiasSlopeScale !== undefined || o.depthBiasClamp !== undefined) return false;
    if (o.depthLayer !== undefined) {
      const layer = typeof o.depthLayer === 'number' ? o.depthLayer : (DEPTH_LAYERS[o.depthLayer] ?? 0);
      if (layer < 0) return false;
    }
    const f = this.pass.formats();
    if (!f.depth || f.depthReadOnly || !f.colors.length || this.fs === null) return false;
    const topo = o.topology ?? 'triangle-list';
    if (topo !== 'triangle-list' && topo !== 'triangle-strip') return false;
    const cmp = o.depthCompare ?? 'greater-equal';
    if (cmp !== 'greater-equal' && cmp !== 'greater') return false;
    if ((o.depthWrite ?? true) === false || !isOpaqueBlend(o.blend)) return false;
    return true;
  }
  private resolveEffShader(): Shader {
    this.effFs = this.fs;
    // (a G-buffer pass's draws use the shader with its fragment entries wrapped to write zeros at 2 (mrt-optout); the
    // same shader's other draws share that one module where they can, rather than a second GPU module of the same
    // source — each module is parsed on Chrome's GPU process main thread, 20-40 ms a large one, in line with the frames)
    const z2 = this.shader.reflect.entries.some((e) => e.stage === 'fragment') ? derivedWithOutputs(this.shader, ZERO2) : null;
    // (see sharedShader)
    if (!this.fs) return z2?.shader ?? this.shader;
    const f = this.pass.formats();
    const o = this.opts;
    const fsEntry = this.shader.reflect.entries.find((e) => e.name === this.fs);
    const locs = fsEntry?.targetLocations;
    const outs = fsEntry?.targets ?? 1;
    const writes = (l: number) => (locs ? locs.includes(l) : l < outs);
    const add: ExtraOutput[] = [];
    // (an opaque draw that doesn't write the G-buffer at 2 writes zeros there: none of what was drawn under it is left)
    const rs = this.pass.reactiveSlot();
    if (f.colors.length > 2 && rs !== 2 && f.depth && !f.depthReadOnly && !/[su]int/.test(f.colors[2])
      && (o.depthWrite ?? true) !== false && isOpaqueBlend(o.blend) && !writes(2)) add.push({ loc: 2 });
    // (a reactive draw writes its coverage at the pass's reactive attachment, wherever that is)
    const g = o.reactive ?? 0;
    if (rs >= 0 && g > 0 && writes(0) && !writes(rs)) add.push({ loc: rs, alpha: Math.min(1, g) });
    if (add.length === 1 && add[0].loc === 2 && add[0].alpha === undefined && z2?.wrapped.has(this.fs)) return z2.shader;
    if (add.length) return shaderWithOutputs(this.shader, this.fs, add);
    // (nothing added: the shared module when this entry is the shader's own there, or the pass has no target at 2)
    if (z2 && (!z2.wrapped.has(this.fs) || this.pass.targetFormats().colors.length <= 2)) return z2.shader;
    // (a pass with something else at 2 — a translucent draw, one that writes 2 itself, a mask: the entry as it was)
    if (z2) { this.effFs = plainEntryName(this.fs); return z2.shader; }
    return this.shader;
  }
  private pickEntries() {
    this.vs = pickEntry(this.shader, 'vertex', this.opts.vertex, this.label);
    this.fs = this.opts.fragment === null ? null : pickEntry(this.shader, 'fragment', this.opts.fragment, this.label);
  }
  rebuild() {
    try {
      this.pickEntries();
      this.effShader = this.resolveEffShader();
      this.pipe.shader = this.effShader;
      if (this.backPipe) this.backPipe.shader = this.effShader;
      this.binder.entries = this.effFs ? [this.vs, this.effFs] : [this.vs];
      this.binder.build();
      this.bundle?.invalidate();
      this.pipe.build();
      this.backPipe?.build();
    } catch (e) { this.kit.report('bind', this.label, (e as Error).message); }
  }
  set(name: keyof NonNullable<DrawOptions<S>['bind']> & string, value: Bindable) {
    this.binder.set(name, value);
    this.bundle?.invalidate();
    return this;
  }

  private descriptor(cullOverride?: 'back' | 'front'): GPURenderPipelineDescriptor {
    const o = this.opts, module = NO_MODULE;
    const f = this.pass.targetFormats();
    const fsEntry = this.effFs ? this.effShader.reflect.entries.find((e) => e.name === this.effFs) : undefined;
    const locs = fsEntry?.targetLocations;
    const outs = fsEntry?.targets ?? 1;
    // (the reactive attachment is blended 'over' and written whole, whatever the draw's one blend and mask: coverage
    // piled up as 1 − Π(1 − a); a list of blends or masks says it for each target)
    const rs = this.pass.reactiveSlot();
    const blends: (BlendMode | undefined)[] = f.colors.map((_, i) => (Array.isArray(o.blend) ? o.blend[i] ?? (i === rs ? 'premultiplied' : undefined) : i === rs ? 'premultiplied' : o.blend as BlendMode | undefined));
    const masks: number[] = Array.isArray(o.writeMask) ? o.writeMask : f.colors.map((_, i) => (i === rs ? 0xf : (o.writeMask as number | undefined) ?? 0xf));
    const targets: GPUColorTargetState[] = f.colors.map((format, i) => ({ format, blend: blendOf(blends[i]), writeMask: (locs ? locs.includes(i) : i < outs) ? masks[i] : 0 }));
    const a2c = !!o.alphaToCoverage && f.samples > 1;
    const tells = !!this.effFs && !!this.effShader.reflect.entries.find((e) => e.name === this.effFs)?.overrides.includes(A2C) && !(o.constants && A2C in o.constants);
    const fsConstants = tells ? { ...o.constants, [A2C]: a2c ? 1 : 0 } : o.constants;
    const topo = o.topology ?? 'triangle-list';
    const isTri = topo === 'triangle-list' || topo === 'triangle-strip';
    const cmp = o.depthCompare ?? 'greater-equal';
    const depthWrite = f.depthReadOnly ? false : (o.depthWrite ?? true);
    const hasExplicitBias = o.depthBias !== undefined || o.depthBiasSlopeScale !== undefined || o.depthBiasClamp !== undefined;
    const canAutoBias = this.pass.opts.autoDepthBias !== false
      && !!f.depth && f.colors.length > 0 && !f.depthReadOnly
      && this.fs !== null && depthWrite && isOpaqueBlend(o.blend)
      && isTri && (cmp === 'greater-equal' || cmp === 'greater') && !hasExplicitBias;
    const hasInstBiasOverride = !!this.effShader.reflect.entries.find((e) => e.name === this.vs)?.overrides.includes(INST_BIAS);
    // (a one-instance draw too: instance 0's tier is 0, so it draws as it would without, and the shader's draws of one
    // copy and of many share one pipeline rather than forking on the constant)
    const useInstBias = canAutoBias && hasInstBiasOverride
      && !(o.constants && INST_BIAS in o.constants)
      && o.instanceBias !== false && !o.indirect;
    const vsConstants = useInstBias ? { ...o.constants, [INST_BIAS]: 5e-7 } : o.constants;
    const desc: GPURenderPipelineDescriptor = {
      label: cullOverride === 'front' ? `${this.label}.back` : this.label,
      layout: this.binder.layout,
      vertex: { module, entryPoint: this.vs, constants: constantsFor(this.effShader, this.vs, vsConstants, this.kit.overrides), buffers: o.vertexBuffers?.map((v) => v.layout) },
      primitive: { topology: topo, cullMode: cullOverride ?? o.cull ?? 'back', frontFace: o.frontFace ?? 'ccw', unclippedDepth: o.unclippedDepth ? true : undefined },
      // (WebGPU refuses alpha to coverage without multisampling: such a pipeline would fail and never draw)
      multisample: { count: f.samples, alphaToCoverageEnabled: a2c },
    };
    // (a fragment shader declaring `override ALPHA_TO_COVERAGE` is told whether it's on — to cut out by alpha itself
    // when its pass has one sample, a phone's — unless the draw sets it; one that doesn't is warned once)
    if (o.alphaToCoverage && f.samples <= 1 && !tells) this.kit.warnOnce(`a2c:${this.label}`, `${this.label}: alphaToCoverage needs a multisampled pass (${this.pass.label} has 1 sample): drawn without it`);
    if (topo === 'triangle-strip' || topo === 'line-strip') desc.primitive!.stripIndexFormat = o.indices ? (o.indices.format ?? 'uint32') : undefined;
    if (this.effFs) desc.fragment = { module, entryPoint: this.effFs, constants: constantsFor(this.effShader, this.effFs, fsConstants, this.kit.overrides), targets };
    if (f.depth) {
      let depthBias = o.depthBias;
      let depthBiasSlopeScale = o.depthBiasSlopeScale;
      let depthBiasClamp = o.depthBiasClamp;
      if (isTri && !hasExplicitBias) {
        const slotKey = `${this.shader.id}|${this.vs}|${this.fs ?? ''}|${stableKey(o.constants)}`;
        if (o.depthLayer !== undefined) {
          const layer = typeof o.depthLayer === 'number' ? o.depthLayer : (DEPTH_LAYERS[o.depthLayer] ?? 0);
          if (layer < 0) {
            depthBias = 0; depthBiasSlopeScale = 0; depthBiasClamp = 0;
          } else {
            const s = shaderBiasSlot(this.kit, slotKey);
            const layerBase = layer === 0 ? 500 : layer === 1 ? 1800 : layer === 2 ? 4400 : 9600 + (layer - 3) * 4000;
            if (cullOverride === 'front') {
              depthBias = layer === 0 ? s * 8 : Math.max(1, layerBase - 400 + s * 8);
              depthBiasSlopeScale = layer === 0 ? s * 0.001 : layer === 1 ? 0.25 + s * 0.005 : 1.40 + (layer - 2) * 1.40 + s * 0.005;
              depthBiasClamp = layer === 0 ? 1.5e-5 : Math.min(5e-3, layer === 1 ? 4e-4 : 1.6e-3 + (layer - 2) * 1e-3);
            } else {
              depthBias = layerBase + s * 28;
              depthBiasSlopeScale = layer === 0 ? 0.05 + s * 0.002 : layer === 1 ? 0.60 + s * 0.015 : 1.90 + (layer - 2) * 1.40 + s * 0.015;
              depthBiasClamp = layer === 0 ? 4e-5 : Math.min(5e-3, layer === 1 ? 8e-4 : 2.4e-3 + (layer - 2) * 1e-3);
            }
          }
        } else if (canAutoBias) {
          const s = shaderBiasSlot(this.kit, slotKey);
          if (cullOverride === 'front') {
            depthBias = s * 8;
            depthBiasSlopeScale = s * 0.001;
            depthBiasClamp = 1.5e-5;
          } else {
            depthBias = 500 + s * 28;
            depthBiasSlopeScale = 0.05 + s * 0.002;
            depthBiasClamp = 4e-5;
          }
        }
      }
      desc.depthStencil = {
        format: f.depth,
        depthWriteEnabled: depthWrite,
        depthCompare: cmp,
        depthBias, depthBiasSlopeScale, depthBiasClamp,
      };
    }
    return desc;
  }

  encode(pe: GPURenderPassEncoder) { this.encodeInto(pe); }
  /** its calls, into a pass or a bundle (nothing while it's off or its pipeline isn't ready); `view` and `shared` in
   *  place of its pass's (a pass replaying it: RenderPassOptions.replay) */
  encodeInto(enc: DrawEncoder, view?: View, shared?: Record<number, Record<string, unknown>>) {
    // (enabled and non-zero work first: a compile scheduler makes a deferred pipeline on the spot when it's read)
    if (!on(this.on_)) return;
    const o = this.opts;
    if (!o.encode) {
      if (o.indirect) { if (val(o.indirect.count, 1) <= 0) return; }
      else if (val(o.count, 3) <= 0 || val(o.instances, 1) <= 0) return;
    }
    this.emit(enc, view, shared);
  }
  private falling = false;
  // (its calls whatever its `enabled` says: a fallback is drawn when the draw it stands in for would be)
  private emit(enc: DrawEncoder, view?: View, shared?: Record<number, Record<string, unknown>>) {
    if (!this.backPipe) {
      this.emitPipe(enc, this.pipe, view, shared, true);
      return;
    }
    if (this.pipe.gate && !this.pipe.gate()) return;
    const v = view ?? this.pass.opts.view ?? this.kit.mainView;
    if (isMirroredView(v)) {
      this.emitPipe(enc, this.backPipe, view, shared, false);
      this.emitPipe(enc, this.pipe, view, shared, true);
    } else {
      this.emitPipe(enc, this.pipe, view, shared, true);
      this.emitPipe(enc, this.backPipe, view, shared, false);
    }
  }
  private emitPipe(enc: DrawEncoder, rec: PipelineRecord<GPURenderPipeline>, view?: View, shared?: Record<number, Record<string, unknown>>, allowFallback = true) {
    const p = rec.pipeline;
    if (!p) {
      const fb = allowFallback && rec.error ? this.opts.fallback : undefined;
      // (none, or one that came back round to this draw: nothing to draw)
      if (!fb || this.falling) { rec.skip(); return; }
      if (rec.gate && !rec.gate()) return;
      if (this.kit.debug) this.kit.warnOnce(`fallback:${this.label}`, `${this.label}: its pipeline failed, drawing its fallback '${fb.label}'`);
      this.falling = true;
      try { fb.emit(enc, view, shared); } finally { this.falling = false; }
      return;
    }
    if (rec.gate && !rec.gate()) return;
    const o = this.opts;
    // (consecutive draws with one pipeline set it once)
    const tracked = enc as TrackedEncoder;
    if (tracked.__weftPipeline !== p) { tracked.__weftPipeline = p; enc.setPipeline(p); }
    this.binder.apply(enc, view ?? this.pass.opts.view ?? this.kit.mainView, shared ?? this.pass.opts.shared);
    const vb = o.vertexBuffers;
    if (vb) {
      let vbBuf = tracked.__weftVbBuf, vbOff = tracked.__weftVbOff;
      if (!vbBuf) { vbBuf = tracked.__weftVbBuf = []; vbOff = tracked.__weftVbOff = []; }
      for (let i = 0; i < vb.length; i++) {
        const buf = gpuBuf(vb[i].buffer), off = vb[i].offset ?? 0;
        if (vbBuf[i] !== buf || vbOff![i] !== off) {
          vbBuf[i] = buf; vbOff![i] = off;
          enc.setVertexBuffer(i, buf, off);
        }
      }
    }
    if (o.indices) {
      const ib = gpuBuf(o.indices.buffer), fmt = o.indices.format ?? 'uint32', off = o.indices.offset ?? 0;
      if (tracked.__weftIbBuf !== ib || tracked.__weftIbFmt !== fmt || tracked.__weftIbOff !== off) {
        tracked.__weftIbBuf = ib; tracked.__weftIbFmt = fmt; tracked.__weftIbOff = off;
        enc.setIndexBuffer(ib, fmt, off);
      }
    }
    if (o.encode) {
      o.encode(enc as GPURenderPassEncoder, this);
      // (the callback may have set its own pipeline or groups)
      forgetPassState(enc);
      return;
    }
    if (o.indirect) {
      const b = gpuBuf(o.indirect.buffer), at = val(o.indirect.offset, 0), n = val(o.indirect.count, 1);
      const stride = o.indirect.stride ?? (o.indices ? 20 : 16);
      for (let k = 0; k < n; k++) {
        if (o.indices) enc.drawIndexedIndirect(b, at + k * stride);
        else enc.drawIndirect(b, at + k * stride);
      }
      return;
    }
    const count = val(o.count, 3), inst = val(o.instances, 1);
    if (count <= 0 || inst <= 0) return;
    if (o.indices) enc.drawIndexed(count, inst, val(o.first, 0), val(o.baseVertex, 0), val(o.firstInstance, 0));
    else enc.draw(count, inst, val(o.first, 0), val(o.firstInstance, 0));
  }
  /** (bundles) whether an option is asked each frame: enabled, the counts, the indirect offset and count, a
   *  scheduler's gate */
  get watched() {
    const o = this.opts, fn = (x: unknown) => typeof x === 'function';
    return fn(this.on_) || fn(o.count) || fn(o.instances) || fn(o.first) || fn(o.firstInstance) || fn(o.baseVertex) || fn(o.indirect?.offset)
      || fn(o.indirect?.count) || !!this.pipe.gate || !!this.backPipe?.gate;
  }
  /** (bundles) those options' values now, into out */
  state(out: number[]) {
    const o = this.opts;
    out[0] = on(this.on_) ? 1 : 0; out[1] = val(o.count, 3); out[2] = val(o.instances, 1); out[3] = val(o.first, 0);
    out[4] = val(o.firstInstance, 0); out[5] = val(o.baseVertex, 0); out[6] = val(o.indirect?.offset, 0);
    out[7] = this.pipe.gate && !this.pipe.gate() ? 0 : 1; out[8] = val(o.indirect?.count, 1);
    return out;
  }
  /** (bundles) whether a vertex, index or indirect buffer is given through a Ref */
  get refBuffers() {
    const o = this.opts;
    return !!(o.vertexBuffers?.some((v) => v.buffer instanceof Ref) || o.indices?.buffer instanceof Ref || o.indirect?.buffer instanceof Ref);
  }
  /** stop drawing it for good: it leaves its pass (or bundle), and its pipeline leaves the kit */
  dispose() {
    this.unsub();
    const list: unknown[] = this.bundle ? this.bundle.draws : this.pass.draws;
    const i = list.indexOf(this);
    if (i >= 0) list.splice(i, 1);
    this.bundle?.invalidate();
    this.pipe.dispose();
    this.backPipe?.dispose();
  }
}

/** what a pass draws, in order: draws, and bundles of static draws */
export type PassItem = Draw | DrawBundle;

export class RenderPass implements RunItem {
  readonly label: string;
  readonly timed = true;
  enabled: boolean | (() => boolean);
  draws: PassItem[] = [];
  private phaseIdx: Map<string, number> | null = null;
  private itemKey = new WeakMap<PassItem, [number, number]>();
  constructor(private kit: Kit, readonly opts: RenderPassOptions) {
    this.label = opts.label ?? 'pass';
    this.enabled = opts.enabled ?? true;
    if (opts.phases?.length) {
      this.phaseIdx = new Map();
      for (let i = 0; i < opts.phases.length; i++) this.phaseIdx.set(opts.phases[i], i);
    }
  }
  private resolvePhase(phase: string | undefined, blend: BlendMode | BlendMode[] | undefined, depthWrite: boolean | undefined): number {
    if (!this.phaseIdx) return 0;
    if (phase !== undefined) {
      const idx = this.phaseIdx.get(phase);
      if (idx !== undefined) return idx;
      this.kit.warnOnce(`phase:${this.label}:${phase}`, `${this.label}: unknown phase '${phase}' (has: ${this.opts.phases!.join(', ')})`);
    }
    // (sensible default when a legacy caller omits `phase` on a phased pass)
    const isTranslucent = (blend !== undefined && blend !== 'opaque' && (!Array.isArray(blend) || blend.some((b) => b && b !== 'opaque'))) || depthWrite === false;
    if (isTranslucent) {
      const t = this.phaseIdx.get('translucent');
      if (t !== undefined) return t;
    } else {
      const o = this.phaseIdx.get('opaque');
      if (o !== undefined) return o;
    }
    return this.phaseIdx.size;
  }
  /** (a phased pass) whether its draws may be out of phase order: something was placed (place()), or pushed while
   *  placing; put back in order, stably, before the next insert and when the outermost place() ends */
  private unsorted = false;
  /** (a phased pass) its draws in phase order again, stably (ties keep their order: a place() beside its anchor, then
   *  declaration order). Without it, one place() whose anchor wasn't in the pass left its draws at the end whatever
   *  their phase, and every binary-searched insert after that could land on the wrong side of them: a site's glass
   *  drawn before its walls, the walls then drawn over it */
  private sortPhased() {
    this.unsorted = false;
    if (!this.phaseIdx) return;
    const key = this.itemKey, end = this.phaseIdx.size, draws = this.draws;
    const cmp = (a: PassItem, b: PassItem) => {
      const ka = key.get(a), kb = key.get(b);
      const pa = ka ? ka[0] : end, pb = kb ? kb[0] : end;
      return pa !== pb ? pa - pb : (ka ? ka[1] : 0) - (kb ? kb[1] : 0);
    };
    for (let i = 1; i < draws.length; i++) {
      if (cmp(draws[i - 1], draws[i]) > 0) { draws.sort(cmp); return; }
    }
  }
  private insertPhased(item: PassItem, phaseIdx: number, order: number) {
    this.itemKey.set(item, [phaseIdx, order]);
    if (!this.phaseIdx || this.placing.length) {
      if (this.phaseIdx) this.unsorted = true;
      this.draws.push(item);
      return;
    }
    this.sortPhased();
    const draws = this.draws, n = draws.length;
    if (!n) { draws.push(item); return; }
    const last = this.itemKey.get(draws[n - 1]);
    if (!last || phaseIdx > last[0] || (phaseIdx === last[0] && order >= last[1])) {
      draws.push(item);
      return;
    }
    // Binary search upper bound for (phaseIdx, order) — O(log N) comparisons
    let lo = 0, hi = n;
    while (lo < hi) {
      const mid = (lo + hi) >>> 1;
      const k = this.itemKey.get(draws[mid]);
      if (!k || k[0] < phaseIdx || (k[0] === phaseIdx && k[1] <= order)) lo = mid + 1;
      else hi = mid;
    }
    draws.splice(lo, 0, item);
  }
  draw<S extends Shader>(shader: S, opts: DrawOptions<S> = {}): Draw<S> {
    const d = new Draw(this.kit, this, shader, opts);
    if (this.phaseIdx) {
      const p = this.resolvePhase(opts.phase, opts.blend, opts.depthWrite);
      this.insertPhased(d as unknown as Draw, p, opts.order ?? 0);
    } else {
      this.draws.push(d as unknown as Draw);
    }
    return d;
  }
  /** a bundle of static draws at this point of the pass's order: its draws are recorded once into a GPURenderBundle
   *  and replayed with one call a frame (see bundle.ts for what re-records it) */
  bundle(label = `${this.label}.bundle`, opts?: DrawBundleOptions): DrawBundle {
    const b = new DrawBundle(this.kit, this, label, opts);
    if (this.phaseIdx) {
      const p = this.resolvePhase(opts?.phase, undefined, undefined);
      this.insertPhased(b, p, opts?.order ?? 0);
    } else {
      this.draws.push(b);
    }
    return b;
  }
  // (place: where each call under way began in `draws`, the outermost first)
  private placing: number[] = [];
  /** the draws and bundles `add` declares in this pass, put right before or after `anchor` in its order instead of at
   *  its end: a system declared late (a site streamed in, a chunk loaded on demand) drawn where it belongs, beside the
   *  opaque draws and before the translucent ones. `anchor` is a draw or bundle of this pass, or a label (the first
   *  item of this pass with it); null, or one not in the pass, leaves them at the end, where they were declared.
   *  `add` declares at once (what it declares after an await isn't placed); while it runs its draws are at the end of
   *  `draws`, as ever. A place inside `add` is fine. Returns what was placed, in order. */
  place(anchor: PassItem | string | null | undefined, where: 'before' | 'after', add: () => void): PassItem[] {
    const stack = this.placing, depth = stack.length;
    stack.push(this.draws.length);
    let placed: PassItem[] = [];
    try { add(); } finally {
      // (what `add` declared before it threw is placed too: the pass's order doesn't depend on how it ended)
      placed = this.draws.splice(stack.pop()!);
      const at = typeof anchor === 'string' ? this.draws.findIndex((d) => d.label === anchor) : anchor ? this.draws.indexOf(anchor) : -1;
      if (placed.length) {
        this.draws.splice(at < 0 ? this.draws.length : where === 'before' ? at : at + 1, 0, ...placed);
        // (put ahead of what a place around this one has declared so far: that one's draws begin further on)
        if (at >= 0) for (let i = 0; i < depth; i++) if (at < stack[i]) stack[i] += placed.length;
      }
      // (a phased pass: back in phase order once the outermost place is done, beside the anchor within its phase)
      if (this.phaseIdx && !stack.length) this.sortPhased();
    }
    return placed;
  }
  /** stop it for good: every draw and bundle in it is disposed */
  dispose() {
    for (const d of [...this.draws]) if (d instanceof Draw || d instanceof DrawBundle) d.dispose();
  }
  /** wait for the pipelines of its draws (and bundles') alone (see kit.ready) */
  ready() { return this.kit.ready(this); }
  /** a fullscreen triangle (the shader includes weft/fullscreen and has a fragment entry) */
  fullscreen<S extends Shader>(shader: S, opts: DrawOptions<S> = {}): Draw<S> {
    return this.draw(shader, { vertex: 'vs_fullscreen', cull: 'none', count: 3, depthWrite: false, depthCompare: 'always', ...opts });
  }

  private replayChecked: RenderPass | null = null;
  private _replayDraws: Draw[] = [];
  // (collect another pass's draws into scratch `_replayDraws`, bundles opened up, filtered by `replayFilter`)
  private collectReplay(src: RenderPass): boolean {
    if (this.replayChecked !== src) {
      const a = this.targetFormats(), b = src.targetFormats();
      if (a.samples !== b.samples || a.depth !== b.depth || a.colors.join() !== b.colors.join()) {
        this.kit.warnOnce(`replay:${this.label}`, `${this.label}: replays ${src.label}, whose targets differ (${b.colors.join()}/${b.depth ?? '-'}×${b.samples} vs ${a.colors.join()}/${a.depth ?? '-'}×${a.samples}): nothing drawn`);
        return false;
      }
      this.replayChecked = src;
    }
    const out = this._replayDraws;
    out.length = 0;
    const keep = this.opts.replayFilter;
    const sd = src.draws;
    for (let i = 0, sn = sd.length; i < sn; i++) {
      const d = sd[i];
      if (d instanceof Draw) { if (!keep || keep(d)) out.push(d); }
      else if (on(d.enabled)) {
        const bd = d.draws;
        for (let j = 0, bn = bd.length; j < bn; j++) {
          const x = bd[j];
          if (!keep || keep(x)) out.push(x);
        }
      }
    }
    return true;
  }

  private targetFormat(t: Target): { format: GPUTextureFormat; samples: number } {
    if (t === 'screen') return { format: this.kit.format, samples: 1 };
    const v = deref(t);
    if (v instanceof Texture) return { format: v.format, samples: v.samples };
    if (v instanceof TexView) return { format: v.texture.format, samples: v.texture.samples };
    throw new BindError(`${this.label}: attachment must be a Texture, a TexView or 'screen' (got ${String(v)})`);
  }
  /** the index of the colour attachment that's the reactive mask (ColorAttachment.reactive: always the last), or -1 */
  reactiveSlot() {
    const c = this.opts.color, n = c ? c.length : 0;
    return n && c![n - 1].reactive ? n - 1 : -1;
  }
  /** the pass's targets as its draws see them: `colors` the colour targets they write themselves — the reactive mask
   *  (ColorAttachment.reactive, the last attachment) left out, so code that picks a shader by how many colour targets
   *  a pass has is told what it was before the mask, which is given as `reactive` */
  formats() {
    const f = this.targetFormats(), r = this.reactiveSlot() >= 0;
    return { colors: r ? f.colors.slice(0, -1) : f.colors, reactive: r ? f.colors[f.colors.length - 1] : undefined, depth: f.depth, depthReadOnly: f.depthReadOnly, samples: f.samples };
  }
  /** every attachment's format in order, the reactive mask's too (what a pipeline and a bundle are made for) */
  targetFormats() {
    const cs = this.opts.color ?? [];
    for (let i = 0; i < cs.length - 1; i++) if (cs[i].reactive) this.kit.warnOnce(`reactive-last:${this.label}`, `${this.label}: the reactive attachment must be the last colour attachment (it's at ${i} of ${cs.length}): it's drawn as a plain one`);
    const colors = cs.map((c) => this.targetFormat(c.target));
    const d = this.opts.depth ? this.targetFormat(this.opts.depth.target) : null;
    return { colors: colors.map((c) => c.format), depth: d?.format, depthReadOnly: !!this.opts.depth?.readOnly, samples: colors[0]?.samples ?? d?.samples ?? 1 };
  }
  /** zero-alloc format equality check for DrawBundle.stale() */
  formatsMatch(f: { colors: GPUTextureFormat[]; depth: GPUTextureFormat | undefined; depthReadOnly: boolean; samples: number }): boolean {
    const o = this.opts, cols = o.color, n = cols ? cols.length : 0;
    if (n !== f.colors.length) return false;
    let samples = -1;
    for (let i = 0; i < n; i++) {
      const t = cols![i].target;
      let fmt: GPUTextureFormat, smp: number;
      if (t === 'screen') { fmt = this.kit.format; smp = 1; }
      else {
        const v = deref(t);
        if (v instanceof Texture) { fmt = v.format; smp = v.samples; }
        else if (v instanceof TexView) { fmt = v.texture.format; smp = v.texture.samples; }
        else return false;
      }
      if (fmt !== f.colors[i]) return false;
      if (i === 0) samples = smp;
    }
    const d = o.depth;
    if (!!d?.readOnly !== f.depthReadOnly) return false;
    if (d) {
      const v = deref(d.target);
      let fmt: GPUTextureFormat, smp: number;
      if (v instanceof Texture) { fmt = v.format; smp = v.samples; }
      else if (v instanceof TexView) { fmt = v.texture.format; smp = v.texture.samples; }
      else return false;
      if (fmt !== f.depth) return false;
      if (samples < 0) samples = smp;
    } else if (f.depth !== undefined) {
      return false;
    }
    return (samples < 0 ? 1 : samples) === f.samples;
  }
  private attachView(t: Target): GPUTextureView {
    if (t === 'screen') return this.kit.screenView();
    const v = deref(t);
    if (v instanceof Texture || v instanceof TexView) return v.attachment;
    throw new BindError(`${this.label}: bad attachment`);
  }
  private _colorAtts: GPURenderPassColorAttachment[] = [];
  private _depthAtt: GPURenderPassDepthStencilAttachment | null = null;
  private _depthReadOnly = false;
  private _depthHasStencil = false;
  private _depthFmt: GPUTextureFormat | '' = '';
  private _passDesc: GPURenderPassDescriptor | null = null;
  private _pipeCount = new Map<GPURenderPipeline, number>();
  private _pipeSeen = new Map<GPURenderPipeline, number>();
  private _vpRect: [number, number, number, number] = [0, 0, 0, 0];
  private static readonly DEFAULT_CLEAR: GPUColor = [0, 0, 0, 0];
  private resolveViewportRect(): boolean {
    const o = this.opts, r = this._vpRect;
    if (o.viewport) {
      const v = vals(o.viewport);
      r[0] = v[0]; r[1] = v[1]; r[2] = v[2]; r[3] = v[3];
      return r[2] > 0 && r[3] > 0;
    }
    const t = o.color?.[0]?.target ?? o.depth?.target;
    if (!t) return false;
    if (t === 'screen') {
      const sz = this.kit.size?.canvas;
      if (!sz || sz[0] <= 0 || sz[1] <= 0) return false;
      r[0] = 0; r[1] = 0; r[2] = sz[0]; r[3] = sz[1];
      return true;
    }
    const v = deref(t);
    if (v instanceof Texture) {
      if (v.width <= 0 || v.height <= 0) return false;
      r[0] = 0; r[1] = 0; r[2] = v.width; r[3] = v.height;
      return true;
    }
    if (v instanceof TexView) {
      const m = v.desc.baseMipLevel ?? 0;
      const w = Math.max(1, v.texture.width >> m), h = Math.max(1, v.texture.height >> m);
      r[0] = 0; r[1] = 0; r[2] = w; r[3] = h;
      return true;
    }
    return false;
  }
  encode(enc: GPUCommandEncoder, ts?: GPURenderPassTimestampWrites) {
    const o = this.opts, cols = o.color, n = cols ? cols.length : 0;
    const colorAttachments = this._colorAtts;
    if (colorAttachments.length !== n) colorAttachments.length = n;
    for (let i = 0; i < n; i++) {
      const c = cols![i];
      let a = colorAttachments[i];
      if (!a) {
        a = colorAttachments[i] = {
          view: this.attachView(c.target),
          resolveTarget: c.resolve ? this.attachView(c.resolve) : undefined,
          loadOp: c.clear === false ? 'load' : 'clear',
          clearValue: c.clear === false ? undefined : (c.clear ?? RenderPass.DEFAULT_CLEAR),
          storeOp: c.store === false ? 'discard' : 'store',
        };
      } else {
        a.view = this.attachView(c.target);
        a.resolveTarget = c.resolve ? this.attachView(c.resolve) : undefined;
        a.loadOp = c.clear === false ? 'load' : 'clear';
        a.clearValue = c.clear === false ? undefined : (c.clear ?? RenderPass.DEFAULT_CLEAR);
        a.storeOp = c.store === false ? 'discard' : 'store';
      }
    }
    let depthStencilAttachment: GPURenderPassDepthStencilAttachment | undefined;
    let depthTex: Texture | null = null;
    if (o.depth) {
      const d = o.depth;
      const tex = deref(d.target);
      let fmt: GPUTextureFormat, view: GPUTextureView;
      if (tex instanceof Texture) { fmt = tex.format; view = tex.attachment; depthTex = tex; }
      else if (tex instanceof TexView) { fmt = tex.texture.format; view = tex.attachment; depthTex = tex.texture; }
      else throw new BindError(`${this.label}: bad attachment`);
      if (fmt !== this._depthFmt) {
        this._depthFmt = fmt;
        this._depthHasStencil = fmt.includes('stencil');
        this._depthAtt = null;
      }
      const ro = !!d.readOnly;
      if (!this._depthAtt || this._depthReadOnly !== ro) {
        this._depthReadOnly = ro;
        this._depthAtt = ro
          ? { view, depthReadOnly: true, ...(this._depthHasStencil ? { stencilReadOnly: true } : {}) }
          : {
            view,
            depthLoadOp: d.clear === false ? 'load' : 'clear',
            depthClearValue: d.clear === false ? undefined : (d.clear ?? 0),
            depthStoreOp: d.store === false ? 'discard' : 'store',
            ...(this._depthHasStencil ? { stencilLoadOp: 'clear' as const, stencilStoreOp: 'discard' as const } : {}),
          };
      } else {
        this._depthAtt.view = view;
        if (!ro) {
          this._depthAtt.depthLoadOp = d.clear === false ? 'load' : 'clear';
          this._depthAtt.depthClearValue = d.clear === false ? undefined : (d.clear ?? 0);
          this._depthAtt.depthStoreOp = d.store === false ? 'discard' : 'store';
        }
      }
      depthStencilAttachment = this._depthAtt;
    }
    let desc = this._passDesc;
    if (!desc) {
      desc = this._passDesc = { label: this.label, colorAttachments, depthStencilAttachment, timestampWrites: ts };
    } else {
      desc.depthStencilAttachment = depthStencilAttachment;
      desc.timestampWrites = ts;
    }
    const pe = enc.beginRenderPass(desc);
    const hasVpApi = typeof pe.setViewport === 'function';
    const hasVpRect = hasVpApi && this.resolveViewportRect();
    const vp = this._vpRect;
    // Detect same-pipeline opaque multi-draw collisions in color+writable-depth passes (including replay passes, zero
    // extra pipelines): clearing passes reserve VIEWPORT_BASE_MAX_D headroom on `depthTex._baseMaxDepth` so both this
    // pass and any downstream `clear: false` / `replay` / `readOnly` pass share one exact depth range while colliding
    // same-pipeline draws step maxDepth upward toward 1.0 in painter's order (keeping z=0 sky exact).
    const replayOk = o.replay ? this.collectReplay(o.replay) : false;
    const list: readonly (Draw | DrawBundle)[] = o.replay ? (replayOk ? this._replayDraws : []) : this.draws;
    let tiering = false;
    let baseMaxD = 1;
    if (o.depth && o.autoDepthBias !== false && hasVpRect) {
      if (!o.depth.readOnly && n > 0) {
        const pc = this._pipeCount;
        pc.clear();
        for (let i = 0, dn = list.length; i < dn; i++) {
          const item = list[i];
          if (!(item instanceof Draw) || !item.viewportTierEligible || !on(item.enabled)) continue;
          const p = item.pipe._pipe;
          if (!p) continue;
          const c = (pc.get(p) ?? 0) + 1;
          pc.set(p, c);
          if (c > 1) tiering = true;
        }
        if (o.depth.clear !== false) {
          baseMaxD = VIEWPORT_BASE_MAX_D;
          if (depthTex) depthTex._baseMaxDepth = baseMaxD;
        } else if (depthTex) {
          baseMaxD = depthTex._baseMaxDepth;
        }
      } else if (depthTex && depthTex._baseMaxDepth < 1) {
        baseMaxD = depthTex._baseMaxDepth;
      }
    } else if (depthTex && o.depth && !o.depth.readOnly && o.depth.clear !== false) {
      depthTex._baseMaxDepth = 1;
    }

    if (o.viewport) {
      pe.setViewport(vp[0], vp[1], vp[2], vp[3], 0, baseMaxD);
      pe.setScissorRect(Math.max(0, Math.floor(vp[0])), Math.max(0, Math.floor(vp[1])), Math.max(1, Math.floor(vp[2])), Math.max(1, Math.floor(vp[3])));
    } else if (hasVpRect && baseMaxD < 1) {
      pe.setViewport(vp[0], vp[1], vp[2], vp[3], 0, baseMaxD);
    }

    const rView = o.replay ? (o.view ?? this.kit.mainView) : undefined;
    const rShared = o.replay ? o.shared : undefined;
    if (!tiering) {
      if (o.replay) {
        for (let i = 0, dn = list.length; i < dn; i++) (list[i] as Draw).encodeInto(pe, rView, rShared);
      } else {
        for (let i = 0, dn = list.length; i < dn; i++) list[i].encode(pe);
      }
    } else {
      const pc = this._pipeCount, ps = this._pipeSeen;
      ps.clear();
      let curMaxD = baseMaxD;
      for (let i = 0, dn = list.length; i < dn; i++) {
        const item = list[i];
        let wantMaxD = baseMaxD;
        if (item instanceof Draw && item.viewportTierEligible) {
          const p = item.pipe._pipe;
          if (p && (pc.get(p) ?? 0) > 1 && on(item.enabled)) {
            const idx = ps.get(p) ?? 0;
            ps.set(p, idx + 1);
            if (idx > 0) {
              const slot = 1 + ((idx - 1) & 7);
              wantMaxD = Math.min(1, baseMaxD + slot * VIEWPORT_SLOT_STEP);
            }
          }
        }
        if (wantMaxD !== curMaxD) {
          pe.setViewport(vp[0], vp[1], vp[2], vp[3], 0, wantMaxD);
          curMaxD = wantMaxD;
        }
        if (o.replay) (item as Draw).encodeInto(pe, rView, rShared);
        else item.encode(pe);
      }
    }
    if (o.replay) this._replayDraws.length = 0;
    pe.end();
  }
}

/** a draw's calls as a list of values, optionally passed on to a render bundle; or checked against an earlier list */
class BundleRecorder implements DrawEncoder {
  readonly calls: unknown[] = [];
  private at = 0;
  private same = true;
  constructor(private into: GPURenderBundleEncoder | null, private expect: unknown[] | null = null) {}
  /** the calls matched the expected list exactly */
  get matched() { return this.same && this.at === this.expect?.length; }
  private put(v: unknown) {
    if (this.expect) { if (this.expect[this.at] !== v) this.same = false; }
    else this.calls.push(v);
    this.at++;
  }
  setPipeline(p: GPURenderPipeline) { this.put(1); this.put(p); this.into?.setPipeline(p); }
  setBindGroup(i: number, g: GPUBindGroup) { this.put(2); this.put(i); this.put(g); this.into?.setBindGroup(i, g); }
  setVertexBuffer(slot: number, b: GPUBuffer, offset = 0) { this.put(3); this.put(slot); this.put(b); this.put(offset); this.into?.setVertexBuffer(slot, b, offset); }
  setIndexBuffer(b: GPUBuffer, format: GPUIndexFormat, offset = 0) { this.put(4); this.put(b); this.put(format); this.put(offset); this.into?.setIndexBuffer(b, format, offset); }
  draw(count: number, instances = 1, first = 0, firstInstance = 0) {
    this.put(5); this.put(count); this.put(instances); this.put(first); this.put(firstInstance);
    this.into?.draw(count, instances, first, firstInstance);
  }
  drawIndexed(count: number, instances = 1, first = 0, baseVertex = 0, firstInstance = 0) {
    this.put(6); this.put(count); this.put(instances); this.put(first); this.put(baseVertex); this.put(firstInstance);
    this.into?.drawIndexed(count, instances, first, baseVertex, firstInstance);
  }
  drawIndirect(b: GPUBuffer, offset: number) { this.put(7); this.put(b); this.put(offset); this.into?.drawIndirect(b, offset); }
  drawIndexedIndirect(b: GPUBuffer, offset: number) { this.put(8); this.put(b); this.put(offset); this.into?.drawIndexedIndirect(b, offset); }
}

type BundleFormats = ReturnType<RenderPass['targetFormats']>;

export interface DrawBundleOptions {
  phase?: string;
  order?: number;
  tags?: DrawTags;
  owner?: string;
}

export class DrawBundle {
  /** drawn or not (a function is asked each frame) */
  enabled: boolean | (() => boolean) = true;
  readonly draws: Draw[] = [];
  readonly tags?: DrawTags;
  readonly owner?: string;
  readonly phase?: string;
  /** how many times it has been recorded */
  records = 0;
  private bundle: GPURenderBundle | null = null;
  private list: GPURenderBundle[] = [];
  private dirty = true;
  // what the recording was made with
  private formats: BundleFormats | null = null;
  private view: View | null = null;
  private group0: GPUBindGroup | null = null;
  private shared: { group: SharedGroup; bg: GPUBindGroup }[] = [];
  private watched: { draw: Draw; was: number[] }[] = [];
  private calls: unknown[] = [];
  private gen = -1;
  private epoch = -1;
  private moves = false;
  private now: number[] = [];

  constructor(private kit: Kit, readonly pass: RenderPass, readonly label: string, opts?: DrawBundleOptions) {
    this.tags = opts?.tags;
    this.owner = opts?.owner;
    this.phase = opts?.phase;
  }

  hasTag(key: string, value?: string | number | boolean): boolean {
    const v = this.tags?.[key];
    return value === undefined ? v !== undefined && v !== false : v === value;
  }

  draw<S extends Shader>(shader: S, opts: DrawOptions<S> = {}): Draw<S> {
    const d = new Draw(this.kit, this.pass, shader, opts, this);
    this.draws.push(d as unknown as Draw);
    this.dirty = true;
    return d;
  }
  /** a fullscreen triangle (the shader includes weft/fullscreen and has a fragment entry) */
  fullscreen<S extends Shader>(shader: S, opts: DrawOptions<S> = {}): Draw<S> {
    return this.draw(shader, { vertex: 'vs_fullscreen', cull: 'none', count: 3, depthWrite: false, depthCompare: 'always', ...opts });
  }
  /** record it again at its next use (after changing a draw's plain options in place) */
  invalidate() { this.dirty = true; }
  /** wait for its draws' pipelines alone (see kit.ready) */
  ready() { return this.kit.ready(this); }

  encode(pe: GPURenderPassEncoder) {
    if (!on(this.enabled)) return;
    if (this.stale()) this.record();
    if (!this.bundle) return;
    pe.executeBundles(this.list);
    // (a pass has no pipeline or groups set after executing bundles)
    forgetPassState(pe);
  }

  /** stop it for good: its draws are disposed and it leaves its pass */
  dispose() {
    for (const d of [...this.draws]) d.dispose();
    const i = this.pass.draws.indexOf(this);
    if (i >= 0) this.pass.draws.splice(i, 1);
    this.bundle = null;
  }

  private stale(): boolean {
    if (this.dirty || !this.bundle) return true;
    const k = this.kit, view = this.pass.opts.view ?? k.mainView;
    if (view !== this.view || view.group0() !== this.group0 || !this.pass.formatsMatch(this.formats!)) return true;
    const shared = this.shared, passShared = this.pass.opts.shared;
    for (let i = 0; i < shared.length; i++) {
      const s = shared[i];
      if (s.group.bindGroup(passShared?.[s.group.index]) !== s.bg) return true;
    }
    const watched = this.watched;
    for (let i = 0; i < watched.length; i++) {
      const w = watched[i], now = w.draw.state(this.now), was = w.was;
      for (let j = 0; j < now.length; j++) if (now[j] !== was[j]) return true;
    }
    if (k.resourceGen !== this.gen || (this.moves && k.bindEpoch !== this.epoch)) {
      // (something was reallocated, or a Ref may have moved: what would the draws encode now?)
      const check = new BundleRecorder(null, this.calls);
      for (let i = 0; i < this.draws.length; i++) this.draws[i].encodeInto(check);
      if (!check.matched) return true;
      this.gen = k.resourceGen;
      this.epoch = k.bindEpoch;
    }
    return false;
  }

  private record() {
    const k = this.kit, f = this.pass.targetFormats(), view = this.pass.opts.view ?? k.mainView;
    const enc = k.device.createRenderBundleEncoder({
      label: this.label, colorFormats: f.colors, depthStencilFormat: f.depth, sampleCount: f.samples,
      depthReadOnly: f.depthReadOnly, stencilReadOnly: f.depthReadOnly && !!f.depth?.includes('stencil'),
    });
    const rec = new BundleRecorder(enc);
    for (const d of this.draws) d.encodeInto(rec);
    this.bundle = enc.finish({ label: this.label });
    this.list = [this.bundle];
    this.calls = rec.calls;
    this.formats = f;
    this.view = view;
    this.group0 = view.group0();
    const shared = new Set<SharedGroup>();
    for (const d of this.draws) for (const g of d.binder.groups) if (g.shared) shared.add(g.shared);
    this.shared = [...shared].map((group) => ({ group, bg: group.bindGroup(this.pass.opts.shared?.[group.index]) }));
    this.watched = this.draws.filter((d) => d.watched).map((draw) => ({ draw, was: draw.state([]) }));
    const moving = this.draws.find((d) => d.binder.moves || d.refBuffers);
    this.moves = !!moving;
    if (moving) k.warnOnce(`bundle-ref:${this.label}`, `${this.label}: '${moving.label}' binds through a Ref, so the bundle is checked every run and re-recorded whenever it moves`);
    this.gen = k.resourceGen;
    this.epoch = k.bindEpoch;
    this.records++;
    // (a pipeline made on the spot while recording is in this recording)
    this.dirty = false;
  }
}
