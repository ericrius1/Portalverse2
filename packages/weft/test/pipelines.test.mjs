// Pipelines shared by descriptor (passes.ts): computes and draws whose pipelines would be the same — labels and the
// resources they bind aside — compile once and share one GPU pipeline; anything that tells two apart (an entry point,
// a constant, the blend, the cull, a filtering or non-filtering sampler in the layout, a hot edit) compiles its own.
// And waiting for some pipelines alone (kit.ready(...items): pipelinesOf + settle). Without a GPU: a stand-in device
// counts the compiles. Run with `npm test` after `npm run build`.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { register } from 'node:module';

register('./hooks.mjs', import.meta.url);
register('./wgsl-stub.mjs', import.meta.url);
const { Compute, RenderPass, RawItem, stableKey, pipelineKey, pipelinesOf, settle } = await import('../dist/src/passes.js');
const { defineShader } = await import('../dist/src/shader.js');
const { StorageBuffer } = await import('../dist/src/resources.js');
const { reflectWgsl } = await import('../dist/plugin/wgsl.js');

globalThis.GPUTextureView ??= class GPUTextureView {};
const tick = () => new Promise((r) => setImmediate(r));
const shader = (id, code) => defineShader({ id, label: id, code, files: [id], runs: [], reflect: reflectWgsl(code) });

const FILL = `
override GAIN: f32 = 1.0;
override BIAS: f32 = 0.0;
@group(1) @binding(0) var<storage, read_write> data: array<f32>;
@compute @workgroup_size(64) fn fill(@builtin(global_invocation_id) id: vec3u) { data[id.x] = f32(id.x) * GAIN + BIAS; }
@compute @workgroup_size(64) fn clear(@builtin(global_invocation_id) id: vec3u) { data[id.x] = 0.0; }`;
const SPRITE = `
@group(1) @binding(0) var tex: texture_2d<f32>;
@group(1) @binding(1) var samp: sampler;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f { return vec4f(f32(i), 0.0, 0.0, 1.0); }
@fragment fn fs() -> @location(0) vec4f { return textureSample(tex, samp, vec2f(0.5)); }`;

/** a kit as far as declaring passes needs one, its device counting compiles (`hold`: labels whose compiles wait for
 *  release(); `fail`: labels whose compiles fail) */
function fakeKit() {
  const compiled = [];
  const hold = new Set(), fail = new Set();
  let release;
  const held = new Promise((r) => { release = r; });
  const compile = (d) => {
    compiled.push(d);
    const p = { label: d.label };
    if (fail.has(d.label)) return Promise.reject(new Error(`${d.label} failed to compile`));
    return hold.has(d.label) ? held.then(() => p) : tick().then(() => p);
  };
  const device = {
    createBuffer: (d) => ({ ...d, destroy() {} }),
    createBindGroupLayout: (d) => ({ bgl: d.label }),
    createPipelineLayout: (d) => ({ layout: d.label }),
    createComputePipelineAsync: compile,
    createRenderPipelineAsync: compile,
    createComputePipeline: (d) => { compiled.push(d); return { label: d.label, now: true }; },
    createRenderPipeline: (d) => { compiled.push(d); return { label: d.label, now: true }; },
  };
  const samplers = { linear: { s: 'linear' }, nearest: { s: 'nearest' } };
  const bgls = new Map();
  const kit = {
    device, compiled, hold, fail, release, pipelines: [], pipelineCache: new Map(), overrides: new Map(), compiler: null, sharedGroups: new Map(),
    frameLayout: { bgl: 'frame' }, nonFiltering: new WeakSet([samplers.nearest]), features: new Set(), format: 'bgra8unorm',
    resourceGen: 0, bindEpoch: 0, errors: [],
    setOverride(name, value) {
      if (this.overrides.get(name) === value) return;
      if (value === undefined) this.overrides.delete(name); else this.overrides.set(name, value);
      for (const rec of this.pipelines) if (name in rec.shader.reflect.overrides && rec.shader.reflect.entries.some((e) => e.overrides.includes(name))) rec.build();
    },
    bindGroupLayout(entries, label, key = JSON.stringify(entries)) {
      let l = bgls.get(key);
      if (!l) bgls.set(key, (l = device.createBindGroupLayout({ label, entries })));
      return l;
    },
    module: async (s) => ({ module: `${s.id}@${s.version}` }),
    moduleNow: (s) => ({ module: `${s.id}@${s.version}` }),
    report(kind, label) { this.errors.push(`${kind} ${label}`); },
    clearError() {},
    warnOnce() {},
    namedSampler: (n) => samplers[n],
    // (kit.ts's ready, which can't load here: its frame shader is a .wgsl import)
    ready: (...items) => settle(items.length ? () => pipelinesOf(items) : () => kit.pipelines),
  };
  return kit;
}
const buffer = (kit) => new StorageBuffer(kit, { size: 256 });

test('the key: labels aside, the same descriptor however its objects were spelled', () => {
  assert.equal(stableKey({ b: 1, a: [1, { d: 2, c: undefined }] }), stableKey({ a: [1, { d: 2 }], b: 1 }));
  assert.equal(stableKey([1, undefined, -0]), '[1,null,0]');
  assert.notEqual(stableKey({ a: [1, 2] }), stableKey({ a: [2, 1] }));
  // (anything but plain data by identity)
  class Thing {}
  const t = new Thing();
  assert.equal(stableKey({ x: t }), stableKey({ x: t }));
  assert.notEqual(stableKey({ x: t }), stableKey({ x: new Thing() }));
  const desc = (label, layout, module) => ({ label, layout, vertex: { module, entryPoint: 'vs' }, fragment: { module, entryPoint: 'fs', targets: [{ format: 'rgba8unorm' }] } });
  assert.equal(pipelineKey(desc('a', {}, {}), 'L', 'S@1'), pipelineKey(desc('b', {}, {}), 'L', 'S@1'));
  assert.notEqual(pipelineKey(desc('a', {}, {}), 'L', 'S@1'), pipelineKey(desc('a', {}, {}), 'L', 'S@2'));
  assert.notEqual(pipelineKey(desc('a', {}, {}), 'L', 'S@1'), pipelineKey(desc('a', {}, {}), 'L2', 'S@1'));
});

test('computes of one shader, entry, constants and layout share one compile', async () => {
  const kit = fakeKit(), sh = shader('test/share.wgsl', FILL);
  const c = (opts) => new Compute(kit, sh, { entry: 'fill', bind: { data: buffer(kit) }, ...opts });
  const a = c({ label: 'level0' }), b = c({ label: 'level1' });
  const gain = c({ label: 'gain', constants: { GAIN: 2, BIAS: 1 } }), gain2 = c({ label: 'gain2', constants: { BIAS: 1, GAIN: 2 } });
  const clear = c({ label: 'clear', entry: 'clear' });
  // (constants the entry doesn't read are as none)
  const clear2 = c({ label: 'clear2', entry: 'clear', constants: { GAIN: 3 } });
  await tick();
  assert.equal(kit.compiled.length, 3, 'one compile each for fill, fill with constants, clear — declared together');
  const r = await kit.ready();
  assert.deepEqual(r, { pipelines: 6, distinct: 3, failed: 0, errors: [] });
  assert.equal(kit.compiled.length, 3);
  assert.equal(kit.pipelineCache.size, 3);
  assert.ok(a.pipe.pipeline && a.pipe.pipeline === b.pipe.pipeline);
  assert.ok(gain.pipe.pipeline === gain2.pipe.pipeline && gain.pipe.pipeline !== a.pipe.pipeline);
  assert.ok(clear.pipe.pipeline === clear2.pipe.pipeline && clear.pipe.pipeline !== a.pipe.pipeline);
  assert.equal(a.pipe.shared, false);
  assert.equal(b.pipe.shared, true);
  assert.equal(a.pipe.entry.users.size, 2);
  // (labels stay each record's; the shared pipeline carries the first's)
  assert.deepEqual(kit.pipelines.map((p) => p.label), ['level0', 'level1', 'gain', 'gain2', 'clear', 'clear2']);
  assert.equal(b.pipe.pipeline.label, 'level0');
  // (one declared once it's compiled has it at once)
  const late = c({ label: 'late' });
  await late.ready();
  assert.equal(kit.compiled.length, 3);
  assert.equal(late.pipe.pipeline, a.pipe.pipeline);
});

test('draws: the blend, the cull, a filtering or non-filtering sampler tell pipelines apart; labels and resources don\'t', async () => {
  const kit = fakeKit(), sh = shader('test/sprite.wgsl', SPRITE);
  const pass = new RenderPass(kit, { label: 'scene', color: [{ target: 'screen' }] });
  const d = (opts) => pass.draw(sh, { bind: { tex: new GPUTextureView(), samp: 'linear' }, ...opts });
  const hero = d({ label: 'scene.hero' }), lo = d({ label: 'scene.hero.lo' });
  const nearest = d({ label: 'nearest', bind: { tex: new GPUTextureView(), samp: 'nearest' } });
  const alpha = d({ label: 'alpha', blend: 'alpha' });
  // (the same blend as 'alpha', written out in another order)
  const alpha2 = d({ label: 'alpha2', blend: { alpha: { dstFactor: 'one-minus-src-alpha', srcFactor: 'one' }, color: { dstFactor: 'one-minus-src-alpha', srcFactor: 'src-alpha' } } });
  const noCull = d({ label: 'noCull', cull: 'none' });
  const r = await pass.ready();
  assert.deepEqual(r, { pipelines: 6, distinct: 4, failed: 0, errors: [] });
  assert.equal(kit.compiled.length, 4);
  assert.equal(hero.pipe.pipeline, lo.pipe.pipeline);
  assert.equal(alpha.pipe.pipeline, alpha2.pipe.pipeline);
  for (const x of [nearest, alpha, noCull]) assert.notEqual(x.pipe.pipeline, hero.pipe.pipeline, x.label);
  assert.notEqual(nearest.binder.layoutKey, hero.binder.layoutKey);
  assert.equal(lo.binder.layoutKey, hero.binder.layoutKey);
});

test('a hot edit compiles anew, and the old compile leaves the cache', async () => {
  const kit = fakeKit(), id = 'test/hot.wgsl', sh = shader(id, FILL);
  const a = new Compute(kit, sh, { label: 'a', entry: 'fill', bind: { data: buffer(kit) } });
  const b = new Compute(kit, sh, { label: 'b', entry: 'fill', bind: { data: buffer(kit) } });
  await kit.ready();
  const before = a.pipe.pipeline;
  assert.equal(kit.compiled.length, 1);
  shader(id, FILL.replace('* GAIN + BIAS', '* GAIN - BIAS'));
  await kit.ready();
  assert.equal(kit.compiled.length, 2);
  assert.ok(a.pipe.pipeline !== before && a.pipe.pipeline === b.pipe.pipeline);
  assert.equal(kit.pipelineCache.size, 1);
  assert.equal(a.pipe.builds, 2);
});

test('dispose lets the compile go with its last record', async () => {
  const kit = fakeKit(), sh = shader('test/dispose.wgsl', FILL);
  const c = (label) => new Compute(kit, sh, { label, entry: 'fill', bind: { data: buffer(kit) } });
  const a = c('a'), b = c('b');
  await kit.ready();
  a.dispose();
  assert.equal(kit.pipelineCache.size, 1);
  assert.ok(b.pipe.pipeline);
  b.dispose();
  assert.equal(kit.pipelineCache.size, 0);
  assert.equal(kit.pipelines.length, 0);
  await c('c').ready();
  assert.equal(kit.compiled.length, 2);
  // (one disposed before its module came doesn't join a compile)
  const gone = c('gone');
  gone.dispose();
  await tick();
  assert.equal(kit.pipelineCache.size, 1);
  assert.equal([...kit.pipelineCache.values()][0].users.size, 1);
});

test('a failed compile fails every record sharing it, and the next one asking tries again', async () => {
  const kit = fakeKit(), sh = shader('test/fail.wgsl', FILL);
  const c = (label) => new Compute(kit, sh, { label, entry: 'fill', bind: { data: buffer(kit) } });
  kit.fail.add('bad');
  const a = c('bad'), b = c('bad.too');
  const r = await kit.ready();
  assert.deepEqual(r, { pipelines: 2, distinct: 1, failed: 2, errors: [{ label: 'bad', message: 'bad failed to compile' }, { label: 'bad.too', message: 'bad failed to compile' }] });
  assert.deepEqual(kit.errors, ['pipeline bad', 'pipeline bad.too']);
  assert.ok(a.pipe.error && b.pipe.error && !a.pipe.pipeline);
  assert.equal(kit.pipelineCache.size, 0);
  kit.fail.clear();
  const ok = c('ok');
  await ok.ready();
  assert.equal(kit.compiled.length, 2);
  assert.ok(ok.pipe.pipeline && !ok.pipe.error);
});

test('a compile the compiler service drops (reason internal) is asked once more; a validation error is not', async () => {
  const kit = fakeKit(), sh = shader('test/retry.wgsl', FILL);
  const real = kit.device.createComputePipelineAsync, tries = new Map();
  kit.device.createComputePipelineAsync = (d) => {
    const n = (tries.get(d.label) ?? 0) + 1;
    tries.set(d.label, n);
    if (d.label === 'flaky' && n === 1) return Promise.reject(Object.assign(new Error('XPC_ERROR_CONNECTION_INTERRUPTED'), { reason: 'internal' }));
    // (a validation error whose message only happens to hold the word)
    if (d.label === 'invalid') return Promise.reject(Object.assign(new Error("unresolved value 'internalGain'"), { reason: 'validation' }));
    return real(d);
  };
  const flaky = new Compute(kit, sh, { label: 'flaky', entry: 'fill', bind: { data: buffer(kit) } });
  const invalid = new Compute(kit, sh, { label: 'invalid', entry: 'clear', bind: { data: buffer(kit) } });
  const r = await kit.ready();
  assert.deepEqual(r, { pipelines: 2, distinct: 2, failed: 1, errors: [{ label: 'invalid', message: "unresolved value 'internalGain'" }] });
  assert.equal(tries.get('flaky'), 2);
  assert.ok(flaky.pipe.pipeline && !flaky.pipe.error);
  assert.equal(tries.get('invalid'), 1);
  assert.ok(invalid.pipe.error && !invalid.pipe.pipeline);
});

test('kit.ready(...items) waits for those alone; kit.ready() for everything', async () => {
  const kit = fakeKit(), sh = shader('test/ready.wgsl', FILL);
  const slow = new Compute(kit, sh, { label: 'slow', entry: 'clear', bind: { data: buffer(kit) } });
  const fast = new Compute(kit, sh, { label: 'fast', entry: 'fill', bind: { data: buffer(kit) } });
  kit.hold.add('slow');
  const pass = new RenderPass(kit, { color: [{ target: 'screen' }] });
  const draw = pass.draw(shader('test/ready-sprite.wgsl', SPRITE), { bind: { tex: new GPUTextureView(), samp: 'linear' } });
  // (a run list as it is: what has no pipeline is passed over, a record listed twice counted once)
  assert.deepEqual(pipelinesOf([fast, null, false, new RawItem(() => {}), [pass, [fast]]]), [fast.pipe, draw.pipe]);
  assert.deepEqual(pipelinesOf([]), []);
  // (a run item made of passes of its own, a MipChain's: theirs)
  assert.deepEqual(pipelinesOf([{ label: 'mips', passes: [pass] }]), [draw.pipe]);
  const r = await kit.ready([fast, pass]);
  assert.deepEqual(r, { pipelines: 2, distinct: 2, failed: 0, errors: [] });
  assert.ok(fast.pipe.pipeline && draw.pipe.pipeline && !slow.pipe.pipeline && slow.pipe.pending);
  // (an empty list waits for nothing)
  assert.deepEqual(await kit.ready([]), { pipelines: 0, distinct: 0, failed: 0, errors: [] });
  let all = false;
  const everything = kit.ready().then(() => { all = true; });
  await tick(); await tick();
  assert.equal(all, false, 'kit.ready() waits for the held compile');
  kit.release();
  await everything;
  assert.ok(slow.pipe.pipeline);
});

test('a compile scheduler: asked for each record sharing a compile, compiled once; one made on the spot is made for all', async () => {
  const kit = fakeKit(), sh = shader('test/sched.wgsl', FILL);
  const parked = new Map();
  kit.compiler = {
    holding: true,
    compile: (rec) => new Promise((res) => parked.set(rec, res)),
    now(rec) {
      const m = kit.moduleNow(rec.shader);
      if (!m || rec._pipe) return;
      const p = rec.makeNow(m);
      rec.deferred = false;
      rec.pipeline = p;
      parked.get(rec)?.(p);
    },
  };
  const c = (label) => new Compute(kit, sh, { label, entry: 'fill', bind: { data: buffer(kit) } });
  const a = c('a'), b = c('b');
  const r = await kit.ready();
  assert.equal(parked.size, 2, 'asked for each record (one compile between them)');
  assert.ok(a.pipe.deferred && b.pipe.deferred && !a.pipe._pipe && r.pipelines === 2);
  // (the second read first: made on the spot for both)
  const p = b.pipe.pipeline;
  assert.ok(p?.now && a.pipe._pipe === p);
  await Promise.all([a.pipe.pending, b.pipe.pending]);
  assert.equal(kit.compiled.length, 1);
  assert.ok(!a.pipe.error && !b.pipe.error);
});

test("a compile scheduler holding one record back doesn't hold back a twin it lets through", async () => {
  // (a mirror's draw, not in the first frame, declared first and held; the scene's own draw of the same pipeline, which
  // the first frame waits on, let through: it compiles, once, and the mirror has it too)
  const kit = fakeKit(), sh = shader('test/twin.wgsl', FILL);
  const held = new Set();
  kit.compiler = {
    holding: false,
    compile: (rec, start) => (rec.label.startsWith('mirror') ? new Promise(() => held.add(rec)) : start()),
    now() {},
  };
  const c = (label) => new Compute(kit, sh, { label, entry: 'fill', bind: { data: buffer(kit) } });
  const mirror = c('mirror.house'), scene = c('house');
  const r = await Promise.race([scene.ready().then(() => 'compiled'), new Promise((res) => setTimeout(() => res('stuck'), 500))]);
  assert.equal(r, 'compiled');
  assert.equal(kit.compiled.length, 1, 'one compile');
  assert.ok(held.has(mirror.pipe), "the mirror's own ask is still held");
  await mirror.pipe.pending;
  assert.ok(scene.pipe.pipeline && mirror.pipe.pipeline === scene.pipe.pipeline);
});

const PIECES = `
@vertex fn vs(@builtin(vertex_index) i: u32, @builtin(instance_index) k: u32) -> @builtin(position) vec4f { return vec4f(f32(i), f32(k), 0.0, 1.0); }
@fragment fn fs() -> @location(0) vec4f { return vec4f(1.0); }`;

test('a multi-draw indirect: `count` draws `stride` bytes apart, one Draw; in a bundle recorded once, again when the count moves', async () => {
  const kit = fakeKit(), sh = shader('test/pieces.wgsl', PIECES);
  const encoder = (into) => ({
    setPipeline() {}, setBindGroup() {}, setVertexBuffer() {}, setIndexBuffer() {}, draw() {}, drawIndexed() {}, executeBundles() {},
    drawIndirect: (b, at) => into.push(['drawIndirect', at]), drawIndexedIndirect: (b, at) => into.push(['drawIndexedIndirect', at]), finish: () => ({}),
  });
  const recorded = [];
  kit.mainView = { group0: () => 'g0' };
  kit.device.createRenderBundleEncoder = () => encoder(recorded);
  const pass = new RenderPass(kit, { color: [{ target: 'screen' }] });
  const args = buffer(kit), idx = buffer(kit);
  const one = pass.draw(sh, { indices: { buffer: idx, format: 'uint16' }, indirect: { buffer: args, offset: 40 } });
  let n = 3;
  const bundle = pass.bundle('pieces');
  bundle.draw(sh, { indices: { buffer: idx, format: 'uint16' }, indirect: { buffer: args, offset: 20, count: () => n } });
  bundle.draw(sh, { indirect: { buffer: args, count: 2 } });
  bundle.draw(sh, { indirect: { buffer: args, offset: 8, count: 2, stride: 32 } });
  await pass.ready();
  // (without a count: one draw, as before)
  const direct = [];
  one.encodeInto(encoder(direct));
  assert.deepEqual(direct, [['drawIndexedIndirect', 40]]);
  const pe = encoder([]);
  bundle.encode(pe);
  assert.deepEqual(recorded, [['drawIndexedIndirect', 20], ['drawIndexedIndirect', 40], ['drawIndexedIndirect', 60],
    ['drawIndirect', 0], ['drawIndirect', 16], ['drawIndirect', 8], ['drawIndirect', 40]]);
  bundle.encode(pe);
  assert.equal(bundle.records, 1, 'replayed, not recorded again');
  recorded.length = 0;
  n = 1;
  bundle.encode(pe);
  assert.equal(bundle.records, 2, 'recorded again: the count moved');
  assert.deepEqual(recorded.slice(0, 2), [['drawIndexedIndirect', 20], ['drawIndirect', 0]]);
});

test("alpha to coverage: on a one-sample pass drawn without it, a shader declaring ALPHA_TO_COVERAGE told which", async () => {
  const kit = fakeKit();
  const warned = [];
  kit.warnOnce = (k, m) => warned.push(k);
  const CUT = `
override ALPHA_TO_COVERAGE: bool = true;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f { return vec4f(f32(i), 0.0, 0.0, 1.0); }
@fragment fn fs() -> @location(0) vec4f { if (!ALPHA_TO_COVERAGE) { discard; } return vec4f(1.0); }`;
  const cut = shader('test/cut.wgsl', CUT), plain = shader('test/sprite.wgsl', SPRITE);
  const one = new RenderPass(kit, { label: 'one', color: [{ target: 'screen' }] });
  const a = one.draw(cut, { label: 'cut', alphaToCoverage: true });
  const b = one.draw(plain, { label: 'plain', alphaToCoverage: true, bind: { tex: new GPUTextureView(), samp: 'linear' } });
  await one.ready();
  const desc = (d) => kit.compiled.find((x) => x.label === d);
  assert.equal(desc('cut').multisample.alphaToCoverageEnabled, false);
  assert.deepEqual(desc('cut').fragment.constants, { ALPHA_TO_COVERAGE: 0 });
  assert.equal(desc('plain').multisample.alphaToCoverageEnabled, false);
  // (warned only for the shader that can't tell)
  assert.deepEqual(warned, ['a2c:plain']);
  void a; void b;
});

test('a texture sized by the canvas, too small for its mips (1×1 before the canvas is measured), is made big enough to hold them', async () => {
  const { Texture } = await import('../dist/src/resources.js');
  const made = [];
  const kit = { size: { render: [1, 1], canvas: [1, 1] }, features: new Set(), resourceGen: 0, device: { createTexture: (d) => { made.push(d); return { ...d, destroy() {}, createView: () => ({}) }; } } };
  const bloom = new Texture(kit, { label: 'bloom', format: 'rgba16float', size: 'render', scale: 0.5, mips: 6 });
  assert.deepEqual(made[0].size, [32, 1, 1]);
  assert.equal(made[0].mipLevelCount, 6);
  // (sized for real once the canvas is)
  kit.size.render = [1280, 720];
  assert.equal(bloom.alloc(), true);
  assert.deepEqual([bloom.width, bloom.height, bloom.mips], [640, 360, 6]);
  // (a fixed size is as given)
  const fixed = new Texture(kit, { label: 'fixed', format: 'rgba8unorm', size: [64, 64], mips: 'full' });
  assert.equal(fixed.mips, 7);
});

test('pipelineLayout caching shares GPUPipelineLayout by layoutKey and pipeline failure triggers diagnoseShader', async () => {
  const kit = fakeKit();
  const pls = new Map();
  let createdLayouts = 0;
  kit.pipelineLayout = (bindGroupLayouts, label, key) => {
    let l = pls.get(key);
    if (!l) { createdLayouts++; pls.set(key, (l = kit.device.createPipelineLayout({ label, bindGroupLayouts }))); }
    return l;
  };
  const diagnosed = [];
  kit.diagnoseShader = async (s) => { diagnosed.push(s.id); };

  const sh = shader('test/pl-share.wgsl', FILL);
  const a = new Compute(kit, sh, { label: 'a', entry: 'fill', bind: { data: buffer(kit) } });
  const b = new Compute(kit, sh, { label: 'b', entry: 'clear', bind: { data: buffer(kit) } });
  await kit.ready();
  assert.equal(createdLayouts, 1, 'same layoutKey reuses one GPUPipelineLayout');
  assert.equal(a.binder.layout, b.binder.layout);

  const badSh = shader('test/pl-fail.wgsl', FILL);
  kit.fail.add('boom');
  new Compute(kit, badSh, { label: 'boom', entry: 'fill', bind: { data: buffer(kit) } });
  await kit.ready();
  assert.deepEqual(diagnosed, ['test/pl-fail.wgsl']);
});

test('Taau rejects a motion target whose sample count differs from depth', async () => {
  const { Taau } = await import('../dist/src/taau.js');
  const kit = {
    ...fakeKit(),
    mainView: { camera: { jitter: [0, 0] } },
    texture: () => ({ width: 1, height: 1 }),
    pingpong: () => ({ a: { width: 1, height: 1 }, read: {}, write: {}, current: {}, flip() {} }),
    uniforms: () => ({}),
    compute: () => ({}),
  };
  const hdr = { samples: 1 };
  const depth = { samples: 4 };
  const motion = { samples: 1 };
  assert.throws(() => new Taau(kit, hdr, depth, { motion }), /sample count/i);
});

test('holding compiler defers kit.module() until a parked pipeline actually starts compiling', async () => {
  const kit = fakeKit(), sh = shader('test/defer-mod.wgsl', FILL);
  let moduleCalls = 0;
  const baseMod = kit.module;
  kit.module = async (s) => { moduleCalls++; return baseMod(s); };
  const starters = new Map();
  kit.compiler = {
    holding: true,
    compile: (rec, start) => new Promise((res, rej) => starters.set(rec, { start, res, rej })),
    now() {},
  };
  const a = new Compute(kit, sh, { label: 'parked', entry: 'fill', bind: { data: buffer(kit) } });
  await kit.ready();
  assert.equal(starters.size, 1, 'parked record was registered with compiler');
  assert.equal(moduleCalls, 0, 'module() not called while parked');
  const s = starters.get(a.pipe);
  s.start().then(s.res, s.rej);
  await a.pipe.pending;
  assert.equal(moduleCalls, 1, 'module() called once compile started');
  assert.ok(a.pipe.pipeline && !a.pipe.error);
});

test('RenderPass sets writeMask by reflected fragment @location (non-contiguous MRT)', async () => {
  const { Texture } = await import('../dist/src/resources.js');
  const kit = fakeKit();
  kit.device.createTexture = (d) => ({ ...d, createView: () => ({}), destroy() {} });
  const mrt = shader('test/mrt02.wgsl', `
struct Out02 { @location(0) c: vec4f, @location(2) g: vec4f }
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f { return vec4f(f32(i), 0.0, 0.0, 1.0); }
@fragment fn fs02() -> Out02 { return Out02(vec4f(1.0), vec4f(0.5)); }
@fragment fn fs0() -> @location(0) vec4f { return vec4f(1.0); }`);
  const tex = (label) => new Texture(kit, { label, format: 'rgba16float', size: [4, 4] });
  const pass = new RenderPass(kit, {
    label: 'scene.mrt',
    color: [{ target: tex('hdr') }, { target: tex('motion') }, { target: tex('gbuf') }],
  });
  pass.draw(mrt, { label: 'write02', fragment: 'fs02' });
  pass.draw(mrt, { label: 'write0', fragment: 'fs0' });
  await pass.ready();
  const d02 = kit.compiled.find((d) => d.label === 'write02');
  const d0 = kit.compiled.find((d) => d.label === 'write0');
  assert.deepEqual(d02.fragment.targets.map((t) => t.writeMask), [0xf, 0, 0xf]);
  assert.deepEqual(d0.fragment.targets.map((t) => t.writeMask), [0xf, 0, 0]);
});

test('a reactive draw writes its coverage at the pass\'s reactive attachment, wherever it is, blended over', async () => {
  const { Texture } = await import('../dist/src/resources.js');
  const kit = fakeKit();
  kit.device.createTexture = (d) => ({ ...d, createView: () => ({}), destroy() {} });
  const sh = shader('test/reactive.wgsl', `
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f { return vec4f(f32(i), 0.0, 0.0, 1.0); }
@fragment fn fs() -> @location(0) vec4f { return vec4f(0.2, 0.2, 0.2, 0.4); }`);
  const tex = (label, format = 'rgba16float') => new Texture(kit, { label, format, size: [4, 4] });
  const depth = new Texture(kit, { label: 'depth', format: 'depth32float', size: [4, 4] });
  const pass = new RenderPass(kit, {
    label: 'scene.reactive',
    color: [{ target: tex('hdr') }, { target: tex('motion') }, { target: tex('mask', 'r8unorm'), reactive: true }],
    depth: { target: depth, clear: 0 },
  });
  assert.deepEqual(pass.formats().colors, ['rgba16float', 'rgba16float']);
  assert.equal(pass.formats().reactive, 'r8unorm');
  assert.equal(pass.reactiveSlot(), 2);
  pass.draw(sh, { label: 'spray', blend: 'add', depthWrite: false, reactive: 1 });
  pass.draw(sh, { label: 'glass', blend: 'premultiplied', depthWrite: false });
  pass.draw(sh, { label: 'rock' });
  await pass.ready();
  const spray = kit.compiled.find((d) => d.label === 'spray');
  const glass = kit.compiled.find((d) => d.label === 'glass');
  const rock = kit.compiled.find((d) => d.label === 'rock');
  assert.deepEqual(spray.fragment.targets.map((t) => t.writeMask), [0xf, 0, 0xf]);
  assert.equal(spray.fragment.targets[0].blend.color.dstFactor, 'one');
  assert.equal(spray.fragment.targets[2].blend.color.dstFactor, 'one-minus-src-alpha');
  assert.deepEqual(glass.fragment.targets.map((t) => t.writeMask), [0xf, 0, 0]);
  // (an opaque draw in a pass whose third target is the mask isn't given the G-buffer's zero there)
  assert.deepEqual(rock.fragment.targets.map((t) => t.writeMask), [0xf, 0, 0]);
});

test('setOverride rebuilds a live pipeline under a holding compiler without re-deferring it', async () => {
  const kit = fakeKit();
  const OV = `
override MODE: u32 = 0u;
@group(2) @binding(0) var<storage, read_write> data: array<u32>;
@compute @workgroup_size(1) fn fill() { data[0] = MODE; }`;
  const sh = shader('test/ov.wgsl', OV);
  const asks = [];
  kit.compiler = {
    holding: true,
    compile(rec, start, asked) {
      if (asked?.()) return start();
      return new Promise((res, rej) => { asks.push({ rec, start, res, rej }); });
    },
    now() {},
  };
  kit.setOverride('MODE', 0);
  const c = new Compute(kit, sh, { label: 'ov', entry: 'fill', bind: { data: buffer(kit) } });
  await tick();
  assert.equal(asks.length, 1);
  assert.equal(c.pipe.deferred, true, 'initial build is deferred under a holding compiler');
  // Complete initial build with MODE=0
  asks[0].start().then(asks[0].res, asks[0].rej);
  await c.pipe.pending;
  const pipe0 = c.pipe._pipe;
  assert.ok(pipe0 && kit.compiled.length === 1);
  assert.deepEqual(kit.compiled[0].compute.constants, { MODE: 0 });
  c.pipe.deferred = false;
  // Flip override to MODE=1: must stay non-deferred and schedule a fresh compile (not return stale pipe0)
  kit.setOverride('MODE', 1);
  await tick();
  assert.equal(c.pipe.deferred, false, 'live pipeline rebuild stays non-deferred');
  assert.equal(asks.length, 2, 'override change asks compiler for a new variant');
  assert.equal(c.pipe._pipe, pipe0, 'old pipeline remains live while new variant compiles');
  asks[1].start().then(asks[1].res, asks[1].rej);
  await c.pipe.pending;
  assert.equal(kit.compiled.length, 2);
  assert.deepEqual(kit.compiled[1].compute.constants, { MODE: 1 });
  assert.notEqual(c.pipe._pipe, pipe0, 'pipeline swapped to new compiled variant');
});
