// Taau's forward splat (taau.ts, shaders/taau_splat64.wgsl) on a device with `atomic-vec2u-min-max`: the cap's wiring,
// the matrices that carry last frame's surfaces into this frame's pixels, the buffer's budget, the shader's reflection
// (and that the other TAAU shaders stay free of it), and a Taau declared against a stand-in device: nothing extra
// without the feature; with it, a buffer made, cleared, grown and let go as the frames ask.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { register } from 'node:module';
import { resolve } from 'node:path';

register('./hooks.mjs', import.meta.url);
register('./wgsl-real.mjs', import.meta.url);
const { fakeKit } = await import('./fakekit.mjs');
const { gpuCaps, FLOOR_FEATURES, Kit } = await import('../dist/src/kit.js');
const { Taau, taauSplatBytes, taauForwardSplat, TAAU_SPLAT_MAX_BYTES } = await import('../dist/src/taau.js');
const { Camera } = await import('../dist/src/camera.js');
const { compileWgsl } = await import('../dist/plugin/wgsl.js');

// ---------------------------------------------------------------- the cap
test('atomic64 comes from atomic-vec2u-min-max alone, and is never part of the floor', () => {
  assert.deepEqual(gpuCaps(new Set(['atomic-vec2u-min-max'])), { f16: false, atomic64: true });
  assert.deepEqual(gpuCaps(new Set(['shader-f16'])), { f16: true, atomic64: false });
  assert.deepEqual(gpuCaps(new Set()), { f16: false, atomic64: false });
  assert.ok(!FLOOR_FEATURES.includes('atomic-vec2u-min-max'));
});

// ---------------------------------------------------------------- the matrices (column-major 4×4, doubles)
const mul = (a, b) => { const o = new Float64Array(16); for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) { let v = 0; for (let k = 0; k < 4; k++) v += a[k * 4 + r] * b[c * 4 + k]; o[c * 4 + r] = v; } return o; };
const apply = (m, v) => [0, 1, 2, 3].map((r) => m[r] * v[0] + m[4 + r] * v[1] + m[8 + r] * v[2] + m[12 + r] * v[3]);
function inv(m) {
  const a = [0, 1, 2, 3].map((r) => [m[r], m[4 + r], m[8 + r], m[12 + r], r === 0 ? 1 : 0, r === 1 ? 1 : 0, r === 2 ? 1 : 0, r === 3 ? 1 : 0]);
  for (let c = 0; c < 4; c++) {
    let p = c; for (let r = c + 1; r < 4; r++) if (Math.abs(a[r][c]) > Math.abs(a[p][c])) p = r;
    [a[c], a[p]] = [a[p], a[c]];
    const d = a[c][c]; for (let k = 0; k < 8; k++) a[c][k] /= d;
    for (let r = 0; r < 4; r++) if (r !== c) { const f = a[r][c]; for (let k = 0; k < 8; k++) a[r][k] -= f * a[c][k]; }
  }
  const o = new Float64Array(16); for (let r = 0; r < 4; r++) for (let c = 0; c < 4; c++) o[c * 4 + r] = a[r][4 + c]; return o;
}
const cam = (eye, target, jitter = [0, 0], ortho = null) => {
  const c = new Camera(); c.near = 0.1; if (ortho) c.ortho = ortho;
  c.lookAt(eye, target); c.jitter = jitter; c.update(1280, 720);
  return { proj: Float64Array.from(c.proj), view: Float64Array.from(c.view) };
};
// (the shader's arithmetic, taau_splat64.wgsl taauSplatFwd, in doubles)
function carry(fwd, fwdTo, ndcPrev, histDepth, ortho) {
  if (ortho) { const v = apply(fwd, [ndcPrev[0], ndcPrev[1], histDepth, 1]); return apply(fwdTo, v.map((x) => x / v[3])); }
  const r = apply(fwd, [ndcPrev[0], ndcPrev[1], 1, 1]);
  return apply(fwdTo, [r[0] * histDepth, r[1] * histDepth, r[2] * histDepth, 1]);
}
const POINTS = [[3, 1.5, -20], [-40, 8, -300], [0.4, 0.1, -2.5], [900, -50, -4000], [-2, 0, -7]];

test('the splat puts each of last frame\'s surfaces where this frame\'s jittered projection draws it (perspective)', () => {
  const prev = cam([0, 2, 5], [0, 1, -10]);
  const cur = cam([0.7, 2.1, 4.2], [0.6, 1.05, -10], [0.31, -0.27]);
  const step = mul(prev.view, inv(cur.view));
  const fwd = new Float64Array(16), fwdTo = new Float64Array(16);
  taauForwardSplat(prev.proj, step, cur.proj, fwd, fwdTo);
  for (const X of POINTS) {
    const pc = apply(mul(prev.proj, prev.view), [...X, 1]);
    // (the history keeps the view distance: clip w)
    const got = carry(fwd, fwdTo, [pc[0] / pc[3], pc[1] / pc[3]], pc[3], false);
    const want = apply(mul(cur.proj, cur.view), [...X, 1]);
    for (let i = 0; i < 3; i++) assert.ok(Math.abs(got[i] / got[3] - want[i] / want[3]) <= 1e-6 * Math.max(1, Math.abs(want[i] / want[3])), `${X} axis ${i}: ${got[i] / got[3]} vs ${want[i] / want[3]}`);
    // (reversed-Z: the nearer of two surfaces has the greater depth, so a 64-bit max with depth the high word keeps it)
    assert.ok(got[2] / got[3] > 0 && got[2] / got[3] <= 1);
  }
});

test('and in orthographic, where the history keeps the depth itself', () => {
  const o = { halfWidth: 40, halfHeight: 22.5 };
  const prev = cam([0, 50, 0.01], [0, 0, 0], [0, 0], o);
  const cur = cam([1.5, 50, -0.8], [1.5, 0, -0.81], [0.2, 0.4], o);
  const fwd = new Float64Array(16), fwdTo = new Float64Array(16);
  taauForwardSplat(prev.proj, mul(prev.view, inv(cur.view)), cur.proj, fwd, fwdTo);
  for (const X of [[3, 1, -5], [-20, -10, 8], [0, 0, 0]]) {
    const pc = apply(mul(prev.proj, prev.view), [...X, 1]);
    const got = carry(fwd, fwdTo, [pc[0] / pc[3], pc[1] / pc[3]], pc[2] / pc[3], true);
    const want = apply(mul(cur.proj, cur.view), [...X, 1]);
    for (let i = 0; i < 3; i++) assert.ok(Math.abs(got[i] / got[3] - want[i] / want[3]) <= 1e-6, `${X} axis ${i}`);
  }
});

test('a still camera carries every surface onto itself, shifted by this frame\'s jitter alone', () => {
  const prev = cam([10, 3, -4], [0, 0, -30]);
  const cur = cam([10, 3, -4], [0, 0, -30], [0.5, 0.5]);
  const fwd = new Float64Array(16), fwdTo = new Float64Array(16);
  taauForwardSplat(prev.proj, mul(prev.view, inv(cur.view)), cur.proj, fwd, fwdTo);
  const pc = apply(mul(prev.proj, prev.view), [2, 1, -25, 1]);
  const got = carry(fwd, fwdTo, [pc[0] / pc[3], pc[1] / pc[3]], pc[3], false);
  // (half a pixel of jitter: one pixel of NDC is 2/size)
  assert.ok(Math.abs(got[0] / got[3] - (pc[0] / pc[3] + 0.5 * 2 / 1280)) < 1e-9);
  assert.ok(Math.abs(got[1] / got[3] - (pc[1] / pc[3] + 0.5 * 2 / 720)) < 1e-9);
  assert.ok(Math.abs(got[2] / got[3] - pc[2] / pc[3]) < 1e-12);
});

// ---------------------------------------------------------------- the budget
test('the buffer is 8 bytes a render pixel, within 64 MiB and the device\'s binding and buffer sizes', () => {
  const big = { maxStorageBufferBindingSize: 2 ** 31, maxBufferSize: 2 ** 32 };
  assert.equal(TAAU_SPLAT_MAX_BYTES, 64 * 1024 * 1024);
  assert.equal(taauSplatBytes(1920, 1080, big), 1920 * 1080 * 8);
  assert.equal(taauSplatBytes(3840, 2160, big), 3840 * 2160 * 8);
  assert.equal(taauSplatBytes(4096, 2160, big), 0);
  assert.equal(taauSplatBytes(2560, 1440, { maxStorageBufferBindingSize: 16 * 1024 * 1024 }), 0);
  assert.equal(taauSplatBytes(1280, 720, { maxStorageBufferBindingSize: 128 * 1024 * 1024, maxBufferSize: 4 * 1024 * 1024 }), 0);
  assert.equal(taauSplatBytes(1280, 720, null), 1280 * 720 * 8);
  for (const bad of [[0, 720], [1280, 0], [NaN, 10], [-4, 4]]) assert.equal(taauSplatBytes(bad[0], bad[1], big), 0);
});

// ---------------------------------------------------------------- the shaders
const shaders = resolve(import.meta.dirname, '../shaders');
const compile = (f) => compileWgsl(resolve(shaders, f), { root: resolve(shaders, '..'), libs: { weft: shaders } });
const counts = (r, e) => {
  let sb = 0, st = 0;
  for (const n of e.resources) { const b = r.reflect.bindings[n]; if (b?.kind === 'storage') sb++; if (b?.kind === 'storageTexture' || /texture_storage/.test(b?.type ?? '')) st++; }
  return { sb, st };
};
test('taau_splat64.wgsl enables the extension, splats with the atomic and resolves reading plain words', () => {
  const r = compile('taau_splat64.wgsl');
  assert.match(r.code, /^enable atomic_vec2u_min_max;/);
  const b = r.reflect.bindings;
  assert.deepEqual([b.taauSplatW.group, b.taauSplatW.binding, b.taauSplatW.kind, b.taauSplatW.access, b.taauSplatW.elem], [3, 13, 'storage', 'read_write', 'atomic<vec2u>']);
  assert.deepEqual([b.taauSplat.group, b.taauSplat.binding, b.taauSplat.access, b.taauSplat.elem], [3, 12, 'read', 'vec2u']);
  const ent = Object.fromEntries(r.reflect.entries.map((e) => [e.name, e]));
  assert.deepEqual([...ent.splat.resources].sort(), ['T', 'taauHist', 'taauSplatW', 'taauSrc']);
  assert.deepEqual(ent.splat.workgroupSize, [8, 8, 1]);
  const names = ['resolveS', 'resolveSMS', 'resolveSObj', 'resolveSObjMS', 'resolveSR', 'resolveSRMS', 'resolveSObjR', 'resolveSObjRMS'];
  for (const n of names) {
    const e = ent[n];
    assert.ok(e, n);
    assert.ok(e.resources.includes('taauSplat') && !e.resources.includes('taauSplatW'), n);
    // (within the floor: 10 storage buffers, 8 storage textures a stage)
    const c = counts(r, e);
    assert.ok(c.sb <= 10 && c.st <= 8, `${n}: ${c.sb} buffers, ${c.st} storage textures`);
    // (and the same textures as its namesake without the splat)
    const plain = ent[n.replace('resolveS', 'resolve')];
    assert.deepEqual([...e.resources].filter((x) => x !== 'taauSplat').sort(), [...plain.resources].sort(), n);
  }
});

test('the TAAU shaders without the splat stay free of the extension, and Taau\'s uniform keeps its layout', () => {
  for (const f of ['taau.wgsl', 'taaumotion.wgsl', 'taaureactive.wgsl']) {
    const r = compile(f);
    assert.ok(!/enable\s+atomic_vec2u_min_max/.test(r.code) && !/atomic<vec2u>/.test(r.code) && !/taauSplat/.test(r.code), f);
  }
  const T = compile('taau.wgsl').reflect.structs.Taau;
  const at = Object.fromEntries(T.fields.map((f) => [f.name, f.offset]));
  assert.deepEqual([at.toCur, at.toPrev, at.jitter, at.k, at.o, at.m, at.iw], [0, 64, 128, 144, 160, 176, 192]);
  assert.deepEqual([at.fwd, at.fwdTo, at.sp, T.size], [208, 272, 336, 352]);
});

// ---------------------------------------------------------------- a Taau on a stand-in device
function standIn({ atomic64, limits = {} }) {
  const kit = fakeKit();
  const made = [], cleared = [];
  Object.assign(kit.device, {
    createTexture: (d) => ({ ...d, createView: () => ({}), destroy() {} }),
    createBuffer: (d) => { const b = { ...d, destroyed: false, destroy() { this.destroyed = true; } }; made.push(b); return b; },
    limits: { maxStorageBufferBindingSize: 2 ** 31, maxBufferSize: 2 ** 32, ...limits },
  });
  const camera = new Camera();
  Object.assign(kit, {
    caps: { f16: false, atomic64 }, size: { render: [640, 360], canvas: [1280, 720] },
    textures: new Set(), buffers: new Set(), uniformBuffers: new Set(), dirtyUniforms: new Set(),
    texture: Kit.prototype.texture, storage: Kit.prototype.storage, uniforms: Kit.prototype.uniforms, pingpong: Kit.prototype.pingpong,
    compute: Kit.prototype.compute, raw: Kit.prototype.raw, release: Kit.prototype.release,
  });
  kit.mainView = { camera, group0: () => 'g0', get width() { return kit.size.render[0]; }, get height() { return kit.size.render[1]; } };
  // (a frame: the camera made, then the items as kit.run takes them — enabled checked as each comes)
  kit.frame = (taau) => {
    camera.update(kit.mainView.width, kit.mainView.height);
    const ran = [];
    for (const it of taau.items) {
      if (!it) continue;
      const en = it.enabled;
      if (en === false || (typeof en === 'function' && !en())) continue;
      if ('fn' in it && !('encode' in it)) it.fn(); else if (it.label.endsWith('.splat.clear')) it.encode({ clearBuffer: (b, o, n) => cleared.push([b.label, o, n]) });
      ran.push(it.label);
    }
    return ran;
  };
  kit.made = made; kit.cleared = cleared; kit.camera = camera;
  return kit;
}
const mk = (kit, o) => {
  const hdr = kit.texture({ label: 'hdr', format: 'rgba16float', size: 'render' });
  const depth = kit.texture({ label: 'depth', format: 'depth32float', size: 'render' });
  return new Taau(kit, hdr, depth, o);
};

test('without atomic64: the same items as ever, no splat pass, no buffer', () => {
  const kit = standIn({ atomic64: false });
  const t = mk(kit, {});
  assert.equal(t.splat, false);
  assert.deepEqual(t.items.map((i) => i?.label ?? null), ['taau.begin', 'taau.resolve', 'taau.swap', 'taau.sharpen']);
  assert.equal(t.items[1].shader.label.endsWith('taau.wgsl') || /taau(?!_splat)/.test(t.items[1].shader.id), true);
  for (let f = 0; f < 3; f++) kit.frame(t);
  assert.equal(kit.buffers.size, 0);
  assert.equal(t.splatMemory, 0);
  assert.equal(t.u.get('sp')[0], 0);
});

test('with atomic64: the splat runs from the second frame, its buffer cleared, skipped on a cut and let go when off', () => {
  const kit = standIn({ atomic64: true });
  const t = mk(kit, { motion: undefined });
  assert.equal(t.splat, true);
  assert.deepEqual(t.items.map((i) => i?.label ?? null), ['taau.begin', 'taau.splat.clear', 'taau.splat', 'taau.resolve', 'taau.swap', 'taau.sharpen']);
  assert.match(t.items[3].shader.id, /taau_splat64/);
  // (first frame: no last frame to carry)
  assert.ok(!kit.frame(t).includes('taau.splat'));
  assert.equal(t.u.get('sp')[0], 0);
  // (second: the buffer at the render size, cleared, then splatted)
  const ran = kit.frame(t);
  assert.ok(ran.includes('taau.splat') && ran.includes('taau.splat.clear'));
  assert.equal(t.splatMemory, 640 * 360 * 8);
  assert.deepEqual(kit.cleared.at(-1), ['taau.splat', 0, 640 * 360 * 8]);
  assert.equal(t.u.get('sp')[0], 1);
  assert.ok(Array.from(t.u.get('fwdTo')).some((x) => x !== 0));
  // (a cut: not this frame)
  t.cut();
  assert.ok(!kit.frame(t).includes('taau.splat'));
  assert.equal(t.u.get('sp')[0], 0);
  assert.ok(kit.frame(t).includes('taau.splat'));
  // (a smaller render keeps the buffer, clearing only what it uses; a bigger one grows it)
  kit.size.render = [320, 180];
  for (const tex of kit.textures) tex.alloc();
  kit.frame(t);
  assert.equal(t.splatMemory, 640 * 360 * 8);
  assert.deepEqual(kit.cleared.at(-1), ['taau.splat', 0, 320 * 180 * 8]);
  kit.size.render = [800, 450];
  for (const tex of kit.textures) tex.alloc();
  kit.frame(t);
  assert.equal(t.splatMemory, 800 * 450 * 8);
  const live = () => kit.made.filter((b) => b.label === 'taau.splat' && !b.destroyed).length;
  assert.equal(live(), 1);
  // (off: its buffer goes; the resolve still reads the 16-byte stand-in, told not to)
  t.params.forwardSplat = false;
  assert.ok(!kit.frame(t).includes('taau.splat'));
  assert.equal(t.splatMemory, 0);
  assert.equal(live(), 0);
  t.params.forwardSplat = true;
  kit.frame(t);
  assert.equal(live(), 1);
  // (dispose: nothing of it left)
  t.dispose();
  assert.equal(live(), 0);
  assert.equal([...kit.buffers].filter((b) => !b.destroyed).length, 0);
});

test('past its budget the splat sleeps, holding nothing', () => {
  const kit = standIn({ atomic64: true, limits: { maxStorageBufferBindingSize: 1024 * 1024 } });
  const t = mk(kit, {});
  kit.frame(t);
  assert.ok(!kit.frame(t).includes('taau.splat'));
  assert.equal(t.splatMemory, 0);
  assert.equal(t.u.get('sp')[0], 0);
  // (a render that fits wakes it)
  kit.size.render = [320, 180];
  for (const tex of kit.textures) tex.alloc();
  assert.ok(kit.frame(t).includes('taau.splat'));
  assert.equal(t.splatMemory, 320 * 180 * 8);
});

test('the matrices Taau uploads carry a world point from last frame\'s pixels into this frame\'s jittered ones', () => {
  const kit = standIn({ atomic64: true });
  const t = mk(kit, {});
  const c = kit.camera;
  c.near = 0.1;
  const look = (eye, at) => { c.lookAt(eye, at); };
  // (an unjittered twin of the camera, for last frame's history: the resolve stores it unjittered)
  const twin = (eye, at) => { const k = new Camera(); k.near = 0.1; k.lookAt(eye, at); k.update(640, 360); return k; };
  look([0, 2, 5], [0, 1, -10]);
  kit.frame(t);
  const A = [[0, 2, 5], [0, 1, -10]], B = [[0.9, 2.2, 3.9], [0.7, 1.1, -10]];
  look(...A);
  kit.frame(t);
  look(...B);
  // (the jitter this frame draws with is the one the last begin() left on the camera)
  const ran = kit.frame(t);
  assert.ok(ran.includes('taau.splat'));
  const prev = twin(...A);
  const curP = Float64Array.from(c.proj), curV = Float64Array.from(c.view);
  assert.ok(c.jitter[0] !== 0 || c.jitter[1] !== 0);
  const fwd = Float64Array.from(t.u.get('fwd')), fwdTo = Float64Array.from(t.u.get('fwdTo'));
  for (const X of POINTS) {
    const pc = apply(mul(Float64Array.from(prev.proj), Float64Array.from(prev.view)), [...X, 1]);
    const got = carry(fwd, fwdTo, [pc[0] / pc[3], pc[1] / pc[3]], pc[3], false);
    const want = apply(mul(curP, curV), [...X, 1]);
    // (float32 matrices: a few parts in a million, a hundredth of a pixel at 640 wide)
    for (let i = 0; i < 3; i++) assert.ok(Math.abs(got[i] / got[3] - want[i] / want[3]) <= 2e-5 * Math.max(1, Math.abs(want[i] / want[3])), `${X} axis ${i}: ${got[i] / got[3]} vs ${want[i] / want[3]}`);
  }
  const sp = t.u.get('sp');
  assert.deepEqual([sp[0], Math.round(sp[1] * 100) / 100], [1, 0.1]);
});
