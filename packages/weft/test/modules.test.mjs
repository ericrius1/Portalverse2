// kit.module(): shaders whose expanded WGSL is the same, character for character, share one GPUShaderModule (Chrome
// parses and checks each module on its GPU process's main thread); different code, a hot edit or a shader with an
// error get their own; the module goes once its last shader lets it go. Without a GPU: a stand-in device counts the
// createShaderModule calls. Run with `npm test` after `npm run build`.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { register } from 'node:module';

register('./hooks.mjs', import.meta.url);
register('./wgsl-stub.mjs', import.meta.url);
const { Kit } = await import('../dist/src/kit.js');

const made = [];
function fakeKit() {
  made.length = 0;
  const k = Object.create(Kit.prototype);
  Object.assign(k, {
    device: {
      createShaderModule: (d) => { made.push(d.label); return { label: d.label, getCompilationInfo: async () => ({ messages: [] }) }; },
      pushErrorScope() {},
      popErrorScope: async () => null,
    },
    debug: false,
    modules: new Map(),
    modulesByCode: new Map(),
    modulesShared: 0,
    pipelines: [],
    pipelineCache: new Map(),
    warmPipelines: new Map(),
    warmHits: 0,
    warmEvictions: 0,
  });
  return k;
}
const shader = (id, code, extra = {}) => ({ id, code, version: 0, files: [id], ...extra });

test('identical code compiles one module; different code its own', async () => {
  const kit = fakeKit();
  const a = shader('a.wgsl', 'fn main() {}'), b = shader('b.wgsl', 'fn main() {}'), c = shader('c.wgsl', 'fn other() {}');
  assert.equal(kit.hasModule(b), false);
  const ma = await kit.module(a);
  assert.equal(kit.hasModule(b), true, 'b will make no new module');
  const mb = await kit.module(b);
  const mc = await kit.module(c);
  assert.equal(ma, mb);
  assert.notEqual(ma, mc);
  assert.deepEqual(made, ['a.wgsl', 'c.wgsl']);
  assert.equal(kit.moduleNow(b), ma);
  const st = kit.pipelineStats();
  assert.equal(st.modules, 2);
  assert.equal(st.moduleShaders, 3);
  assert.equal(st.modulesShared, 1);
});

test('a hot edit makes a new module; the old goes when its last shader leaves', async () => {
  const kit = fakeKit();
  const a = shader('a.wgsl', 'fn main() {}'), b = shader('b.wgsl', 'fn main() {}');
  await kit.module(a); await kit.module(b);
  a.code = 'fn main() { let x = 1; }'; a.version++;
  await kit.module(a);
  assert.deepEqual(made, ['a.wgsl', 'a.wgsl']);
  assert.equal(kit.pipelineStats().modules, 2, 'b still holds the old code');
  kit.releaseModuleIfUnused(b);
  assert.equal(kit.pipelineStats().modules, 1);
  const b2 = shader('b2.wgsl', 'fn main() {}');
  await kit.module(b2);
  assert.equal(made.length, 3, 'released code compiles again');
});

test('a shader with an error is never shared and still rejects', async () => {
  const kit = fakeKit();
  const bad = shader('bad.wgsl', 'fn main() {}', { error: 'bad.wgsl:1 unknown thing' });
  const good = shader('good.wgsl', 'fn main() {}');
  await assert.rejects(kit.module(bad), /unknown thing/);
  assert.equal(kit.hasModule(good), false);
  await kit.module(good);
  assert.deepEqual(made, ['good.wgsl']);
});

test('debug: a failing module rejects for every shader sharing it, reported once', async () => {
  const kit = fakeKit();
  kit.debug = true;
  const reported = [];
  kit.report = (kind, label) => reported.push(label);
  kit.clearError = () => {};
  kit.device.createShaderModule = (d) => {
    made.push(d.label);
    return { getCompilationInfo: async () => ({ messages: [{ type: 'error', lineNum: 1, linePos: 1, message: 'nope' }] }) };
  };
  const a = shader('a.wgsl', 'fn main() {}', { runs: [] }), b = shader('b.wgsl', 'fn main() {}', { runs: [] });
  await assert.rejects(kit.module(a), /failed to compile/);
  await assert.rejects(kit.module(b), /failed to compile/);
  assert.deepEqual(made, ['a.wgsl']);
  assert.deepEqual(reported, ['a.wgsl']);
});
