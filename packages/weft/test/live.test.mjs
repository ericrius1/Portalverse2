import test from 'node:test';
import assert from 'node:assert/strict';
import { compileLiveWgsl, preprocessLiveWgsl, applyLiveWgsl, WEFT_BUILTIN_SHADERS } from '../dist/src/live.js';

test('WEFT_BUILTIN_SHADERS exposes core weft includes', () => {
  assert.ok(typeof WEFT_BUILTIN_SHADERS['weft/frame'] === 'string');
  assert.ok(typeof WEFT_BUILTIN_SHADERS['weft/fullscreen'] === 'string');
  assert.ok(typeof WEFT_BUILTIN_SHADERS['weft/output'] === 'string');
});

test('preprocessLiveWgsl expands weft/* and custom virtual includes with line map', () => {
  const src = [
    '#include "weft/fullscreen"',
    '#include "custom/palette"',
    'struct Params { gain: f32, }',
    '@group(1) @binding(0) var<uniform> p: Params;',
    '@fragment fn fs(in: FullscreenOut) -> @location(0) vec4f {',
    '  return vec4f(tint(in.uv) * p.gain, 1.0);',
    '}',
  ].join('\n');
  const pre = preprocessLiveWgsl(src, 'live/demo.wgsl', {
    'custom/palette': 'fn tint(uv: vec2f) -> vec3f { return vec3f(uv, 0.5); }',
  });
  assert.ok(pre.code.includes('struct FullscreenOut'));
  assert.ok(pre.code.includes('fn tint(uv: vec2f)'));
  assert.ok(pre.files.includes('live/demo.wgsl'));
  assert.ok(pre.files.includes('weft/fullscreen.wgsl'));
  assert.ok(pre.files.includes('custom/palette'));
});

test('compileLiveWgsl reflects structs, bindings, entries and hot-swaps via defineShader', () => {
  const v1 = [
    '#include "weft/fullscreen"',
    'struct Params { gain: f32, tint: vec3f, }',
    '@group(1) @binding(0) var<uniform> params: Params;',
    '@fragment fn fs(in: FullscreenOut) -> @location(0) vec4f { return vec4f(params.tint * params.gain, 1.0); }',
  ].join('\n');
  const r1 = compileLiveWgsl('live/hot.wgsl', v1);
  assert.equal(r1.ok, true);
  assert.ok(r1.shader);
  assert.equal(r1.shader.version, 1);
  assert.ok(r1.shader.structs.Params);
  assert.equal(r1.shader.bindings.params.kind, 'uniform');
  assert.equal(r1.shader.reflect.entries.some((e) => e.name === 'fs' && e.stage === 'fragment'), true);

  let notified = 0;
  const off = r1.shader.onChange(() => { notified++; });
  const v2 = v1.replace('params.gain', 'params.gain * 0.5');
  const r2 = compileLiveWgsl('live/hot.wgsl', v2);
  off();
  assert.equal(r2.ok, true);
  assert.equal(r2.shader, r1.shader);
  assert.equal(r2.shader.version, 2);
  assert.equal(notified, 1);
});

test('compileLiveWgsl reports missing include and syntax errors cleanly without throwing', () => {
  const missing = compileLiveWgsl('live/missing.wgsl', '#include "nope/missing"\n');
  assert.equal(missing.ok, false);
  assert.match(missing.error, /not found/);

  const broken = compileLiveWgsl('live/broken.wgsl', 'struct Broken { x: ');
  assert.equal(broken.ok, false);
  assert.ok(broken.diagnostics.length > 0);
});

test('applyLiveWgsl validates on fake GPUDevice before committing', async () => {
  let failMode = false;
  const fakeKit = {
    device: {
      pushErrorScope() {},
      async popErrorScope() { return null; },
      createShaderModule() {
        return {
          async getCompilationInfo() {
            return {
              messages: failMode
                ? [{ type: 'error', message: 'unknown identifier foo', lineNum: 3, linePos: 10 }]
                : [],
            };
          },
        };
      },
    },
  };

  const good = await applyLiveWgsl(
    fakeKit,
    'live/atomic.wgsl',
    '@fragment fn fs() -> @location(0) vec4f { return vec4f(1.0); }',
  );
  assert.equal(good.ok, true);
  assert.equal(good.shader.version, 1);

  failMode = true;
  const bad = await applyLiveWgsl(
    fakeKit,
    'live/atomic.wgsl',
    '@fragment fn fs() -> @location(0) vec4f {\n  let x = foo;\n  return vec4f(x);\n}',
  );
  assert.equal(bad.ok, false);
  assert.match(bad.error, /unknown identifier foo/);
  // Existing live shader stayed at version 1 (uncorrupted!)
  assert.equal(good.shader.version, 1);
});
