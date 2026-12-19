// The profiler's smoothed times (profiler.ts ms) hold only passes still running: one that ran while loading, or was
// switched off, leaves after `stale` frames read back unseen, and comes back fresh; and timestamps whose frames last far
// longer than the time between frames (an iPhone's) aren't trusted. Without a GPU: a stand-in device
// hands back a millisecond a pass. Run with `npm test` after `npm run build`.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { register } from 'node:module';

register('./hooks.mjs', import.meta.url);
const { Profiler } = await import('../dist/src/profiler.js');

const tick = () => new Promise((r) => setImmediate(r));

function fakeKit(gap = 2) {
  // (pass p began at p * gap ms and ended 1 ms later)
  const stamps = new BigUint64Array(512).map((_, i) => BigInt((Math.floor(i / 2) * gap + (i % 2)) * 1e6 + 1e6));
  const encoder = () => ({ resolveQuerySet() {}, copyBufferToBuffer() {}, finish: () => ({}) });
  const buffer = () => ({ mapAsync: async () => {}, getMappedRange: () => stamps.buffer.slice(0), unmap() {} });
  return {
    features: new Set(['timestamp-query']),
    overlay: { open: true },
    device: { createQuerySet: () => ({}), createBuffer: buffer, createCommandEncoder: encoder },
    queue: { submit() {} },
  };
}

async function frame(p, labels) {
  p.beginFrame();
  for (const l of labels) p.writes(l);
  p.resolve([]);
  p.endFrame();
  await tick();
}

test('a pass unseen for `stale` frames leaves the smoothed times', async () => {
  const p = new Profiler(fakeKit());
  p.stale = 5;
  await frame(p, ['load.bake', 'scene']);
  assert.deepEqual([...p.ms.keys()].sort(), ['load.bake', 'scene']);
  assert.ok(Math.abs(p.ms.get('scene') - 1) < 1e-9);
  for (let i = 0; i < 5; i++) await frame(p, ['scene']);
  assert.ok(p.ms.has('load.bake'), 'kept through `stale` frames');
  await frame(p, ['scene']);
  assert.deepEqual([...p.ms.keys()], ['scene']);
  // (back again: smoothed from its new times, not the old)
  await frame(p, ['scene', 'load.bake']);
  assert.ok(p.ms.has('load.bake'));
});

test('passes past the 256 a frame has room for run untimed: counted for the frame, said once', async () => {
  const kit = fakeKit(0.5), p = new Profiler(kit);
  const warned = [];
  kit.warnOnce = (key, message) => { if (!warned.some((w) => w[0] === key)) warned.push([key, message]); };
  const labels = Array.from({ length: 259 }, (_, i) => `pass${i}`);
  p.beginFrame();
  const got = labels.map((l) => p.writes(l));
  assert.equal(got.filter(Boolean).length, 256);
  assert.deepEqual(got.slice(256), [undefined, undefined, undefined]);
  assert.equal(got[255].endOfPassWriteIndex, 511);
  assert.equal(p.dropped, 3);
  assert.equal(warned.length, 1);
  assert.match(warned[0][1], /more than 256 timed passes.*'pass256' the first/);
  p.resolve([]);
  p.endFrame();
  await tick();
  assert.equal(p.lastMs.size, 256);
  assert.ok(!p.lastMs.has('pass256'));
  assert.equal(p.writes('between.frames'), undefined);
  assert.equal(p.dropped, 3);
  // (a frame within its room: none dropped, nothing more said)
  await frame(p, ['a', 'b']);
  assert.equal(p.dropped, 0);
  await frame(p, labels);
  assert.equal(p.dropped, 3);
  assert.equal(warned.length, 1);
  // (while it isn't timing, nothing is dropped)
  kit.overlay.open = false;
  await frame(p, labels);
  assert.equal(p.dropped, 0);
});

test('timing again after a while off starts afresh', async () => {
  const kit = fakeKit(), p = new Profiler(kit);
  await frame(p, ['a', 'b']);
  kit.overlay.open = false;
  await frame(p, []);
  assert.ok(p.ms.has('a'));
  kit.overlay.open = true;
  await frame(p, ['a']);
  assert.deepEqual([...p.ms.keys()], ['a']);
});

test('timestamps that add up stay trusted', async () => {
  const p = new Profiler(fakeKit());
  for (let i = 0; i < 40; i++) await frame(p, ['shadow', 'scene', 'post']);
  assert.equal(p.trusted, true);
  assert.ok(Math.abs(p.lastFrameMs - 5) < 1e-9, `a frame of 5 ms (${p.lastFrameMs})`);
  assert.ok(Math.abs(p.lastPassSumMs - 3) < 1e-9, `sum of 3 passes = 3 ms (${p.lastPassSumMs})`);
  assert.ok(Math.abs(p.passSumMs - 3) < 1e-6, `smoothed pass sum = 3 ms (${p.passSumMs})`);
});

test('frames far longer than the time between them: the timestamps not trusted', async () => {
  // (each pass a plausible millisecond, but seconds apart: frames of 10 s, read back a moment apart)
  const p = new Profiler(fakeKit(5000));
  // A device can return good timestamps at first, then begin mixing batches.
  for (let i = 0; i < 60; i++) await frame(p, ['scene']);
  for (let i = 0; i < 19; i++) await frame(p, ['shadow', 'scene', 'post']);
  assert.equal(p.trusted, true, 'not judged on a few frames');
  assert.equal(p.serial, 60);
  assert.equal(p.rejected, 19);
  assert.equal(p.lastFrameMs, 1);
  for (let i = 0; i < 5; i++) await frame(p, ['shadow', 'scene', 'post']);
  assert.equal(p.trusted, false);
});

test('portable device without timestamps never allocates a query set', async () => {
  const kit = fakeKit();
  kit.features.clear();
  kit.device.createQuerySet = () => assert.fail('timestamp-query unavailable');
  const p = new Profiler(kit);
  p.force = true;
  await frame(p, ['scene']);
  assert.equal(p.available, false);
  assert.equal(p.active, false);
  assert.equal(p.serial, 0);
});
