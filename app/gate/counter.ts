// Counts what actually reaches the GPU. The WebGPU encoder methods are wrapped once, so the gate sees every pass,
// draw and dispatch a room records (bundled or not) without the room or the engine doing anything for it.

export interface DrawCounts {
  renderPasses: number;
  computePasses: number;
  dispatches: number;
  drawCalls: number;
  /** draws whose counts live in a GPU buffer: they count as draw calls, but their triangles can't be counted here */
  indirectDraws: number;
  triangles: number;
}

export const zeroCounts = (): DrawCounts => ({
  renderPasses: 0, computePasses: 0, dispatches: 0, drawCalls: 0, indirectDraws: 0, triangles: 0,
});

/** Triangles drawn by `vertices` vertices (or indices) of `topology`, `instances` times. */
export function trianglesOf(topology: GPUPrimitiveTopology, vertices: number, instances: number): number {
  if (topology === 'triangle-list') return Math.floor(vertices / 3) * instances;
  if (topology === 'triangle-strip') return Math.max(0, vertices - 2) * instances;
  return 0;
}

/** Adds `b` into `a`. */
export function addCounts(a: DrawCounts, b: DrawCounts) {
  a.renderPasses += b.renderPasses;
  a.computePasses += b.computePasses;
  a.dispatches += b.dispatches;
  a.drawCalls += b.drawCalls;
  a.indirectDraws += b.indirectDraws;
  a.triangles += b.triangles;
}

// (what each pipeline draws, the pipeline each encoder last set, and the draws baked into each render bundle)
const topologyOf = new WeakMap<GPURenderPipeline, GPUPrimitiveTopology>();
const encoderTopology = new WeakMap<object, GPUPrimitiveTopology>();
const bundleCounts = new WeakMap<object, DrawCounts>();
let current: DrawCounts | null = null;
let installed = false;

/** Live GPU buffers and textures made on any device, by anyone (the kit or a room's own raw WebGPU calls). */
export const liveGpu = { buffers: new Set<GPUBuffer>(), textures: new Set<GPUTexture>() };

type Fn = (...args: any[]) => any;
function wrap<T extends object>(proto: T, name: string, make: (original: Fn) => Fn) {
  const original = (proto as Record<string, unknown>)[name];
  if (typeof original !== 'function') return;
  (proto as Record<string, unknown>)[name] = make(original as Fn);
}

/** Wrap the WebGPU methods (once). Call before the device is made. */
export function installCounter() {
  if (installed || typeof GPUDevice === 'undefined') return;
  installed = true;

  const remember = (p: GPURenderPipeline, desc: GPURenderPipelineDescriptor) => {
    topologyOf.set(p, desc.primitive?.topology ?? 'triangle-list');
    return p;
  };
  wrap(GPUDevice.prototype, 'createRenderPipeline', (orig) => function (this: GPUDevice, desc: GPURenderPipelineDescriptor) {
    return remember(orig.call(this, desc), desc);
  });
  wrap(GPUDevice.prototype, 'createRenderPipelineAsync', (orig) => async function (this: GPUDevice, desc: GPURenderPipelineDescriptor) {
    return remember(await orig.call(this, desc), desc);
  });
  wrap(GPUDevice.prototype, 'createBuffer', (orig) => function (this: GPUDevice, desc: GPUBufferDescriptor) {
    const b = orig.call(this, desc) as GPUBuffer;
    liveGpu.buffers.add(b);
    return b;
  });
  wrap(GPUDevice.prototype, 'createTexture', (orig) => function (this: GPUDevice, desc: GPUTextureDescriptor) {
    const t = orig.call(this, desc) as GPUTexture;
    liveGpu.textures.add(t);
    return t;
  });
  wrap(GPUBuffer.prototype, 'destroy', (orig) => function (this: GPUBuffer) {
    liveGpu.buffers.delete(this);
    return orig.call(this);
  });
  wrap(GPUTexture.prototype, 'destroy', (orig) => function (this: GPUTexture) {
    liveGpu.textures.delete(this);
    return orig.call(this);
  });

  wrap(GPUCommandEncoder.prototype, 'beginRenderPass', (orig) => function (this: GPUCommandEncoder, d: GPURenderPassDescriptor) {
    if (current) current.renderPasses++;
    return orig.call(this, d);
  });
  wrap(GPUCommandEncoder.prototype, 'beginComputePass', (orig) => function (this: GPUCommandEncoder, d?: GPUComputePassDescriptor) {
    if (current) current.computePasses++;
    return orig.call(this, d);
  });
  for (const name of ['dispatchWorkgroups', 'dispatchWorkgroupsIndirect']) {
    wrap(GPUComputePassEncoder.prototype, name, (orig) => function (this: GPUComputePassEncoder, ...args: unknown[]) {
      if (current) current.dispatches++;
      return orig.apply(this, args);
    });
  }

  // (a bundle's draws are counted as it's recorded, and charged each time a pass runs it)
  const sink = (encoder: object): DrawCounts | null => {
    if (!(encoder instanceof GPURenderBundleEncoder)) return current;
    let c = bundleCounts.get(encoder);
    if (!c) bundleCounts.set(encoder, (c = zeroCounts()));
    return c;
  };
  for (const proto of [GPURenderPassEncoder.prototype, GPURenderBundleEncoder.prototype]) {
    wrap(proto, 'setPipeline', (orig) => function (this: object, p: GPURenderPipeline) {
      encoderTopology.set(this, topologyOf.get(p) ?? 'triangle-list');
      return orig.call(this, p);
    });
    wrap(proto, 'draw', (orig) => function (this: object, vertexCount: number, instanceCount = 1, ...rest: unknown[]) {
      const c = sink(this);
      if (c) {
        c.drawCalls++;
        c.triangles += trianglesOf(encoderTopology.get(this) ?? 'triangle-list', vertexCount, instanceCount);
      }
      return orig.call(this, vertexCount, instanceCount, ...rest);
    });
    wrap(proto, 'drawIndexed', (orig) => function (this: object, indexCount: number, instanceCount = 1, ...rest: unknown[]) {
      const c = sink(this);
      if (c) {
        c.drawCalls++;
        c.triangles += trianglesOf(encoderTopology.get(this) ?? 'triangle-list', indexCount, instanceCount);
      }
      return orig.call(this, indexCount, instanceCount, ...rest);
    });
    for (const name of ['drawIndirect', 'drawIndexedIndirect']) {
      wrap(proto, name, (orig) => function (this: object, ...args: unknown[]) {
        const c = sink(this);
        if (c) { c.drawCalls++; c.indirectDraws++; }
        return orig.apply(this, args);
      });
    }
  }
  wrap(GPURenderBundleEncoder.prototype, 'finish', (orig) => function (this: GPURenderBundleEncoder, d?: GPURenderBundleDescriptor) {
    const bundle = orig.call(this, d) as GPURenderBundle;
    bundleCounts.set(bundle, bundleCounts.get(this) ?? zeroCounts());
    return bundle;
  });
  wrap(GPURenderPassEncoder.prototype, 'executeBundles', (orig) => function (this: GPURenderPassEncoder, bundles: Iterable<GPURenderBundle>) {
    const list = [...bundles];
    if (current) {
      for (const b of list) {
        const c = bundleCounts.get(b);
        if (!c) continue;
        current.drawCalls += c.drawCalls;
        current.indirectDraws += c.indirectDraws;
        current.triangles += c.triangles;
      }
    }
    return orig.call(this, list);
  });
}

/** Run `fn` and return what it recorded on the GPU. */
export function countDuring(fn: () => void): DrawCounts {
  const counts = zeroCounts();
  const prev = current;
  current = counts;
  try {
    fn();
  } finally {
    current = prev;
  }
  return counts;
}
