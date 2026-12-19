// Image and constant textures: decoded off the main thread by
// createImageBitmap, copied straight to the GPU, mip chains box-filtered on the GPU at once.
//
//   const sky = await loadImageTexture(kit, assets.url('sky/env.webp'), { srgb: true, mips: true });
//   generateMips(kit, myTexture);           // a texture filled by hand, its chain filled now
//
// generateMips is for one-off chains (an image as it arrives). A chain refilled every frame (a render target's)
// belongs in the frame's list: MipChain.
import type { Kit } from './kit';
import type { Texture } from './resources';
import { fetchKept, getAssetCache } from './assets';

/** an image's bytes decoded as they are (no colour-space conversion, alpha not premultiplied) */
export function bitmapOf(blob: Blob): Promise<ImageBitmap> {
  return createImageBitmap(blob, { colorSpaceConversion: 'none', premultiplyAlpha: 'none' });
}
export async function loadBitmap(url: string, init?: RequestInit): Promise<ImageBitmap> {
  const r = await fetchKept(url, init, getAssetCache());
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  return bitmapOf(await r.blob());
}

export interface ImageTextureOptions {
  /** sRGB-encoded colour (an albedo, a sky) rather than data */
  srgb?: boolean;
  /** a full mip chain, filled at once */
  mips?: boolean;
  label?: string;
  /** keep at most this many pixels a side: a mipmapped image bigger than it is kept from its first mip within it (a
   *  phone's memory: the mip it would sample anyway, the rest never on the GPU) */
  max?: number;
  /** Keep a 2D array binding even when a material palette contains a single layer. */
  arrayView?: boolean;
}

/** one texture of the bitmaps (more than one: a 2D array, one a layer; all the first one's size) */
export function textureFromBitmaps(kit: Kit, bitmaps: ImageBitmap[], o: ImageTextureOptions = {}): Texture {
  const w = bitmaps[0].width, h = bitmaps[0].height;
  const label = o.label ?? 'image';
  const format = o.srgb ? 'rgba8unorm-srgb' : 'rgba8unorm';
  const make = (lbl: string, mw: number, mh: number, layers = bitmaps.length, mips: 'full' | number = o.mips ? 'full' : 1) => kit.texture({
    label: lbl, format, size: [mw, mh, layers],
    mips, view: layers > 1 || (o.arrayView && lbl === label) ? '2d-array' : undefined,
  });
  let k = 0;
  const cap = o.max ?? Infinity;
  while (o.mips && Math.max(w, h) >> k > cap) k++;
  if (!k) {
    const t = make(label, w, h);
    bitmaps.forEach((b, i) => kit.queue.copyExternalImageToTexture({ source: b }, { texture: t.gpu, origin: [0, 0, i] }, [w, h, 1]));
    if (o.mips) generateMips(kit, t);
    return t;
  }
  // (downsample one layer at a time through a single-layer scratch texture so an N-layer array never spikes N*full-res
  // VRAM on a phone, and release the scratch through kit.release() so proxied kits remove it from tracking too)
  const fw = Math.max(1, w >> k), fh = Math.max(1, h >> k);
  const fit = make(label, fw, fh);
  const scratch = make(`${label}.fit`, w, h, 1, k + 1);
  try {
    for (let i = 0; i < bitmaps.length; i++) {
      kit.queue.copyExternalImageToTexture({ source: bitmaps[i] }, { texture: scratch.gpu }, [w, h, 1]);
      // (the scratch's chain and the copy out of it in one encoder: one submit a layer, not two)
      const enc = kit.device.createCommandEncoder({ label: `${label}.fit.${i}` });
      encodeMips(kit, enc, scratch);
      enc.copyTextureToTexture({ texture: scratch.gpu, mipLevel: k }, { texture: fit.gpu, origin: [0, 0, i] }, [fw, fh, 1]);
      // (the last layer's encoder fills the fitted texture's own chain too)
      if (i === bitmaps.length - 1) encodeMips(kit, enc, fit);
      kit.queue.submit([enc.finish()]);
    }
  } finally {
    kit.release(scratch);
  }
  return fit;
}

/** an image as a texture (`label` defaults to its URL) */
export async function loadImageTexture(kit: Kit, url: string, o: ImageTextureOptions = {}, init?: RequestInit) {
  const mip = o.mips ? warmMips(kit, [o.srgb ? 'rgba8unorm-srgb' : 'rgba8unorm']) : null;
  const bm = await loadBitmap(url, init);
  try {
    if (mip) await mip;
    return textureFromBitmaps(kit, [bm], { label: url, ...o });
  } finally {
    bm.close();
  }
}
/** images as one 2D array texture, a layer each */
export async function loadImageArray(kit: Kit, urls: string[], o: ImageTextureOptions = {}, init?: RequestInit) {
  const mip = o.mips ? warmMips(kit, [o.srgb ? 'rgba8unorm-srgb' : 'rgba8unorm']) : null;
  // On failure close completed layers as well as decodes that finish after cancellation.
  const bms: ImageBitmap[] = [];
  let closed = false;
  try {
    await Promise.all(urls.map(async (url, i) => {
      const bm = await loadBitmap(url, init);
      if (closed) bm.close();
      else bms[i] = bm;
    }));
    if (mip) await mip;
    init?.signal?.throwIfAborted();
    return textureFromBitmaps(kit, bms, o);
  } finally {
    closed = true;
    for (const b of bms) b?.close();
  }
}

// (a tiny pipeline made synchronously the first time a format's asked for: the kit's own compile asynchronously, so a
// one-off run right after making one would draw nothing. The common formats are compiled in the background the first
// time any is, so a later first use of another — a texture arriving as you come somewhere — doesn't wait for its
// compile, tens of ms with the page held)
const pipeSets = new WeakMap<GPUDevice, Map<string, GPURenderPipeline>>();
const modules = new WeakMap<GPUDevice, GPUShaderModule>();
const warmed = new WeakMap<GPUDevice, Map<string, Promise<void>>>();
const pipesOf = (dev: GPUDevice) => { let m = pipeSets.get(dev); if (!m) pipeSets.set(dev, (m = new Map())); return m; };
const MIP_FORMATS: GPUTextureFormat[] = ['rgba8unorm', 'rgba8unorm-srgb', 'rgba16float', 'bgra8unorm', 'r8unorm', 'rg8unorm'];
function mipDesc(dev: GPUDevice, format: GPUTextureFormat): GPURenderPipelineDescriptor {
  let module = modules.get(dev);
  if (!module) {
    module = dev.createShaderModule({
      label: 'weft.mips',
      code: `@group(0) @binding(0) var src: texture_2d<f32>; @group(0) @binding(1) var smp: sampler;
      struct O { @builtin(position) p: vec4f, @location(0) uv: vec2f }
      @vertex fn vs(@builtin(vertex_index) i: u32) -> O { let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u)); var o: O; o.p = vec4f(p * 2.0 - 1.0, 0.0, 1.0); o.uv = vec2f(p.x, 1.0 - p.y); return o; }
      @fragment fn fs(i: O) -> @location(0) vec4f { return textureSampleLevel(src, smp, i.uv, 0.0); }`,
    });
    modules.set(dev, module);
  }
  return {
    label: `weft.mips.${format}`, layout: 'auto', vertex: { module, entryPoint: 'vs' }, fragment: { module, entryPoint: 'fs', targets: [{ format }] },
    primitive: { topology: 'triangle-list' },
  };
}
/** compile the mip pipelines asynchronously for `formats` (defaults to common formats); each format warmed at most once per device */
export function warmMips(kit: Kit, formats: readonly GPUTextureFormat[] = MIP_FORMATS): Promise<void> {
  const dev = kit.device, pipes = pipesOf(dev);
  let seen = warmed.get(dev);
  if (!seen) warmed.set(dev, (seen = new Map()));
  const wait: Promise<void>[] = [];
  for (const f of formats) {
    if (pipes.has(f)) continue;
    let p = seen.get(f);
    if (!p) {
      p = dev.createRenderPipelineAsync(mipDesc(dev, f)).then((pipe) => { if (!pipes.has(f)) pipes.set(f, pipe); }, () => {});
      seen.set(f, p);
    }
    wait.push(p);
  }
  return wait.length ? Promise.all(wait).then(() => {}) : Promise.resolve();
}
function encodeMips(kit: Kit, enc: GPUCommandEncoder, t: Texture, layer?: number) {
  const dev = kit.device, pipes = pipesOf(dev);
  let pipe = pipes.get(t.format);
  if (!pipe) pipes.set(t.format, pipe = dev.createRenderPipeline(mipDesc(dev, t.format)));
  const l0 = layer !== undefined ? Math.max(0, Math.min(t.layers - 1, layer)) : 0;
  const l1 = layer !== undefined ? l0 + 1 : t.layers;
  for (let l = l0; l < l1; l++) {
    for (let m = 1; m < t.mips; m++) {
      const src = t.gpu.createView({ dimension: '2d', baseMipLevel: m - 1, mipLevelCount: 1, baseArrayLayer: l, arrayLayerCount: 1 });
      const dst = t.gpu.createView({ dimension: '2d', baseMipLevel: m, mipLevelCount: 1, baseArrayLayer: l, arrayLayerCount: 1 });
      const bg = dev.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: [{ binding: 0, resource: src }, { binding: 1, resource: kit.samplers.linear }] });
      const pass = enc.beginRenderPass({ colorAttachments: [{ view: dst, loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 0] }] });
      pass.setPipeline(pipe);
      pass.setBindGroup(0, bg);
      pass.draw(3);
      pass.end();
    }
  }
}

/** fill every mip from the one above, box-filtered, now (render passes: the format must be renderable).
 *  `layer`: regenerate only one array slice (for 2d-array textures updated one layer at a time); omitted: every layer */
export function generateMips(kit: Kit, t: Texture, layer?: number) {
  const enc = kit.device.createCommandEncoder({ label: `${t.label}.mips` });
  encodeMips(kit, enc, t, layer);
  kit.queue.submit([enc.finish()]);
}

/** fill mip chains for several textures/layers in a single command encoder and one `queue.submit()`. */
export function generateMipsBatch(kit: Kit, items: readonly { tex: Texture; layer?: number }[]) {
  if (!items.length) return;
  const enc = kit.device.createCommandEncoder({ label: 'weft.mips.batch' });
  for (let i = 0; i < items.length; i++) encodeMips(kit, enc, items[i].tex, items[i].layer);
  kit.queue.submit([enc.finish()]);
}

/** a small constant texture (layers > 1: a 2D array) */
export function solidTexture(kit: Kit, rgba: [number, number, number, number], layers = 1, label = 'solid'): Texture {
  const t = kit.texture({ label, format: 'rgba8unorm', size: [4, 4, layers], view: layers > 1 ? '2d-array' : undefined });
  const px = new Uint8Array(4 * 4 * 4);
  for (let i = 0; i < 16; i++) px.set(rgba, i * 4);
  for (let l = 0; l < layers; l++) t.write(px, { layer: l });
  return t;
}
