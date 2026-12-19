// GPU resources with identities and versions. A bind group remembers the (uid, version) of everything it holds, so a
// resize, a buffer that grew, or a ping-pong swap just produces a different identity and a fresh (or cached) bind
// group: nothing ever binds a destroyed texture. Every reallocation also bumps kit.resourceGen, which tells the binder
// when bind groups of direct resources need checking at all. destroy() frees a resource for good: it leaves the kit's
// sets, so a resize doesn't bring it back and the memory tally (kit.memory) drops it.
import type { Kit } from './kit';
import type { StructDef } from './shader';
import { StructView, type DeepPartial } from './struct';
import { BUF, TEX, MAP } from './gpuconst';
import { separateCoplanar, type CoplanarOptions, type CoplanarStats } from './coplanar';

let UID = 1;
const nextUid = () => UID++;
const rawIds = new WeakMap<object, number>();
/** a stable id for raw GPU objects handed to the kit */
export const rawUid = (o: object) => { let id = rawIds.get(o); if (!id) rawIds.set(o, (id = UID++)); return id; };

export interface Resource { readonly uid: number; version: number; label: string }

/** a value resolved at bind / encode time (ping-pong sides, views of a mip, …) */
export class Ref<T = unknown> {
  constructor(readonly get: () => T, readonly label = 'ref') {}
}
export const deref = (v: unknown): unknown => { while (v instanceof Ref) v = v.get(); return v; };

// ---------------------------------------------------------------- buffers
export type BufferUse = 'storage' | 'uniform' | 'vertex' | 'index' | 'indirect' | 'copy-src' | 'copy-dst' | 'map-read' | 'query';
const BU: Record<BufferUse, number> = {
  storage: BUF.STORAGE, uniform: BUF.UNIFORM, vertex: BUF.VERTEX, index: BUF.INDEX,
  indirect: BUF.INDIRECT, 'copy-src': BUF.COPY_SRC, 'copy-dst': BUF.COPY_DST,
  'map-read': BUF.MAP_READ, query: BUF.QUERY_RESOLVE,
};
const bufferUsage = (u: BufferUse[]) => u.reduce((a, x) => a | BU[x], 0);

/** a uniform buffer laid out from a WGSL struct; dirty values upload once at the start of the next kit.run().
 *  `set()` marks dirty only when at least one 32-bit word changed bit-wise; direct writes to `view.f32`/`u32`/`i32`
 *  (or direct GPU writes into `gpu`) must set `dirty = true` to schedule an upload. */
export class UniformBuffer<T = Record<string, unknown>> implements Resource {
  readonly uid = nextUid();
  private v = 1;
  gpu: GPUBuffer;
  view: StructView<T>;
  private _dirty = true;
  destroyed = false;
  private layoutVersion: number;
  constructor(private kit: Kit, readonly def: StructDef<T>, public label: string) {
    this.view = new StructView(def);
    this.layoutVersion = def.version;
    this.gpu = kit.device.createBuffer({ label, size: this.view.data.byteLength, usage: BUF.UNIFORM | BUF.COPY_DST });
    kit.dirtyUniforms?.add(this as UniformBuffer<any>);
  }
  /** bumped when its GPU buffer is replaced (and kit.resourceGen with it, so bind groups are checked again) */
  get version() { return this.v; }
  set version(n: number) { this.v = n; this.kit.resourceGen++; }
  get dirty() { return this._dirty; }
  set dirty(v: boolean) {
    if (v && this.destroyed) return;
    if (v === this._dirty) return;
    this._dirty = v;
    if (v) this.kit.dirtyUniforms?.add(this as UniformBuffer<any>);
    else this.kit.dirtyUniforms?.delete(this as UniformBuffer<any>);
  }
  /** write fields into the CPU view and mark dirty only if any 32-bit word changed; direct `view` writes need `dirty = true` */
  set(values: DeepPartial<T>) {
    if (this.destroyed) return this;
    if (this.def.version !== this.layoutVersion) this.relayout();
    if (this.view.setChanged(values)) this.dirty = true;
    return this;
  }
  get(field: keyof T & string) { return this.view.get(field); }
  /** check if a hot shader edit changed this struct's layout */
  checkLayout() {
    if (!this.destroyed && this.def.version !== this.layoutVersion) this.relayout();
  }
  /** upload now if dirty (kit.run does this for every dirty uniform buffer) */
  upload() {
    if (this.destroyed) { this.kit.dirtyUniforms?.delete(this as UniformBuffer<any>); return; }
    if (this.def.version !== this.layoutVersion) this.relayout();
    if (!this._dirty) return;
    this.kit.queue.writeBuffer(this.gpu, 0, this.view.data);
    this._dirty = false;
    this.kit.dirtyUniforms?.delete(this as UniformBuffer<any>);
  }
  // a hot edit changed the struct: re-lay out, carrying every field that still exists over by name
  private relayout() {
    const old = this.view.toObject();
    this.view = new StructView(this.def);
    const keep: Record<string, unknown> = {};
    for (const f of this.def.fields) if (f.name in old) keep[f.name] = old[f.name];
    try { this.view.set(keep as DeepPartial<T>); } catch { /* a field changed type: leave it zero */ }
    this.layoutVersion = this.def.version;
    if (this.gpu.size < this.view.data.byteLength) {
      this.gpu.destroy();
      this.gpu = this.kit.device.createBuffer({ label: this.label, size: this.view.data.byteLength, usage: BUF.UNIFORM | BUF.COPY_DST });
      this.version++;
    }
    this.dirty = true;
  }
  /** free it for good (it's no longer uploaded) */
  destroy() {
    this.gpu.destroy();
    this.destroyed = true;
    this._dirty = false;
    this.kit.uniformBuffers.delete(this as UniformBuffer<any>);
    this.kit.dirtyUniforms?.delete(this as UniformBuffer<any>);
  }
}

export interface StorageGeometryOptions extends CoplanarOptions {
  /** optional triangle index buffer when separating indexed vertex data stored in this buffer */
  indices?: Uint32Array | Uint16Array | readonly number[];
  /** set false to skip automatic coplanar separation on upload (default true) */
  separateCoplanar?: boolean;
  /** copy `data` before separating so the caller's TypedArray is not modified in place (default false) */
  copy?: boolean;
}

export interface StorageOptions {
  label?: string;
  /** size in bytes; or count × (struct size | stride | 4) */
  size?: number;
  count?: number;
  struct?: StructDef<unknown>;
  stride?: number;
  usage?: BufferUse[];
  data?: ArrayBufferView | ArrayBuffer;
  /** when uploading triangle vertex data (Float32Array/Float64Array/ArrayBuffer), automatically runs
   *  `separateCoplanar()` before uploading so custom mesh builders never z-fight internally */
  geometry?: StorageGeometryOptions;
}

export class StorageBuffer implements Resource {
  readonly uid = nextUid();
  private v = 1;
  gpu!: GPUBuffer;
  size = 0;
  count: number;
  stride: number;
  label: string;
  readonly usage: number;
  /** true when this buffer's vertex data was processed by `separateCoplanar()` on creation */
  coplanarSeparated = false;
  /** stats from the automatic `geometry` coplanar separation pass, if run */
  coplanarStats?: CoplanarStats;
  /** freed for good (destroy) */
  destroyed = false;
  private cutSaid = 0;
  constructor(private kit: Kit, o: StorageOptions) {
    this.label = o.label ?? 'storage';
    this.stride = o.stride ?? (o.struct ? Math.ceil(o.struct.size / o.struct.align) * o.struct.align : 4);
    let uploadData = o.data;
    if (uploadData && o.geometry && o.geometry.separateCoplanar !== false) {
      const g = o.geometry;
      let floats: Float32Array | Float64Array | null = null;
      if (uploadData instanceof Float32Array) {
        floats = g.copy ? new Float32Array(uploadData) : uploadData;
        uploadData = floats;
      } else if (uploadData instanceof Float64Array) {
        floats = g.copy ? new Float64Array(uploadData) : uploadData;
        uploadData = floats;
      } else if (uploadData instanceof ArrayBuffer && (uploadData.byteLength & 3) === 0) {
        const buf = g.copy ? uploadData.slice(0) : uploadData;
        floats = new Float32Array(buf);
        uploadData = floats;
      }
      if (floats) {
        const stride = g.stride ?? (o.stride && (o.stride & 3) === 0 ? o.stride >>> 2 : 3);
        this.coplanarStats = separateCoplanar(floats, g.indices, { ...g, stride });
        this.coplanarSeparated = true;
      }
    }
    const dataBytes = uploadData ? uploadData.byteLength : 0;
    this.count = o.count ?? (o.size ? Math.floor(o.size / this.stride) : Math.floor(dataBytes / this.stride));
    const size = o.size ?? Math.max(this.count * this.stride, dataBytes);
    this.usage = bufferUsage(o.usage ?? ['storage', 'copy-dst', 'copy-src']) | BUF.COPY_DST;
    this.alloc(size);
    if (uploadData) this.write(uploadData);
  }
  /** bumped when its GPU buffer is replaced (and kit.resourceGen with it, so bind groups are checked again) */
  get version() { return this.v; }
  set version(n: number) { this.v = n; this.kit.resourceGen++; }
  private alloc(size: number) {
    this.size = Math.max(16, Math.ceil(size / 16) * 16);
    this.gpu = this.kit.device.createBuffer({ label: this.label, size: this.size, usage: this.usage });
  }
  /** upload `data` at `byteOffset`: what fits, in whole 4-byte words (the GPU takes no less). Data past the buffer's
   *  end, or a last 1-3 bytes short of a word, is left out: said once per buffer (grow it first with ensure(), pad
   *  the data to a multiple of 4) */
  write(data: ArrayBufferView | ArrayBuffer, byteOffset = 0) {
    const isView = ArrayBuffer.isView(data);
    const len = data.byteLength;
    const room = this.size - byteOffset, n = Math.min(len, room) & ~3;
    if (n !== len) {
      // (said once a buffer and a kind: a flag here first, so a write that's cut every frame makes no string)
      const past = len > room, bit = past ? 1 : 2;
      if (!(this.cutSaid & bit)) {
        this.cutSaid |= bit;
        if (past) this.kit.warnOnce(`write-past:${this.label}`, `${this.label}: a write of ${len} bytes at ${byteOffset} runs past its ${this.size} bytes: only ${Math.max(0, n)} written (ensure() it first)`);
        else this.kit.warnOnce(`write-odd:${this.label}`, `${this.label}: a write of ${len} bytes isn't a multiple of 4: its last ${len - n} left out (pad the data)`);
      }
    }
    if (n > 0) {
      if (isView) this.kit.queue.writeBuffer(this.gpu, byteOffset, data.buffer, data.byteOffset, n);
      else this.kit.queue.writeBuffer(this.gpu, byteOffset, data, 0, n);
    }
    return this;
  }
  /** grow (contents are not kept); bind groups follow automatically */
  ensure(bytes: number) {
    if (this.destroyed) {
      // (freed for good, then asked for again: made anew — and counted again by the kit, which the buffer it made
      // before this was not — but an app that frees a buffer shouldn't still be using it)
      this.kit.warnOnce(`ensure-freed:${this.label}`, `${this.label}: ensure() after destroy(): made again, ${Math.max(bytes, this.size)} bytes`);
      this.destroyed = false;
      this.alloc(Math.max(bytes, this.size));
      this.count = Math.floor(this.size / this.stride);
      this.kit.buffers.add(this);
      this.version++;
      return true;
    }
    if (bytes <= this.size) return false;
    this.gpu.destroy();
    this.alloc(Math.max(bytes, this.size * 2));
    this.count = Math.floor(this.size / this.stride);
    this.version++;
    return true;
  }
  private readStaging: { buf: GPUBuffer; size: number; busy: boolean } | null = null;
  /** copy the contents back to the CPU */
  async read(byteOffset = 0, byteLength = this.size - byteOffset): Promise<ArrayBuffer> {
    const d = this.kit.device;
    const aligned = Math.ceil(byteLength / 4) * 4;
    const poolable = aligned > 0 && aligned <= 4096 && (!this.readStaging || !this.readStaging.busy);
    let staging: GPUBuffer;
    if (poolable) {
      if (!this.readStaging || this.readStaging.size < aligned) {
        this.readStaging?.buf.destroy();
        this.readStaging = { buf: d.createBuffer({ size: aligned, usage: BUF.MAP_READ | BUF.COPY_DST }), size: aligned, busy: false };
      }
      this.readStaging.busy = true;
      staging = this.readStaging.buf;
    } else {
      staging = d.createBuffer({ size: Math.max(4, aligned), usage: BUF.MAP_READ | BUF.COPY_DST });
    }
    const enc = d.createCommandEncoder();
    enc.copyBufferToBuffer(this.gpu, byteOffset, staging, 0, aligned);
    this.kit.queue.submit([enc.finish()]);
    try {
      await staging.mapAsync(MAP.READ, 0, aligned);
      const out = staging.getMappedRange(0, aligned).slice(0, byteLength);
      if (poolable) staging.unmap();
      else staging.destroy();
      return out;
    } catch (err) {
      if (poolable) {
        this.readStaging = null;
        staging.destroy();
      } else {
        staging.destroy();
      }
      throw err;
    } finally {
      if (poolable && this.readStaging?.buf === staging) this.readStaging.busy = false;
    }
  }
  /** free it for good */
  destroy() {
    this.readStaging?.buf.destroy();
    this.readStaging = null;
    this.gpu.destroy();
    this.destroyed = true;
    this.kit.buffers.delete(this);
  }
}

// ---------------------------------------------------------------- textures
export type TexUse = 'sample' | 'storage' | 'render' | 'copy-src' | 'copy-dst';
const TU: Record<TexUse, number> = {
  sample: TEX.TEXTURE_BINDING, storage: TEX.STORAGE_BINDING, render: TEX.RENDER_ATTACHMENT,
  'copy-src': TEX.COPY_SRC, 'copy-dst': TEX.COPY_DST,
};
export const isDepthFormat = (f: string) => f.startsWith('depth') || f.startsWith('stencil');
const notRenderable = (f: string) => /snorm|rgb9e5|^bc|^etc2|^eac|^astc/.test(f);

export interface TextureDesc {
  label?: string;
  format: GPUTextureFormat;
  /** pixels, or relative to the kit's render size ('render') / the canvas ('canvas') times `scale` */
  size: [number, number] | [number, number, number] | 'render' | 'canvas';
  scale?: number;
  dimension?: GPUTextureDimension;
  /** mip levels; 'full' = down to 1×1 */
  mips?: number | 'full';
  samples?: number;
  usage?: TexUse[];
  /** view dimension for the default view ('cube' for a 6-layer cubemap) */
  view?: GPUTextureViewDimension;
}

export class Texture implements Resource {
  readonly uid = nextUid();
  private v = 0;
  gpu!: GPUTexture;
  width = 0; height = 0; layers = 1; mips = 1; samples = 1;
  label: string;
  readonly format: GPUTextureFormat;
  readonly usage: number;
  /** freed for good (destroy): a resize no longer reallocates it */
  destroyed = false;
  /** internal: base viewport maxDepth written by the last RenderPass clearing this depth texture (passes.ts) */
  _baseMaxDepth = 1;
  private views = new Map<string, GPUTextureView>();
  private readonly blk: { bw: number; bh: number; bytes: number };
  constructor(private kit: Kit, readonly desc: TextureDesc) {
    this.label = desc.label ?? 'texture';
    this.format = desc.format;
    this.blk = compressedBlock(desc.format);
    const depth = isDepthFormat(desc.format);
    const def: TexUse[] = depth ? ['sample', 'render'] : notRenderable(desc.format) ? ['sample', 'copy-dst', 'copy-src'] : ['sample', 'render', 'copy-dst', 'copy-src'];
    this.usage = (desc.usage ?? def).reduce((a, x) => a | TU[x], 0);
    this.samples = desc.samples ?? 1;
    if (this.samples > 1) this.usage &= ~(TEX.STORAGE_BINDING | TEX.COPY_DST | TEX.COPY_SRC);
    this.alloc();
  }
  /** bumped whenever its GPU texture is replaced (and kit.resourceGen with it, so bind groups are checked again) */
  get version() { return this.v; }
  set version(n: number) { this.v = n; this.kit.resourceGen++; }
  get relative() { return typeof this.desc.size === 'string'; }
  /** size this texture wants right now */
  wanted(): [number, number, number] {
    const s = this.desc.size;
    if (typeof s === 'string') {
      const base = s === 'render' ? this.kit.size.render : this.kit.size.canvas;
      const k = this.desc.scale ?? 1;
      return [Math.max(1, Math.round(base[0] * k)), Math.max(1, Math.round(base[1] * k)), 1];
    }
    return [s[0], s[1], s[2] ?? 1];
  }
  /** (re)allocate if the wanted size changed; returns true when it did */
  alloc(): boolean {
    if (this.destroyed) return false;
    let [w, h, l] = this.wanted();
    const m = this.desc.mips;
    const dim = this.desc.dimension ?? '2d';
    // (a size relative to the canvas starts at 1×1, before the canvas is measured — or is that small in a tiny
    // window — and a mip count it can't hold is a validation error: such a texture is made just big enough to hold
    // its levels (its longer side 2^(mips-1)), so every mip view still exists; it's sized for real once the canvas is)
    if (typeof m === 'number' && m > 1 && this.relative && dim === '2d') {
      const least = 1 << (m - 1);
      if (Math.max(w, h) < least) { if (w >= h) w = least; else h = least; }
    }
    if (this.gpu && w === this.width && h === this.height && l === this.layers) return false;
    const first = !this.gpu;
    this.gpu?.destroy();
    this.width = w; this.height = h; this.layers = l;
    this.mips = m === 'full' ? Math.floor(Math.log2(Math.max(w, h, dim === '3d' ? l : 1))) + 1 : (m ?? 1);
    this.gpu = this.kit.device.createTexture({
      label: this.label, format: this.format, size: [w, h, l], dimension: dim, mipLevelCount: this.mips,
      sampleCount: this.samples, usage: this.usage,
    });
    this.views.clear();
    this.attach = null;
    // (a new texture is in no bind group yet: only a reallocation needs them checked)
    if (first) this.v++; else this.version++;
    return true;
  }
  /** a view, cached per descriptor until the texture is reallocated */
  view(d: GPUTextureViewDescriptor = {}): GPUTextureView {
    const key = `${d.dimension ?? ''}|${d.baseMipLevel ?? 0}|${d.mipLevelCount ?? ''}|${d.baseArrayLayer ?? 0}|${d.arrayLayerCount ?? ''}|${d.aspect ?? ''}|${d.format ?? ''}`;
    let v = this.views.get(key);
    if (!v) {
      const dd = { ...d };
      if (!dd.dimension && this.desc.view) dd.dimension = this.desc.view;
      if (!dd.dimension && this.layers > 1 && (this.desc.dimension ?? '2d') === '2d') dd.dimension = '2d-array';
      v = this.gpu.createView({ label: `${this.label}:${key}`, ...dd });
      this.views.set(key, v);
    }
    return v;
  }
  private attach: GPUTextureView | null = null;
  /** its view as a pass's attachment: mip 0 of layer 0, as a 2D view (kept until it's reallocated: a pass asks every
   *  frame) */
  get attachment(): GPUTextureView {
    return (this.attach ??= this.view({ dimension: '2d', baseMipLevel: 0, mipLevelCount: 1, baseArrayLayer: 0, arrayLayerCount: 1 }));
  }
  /** a bindable/attachable view of one mip level (and optionally one layer) */
  mip(level: number, layer?: number) { return new TexView(this, { baseMipLevel: level, mipLevelCount: 1, ...(layer !== undefined ? { baseArrayLayer: layer, arrayLayerCount: 1, dimension: '2d' as const } : {}) }); }
  layer(i: number) { return new TexView(this, { baseArrayLayer: i, arrayLayerCount: 1, dimension: '2d', baseMipLevel: 0, mipLevelCount: 1 }); }
  /** upload pixels or compressed blocks (rows tightly packed unless bytesPerRow is given) */
  write(data: ArrayBufferView, o: { mip?: number; layer?: number; width?: number; height?: number; bytesPerRow?: number; origin?: [number, number] } = {}) {
    const mip = o.mip ?? 0;
    const w = o.width ?? Math.max(1, this.width >> mip), h = o.height ?? Math.max(1, this.height >> mip);
    const blk = this.blk;
    const blocksX = Math.ceil(w / blk.bw), blocksY = Math.ceil(h / blk.bh);
    const copyW = blocksX * blk.bw, copyH = blocksY * blk.bh;
    this.kit.queue.writeTexture(
      { texture: this.gpu, mipLevel: mip, origin: [o.origin?.[0] ?? 0, o.origin?.[1] ?? 0, o.layer ?? 0] },
      data as GPUAllowSharedBufferSource,
      { bytesPerRow: o.bytesPerRow ?? blocksX * blk.bytes, rowsPerImage: blocksY },
      [copyW, copyH, 1],
    );
    return this;
  }
  /** copy an image in (a canvas, an ImageBitmap, a video frame…): all of it at the origin, or a part of it
   *  (`from`: its x, y; `size`: how much) at `origin`. `premultiply`: alpha multiplied in, as filtering and mips want
   *  for anything with transparent edges (text, sprites); `flipY` turns it upside down. The texture needs 'copy-dst'
   *  and 'render' in its usage (the browser renders the copy). */
  writeImage(source: GPUCopyExternalImageSource, o: { from?: [number, number]; size?: [number, number]; origin?: [number, number]; mip?: number; layer?: number; premultiply?: boolean; flipY?: boolean } = {}) {
    // (a video's own size is its videoWidth, a VideoFrame's its displayWidth: their width is something else or absent)
    const s = source as { width?: number; height?: number; videoWidth?: number; videoHeight?: number; displayWidth?: number; displayHeight?: number };
    const size = o.size ?? [s.videoWidth || s.displayWidth || s.width || 1, s.videoHeight || s.displayHeight || s.height || 1];
    this.kit.queue.copyExternalImageToTexture(
      { source, origin: o.from ?? [0, 0], flipY: o.flipY ?? false },
      { texture: this.gpu, mipLevel: o.mip ?? 0, origin: [o.origin?.[0] ?? 0, o.origin?.[1] ?? 0, o.layer ?? 0], premultipliedAlpha: o.premultiply ?? false },
      [size[0], size[1], 1]);
    return this;
  }
  /** copy one mip level back to the CPU (rows tightly packed) */
  async read(mip = 0, layer = 0): Promise<ArrayBuffer> {
    const w = Math.max(1, this.width >> mip), h = Math.max(1, this.height >> mip);
    const bpp = bytesPerPixel(this.format);
    const bpr = Math.ceil((w * bpp) / 256) * 256;
    const d = this.kit.device;
    // (repeated readbacks reuse staging buffers so two reads can be in flight without reallocating)
    const size = bpr * h;
    const i = this.stagings.findIndex((b) => b.size === size);
    const staging = i >= 0 ? this.stagings.splice(i, 1)[0] : d.createBuffer({ label: `${this.label}.read`, size, usage: BUF.MAP_READ | BUF.COPY_DST });
    const enc = d.createCommandEncoder();
    enc.copyTextureToBuffer({ texture: this.gpu, mipLevel: mip, origin: [0, 0, layer] }, { buffer: staging, bytesPerRow: bpr, rowsPerImage: h }, [w, h, 1]);
    this.kit.queue.submit([enc.finish()]);
    await staging.mapAsync(MAP.READ);
    const src = new Uint8Array(staging.getMappedRange());
    const out = new Uint8Array(w * h * bpp);
    if (bpr === w * bpp) out.set(src.subarray(0, out.length));
    else for (let y = 0; y < h; y++) out.set(src.subarray(y * bpr, y * bpr + w * bpp), y * w * bpp);
    staging.unmap();
    if (this.stagings.length < 2 && !this.destroyed) this.stagings.push(staging); else staging.destroy();
    return out.buffer;
  }
  private stagings: GPUBuffer[] = [];
  private probes: GPUBuffer[] = [];
  /** one texel back to the CPU without stalling the frame: what the GPU last drew there, a frame or two later (null
   *  outside the texture). Its staging buffers are pooled, so picking or a cursor's depth can ask every frame. The
   *  texture needs 'copy-src' in its usage (a depth texture is read depth-only). */
  async readTexel(x: number, y: number, o: { mip?: number; layer?: number } = {}): Promise<ArrayBuffer | null> {
    const mip = o.mip ?? 0, w = Math.max(1, this.width >> mip), h = Math.max(1, this.height >> mip);
    x = Math.floor(x); y = Math.floor(y);
    if (x < 0 || y < 0 || x >= w || y >= h) return null;
    const d = this.kit.device, bpp = bytesPerPixel(this.format);
    const buf = this.probes.pop() ?? d.createBuffer({ label: `${this.label}.probe`, size: 256, usage: BUF.MAP_READ | BUF.COPY_DST });
    const enc = d.createCommandEncoder({ label: `${this.label}.probe` });
    if (isDepthFormat(this.format)) {
      // (a depth texture can only be copied whole: a one-thread compute reads the texel instead)
      depthProbe(this.kit).encode(enc, this, x, y, mip, buf);
    } else {
      enc.copyTextureToBuffer({ texture: this.gpu, mipLevel: mip, origin: [x, y, o.layer ?? 0] }, { buffer: buf, bytesPerRow: 256 }, [1, 1, 1]);
    }
    this.kit.queue.submit([enc.finish()]);
    try {
      await buf.mapAsync(MAP.READ);
      const out = buf.getMappedRange(0, Math.max(4, bpp)).slice(0);
      buf.unmap();
      if (this.probes.length < 8) this.probes.push(buf); else buf.destroy();
      return out;
    } catch {
      buf.destroy();
      return null;
    }
  }
  /** bytes it holds on the GPU: every mip of every layer, times its samples (exact block sizing for BC/ETC2/ASTC) */
  get bytes() {
    if (this.destroyed) return 0;
    const blk = this.blk, deep = (this.desc.dimension ?? '2d') === '3d';
    let n = 0;
    for (let m = 0; m < this.mips; m++) {
      const mw = Math.max(1, this.width >> m), mh = Math.max(1, this.height >> m);
      const ml = deep ? Math.max(1, this.layers >> m) : this.layers;
      n += Math.ceil(mw / blk.bw) * Math.ceil(mh / blk.bh) * blk.bytes * ml;
    }
    return n * this.samples;
  }
  /** free it for good: it leaves kit.textures, so a resize doesn't reallocate it */
  destroy() {
    this.gpu.destroy();
    for (const b of [...this.probes, ...this.stagings]) b.destroy();
    this.probes = [];
    this.stagings = [];
    this.views.clear();
    this.attach = null;
    this.destroyed = true;
    this.kit.textures.delete(this);
  }
}

// reads one depth texel into a buffer (Texture.readTexel on a depth format)
class DepthProbe {
  private pipe: GPUComputePipeline;
  private at: GPUBuffer;
  private out: GPUBuffer;
  constructor(private kit: Kit) {
    const d = kit.device;
    const module = d.createShaderModule({
      label: 'weft.depthProbe',
      code: `@group(0) @binding(0) var t: texture_depth_2d;
@group(0) @binding(1) var<storage, read_write> o: array<f32, 4>;
@group(0) @binding(2) var<uniform> at: vec4u;
@compute @workgroup_size(1) fn main() { o[0] = textureLoad(t, at.xy, i32(at.z)); }`,
    });
    this.pipe = d.createComputePipeline({ label: 'weft.depthProbe', layout: 'auto', compute: { module, entryPoint: 'main' } });
    this.at = d.createBuffer({ label: 'weft.depthProbe.at', size: 16, usage: BUF.UNIFORM | BUF.COPY_DST });
    this.out = d.createBuffer({ label: 'weft.depthProbe.out', size: 16, usage: BUF.STORAGE | BUF.COPY_SRC });
  }
  encode(enc: GPUCommandEncoder, tex: Texture, x: number, y: number, mip: number, dst: GPUBuffer) {
    const d = this.kit.device;
    // (the queue write lands before this encoder's commands: one probe per submit, as readTexel does)
    this.kit.queue.writeBuffer(this.at, 0, new Uint32Array([x, y, mip, 0]));
    const bg = d.createBindGroup({
      layout: this.pipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: tex.view({ aspect: 'depth-only', dimension: '2d', baseMipLevel: 0, mipLevelCount: tex.mips }) },
        { binding: 1, resource: { buffer: this.out } },
        { binding: 2, resource: { buffer: this.at } },
      ],
    });
    const p = enc.beginComputePass({ label: 'weft.depthProbe' });
    p.setPipeline(this.pipe);
    p.setBindGroup(0, bg);
    p.dispatchWorkgroups(1);
    p.end();
    enc.copyBufferToBuffer(this.out, 0, dst, 0, 16);
  }
}
const depthProbes = new WeakMap<Kit, DepthProbe>();
function depthProbe(kit: Kit) {
  let p = depthProbes.get(kit);
  if (!p) depthProbes.set(kit, (p = new DepthProbe(kit)));
  return p;
}

/** a specific view of a texture (one mip, one layer…) usable as a binding or an attachment */
export class TexView {
  private id = 0;
  constructor(readonly texture: Texture, readonly desc: GPUTextureViewDescriptor) {}
  get view() { return this.texture.view(this.desc); }
  private att: GPUTextureView | null = null;
  private attFor = -1;
  /** its view as a pass's attachment (2D), kept until its texture is reallocated */
  get attachment(): GPUTextureView {
    const t = this.texture;
    if (!this.att || this.attFor !== t.version) { this.att = t.view({ ...this.desc, dimension: '2d' }); this.attFor = t.version; }
    return this.att;
  }
  get key() { return `${this.texture.uid}.${this.texture.version}:${JSON.stringify(this.desc)}`; }
  /** a number per distinct description: views of equal descriptions share it (so they bind alike) */
  get descId() {
    if (!this.id) {
      const k = JSON.stringify(this.desc);
      let id = descIds.get(k);
      if (!id) descIds.set(k, (id = descIds.size + 1));
      this.id = id;
    }
    return this.id;
  }
}
const descIds = new Map<string, number>();

export function bytesPerPixel(f: GPUTextureFormat): number {
  if (/^(r8|r8unorm|r8snorm|r8uint|r8sint|stencil8)$/.test(f)) return 1;
  if (/^(rg8|r16)/.test(f) || f === 'depth16unorm') return 2;
  if (/^(rgba8|bgra8|rg16|r32|rgb10a2|rg11b10|rgb9e5)/.test(f) || f === 'depth32float' || f === 'depth24plus' || f === 'depth24plus-stencil8') return 4;
  if (/^(rgba16|rg32)/.test(f)) return 8;
  if (/^rgba32/.test(f)) return 16;
  return 4;
}

/** Texel block dimensions and bytes-per-block for compressed and uncompressed WebGPU texture formats. */
export function compressedBlock(f: GPUTextureFormat): { bw: number; bh: number; bytes: number } {
  if (/^(bc1|bc4|etc2-rgb8|eac-r11)/.test(f)) return { bw: 4, bh: 4, bytes: 8 };
  if (/^(bc2|bc3|bc5|bc6h|bc7|etc2-rgba8|eac-rg11)/.test(f)) return { bw: 4, bh: 4, bytes: 16 };
  const astc = /^astc-(\d+)x(\d+)/.exec(f);
  if (astc) return { bw: Number(astc[1]), bh: Number(astc[2]), bytes: 16 };
  return { bw: 1, bh: 1, bytes: bytesPerPixel(f) };
}

// ---------------------------------------------------------------- ping-pong
/** two resources that trade places: `read` / `write` are refs resolved when bound; `swap` is a run item */
export class PingPong<T> {
  private parity = 0;
  readonly read: Ref<T>;
  readonly write: Ref<T>;
  readonly swap: RunAction;
  constructor(readonly a: T, readonly b: T, label = 'pingpong') {
    this.read = new Ref(() => (this.parity ? this.b : this.a), label + '.read');
    this.write = new Ref(() => (this.parity ? this.a : this.b), label + '.write');
    this.swap = new RunAction(() => { this.parity ^= 1; }, label + '.swap');
  }
  get current(): T { return this.parity ? this.b : this.a; }
  get next(): T { return this.parity ? this.a : this.b; }
  flip() { this.parity ^= 1; }
}

/** a CPU step inside a run list (it runs at that point of the encoding order) */
export class RunAction {
  enabled = true;
  constructor(readonly fn: () => void, readonly label = 'action') {}
}
