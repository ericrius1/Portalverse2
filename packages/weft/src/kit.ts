// The kit: device + canvas, the resource factories, the frame loop and `run([...])`, which encodes an explicit,
// ordered list of passes. No scene graph, no hidden scheduling: what you list is what runs, in that order.
// Each run (and each RunAction in it) starts a bind epoch, the span in which a bind group once resolved is reused; the
// canvas is SDR (the preferred 8-bit format) unless an HDR one is asked for and the display has it (kit.hdr).
import frameShader from '../shaders/frame.wgsl';
import type { Shader, StructDef } from './shader';
import { sourceLine, structLayoutGen } from './shader';
import { Camera } from './camera';
import { UniformBuffer, StorageBuffer, Texture, PingPong, RunAction, type StorageOptions, type TextureDesc } from './resources';
import { Compute, ComputeBatch, RenderPass, RawItem, pipelinesOf, settle, type AnyPipelineRecord, type Compiler, type ComputeBatchOptions, type ComputeOptions, type RenderPassOptions, type RunItem,
  type SharedPipeline, type Waitable } from './passes';
import { FrameGraph } from './graph';
import { HiZ, type HiZOptions } from './hiz';
import { SharedGroup, type SamplerName } from './binder';
import { STAGE, TEX } from './gpuconst';
import { Profiler } from './profiler';
import { DebugOverlay } from './debug';
import { warmMips } from './images';
import type { Frame } from '../shaders/frame.wgsl';

export interface KitOptions {
  /** Offscreen pass group. The canvas supplies input and layout only. The
   * owner is the sole swapchain, frame clock and GPU submission budget. */
  surface?: { owner: Kit; output(width:number,height:number): GPUTexture };
  /** For smaller scenes that support WebGPU baseline devices. */
  portable?: boolean;
  /** optional features requested when the adapter has them */
  features?: GPUFeatureName[];
  /** features the app can't run without, past weft's own floor (FLOOR_FEATURES) */
  requiredFeatures?: GPUFeatureName[];
  /** limits to raise (capped to what the adapter offers): a binding count named here may go past FLOOR_LIMITS */
  limits?: Record<string, number>;
  powerPreference?: GPUPowerPreference;
  /** an adapter already asked for (a page that asks for it as it opens, before its bundle has come): used once if it
   *  came; null, or a request that failed, falls back to asking here with `powerPreference` */
  adapter?: GPUAdapter | Promise<GPUAdapter | null> | null;
  /** cap on devicePixelRatio (default 2) */
  maxPixelRatio?: number;
  /** internal resolution / canvas resolution (default 1) */
  renderScale?: number;
  alphaMode?: GPUCanvasAlphaMode;
  /** per-pass error scopes + overlay open (also `?debug` in the URL) */
  debug?: boolean;
  /** an HDR canvas when the display is HDR (dynamic-range: high) and the browser can tone-map one: rgba16float with
   *  extended tone mapping, in Display P3 where supported ('force': skip the display check). See kit.hdr for what the
   *  last pass must write then. Without it (or without the display) the canvas is SDR as always. */
  hdr?: boolean | 'force';
  /** max unused compiled GPU pipelines kept warm in LRU across site evictions so revisits pay 0 ms compile (default 192; 0 disables) */
  warmPipelines?: number;
  /** cap frames in flight via queue.onSubmittedWorkDone (0: uncapped; default 2) */
  maxInFlight?: number;
  /** override `kit.format` when rendering into an external host `outputView` (e.g. a parent host's `rgba16float` HDR texture) */
  outputFormat?: GPUTextureFormat;
}

/** how the canvas is set up: SDR (the preferred 8-bit format, values 0..1) or HDR (rgba16float with extended tone
 *  mapping: values past 1 are brighter than SDR white, up to the display's headroom). Either way the last pass writes
 *  colour in the canvas colour space with its transfer function — sRGB's, which Display P3 shares; in Display P3 its
 *  primaries too. weft/output.wgsl has canvasEncode() for it. */
export interface HdrState {
  enabled: boolean;
  format: GPUTextureFormat;
  colorSpace: PredefinedColorSpace;
  toneMapping: GPUCanvasToneMappingMode;
}

export type WebGPUUnavailableReason = 'no-api' | 'no-adapter' | 'missing-floor' | 'no-context' | 'device-failed';

/** no WebGPU, no adapter, or an adapter short of the floor: `missing` names what it lacks (features, and limits as
 *  `name >= value`); empty when there's no WebGPU at all */
export class WebGPUUnavailable extends Error {
  readonly reason: WebGPUUnavailableReason;
  constructor(message: string, readonly missing: string[] = [], reason?: WebGPUUnavailableReason) {
    super(message);
    this.reason = reason ?? (missing.length ? 'missing-floor' : 'no-api');
  }
}

const COMPILE_INFO_WAIT = 4000;

/** what weft requires of a device: laptops and up on Chromium's WebGPU (Chrome, Edge, Arc, Electron); the floor is an
 *  M1 MacBook Air (Metal) and a PC with Intel Iris Xe, AMD or NVIDIA graphics (D3D12). Dawn gives each of these on
 *  every such device (D3D12: always, bar subgroups without DXC and timestamps on a vGPU; Metal: on all Apple silicon),
 *  so nothing branches on them: an r32float texture filters, a KTX2 is BC7, a pass can be timed. */
export const FLOOR_FEATURES: readonly GPUFeatureName[] = [
  'float32-filterable', 'texture-compression-bc', 'depth-clip-control', 'indirect-first-instance', 'rg11b10ufloat-renderable',
  'timestamp-query', 'subgroups' as GPUFeatureName,
];

/** asked for where the adapter has them, never required: Dawn turns shader-f16 off on AMD's D3D12 (a driver bug) and
 *  older Intel lacks it, so a shader using f16 keeps an f32 twin (kit.caps.f16) */
const OPTIONAL_FEATURES: readonly GPUFeatureName[] = ['shader-f16', 'atomic-vec2u-min-max'];

/** the floor's limits: Chrome's tiered limits on an M1 (Metal Apple7: 10 storage buffers, 48 sampled and 8 storage
 *  textures a stage, 64 colour bytes a sample); D3D12 offers at least as much. The device gets exactly these, however
 *  much more a card offers, so a shader past the floor fails on the biggest card too, not first on an Air. */
export const FLOOR_LIMITS: Readonly<Record<string, number>> = {
  maxSampledTexturesPerShaderStage: 48, maxStorageBuffersPerShaderStage: 10, maxStorageTexturesPerShaderStage: 8,
  maxColorAttachmentBytesPerSample: 64, maxBindGroups: 4,
  maxComputeWorkgroupStorageSize: 32768, maxComputeInvocationsPerWorkgroup: 1024, maxComputeWorkgroupSizeX: 1024,
  maxComputeWorkgroupSizeY: 1024, maxTextureDimension2D: 16384, maxTextureArrayLayers: 2048,
};

/** a GPUShaderModule and the shader versions using it (kit.module): `code` null for a shader with an error (never shared) */
interface ShaderModuleEntry {
  code: string | null;
  module: Promise<GPUShaderModule>;
  raw: GPUShaderModule | null;
  checked?: boolean;
  users: number;
}

/** this device's optional capabilities (the floor's features are always there) */
export interface GpuCaps {
  readonly f16: boolean;
  /** `atomic-vec2u-min-max`: 64-bit atomic min/max on `atomic<vec2u>` (WGSL `enable atomic_vec2u_min_max;`), for a
   *  visibility raster or a forward splat (Taau's). Optional, never in the floor: a shader using it keeps a path without */
  readonly atomic64: boolean;
}
/** the optional capabilities a device's features give (kit.caps) */
export function gpuCaps(features: { has(name: string): boolean }): GpuCaps {
  return { f16: features.has('shader-f16'), atomic64: features.has('atomic-vec2u-min-max') };
}
/** limits raised to whatever the adapter offers: sizes, so a card with more memory may use it */
const RAISED = ['maxStorageBufferBindingSize', 'maxBufferSize'];

export type RunEntry = RunItem | RunAction | null | undefined | false;

/** a camera + its own Frame uniform and group-0 bind group (the main view, a reflection, a shadow cascade…) */
export class View {
  frame: UniformBuffer<Frame>;
  private group: GPUBindGroup | null = null;
  // (what the frame group holds: the Frame buffer's version, the globals and their version)
  private groupFrame = -1;
  private groupGlobals: UniformBuffer<any> | null = null;
  private groupGlobalsVersion = -1;
  updatedFrame = -1;
  /** per-view values for the shaders (Frame.user): a reflection's clip plane, a flag… */
  user: [number, number, number, number] = [0, 0, 0, 0];
  /** this view's own globals (group 0, binding 1) in place of the kit's: a second world drawn in the same frame (a
   *  place mounted in another's frame, with its own sun and shadows) binds its own copy of the app's globals struct
   *  here. It must be laid out as the kit's (`kit.setGlobals`' struct); null (the default) binds the kit's */
  globals: UniformBuffer<any> | null = null;
  /** pixels: fixed, or a fraction of the render size (a half-res reflection: 0.5), or the render size (null) */
  constructor(private kit: Kit, public camera: Camera, public size: [number, number] | number | null = null, readonly label = 'view') {
    this.frame = kit.uniforms(frameShader.structs.Frame, `${label}.frame`);
  }
  get width() { const s = this.size; return Array.isArray(s) ? s[0] : Math.max(1, Math.round(this.kit.size.render[0] * (s ?? 1))); }
  get height() { const s = this.size; return Array.isArray(s) ? s[1] : Math.max(1, Math.round(this.kit.size.render[1] * (s ?? 1))); }
  /** recompute the camera and fill the Frame uniform (once per frame unless forced) */
  update(force = false) {
    const k = this.kit;
    if (!force && this.updatedFrame === k.frameIndex) return;
    this.updatedFrame = k.frameIndex;
    const c = this.camera, w = this.width, h = this.height;
    c.update(w, h);
    // (one object for the view's life, refilled: set() copies the values out, and a view a frame makes no garbage)
    const v = this.vals;
    v.viewProj = c.viewProj; v.view = c.view; v.proj = c.proj; v.invViewProj = c.invViewProj; v.invProj = c.invProj; v.invView = c.invView;
    v.prevViewProj = c.prevViewProj; v.camPos = c.position; v.time = k.time; v.camFwd = c.forward; v.dt = k.dt; v.camRight = c.right;
    v.near = c.near; v.camUp = c.up; v.frame = k.frameIndex; v.res[0] = w; v.res[1] = h; v.invRes[0] = 1 / w; v.invRes[1] = 1 / h;
    v.jitter = c.jitter; v.fovY = c.fovY; v.aspect = w / h; v.mouse = k.mouse; v.user = this.user;
    v.viewProjRel = c.viewProjRel; v.invViewProjRel = c.invViewProjRel; v.prevViewProjRel = c.prevViewProjRel; v.camLo = c.camLo;
    v.jitterNdc = c.jitterNdc;
    this.frame.set(v as never);
  }
  private vals: Record<string, unknown> & { res: [number, number]; invRes: [number, number] } = { res: [0, 0], invRes: [0, 0] };
  /** its group-0 bind group (made again only when the Frame buffer or the globals change) */
  group0(): GPUBindGroup {
    const g = this.globals ?? this.kit.globals, gv = g ? g.version : 0;
    if (!this.group || this.groupFrame !== this.frame.version || this.groupGlobals !== g || this.groupGlobalsVersion !== gv) {
      const s = this.kit.samplers;
      this.group = this.kit.device.createBindGroup({
        label: `${this.label}.group0`, layout: this.kit.frameLayout,
        entries: [
          { binding: 0, resource: { buffer: this.frame.gpu } },
          { binding: 1, resource: { buffer: g ? g.gpu : this.kit.dummyGlobals } },
          { binding: 2, resource: s.linear }, { binding: 3, resource: s.repeat }, { binding: 4, resource: s.nearest }, { binding: 5, resource: s.shadow },
        ],
      });
      this.groupFrame = this.frame.version;
      this.groupGlobals = g;
      this.groupGlobalsVersion = gv;
    }
    return this.group;
  }
  /** stop updating it for good (a reflection or cascade no longer drawn): it leaves kit.views, its Frame is freed */
  dispose() {
    const list = this.kit.views, i = list.indexOf(this);
    if (i >= 0) list.splice(i, 1);
    this.frame.destroy();
  }
}

export interface FrameTime { time: number; dt: number; frame: number }

export class Kit {
  readonly features: Set<string>;
  readonly caps: GpuCaps;
  readonly queue: GPUQueue;
  readonly format: GPUTextureFormat;
  readonly context: GPUCanvasContext;
  readonly frameLayout: GPUBindGroupLayout;
  readonly emptyGroup: GPUBindGroup;
  readonly dummyGlobals: GPUBuffer;
  readonly samplers: Record<'linear' | 'repeat' | 'nearest' | 'shadow' | 'nearest-repeat' | 'mirror', GPUSampler>;
  readonly nonFiltering = new WeakSet<GPUSampler>();
  readonly rawViews = new WeakMap<GPUTexture, GPUTextureView>();
  /** a record per compute and draw (its label, errors and wait), whether or not its pipeline is shared */
  readonly pipelines: AnyPipelineRecord[] = [];
  /** kit-wide WGSL override defaults applied to any entry point that declares them (unless the draw sets its own) */
  readonly overrides = new Map<string, number>();
  /** the GPU pipelines the records share, one per distinct descriptor (passes.ts pipelineKey) */
  readonly pipelineCache = new Map<string, SharedPipeline>();
  /** recently-disposed compiled pipelines held warm in LRU order (oldest first) so revisiting a place costs 0 ms compile */
  readonly warmPipelines = new Map<string, SharedPipeline>();
  /** pipeline keys pinned against warm-LRU eviction (e.g. active Arrival Plan) */
  readonly pinnedByOwner = new Map<string, Set<string>>();
  /** max entries held in `warmPipelines` (0 disables warm retention) */
  warmLimit: number;
  private warmHits = 0;
  private warmEvictions = 0;
  readonly uniformBuffers = new Set<UniformBuffer<any>>();
  /** optional post-frame hooks run synchronously right after endFrame() (zero cost when empty; used by GPU video capture) */
  readonly afterFrame = new Set<() => void>();
  /** uniform buffers whose CPU data changed since their last upload (checked by kit.run() instead of scanning all uniformBuffers) */
  readonly dirtyUniforms = new Set<UniformBuffer<any>>();
  private seenStructGen = structLayoutGen();
  readonly textures = new Set<Texture>();
  /** the storage buffers made by kit.storage (for the memory tally) */
  readonly buffers = new Set<StorageBuffer>();
  /** the canvas: SDR or HDR, its format and colour space (see HdrState) */
  readonly hdr: HdrState;
  readonly mainView: View;
  readonly profiler: Profiler;
  readonly overlay: DebugOverlay;
  readonly errors = new Map<string, { kind: string; label: string; message: string }>();
  readonly sharedGroups = new Map<number, SharedGroup>();
  globals: UniformBuffer<any> | null = null;
  /** css size, canvas backing size, internal render size */
  size = { css: [1, 1] as [number, number], canvas: [1, 1] as [number, number], render: [1, 1] as [number, number], dpr: 1 };
  renderScale: number;
  maxPixelRatio: number;
  time = 0;
  dt = 1 / 60;
  /** unscaled clamped frame delta (s), unaffected by `timeScale` or `paused` */
  realDt = 1 / 60;
  frameIndex = 0;
  timeScale = 1;
  paused = false;
  /** pixel x, y and buttons of the pointer over the canvas */
  mouse: [number, number, number, number] = [0, 0, 0, 0];
  debug: boolean;
  /** stop the rAF loop (headless capture drives frames with step(dt)) */
  manual = false;
  /** A live outer loop calls step on its own RAF. Keep live streaming,
   *  pressure and input, unlike manual capture. */
  externallyDriven = false;
  private maxFps_ = 0;
  private sleepTimer: ReturnType<typeof setTimeout> | null = null;
  private tickFn: ((now: number) => void) | null = null;
  /** cap the loop's rate (0: every animation frame). 30 on a 60 Hz display renders every other refresh; low caps
   *  (≤15 fps, e.g. unfocused background) sleep via setTimeout instead of spinning rAF at 60–120 Hz and wake immediately
   *  when the cap is raised or cleared */
  get maxFps() { return this.maxFps_; }
  set maxFps(v: number) {
    this.maxFps_ = v;
    if (this.sleepTimer !== null && (!v || v > 15)) {
      clearTimeout(this.sleepTimer);
      this.sleepTimer = null;
      if (this.tickFn && !this.manual) requestAnimationFrame(this.tickFn);
    }
  }
  /** max frames allowed in flight on the GPU queue before skipping rAF ticks (0: uncapped) */
  maxInFlight: number;
  /** holds a GPU frame-time budget by moving renderScale (null: off) — see AutoResolution */
  autoRes: AutoResolution | null = null;
  /** an app's compile scheduler (null: every pipeline compiles the moment it's declared) — see Compiler */
  compiler: Compiler | null = null;
  /** the run epoch: bumped by each run, each RunAction in it, and the frame's end. A bind group resolved once in an
   *  epoch is reused for the rest of it, so a Ref's target may only change between epochs (in an action, or between
   *  runs), as a ping-pong's swap does */
  bindEpoch = 0;
  /** bumped whenever a resource is reallocated (a resize, a buffer grown, a struct relaid out) or the globals change:
   *  bind groups of direct resources are checked again then, and only then */
  resourceGen = 0;
  private bgls = new Map<string, GPUBindGroupLayout>();
  private pls = new Map<string, GPUPipelineLayout>();
  /** each shader's module (for its version): shaders whose WGSL is the same, character for character, share one */
  private modules = new Map<Shader, { version: number; mod: ShaderModuleEntry }>();
  /** the GPU modules by their code: one createShaderModule (one parse and check on the GPU process) per distinct code */
  private modulesByCode = new Map<string, ShaderModuleEntry>();
  /** shader versions given a module another shader's identical code had made already */
  private modulesShared = 0;
  private warned = new Set<string>();
  private canvasConfig: GPUCanvasConfiguration;
  private canvasUsage = 0;
  private screen: GPUTextureView | null = null;
  private resizeObs: ResizeObserver;
  private frameCb: ((t: FrameTime) => void) | null = null;
  private lastNow_ = 0;
  private lastTick = 0;
  private inFlight = 0;
  private inFlightSince = 0;
  private ran: string[] = [];
  private cbPool: GPUCommandBuffer[][] = [];
  private runDepth = 0;

  /** `parent`: the kit whose device this one shares (see sibling) */
  constructor(readonly adapter: GPUAdapter, readonly device: GPUDevice, readonly canvas: HTMLCanvasElement, opts: KitOptions, readonly parent: Kit | null = null) {
    this.queue = device.queue;
    this.features = new Set([...device.features]);
    this.caps = gpuCaps(this.features);
    this.debug = opts.debug ?? new URLSearchParams(location.search).has('debug');
    this.renderScale = opts.renderScale ?? 1;
    this.maxPixelRatio = opts.maxPixelRatio ?? 2;
    this.warmLimit = opts.warmPipelines ?? 192;
    this.maxInFlight = opts.maxInFlight ?? 2;
    if (opts.surface) {
      if (opts.surface.owner.device !== device) throw new Error('A surface must share its owner device');
      this.surface = opts.surface;
      this.externallyDriven = true;
      this.outputView = (w,h) => opts.surface!.output(w,h).createView();
    }
    const ctx = this.surface?.owner.context ?? canvas.getContext('webgpu');
    if (!ctx) throw new WebGPUUnavailable('Could not create a WebGPU canvas context.', [], 'no-context');
    this.context = ctx;
    // Size the canvas backing store before the first ctx.configure() so Chromium never creates a throwaway 300x150
    // swapchain texture that races an immediate resize.
    this.size.css = [canvas.clientWidth || innerWidth, canvas.clientHeight || innerHeight];
    const initDpr = Math.min(devicePixelRatio || 1, this.maxPixelRatio);
    const initCw = Math.max(1, Math.round(this.size.css[0] * initDpr));
    const initCh = Math.max(1, Math.round(this.size.css[1] * initDpr));
    this.size.dpr = initDpr;
    this.size.canvas = [initCw, initCh];
    this.size.render = [Math.max(1, Math.round(initCw * this.renderScale)), Math.max(1, Math.round(initCh * this.renderScale))];
    if (canvas.width !== initCw) canvas.width = initCw;
    if (canvas.height !== initCh) canvas.height = initCh;
    const sdr: GPUCanvasConfiguration = { device, format: navigator.gpu.getPreferredCanvasFormat(), alphaMode: opts.alphaMode ?? 'opaque' };
    this.canvasConfig = sdr;
    this.hdr = { enabled: false, format: sdr.format, colorSpace: 'srgb', toneMapping: 'standard' };
    let configured = !!this.surface;
    if (!this.surface && (opts.hdr === 'force' || (opts.hdr && matchMedia('(dynamic-range: high)').matches))) {
      // (a browser that can't tone-map a canvas leaves toneMapping out of getConfiguration: then it stays SDR)
      for (const colorSpace of ['display-p3', 'srgb'] as const) {
        const want: GPUCanvasConfiguration = { ...sdr, format: 'rgba16float', colorSpace, toneMapping: { mode: 'extended' }, usage: TEX.RENDER_ATTACHMENT };
        try {
          ctx.configure(want);
          const got = ctx.getConfiguration?.();
          if (got?.toneMapping?.mode !== 'extended') break;
          this.canvasConfig = want;
          this.hdr = { enabled: true, format: want.format, colorSpace: got.colorSpace, toneMapping: 'extended' };
          configured = true;
          break;
        } catch (e) { console.warn(`[weft] no ${colorSpace} HDR canvas:`, (e as Error).message); }
      }
    }
    this.format = opts.outputFormat ?? this.hdr.format;
    if (!configured) this.configureCanvas();

    const all = STAGE.VERTEX | STAGE.FRAGMENT | STAGE.COMPUTE;
    this.frameLayout = device.createBindGroupLayout({
      label: 'weft.frame',
      entries: [
        { binding: 0, visibility: all, buffer: { type: 'uniform' } },
        { binding: 1, visibility: all, buffer: { type: 'uniform' } },
        { binding: 2, visibility: all, sampler: { type: 'filtering' } },
        { binding: 3, visibility: all, sampler: { type: 'filtering' } },
        { binding: 4, visibility: all, sampler: { type: 'non-filtering' } },
        { binding: 5, visibility: all, sampler: { type: 'comparison' } },
      ],
    });
    this.emptyGroup = device.createBindGroup({ label: 'weft.empty', layout: device.createBindGroupLayout({ entries: [] }), entries: [] });
    this.dummyGlobals = device.createBuffer({ label: 'weft.noGlobals', size: 4096, usage: 0x40 /* UNIFORM */ });
    const lin: GPUSamplerDescriptor = { magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear' };
    this.samplers = {
      linear: device.createSampler({ label: 'linear', ...lin }),
      repeat: device.createSampler({ label: 'repeat', ...lin, addressModeU: 'repeat', addressModeV: 'repeat', addressModeW: 'repeat', maxAnisotropy: 8 }),
      nearest: device.createSampler({ label: 'nearest' }),
      'nearest-repeat': device.createSampler({ label: 'nearest-repeat', addressModeU: 'repeat', addressModeV: 'repeat' }),
      mirror: device.createSampler({ label: 'mirror', ...lin, addressModeU: 'mirror-repeat', addressModeV: 'mirror-repeat' }),
      shadow: device.createSampler({ label: 'shadow', compare: 'greater-equal', magFilter: 'linear', minFilter: 'linear' }),
    };
    this.nonFiltering.add(this.samplers.nearest);
    this.nonFiltering.add(this.samplers['nearest-repeat']);

    this.mainView = new View(this, new Camera(), null, 'main');
    this.profiler = new Profiler(this);
    // (a sibling has no overlay of its own, and leaves the device's errors and its loss to the kit that made it)
    this.overlay = new DebugOverlay(this, !parent);

    if (!parent) {
      device.lost.then((info) => {
        this.inFlight = 0;
        if (info.reason !== 'destroyed') this.report('device', 'device lost', `${info.message || 'the GPU device was lost'} — reload the page`);
      });
      device.addEventListener('uncapturederror', (e) => {
        const msg = (e as GPUUncapturedErrorEvent).error.message;
        this.report('gpu', 'uncaptured', msg);
      });
    }

    this.resizeObs = new ResizeObserver((entries) => {
      for (const e of entries) {
        const box = e.contentBoxSize?.[0];
        this.size.css = box ? [box.inlineSize, box.blockSize] : [canvas.clientWidth, canvas.clientHeight];
      }
    });
    this.resizeObs.observe(canvas);
    this.size.css = [canvas.clientWidth || innerWidth, canvas.clientHeight || innerHeight];
    canvas.addEventListener('pointermove', (e) => {
      const r = canvas.getBoundingClientRect();
      this.mouse[0] = ((e.clientX - r.left) / r.width) * this.size.render[0];
      this.mouse[1] = ((e.clientY - r.top) / r.height) * this.size.render[1];
      this.mouse[2] = e.buttons;
    });
    this.applySize();
    // (warm common mip blit pipelines asynchronously so generateMips() on early textures doesn't stall synchronously)
    if (!parent) void warmMips(this, ['rgba8unorm', 'rgba8unorm-srgb']);
  }

  get camera() { return this.mainView.camera; }

  /** a kit for another canvas, drawn with this kit's device: an overlay over this one (crisp type at the display's
   *  full resolution over a world drawn at less), a second view. It has its own size, frame, passes and resources
   *  (each kit's resources are its own); drive its frames by hand (beginFrame, run, endFrame) or with its own loop.
   *  No debug overlay; the device's errors and its loss are reported by this kit. The device's features and limits
   *  are this kit's. */
  sibling(canvas: HTMLCanvasElement, opts: Omit<KitOptions, 'features' | 'requiredFeatures' | 'limits' | 'powerPreference' | 'adapter' | 'debug'> = {}) {
    return new Kit(this.adapter, this.device, canvas, opts, this);
  }

  // ------------------------------------------------------------ factories
  uniforms<T>(def: StructDef<T>, label = def.name): UniformBuffer<T> {
    const u = new UniformBuffer(this, def, label);
    this.uniformBuffers.add(u as UniformBuffer<any>);
    return u;
  }
  storage(o: StorageOptions) {
    const b = new StorageBuffer(this, o);
    this.buffers.add(b);
    return b;
  }
  texture(desc: TextureDesc) {
    const t = new Texture(this, desc);
    this.textures.add(t);
    return t;
  }
  pingpong<T>(make: (i: number) => T, label = 'pingpong') { return new PingPong(make(0), make(1), label); }
  sampler(desc: GPUSamplerDescriptor) {
    const s = this.device.createSampler(desc);
    if ((desc.magFilter ?? 'nearest') === 'nearest' && (desc.minFilter ?? 'nearest') === 'nearest' && (desc.mipmapFilter ?? 'nearest') === 'nearest' && !desc.compare) this.nonFiltering.add(s);
    return s;
  }
  namedSampler(n: SamplerName): GPUSampler | undefined { return (this.samplers as Record<string, GPUSampler>)[n]; }
  compute<S extends Shader>(shader: S, opts: ComputeOptions<S> = {}) { return new Compute(this, shader, opts); }
  computeBatch(computes: readonly Compute<any>[], opts: ComputeBatchOptions = {}) { return new ComputeBatch(this, computes, opts); }
  pass(opts: RenderPassOptions) { return new RenderPass(this, opts); }
  raw(fn: (enc: GPUCommandEncoder) => void, label = 'raw') { return new RawItem(fn, label); }
  /** a run item copying one texture into another: all of src's mip 0, or `size` of it (from / to the given origins) */
  copy(src: Texture | (() => Texture), dst: Texture | (() => Texture), label = 'copy',
    o: { from?: () => [number, number, number]; to?: () => [number, number, number]; size?: () => [number, number, number] } = {}) {
    return new RawItem((enc) => {
      const s = typeof src === 'function' ? src() : src, d = typeof dst === 'function' ? dst() : dst;
      const size = o.size?.() ?? [Math.min(s.width, d.width), Math.min(s.height, d.height), 1];
      if (size[0] <= 0 || size[1] <= 0) return;
      enc.copyTextureToTexture({ texture: s.gpu, origin: o.from?.() ?? [0, 0, 0] }, { texture: d.gpu, origin: o.to?.() ?? [0, 0, 0] }, size);
    }, label);
  }
  action(fn: () => void, label = 'action') { return new RunAction(fn, label); }
  /** create an explicit phase-ordered FrameGraph whose cached RunEntry[] passes straight to `kit.run(g.entries())` */
  graph(phases: readonly string[]) { return new FrameGraph(phases); }
  /** build a conservative min/max hierarchical linear-depth (Hi-Z) pyramid (`rg16float`) from a linear view-z texture */
  hiz(src: Texture, opts?: HiZOptions) { return new HiZ(this, src, opts); }
  view(camera = new Camera(), size: [number, number] | number | null = null, label = 'view') {
    const v = new View(this, camera, size, label);
    this.views.push(v);
    return v;
  }
  /** every view made by kit.view (each is brought up to date once a frame, at the first run) */
  readonly views: View[] = [];
  /** the app's globals struct (group 0, binding 1) */
  setGlobals(u: UniformBuffer<any>) {
    this.globals = u;
    this.resourceGen++;
  }
  /** share a bind group (index ≥ 1) between every pipeline whose shader declares it: `shader` is the include that
   *  declares the group, `values` its resources by name. Declare shared groups before the passes that use them. */
  shareGroup(index: number, shader: Shader, values: Record<string, unknown>, label = `shared${index}`) {
    if (index < 1) throw new Error('group 0 is the frame group');
    const g = new SharedGroup(this, index, shader, { ...values }, label);
    // (a group replaced at its index stops following its shader's hot updates)
    const was = this.sharedGroups.get(index);
    if (was && was !== g) was.dispose();
    this.sharedGroups.set(index, g);
    return g;
  }

  /** free things for good: textures and buffers are destroyed (and leave the kit's sets, so a resize doesn't bring them
   *  back), draws, bundles, passes, computes and views disposed (their pipelines leave kit.pipelines) */
  release(...things: ({ destroy(): void } | { dispose(): void } | null | undefined)[]) {
    for (const t of things) {
      if (!t) continue;
      if ('dispose' in t) t.dispose(); else t.destroy();
    }
  }

  /** bytes the kit's textures and buffers hold on the GPU (the canvas's own textures aside) */
  memory() {
    let textures = 0, buffers = 0;
    for (const t of this.textures) textures += t.bytes;
    for (const b of this.buffers) buffers += b.size;
    for (const u of this.uniformBuffers) buffers += u.gpu.size;
    return { textures, buffers, total: textures + buffers };
  }

  /** promote a recently-evicted compiled pipeline back out of the warm LRU cache (0 ms compile on revisit) */
  takeWarmPipeline(key: string): SharedPipeline | undefined {
    const e = this.warmPipelines.get(key);
    if (!e) return undefined;
    this.warmPipelines.delete(key);
    if (!e.pipeline || e.shaderVersion !== e.shader.version) {
      this.releaseModuleIfUnused(e.shader);
      return undefined;
    }
    this.warmHits++;
    return e;
  }

  /** retire an active pipeline whose last user disposed: hold compiled current-version ones in warm LRU, drop stale/failed */
  retirePipeline(e: SharedPipeline) {
    if (e.pipeline && e.shaderVersion === e.shader.version && this.warmLimit > 0) {
      this.warmPipelines.delete(e.key);
      this.warmPipelines.set(e.key, e);
      this.trimWarmPipelines();
    } else {
      this.releaseModuleIfUnused(e.shader);
    }
  }

  private isPinned(key: string): boolean {
    for (const set of this.pinnedByOwner.values()) if (set.has(key)) return true;
    return false;
  }

  /** evict oldest unpinned warm pipelines past `limit` and release any GPUShaderModule no longer referenced */
  trimWarmPipelines(limit = this.warmLimit) {
    if (this.warmPipelines.size <= limit) return;
    for (const [k, e] of this.warmPipelines) {
      if (this.warmPipelines.size <= limit) break;
      if (this.isPinned(k)) continue;
      this.warmPipelines.delete(k);
      this.warmEvictions++;
      this.releaseModuleIfUnused(e.shader);
    }
  }

  /** pin a set of pipeline keys for `owner` against warm-LRU eviction (replaces only that owner's pins) */
  pinPipelines(keys: Iterable<string>, owner = 'default') {
    let set = this.pinnedByOwner.get(owner);
    if (!set) { set = new Set(); this.pinnedByOwner.set(owner, set); }
    else set.clear();
    for (const k of keys) set.add(k);
    if (!set.size) this.pinnedByOwner.delete(owner);
  }

  /** release all warm-LRU pins held by `owner` */
  unpinPipelines(owner = 'default') {
    this.pinnedByOwner.delete(owner);
  }

  /** drop all unpinned warm pipelines (e.g. under memory pressure) */
  clearWarmPipelines() { this.trimWarmPipelines(0); }

  /** release a shader's GPUShaderModule once no live record, active cache entry, or warm pipeline references it */
  releaseModuleIfUnused(shader: Shader) {
    const c = this.modules.get(shader);
    if (!c) return;
    for (const e of this.pipelineCache.values()) if (e.shader === shader) return;
    for (const e of this.warmPipelines.values()) if (e.shader === shader) return;
    for (let i = 0; i < this.pipelines.length; i++) if (this.pipelines[i].shader === shader) return;
    this.modules.delete(shader);
    this.dropModule(c.mod);
  }
  /** one shader version stops using a module: the last one out lets it go */
  private dropModule(m: ShaderModuleEntry) {
    if (--m.users > 0) return;
    if (m.code !== null && this.modulesByCode.get(m.code) === m) this.modulesByCode.delete(m.code);
  }

  /** set or clear a kit-wide WGSL pipeline override default and rebuild any live pipelines whose entry points read it */
  setOverride(name: string, value: number | undefined) {
    const prev = this.overrides.get(name);
    if (prev === value) return;
    if (value === undefined) this.overrides.delete(name);
    else this.overrides.set(name, value);
    for (let i = 0; i < this.pipelines.length; i++) {
      const rec = this.pipelines[i];
      if (name in rec.shader.reflect.overrides && rec.shader.reflect.entries.some((e) => e.overrides.includes(name))) {
        rec.build();
      }
    }
  }

  /** compile, beside what they draw with now, the live pipelines whose entry points read `name` as they'll be once it's
   *  `value` (undefined: cleared): a quick stand-in (an override that leaves out what isn't on) draws while the full
   *  one compiles, and `setOverride(name, value)` once this resolves swaps the full one in at once, its compile done.
   *  Resolves when they're all made (rejects if one fails) */
  prepareOverride(name: string, value: number | undefined) {
    const out: Promise<unknown>[] = [];
    for (let i = 0; i < this.pipelines.length; i++) {
      const rec = this.pipelines[i];
      if (name in rec.shader.reflect.overrides && rec.shader.reflect.entries.some((e) => e.overrides.includes(name))) {
        out.push(rec.prepare({ [name]: value }));
      }
    }
    return Promise.all(out);
  }

  /** live vs warm pipeline and module retention stats */
  pipelineStats() {
    let warmBytes = 0;
    for (const e of this.warmPipelines.values()) warmBytes += e.weight;
    return {
      active: this.pipelineCache.size,
      warm: this.warmPipelines.size,
      modules: this.modulesByCode.size,
      moduleShaders: this.modules.size,
      modulesShared: this.modulesShared,
      warmHits: this.warmHits,
      warmEvictions: this.warmEvictions,
      warmBytes,
    };
  }

  /** (re)configure the canvas as the kit set it up (SDR or HDR), with extra usage (Capture adds copy-src) */
  private readonly surface?: KitOptions['surface'];
  /** Capture the active view even when the canvas belongs to a larger frame. */
  screenTexture() {
    return this.surface?.output(...this.size.canvas) ?? this.context.getCurrentTexture();
  }
  configureCanvas(usage = 0) {
    if (this.surface) return;
    this.canvasUsage = usage;
    this.context.configure({ ...this.canvasConfig, usage: TEX.RENDER_ATTACHMENT | usage });
  }

  /** a console warning, once per key */
  warnOnce(key: string, message: string) {
    if (this.warned.has(key)) return;
    this.warned.add(key);
    console.warn(`[weft] ${message}`);
  }

  bindGroupLayout(entries: GPUBindGroupLayoutEntry[], label: string, key = JSON.stringify(entries)) {
    let l = this.bgls.get(key);
    if (!l) this.bgls.set(key, (l = this.device.createBindGroupLayout({ label, entries })));
    return l;
  }

  pipelineLayout(bindGroupLayouts: GPUBindGroupLayout[], label: string, key: string) {
    let l = this.pls.get(key);
    if (!l) this.pls.set(key, (l = this.device.createPipelineLayout({ label, bindGroupLayouts })));
    return l;
  }

  /** a compiled shader module (once per shader version, and once per distinct WGSL: shaders whose code is the same,
   *  character for character, share one GPUShaderModule — Chrome parses and checks each module on its GPU process's
   *  main thread); in debug mode compile info is awaited up front so warnings and errors appear immediately (once, under
   *  the first shader's name); in production the module is returned without blocking pipeline queueing and compile info
   *  is queried lazily via diagnoseShader() only if a pipeline fails */
  module(shader: Shader): Promise<GPUShaderModule> {
    const c = this.modules.get(shader);
    if (c && c.version === shader.version) return c.mod.module;
    if (c) { this.modules.delete(shader); this.dropModule(c.mod); }
    let mod = shader.error ? undefined : this.modulesByCode.get(shader.code);
    if (mod) this.modulesShared++;
    else {
      const m: ShaderModuleEntry = { code: shader.error ? null : shader.code, module: null!, raw: null, users: 0 };
      m.module = (async () => {
        if (shader.error) throw new Error(shader.error);
        // (scoped, so a bad shader is reported once — mapped to file:line on diagnose — not again as an uncaptured error)
        this.device.pushErrorScope('validation');
        const gm = this.device.createShaderModule({ label: shader.id, code: shader.code });
        m.raw = gm;
        void this.device.popErrorScope();
        if (!this.debug) return gm;
        m.checked = true;
        await this.checkCompilationInfo(shader, gm);
        return gm;
      })();
      if (m.code !== null) this.modulesByCode.set(m.code, m);
      mod = m;
    }
    mod.users++;
    this.modules.set(shader, { version: shader.version, mod });
    return mod.module;
  }
  /** inspect a shader module's compilation info (mapped to source file:line), called eagerly in debug mode or lazily on pipeline failure */
  async diagnoseShader(shader: Shader): Promise<void> {
    const m = this.modules.get(shader)?.mod;
    if (!m?.raw || m.checked) return;
    m.checked = true;
    await this.checkCompilationInfo(shader, m.raw).catch(() => {});
  }
  private async checkCompilationInfo(shader: Shader, m: GPUShaderModule): Promise<void> {
    // (a browser that never answers getCompilationInfo: after a few seconds the module is used as it is — a bad
    // one then fails its pipelines instead — so a shader can't hold kit.ready() for ever)
    let timer: ReturnType<typeof setTimeout> | undefined;
    const late = new Promise<null>((r) => { timer = setTimeout(() => r(null), COMPILE_INFO_WAIT); });
    const info = await Promise.race([m.getCompilationInfo(), late]).finally(() => clearTimeout(timer));
    if (!info) {
      this.warnOnce(`info:${shader.id}`, `${shader.id}: no compile info after ${COMPILE_INFO_WAIT / 1000} s, using the module as it is`);
      return;
    }
    const errs = info.messages.filter((x) => x.type === 'error');
    for (const msg of info.messages) {
      if (msg.type === 'info') continue;
      const at = sourceLine(shader, msg.lineNum);
      const text = `${at.file}:${at.line}:${msg.linePos} ${msg.message}\n    ${(shader.code.split('\n')[msg.lineNum - 1] ?? '').trim()}`;
      if (msg.type === 'warning') console.warn('[weft]', text);
    }
    if (errs.length) {
      const text = errs.map((msg) => {
        const at = sourceLine(shader, msg.lineNum);
        return `${at.file}:${at.line}:${msg.linePos} ${msg.message}\n    ${(shader.code.split('\n')[msg.lineNum - 1] ?? '').trim()}`;
      }).join('\n');
      this.report('shader', shader.id, text);
      throw new Error(`shader ${shader.id} failed to compile`);
    }
    this.clearError(shader.id);
  }
  /** whether the shader's module (this version) is made already: a compile scheduler pacing what it asks of the GPU
   *  process (each new module is parsed and checked on its main thread, in line with the frames: 5-30 ms a large one)
   *  can start a compile whose module is made at once, and spread out the ones that make new modules */
  hasModule(shader: Shader): boolean {
    const c = this.modules.get(shader);
    return (!!c && c.version === shader.version) || (!shader.error && this.modulesByCode.has(shader.code));
  }
  /** the shader's module now, made if it isn't yet (null if the shader has an error): a compile scheduler making a
   *  pipeline on the spot doesn't wait for the module's compile info */
  moduleNow(shader: Shader): GPUShaderModule | null {
    const c = this.modules.get(shader);
    if (c && c.version === shader.version && c.mod.raw) return c.mod.raw;
    void this.module(shader).catch(() => {});
    return this.modules.get(shader)?.mod.raw ?? null;
  }

  /** wait for pipelines to finish compiling.
   *
   *  `kit.ready()`, with nothing given, waits for the whole app: every pipeline declared so far, and any declared while
   *  it waits (it looks again after each wait, up to 20 times). Call it once, behind the loading screen, so nothing
   *  compiles mid-game. It is not the way to wait for one pass: a canyon fill awaiting it waits for every shader the
   *  page has declared by then.
   *
   *  `kit.ready(fill, scene, items)` waits only for what it's given: computes, passes (their draws and bundles), draws,
   *  bundles, and lists of them, so a run list can be given as it is (`await kit.ready(items); kit.run(items)`; what has
   *  no pipeline is passed over, and an empty list waits for nothing). `pass.ready()`, `compute.ready()`,
   *  `draw.ready()` and `bundle.ready()` are the same for one.
   *
   *  Either way pipelines a compile scheduler holds back (deferred) aren't waited for: they're made on the spot when
   *  first used. Resolves with the records waited for, the distinct GPU pipelines among them (records with the same
   *  descriptor share one) and the failures (`failed`, and `errors`: each one's label and message). */
  async ready(...items: Waitable[]) {
    return settle(items.length ? () => pipelinesOf(items) : () => this.pipelines);
  }

  // ------------------------------------------------------------ errors
  report(kind: string, label: string, message: string) {
    const key = `${kind}:${label}`;
    if (this.errors.get(key)?.message === message) return;
    this.errors.set(key, { kind, label, message });
    console.error(`[weft ${kind}] ${label}: ${message}`);
    this.overlay.errorsChanged();
  }
  clearError(label: string) {
    let changed = false;
    for (const [k, e] of this.errors) if (e.label === label) { this.errors.delete(k); changed = true; }
    if (changed) this.overlay.errorsChanged();
  }

  // ------------------------------------------------------------ frame
  private applySize() {
    const dpr = Math.min(devicePixelRatio || 1, this.maxPixelRatio);
    const cw = Math.max(1, Math.round(this.size.css[0] * dpr)), ch = Math.max(1, Math.round(this.size.css[1] * dpr));
    const rw = Math.max(1, Math.round(cw * this.renderScale)), rh = Math.max(1, Math.round(ch * this.renderScale));
    const canvasChanged = cw !== this.size.canvas[0] || ch !== this.size.canvas[1] || this.canvas.width !== cw || this.canvas.height !== ch;
    const renderChanged = rw !== this.size.render[0] || rh !== this.size.render[1];
    this.size.dpr = dpr;
    if (!canvasChanged && !renderChanged) return false;
    this.size.canvas = [cw, ch];
    this.size.render = [rw, rh];
    if (canvasChanged) {
      this.canvas.width = cw;
      this.canvas.height = ch;
      // Reconfigure after a real backing-store resize so Chromium's GPUCanvasContext drops any stale old-dimension
      // WebgpuSwapChainTexture before a compositor snapshot / CopyTextureForBrowser reads it (avoids macOS IOSurface
      // "touches outside of destination" validation errors when the window chrome or viewport height changes mid-load).
      this.screen = null;
      this.configureCanvas(this.canvasUsage);
    }
    for (const t of this.textures) if (t.relative) t.alloc();
    return true;
  }

  /** start a frame by hand (the loop does this for you) */
  beginFrame(dt: number) {
    this.realDt = Math.min(dt, 1 / 15);
    this.dt = this.realDt * this.timeScale;
    if (this.paused) this.dt = 0;
    this.time += this.dt;
    this.frameIndex++;
    // (the frame's own state first: a resize that throws mustn't leave last frame's swapchain view to be drawn into)
    this.screen = null;
    this.ran.length = 0;
    this.profiler.beginFrame();
    this.applySize();
  }
  endFrame() {
    this.bindEpoch++;
    // the texture viewer draws over whatever reached the screen this frame
    if (this.screen && this.overlay.viewerActive) {
      this.guard('viewer', () => {
        const enc = this.device.createCommandEncoder({ label: 'weft.viewer' });
        this.overlay.encodeViewer(enc);
        this.queue.submit([enc.finish()]);
      });
    }
    this.guard('profiler', () => this.profiler.endFrame());
    this.guard('overlay', () => this.overlay.frame(this.ran));
    if (this.autoRes) this.guard('autoRes', () => this.autoRes!.update(this));
    if (!this.surface && !this.manual && this.frameCb && this.maxInFlight > 0 && (this.ran.length > 0 || this.drewLayers)) {
      this.drewLayers = false;
      this.inFlight++;
      if (this.inFlight === 1) this.inFlightSince = performance.now();
      this.queue.onSubmittedWorkDone().then(
        () => { this.inFlight = Math.max(0, this.inFlight - 1); if (this.inFlight > 0) this.inFlightSince = performance.now(); },
        () => { this.inFlight = Math.max(0, this.inFlight - 1); },
      );
    }
  }
  // (a frame's own parts report what goes wrong and carry on: one bad frame never stops the loop)
  private guard(label: string, fn: () => void) {
    try { fn(); } catch (e) { this.report('frame', label, (e as Error).stack ?? String(e)); }
  }

  /** Embed a view in a larger render graph on this device. Resolve once
   *  per frame, after any resize, just like the normal canvas target. */
  outputView?: (width: number, height: number) => GPUTextureView;
  /** the swapchain view for this frame (acquired on first use) */
  screenView(): GPUTextureView {
    if (!this.screen) this.screen = this.outputView?.(...this.size.canvas) ?? this.context.getCurrentTexture().createView();
    return this.screen;
  }

  /** encode + submit an ordered list of passes */
  run(items: readonly RunEntry[]) {
    this.bindEpoch++;
    this.mainView.update();
    const views = this.views;
    for (let i = 0; i < views.length; i++) views[i].update();
    const sGen = structLayoutGen();
    if (this.seenStructGen !== sGen) {
      this.seenStructGen = sGen;
      for (const u of this.uniformBuffers) u.checkLayout();
    }
    if (this.dirtyUniforms.size > 0) {
      for (const u of this.dirtyUniforms) u.upload();
    }
    const scoped = this.debug;
    const depth = this.runDepth++;
    const cbs = this.cbPool[depth] ?? (this.cbPool[depth] = []);
    cbs.length = 0;
    try {
      let enc = this.device.createCommandEncoder({ label: 'weft.run' });
      for (let i = 0; i < items.length; i++) {
        const it = items[i];
        if (!it) continue;
        if (!this.overlay.isEnabled(it.label)) continue;
        const en = it.enabled;
        if (en === false || (typeof en === 'function' && !en())) continue;
        if (it instanceof RunAction) { it.fn(); this.bindEpoch++; continue; }
        const ts = it.timed ? this.profiler.writes(it.label) : undefined;
        if (scoped) {
          this.device.pushErrorScope('validation');
          const e1 = this.device.createCommandEncoder({ label: it.label });
          try { it.encode(e1, ts); } catch (e) { this.report('encode', it.label, (e as Error).message); }
          cbs.push(e1.finish());
          const label = it.label;
          this.device.popErrorScope().then((err) => { if (err) this.report('validation', label, err.message); });
        } else {
          try { it.encode(enc, ts); } catch (e) { this.report('encode', it.label, (e as Error).message); }
        }
        this.ran.push(it.label);
      }
      if (!scoped) {
        this.profiler.resolve(cbs, enc);
        cbs.push(enc.finish());
      } else {
        this.profiler.resolve(cbs);
      }
      this.queue.submit(cbs);
    } finally {
      cbs.length = 0;
      this.runDepth--;
    }
  }

  /** run `cb` every animation frame (resize, time and the overlay are handled; whatever throws, the loop goes on) */
  loop(cb: (t: FrameTime) => void) {
    this.frameCb = cb;
    if (this.externallyDriven) return;
    const tick = (now: number) => {
      if (this.manual || this.externallyDriven) return;
      // (frames-in-flight cap: wait for the GPU to drain a slot so a slow or contended card never builds a multi-frame
      // backlog; 2 s safety escape prevents a broken driver callback from wedging the loop)
      if (this.maxInFlight > 0 && this.inFlight >= this.maxInFlight && now - this.inFlightSince < 2000) { requestAnimationFrame(tick); return; }
      // (capped: skip refreshes until a frame's worth of time has gone; a few ms of slack absorbs rAF jitter. Low caps
      // sleep via setTimeout so an unfocused window doesn't spin 120 Hz rAF and wake the OS compositor every vsync)
      if (this.maxFps_ > 0 && this.lastTick) {
        const wait = 1000 / this.maxFps_ - (now - this.lastTick);
        if (wait > 4) {
          if (this.maxFps_ <= 15 && wait > 50) {
            this.sleepTimer = setTimeout(() => { this.sleepTimer = null; if (!this.manual) requestAnimationFrame(tick); }, Math.min(Math.round(wait - 16), 1000));
          } else {
            requestAnimationFrame(tick);
          }
          return;
        }
      }
      this.lastTick = now;
      const dt = this.lastNow_ ? (now - this.lastNow_) / 1000 : 1 / 60;
      this.lastNow_ = now;
      try { this.step(dt); } finally { requestAnimationFrame(tick); }
    };
    this.tickFn = tick;
    requestAnimationFrame(tick);
  }
  /** the animation frame the loop last stepped on: its timestamp (ms, performance.now()'s clock, as
   *  requestAnimationFrame hands it over). `performance.now() - kit.lastNow` inside a frame is the time the frame's
   *  own work has taken so far. 0 before the loop's first frame, and not moved by frames stepped by hand (step) */
  get lastNow() { return this.lastNow_; }
  /** advance one frame by hand (headless capture / fixed-step films) */
  private drewLayers = false;
  step(dt: number) {
    if (!this.frameCb) return;
    if (this.surface) this.surface.owner.drewLayers = true;
    if (this.externallyDriven) this.lastNow_ = performance.now();
    this.guard('beginFrame', () => this.beginFrame(dt));
    this.guard('loop', () => this.frameCb!({ time: this.time, dt: this.dt, frame: this.frameIndex }));
    this.guard('endFrame', () => this.endFrame());
    if (this.afterFrame.size) {
      for (const fn of this.afterFrame) this.guard('afterFrame', fn);
    }
  }
}

/** dynamic resolution: watches the GPU frame time (timestamp queries) and steps renderScale between min and max to
 *  keep it under `budgetMs` — down quickly when over, up slowly when there's room. Steps are coarse (each one reallocates
 *  the screen-sized targets) and at most one every `interval` seconds. Where the GPU can't time itself (no
 *  timestamp-query, or timestamps that don't add up: profiler.trusted) it paces by the frames' intervals instead — see
 *  `paced` — unless `paced` is false. */
export class AutoResolution {
  min = 0.5;
  max = 1;
  step = 0.08;
  interval = 1.2;
  /** fraction of the budget to aim for when growing (headroom against spikes) */
  headroom = 0.82;
  private t = 0;
  private warm = 0;
  /** with no GPU timing, hold the display's own rate by the frames' intervals (false: stay put there) */
  paced = true;
  /** (paced) a frame counts as late past the display's interval (60 Hz at the fastest) times this */
  slack = 1.25;
  onChange: ((scale: number) => void) | null = null;
  private times: number[] = [];
  private last = 0;
  private good = 0;
  /** (paced) the display's interval: the shortest a second's frames have kept to lately */
  private best = 1 / 60;
  /** (paced) when the scale last stepped up and to what, and a scale that ran late just after, not tried again till */
  private upAt = -Infinity;
  private upTo = 0;
  private ceiling = Infinity;
  private ceilingUntil = 0;
  constructor(public budgetMs: number, opts: Partial<Pick<AutoResolution, 'min' | 'max' | 'step' | 'interval' | 'paced' | 'slack'>> = {}) { Object.assign(this, opts); }
  update(kit: Kit) {
    const p = kit.profiler;
    p.force = true;
    if (!p.trusted) { if (this.paced) this.pace(kit); return; }
    this.t += kit.dt || 1 / 60;
    this.warm++;
    if (p.frameMs <= 0 || this.warm < 30 || this.t < this.interval) return;
    const ms = p.frameMs, s = kit.renderScale;
    // GPU time ~ pixels: the scale that would just fit the budget
    const fit = s * Math.sqrt(this.budgetMs / ms);
    let next = s;
    if (ms > this.budgetMs) next = Math.max(this.min, Math.min(s - this.step, fit));
    else if (ms < this.budgetMs * this.headroom * 0.85) next = Math.min(this.max, s + this.step, fit * Math.sqrt(this.headroom));
    next = Math.round(next / 0.02) * 0.02;
    if (Math.abs(next - s) >= 0.02) {
      kit.renderScale = next;
      this.t = 0;
      this.warm = 0;
      this.onChange?.(next);
    }
  }
  /** the frames' intervals in place of the GPU's time: a second's worth at a time, its slower quarter against the
   *  display's interval — over, down by about what it'd take to keep up; on time three seconds running, a step up, short
   *  of a scale that ran late just after it was stepped up to (for twenty seconds) */
  private pace(kit: Kit) {
    const now = performance.now() / 1000, dt = this.last ? now - this.last : 0;
    this.last = now;
    // (a hidden tab, a stall while something loads: not the GPU's pace; the first frames stall on pipelines and textures)
    if (dt <= 0 || dt > 0.25 || ++this.warm < 90) return;
    this.times.push(dt);
    this.t += dt;
    if (this.t < 1 || this.times.length < 30) return;
    const sorted = this.times.sort((a, b) => a - b);
    const p25 = sorted[Math.floor(sorted.length * 0.25)], p75 = sorted[Math.floor(sorted.length * 0.75)];
    this.times = [];
    this.t = 0;
    // (a window's quicker frames, not one odd pair: and drifting back up, should the display slow)
    this.best = Math.min(p25, this.best * 1.02);
    const s = kit.renderScale, budget = Math.max(this.best, 1 / 60) * this.slack;
    let next = s;
    if (p75 > budget) {
      this.good = 0;
      if (now - this.upAt < 4) { this.ceiling = this.upTo; this.ceilingUntil = now + 20; }
      next = Math.max(this.min, Math.min(s - 0.04, s * Math.sqrt(budget / p75)));
    } else if (++this.good >= 3) {
      this.good = 0;
      next = Math.min(this.max, now < this.ceilingUntil ? this.ceiling - 0.02 : Infinity, s + 0.04);
    }
    next = Math.round(next / 0.02) * 0.02;
    if (Math.abs(next - s) < 0.02) return;
    if (next > s) { this.upAt = now; this.upTo = next; }
    kit.renderScale = next;
    this.onChange?.(next);
  }
}

async function requestAdapterSafe(pref: GPUPowerPreference): Promise<GPUAdapter | null> {
  const alt: GPUPowerPreference = pref === 'high-performance' ? 'low-power' : 'high-performance';
  const attempts: (GPURequestAdapterOptions | undefined)[] = [
    { powerPreference: pref },
    undefined,
    { powerPreference: alt },
  ];
  for (const opt of attempts) {
    try {
      const a = await navigator.gpu.requestAdapter(opt);
      if (a) return a;
    } catch { /* try next fallback */ }
  }
  // Transient GPU-process restart or macOS sleep/wake recovery: brief pause and one default retry.
  await new Promise((r) => setTimeout(r, 250));
  try { return await navigator.gpu.requestAdapter(); } catch { return null; }
}

export async function createKit(canvas: HTMLCanvasElement, opts: KitOptions = {}): Promise<Kit> {
  if (!('gpu' in navigator) || !navigator.gpu) {
    throw new WebGPUUnavailable('This browser does not support WebGPU.', [], 'no-api');
  }
  const pref = opts.powerPreference ?? 'high-performance';
  const early = opts.adapter ? await Promise.resolve(opts.adapter).catch(() => null) : null;
  let used = early ?? await requestAdapterSafe(pref);
  if (!used) throw new WebGPUUnavailable('No WebGPU adapter is available.', [], 'no-adapter');
  let device: GPUDevice;
  try {
    device = await deviceOn(used, opts);
  } catch (e) {
    // (an early adapter gone stale, already consumed, or a transient GPU process restart: once more with a fresh one)
    if (e instanceof WebGPUUnavailable && e.missing.length) throw e;
    const fresh = await requestAdapterSafe(pref);
    if (!fresh) throw new WebGPUUnavailable('No WebGPU adapter is available.', [], 'no-adapter');
    used = fresh;
    try {
      device = await deviceOn(fresh, opts);
    } catch (e2) {
      if (e2 instanceof WebGPUUnavailable) throw e2;
      throw new WebGPUUnavailable(`Could not create a WebGPU device: ${(e2 as Error)?.message ?? String(e2)}`, [], 'device-failed');
    }
  }
  return new Kit(used, device, canvas, opts);
}

/** the device on `adapter`: weft's floor required (WebGPUUnavailable, naming what's missing, if it falls short), the
 *  optional features it has asked for, and the raised limits at what it offers */
async function deviceOn(adapter: GPUAdapter, opts: KitOptions): Promise<GPUDevice> {
  const floor = opts.portable ? [] : FLOOR_FEATURES;
  const limits = opts.portable ? {} : FLOOR_LIMITS;
  const need = [...new Set([...floor, ...(opts.requiredFeatures ?? [])])];
  const al = adapter.limits as unknown as Record<string, number>;
  const missing = [...need.filter((f) => !adapter.features.has(f)),
    ...Object.entries(limits as Record<string, number>).filter(([k, v]) => !(al[k] >= v)).map(([k, v]) => `${k} >= ${v}`)];
  if (missing.length) throw new WebGPUUnavailable(`This GPU lacks ${missing.join(', ')}.`, missing, 'missing-floor');
  const optional = [...(opts.portable ? FLOOR_FEATURES : []), ...OPTIONAL_FEATURES, ...(opts.features ?? [])].filter((f) => adapter.features.has(f));
  const requiredFeatures = [...new Set([...need, ...optional])];
  const requiredLimits: Record<string, number> = { ...limits };
  if (opts.portable) for (const [k,v] of Object.entries(FLOOR_LIMITS)) {
    if (k in al) requiredLimits[k] = Math.min(v, al[k]);
  }
  for (const k of RAISED) if (k in al) requiredLimits[k] = al[k];
  for (const [k, v] of Object.entries(opts.limits ?? {})) if (k in al) requiredLimits[k] = Math.min(v, al[k]);
  return adapter.requestDevice({ requiredFeatures, requiredLimits });
}
