// TAAU: temporal anti-aliasing with upscaling (shaders/taau.wgsl). The scene is drawn at the render size with its
// camera jittered by a sub-pixel Halton offset each frame; `items` gather each frame into a history at the output size
// (the canvas, by default), reprojected by the camera's motion, clipped to what this frame has around each pixel, then
// sharpened by local contrast. What comes out (`out`) is anti-aliased and at the output size, however small the render
// is: an AutoResolution's lowered scale costs detail it gets back over a few frames, not a softer picture; and since
// the history is kept at the output size, a change of render scale doesn't drop it.
//
//   const taau = new Taau(kit, hdr, depth);            // after the scene and its transparent passes, before bloom
//   (hdr single-sample — an MSAA scene's resolve target; depth either the resolved one or the multisampled one itself)
//   kit.run([...scene, ...taau.items, bloomFrom(taau.out), composite(taau.out)]);
//
// The jitter for the next frame is set on the view's camera as the items run, so every pass of a frame sees one jitter
// (whatever a game does with its camera before kit.run, so long as it leaves `jitter` to this). Moving objects reproject
// by the camera's motion alone unless given a `motion` target that they write their own motion into (weft/motion):
// then a followed car, a flown bird, grass in the wind keep their history. Translucent things that move by themselves
// (falling water, spray) write no depth and so no motion: given a `reactive` mask that they write their coverage into
// (DrawOptions.reactive), the history gives way to this frame's colour there, as FSR's reactive mask does. Call `cut()`
// after a camera cut.
//
// On a device with `atomic-vec2u-min-max` (kit.caps.atomic64; params.forwardSplat, on by default) the history's depth is
// also carried forward before the resolve (shaders/taau_splat64.wgsl): last frame's surfaces splatted into this frame's
// pixels, the nearest kept by a 64-bit atomic max, so the resolve drops the history where what stood there last frame
// has gone (a thin silhouette that moved by itself: no foreground smeared onto what it uncovered) or where what's there
// now wasn't. A render-size buffer of 8 bytes a pixel (at most TAAU_SPLAT_MAX_BYTES and the device's binding size, or
// the splat sleeps), skipped on a cut; without the feature, nothing of it is made.
import type { Kit, View, RunEntry } from './kit';
import type { Compute } from './passes';
import { Ref, deref, type Texture, type UniformBuffer, type StorageBuffer, PingPong, RunAction } from './resources';
import taauShader from '../shaders/taau.wgsl';
import taauMotionShader from '../shaders/taaumotion.wgsl';
import taauReactiveShader from '../shaders/taaureactive.wgsl';
import taauSplatShader from '../shaders/taau_splat64.wgsl';

export interface TaauOptions {
  /** the output size: 'canvas' (the default) or 'render' (anti-aliasing alone, no upscale) */
  output?: 'canvas' | 'render';
  /** the view whose camera is jittered and reprojected (default kit.mainView) */
  view?: View;
  /** a label for its textures and passes */
  label?: string;
  /** the app's own motion vectors (rg: screen uv now − uv last frame, at the render size): what moves by itself — a
   *  creature, a car, a jiggling molecule — reprojects instead of ghosting. Without, the camera's motion alone */
  velocity?: Texture;
  /** a motion target (rgba16float, the render size, the depth's sample count — it is a colour target of the same pass,
   *  and WebGPU wants every attachment of a pass at one count; the constructor throws otherwise — cleared to 0 each
   *  frame) that only
   *  the draws moving by themselves write (shaders/motion.wgsl `motionOf`): a texel whose distance is the depth
   *  buffer's there is reprojected by that draw's own motion and its history checked against the distance that surface
   *  had last frame; everywhere else (texels left at 0, or hidden behind a draw that wrote nothing) the camera's motion,
   *  as without. Replaces `velocity` when both are given */
  motion?: Texture;
  /** a reactive mask (r8unorm — any float format, its red read — at the render size, single-sample: in an MSAA scene a
   *  multisampled stand-in is the passes' attachment, resolved into this, as the colour is) cleared to 0 each frame by
   *  the first pass that has it, and marked `reactive: true` as a colour attachment of each pass whose draws write it:
   *  the draws given `reactive` (DrawOptions) write their coverage over it, wherever it is in the pass. Where it's set
   *  the history gives way to this frame's colour (params.reactive, params.reactiveMax): what moves by itself and is
   *  translucent — falling water's marks, spray, sparks — stays crisp instead of trailing its last frames */
  reactive?: Texture;
  /** a sharpening pass after the resolve (default true; false saves its canvas-size texture — a phone's ~20 MB — for
   *  an app whose final pass sharpens) */
  sharpen?: boolean;
  /** a camera move that's a jump, not motion (an autopilot's hop, a teleport that doesn't call Camera.cut()): this
   *  frame's step past `metres` and `rel` times the last frame's, or a turn past `turn` radians, drops the history.
   *  The step against the last one, not the speed: steady fast flight keeps its history. Default { metres: 10, rel: 4,
   *  turn: 0.45 }; null never */
  jump?: { metres: number; rel: number; turn: number } | null;
}

// (4×4 column-major, in doubles; scratch buffers eliminate per-frame TypedArray GC churn)
const _mulTmp = new Float64Array(16);
const _invA = [new Float64Array(8), new Float64Array(8), new Float64Array(8), new Float64Array(8)];
const _Pj = new Float64Array(16), _Pu = new Float64Array(16), _iPj = new Float64Array(16);
const _R = new Float64Array(9), _S = new Float64Array(16), _SP = new Float64Array(16);
const _toCur32 = new Float32Array(16), _toPrev32 = new Float32Array(16);
const _fwd = new Float64Array(16), _fwdTo = new Float64Array(16), _stepInv = new Float64Array(16);
const _fwd32 = new Float32Array(16), _fwdTo32 = new Float32Array(16), _zero16 = new Float32Array(16);
function mul4(a: ArrayLike<number>, b: ArrayLike<number>, out: Float64Array) {
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) {
    let v = 0;
    for (let k = 0; k < 4; k++) v += a[k * 4 + r] * b[c * 4 + k];
    _mulTmp[c * 4 + r] = v;
  }
  out.set(_mulTmp);
  return out;
}
function inv4(m: ArrayLike<number>, out: Float64Array) {
  // (Gauss-Jordan with partial pivoting on [m | I], rows of the row-major form)
  for (let r = 0; r < 4; r++) {
    const row = _invA[r];
    row[0] = m[r]; row[1] = m[4 + r]; row[2] = m[8 + r]; row[3] = m[12 + r];
    row[4] = r === 0 ? 1 : 0; row[5] = r === 1 ? 1 : 0; row[6] = r === 2 ? 1 : 0; row[7] = r === 3 ? 1 : 0;
  }
  for (let c = 0; c < 4; c++) {
    let piv = c;
    for (let r = c + 1; r < 4; r++) if (Math.abs(_invA[r][c]) > Math.abs(_invA[piv][c])) piv = r;
    if (piv !== c) { const tmp = _invA[c]; _invA[c] = _invA[piv]; _invA[piv] = tmp; }
    const d = _invA[c][c] || 1e-30;
    const rc = _invA[c];
    for (let k = 0; k < 8; k++) rc[k] /= d;
    for (let r = 0; r < 4; r++) if (r !== c) {
      const f = _invA[r][c];
      if (f) { const rr = _invA[r]; for (let k = 0; k < 8; k++) rr[k] -= f * rc[k]; }
    }
  }
  for (let r = 0; r < 4; r++) for (let c = 0; c < 4; c++) out[c * 4 + r] = _invA[r][4 + c];
  return out;
}

/** the forward splat's buffer at most (8 bytes a render pixel: a 4K render fits) */
export const TAAU_SPLAT_MAX_BYTES = 64 * 1024 * 1024;
/** the history's far clamp (taau.wgsl: a perspective view distance is kept up to 6e4 m) */
const HIST_FAR = 6.0e4;

/** the forward splat's buffer for a w × h render (8 bytes a pixel), or 0 where it can't be had: past
 *  TAAU_SPLAT_MAX_BYTES, the device's maxStorageBufferBindingSize or maxBufferSize (then the splat sleeps) */
export function taauSplatBytes(w: number, h: number, limits?: { maxStorageBufferBindingSize?: number; maxBufferSize?: number } | null) {
  if (!(w >= 1 && h >= 1)) return 0;
  const bytes = Math.ceil(w) * Math.ceil(h) * 8;
  const cap = Math.min(TAAU_SPLAT_MAX_BYTES, limits?.maxStorageBufferBindingSize ?? Infinity, limits?.maxBufferSize ?? Infinity);
  return bytes <= cap ? bytes : 0;
}

/** the forward splat's matrices, in doubles (Taau.begin's; exported for its tests): `fwd` last frame's unjittered NDC →
 *  its view space (the inverse of its unjittered projection `prevP`), `fwdTo` last frame's view space → this frame's
 *  jittered clip space (`Pj` · the camera's step back: `step` maps this frame's view space to last frame's). In
 *  perspective a pixel's point is `(fwd · (x, y, 1, 1)).xyz × its view distance`; in orthographic `fwd · (x, y, z, 1)` */
export function taauForwardSplat(prevP: ArrayLike<number>, step: ArrayLike<number>, Pj: ArrayLike<number>, fwd: Float64Array, fwdTo: Float64Array) {
  inv4(prevP, fwd);
  mul4(Pj, inv4(step, _stepInv), fwdTo);
}

const halton = (i: number, b: number) => { let f = 1, r = 0; while (i > 0) { f /= b; r += f * (i % b); i = Math.floor(i / b); } return r; };

export class Taau {
  /** on: off leaves the camera unjittered and `out` the source; feedback: the least share of a new frame (lower:
   *  smoother, slower to settle); clip: the history's clip box width (sigmas); antiFlicker: how much a clipped history
   *  lets the new frame in; sharpen 0..1 (0: no sharpening pass); phases: the jitter sequence's length (more when
   *  upscaling further: about 8 × (output / render)²); debug: the history's rejections in red */
  params = {
    on: true, feedback: 1 / 12, clip: 1, antiFlicker: 0.6, sharpen: 0.35, phases: 16, debug: false,
    /** the depth mismatch (relative) past which the history is dropped: what moved by itself, what was uncovered */
    depthReject: 0.035,
    /** (with a motion target) how near a motion texel's distance must be the depth buffer's to be the visible surface's
     *  (relative): a static draw in front of a moving one, at a greater gap than this, is reprojected by the camera */
    motionMatch: 0.02,
    /** (with a reactive mask) the mask's gain, and the most of this frame it lets in where it's 1: below 1, so the
     *  jitter's own flicker is still smoothed there (FSR's advice: about 0.9 at most) */
    reactive: 1,
    reactiveMax: 0.8,
    /** temporal stability polish (0 legacy .. 1 anti-ringing Catmull-Rom, rounded 3x3/cross-5 box, Karis specular gather,
     *  and static high-contrast anti-flicker that preserves fast motion & reactive masks) */
    stability: 1,
    /** the scene's exposure (or a function giving it each frame): the blend's tonemap sees what the eye will, so a
     *  night scene's dim values and a day's bright ones are weighed alike */
    exposure: 1 as number | (() => number),
    /** (kit.caps.atomic64 only; nothing elsewhere) carry last frame's surfaces forward to find what was uncovered or came
     *  in front (shaders/taau_splat64.wgsl): off lets its buffer go */
    forwardSplat: true,
    /** (the forward splat) the depth mismatch (relative) past which every splat round a pixel must disagree with it */
    splatReject: 0.1,
  };
  /** the jitter this frame was drawn with (render pixels, Camera.jitter's sense): for an app whose own ray marches
   *  build their rays without the camera's projection, to jitter them the same */
  jitter: [number, number] = [0, 0];
  /** the anti-aliased picture at the output size (a Ref: bind it where the source was; read its rgb — with sharpening
   *  off its alpha is the history's depth) */
  readonly out: Ref<Texture>;
  /** the run items: put them after the scene's last pass that should be anti-aliased */
  readonly items: RunEntry[];
  readonly hist: PingPong<Texture>;
  readonly sharp: Texture | null;
  readonly u: UniformBuffer<any>;
  /** whether this Taau carries its history forward (kit.caps.atomic64 when made) */
  readonly splat: boolean;
  private resolveC: Compute;
  private splatC: Compute | null = null;
  private splatClear: RunEntry = null;
  private splatNone: StorageBuffer | null = null;
  private splatBuf: StorageBuffer | null = null;
  private splatBytes = 0;
  private splatLive = false;
  private label: string;
  private sharpC: Compute | null;
  private view: View;
  // (last frame's unjittered projection, rotation and position, in doubles: the reprojection is made from the camera's
  // step, never from world positions — two thousand kilometres up, a float's world position is ~12 cm coarse)
  private prevP = new Float64Array(16);
  private prevR = new Float64Array(9);
  private prevPos = [0, 0, 0];
  private toCur = new Float64Array(16);
  private toPrev = new Float64Array(16);
  private have = false;
  private dropNext = true;
  private histSize = [0, 0];
  private index = 0;
  private cuts = -1;
  private seams = -1;
  private shifted = [0, 0, 0];

  private jump: { metres: number; rel: number; turn: number } | null;
  private lastPos: number[] | null = null;
  private lastStep = 0;
  private lastFwd: number[] | null = null;

  /** src: the scene's colour at the render size (single-sample: an MSAA scene's resolve target), or a Ref to it;
   *  depth: its depth (depth32float — the resolved one, or the multisampled one itself) */
  constructor(private kit: Kit, readonly src: Texture | Ref<Texture>, readonly depth: Texture, opts: TaauOptions = {}) {
    const k = kit, label = opts.label ?? 'taau', size = opts.output ?? 'canvas';
    this.label = label;
    this.view = opts.view ?? k.mainView;
    const tex = (l: string) => k.texture({ label: l, format: 'rgba16float', size, usage: ['storage', 'sample', 'copy-src'] });
    this.hist = k.pingpong((i) => tex(`${label}.hist${i}`), `${label}.hist`);
    this.sharp = opts.sharpen === false ? null : tex(`${label}.sharp`);
    this.jump = opts.jump === undefined ? { metres: 10, rel: 4, turn: 0.45 } : opts.jump;
    this.u = k.uniforms(taauShader.structs.Taau, label);
    const on = () => this.params.on;
    const threads = () => [this.hist.a.width, this.hist.a.height];
    // (an MSAA scene's depth read straight from its first sample: no resolve needed)
    const ms = depth.samples > 1;
    this.velocity = opts.motion ? null : opts.velocity ?? null;
    const mo = opts.motion ?? null;
    if (mo && mo.samples !== depth.samples) throw new Error(`Taau: the motion target has ${mo.samples} sample(s), the depth ${depth.samples}: give it the scene pass's sample count (it is one of that pass's targets)`);
    this.motion = mo;
    const rm = opts.reactive ?? null;
    if (rm && rm.samples > 1) throw new Error(`Taau: the reactive mask has ${rm.samples} samples: give it the single-sample texture that the passes' multisampled mask resolves into`);
    this.reactive = rm;
    // (a motion target: its own shader file, so an app without one is given the same code as before; read like the
    // depth, its first sample when multisampled)
    const bind: Record<string, unknown> = { T: this.u, taauSrc: src, [ms ? 'taauDepthMS' : 'taauDepth']: depth, taauHist: this.hist.read, taauOut: this.hist.write };
    if (mo) bind[mo.samples > 1 ? 'taauMotionMS' : 'taauMotion'] = mo;
    else bind.taauVel = opts.velocity ?? k.texture({ label: `${label}.noVelocity`, format: 'rg16float', size: [1, 1], usage: ['sample'] });
    if (rm) bind.taauReactive = rm;
    // (the forward splat: its resolves read the splat buffer — or a stand-in while it sleeps — and only a device with
    // the feature compiles taau_splat64.wgsl at all)
    this.splat = !!k.caps?.atomic64;
    const splatRef = this.splat ? new Ref<StorageBuffer>(() => this.splatBuf ?? this.splatNone!, `${label}.splat`) : null;
    if (splatRef) {
      this.splatNone = k.storage({ label: `${label}.splat.none`, size: 16, usage: ['storage'] });
      bind.taauSplat = splatRef;
    }
    // (resolve, resolveObj with a motion target; R with a reactive mask; MS reading a multisampled depth; S reading the
    // forward splat)
    const entry = `resolve${this.splat ? 'S' : ''}${mo ? 'Obj' : ''}${rm ? 'R' : ''}${ms ? 'MS' : ''}`;
    this.resolveC = k.compute(this.splat ? taauSplatShader : rm ? taauReactiveShader : mo ? taauMotionShader : taauShader, { label: `${label}.resolve`, entry, view: this.view, enabled: on, threads, bind: bind as never });
    if (splatRef) {
      this.splatClear = k.raw((enc) => { if (this.splatLive && this.splatBuf) enc.clearBuffer(this.splatBuf.gpu, 0, this.splatBytes); }, `${label}.splat.clear`);
      const sz = () => deref(this.src) as Texture;
      this.splatC = k.compute(taauSplatShader, {
        label: `${label}.splat`, entry: 'splat', view: this.view, enabled: () => on() && this.splatLive,
        threads: () => [sz().width, sz().height],
        bind: { T: this.u, taauSrc: src, taauHist: this.hist.read, taauSplatW: splatRef } as never,
      });
    }
    this.sharpC = this.sharp ? k.compute(taauShader, {
      label: `${label}.sharpen`, entry: 'sharpen', view: this.view, threads, enabled: () => on() && this.params.sharpen > 0,
      bind: { T: this.u, sharpSrc: this.hist.read, sharpOut: this.sharp },
    }) : null;
    const swap = new RunAction(() => { if (this.params.on) this.hist.flip(); }, `${label}.swap`);
    this.out = new Ref(() => (!this.params.on ? deref(this.src) as Texture : this.sharp && this.params.sharpen > 0 ? this.sharp : this.hist.current), `${label}.out`);
    this.items = this.splat
      ? [new RunAction(() => this.begin(), `${label}.begin`), this.splatClear, this.splatC, this.resolveC, swap, this.sharpC]
      : [new RunAction(() => this.begin(), `${label}.begin`), this.resolveC, swap, this.sharpC];
    // (a Ref source is bound as given: resolved each run, so it may switch — the motion blur's output or the scene's)
  }

  private velocity: Texture | null;
  /** the motion target the moving draws write (TaauOptions.motion), or null */
  readonly motion: Texture | null;
  /** the reactive mask the moving translucent draws write (TaauOptions.reactive), or null */
  readonly reactive: Texture | null;

  /** drop the history (a camera cut, a teleport): the next frame starts it over */
  cut() { this.dropNext = true; }

  /** the world's origin moved by d this frame (a floating origin: what was at p is drawn at p − d now), so last
   *  frame's matrix is carried over to the new origin and the history still lines up */
  shift(dx: number, dy: number, dz: number) { this.shifted[0] += dx; this.shifted[1] += dy; this.shifted[2] += dz; }

  // (a jump: this frame's step far past the last one's, or a sharp turn — Camera.cut() not called)
  private jumped(cam: { position: ArrayLike<number>; forward: ArrayLike<number> }) {
    const p = cam.position, f = cam.forward, J = this.jump;
    let hop = false;
    if (J && this.lastPos && this.lastFwd) {
      const step = Math.hypot(p[0] - this.lastPos[0], p[1] - this.lastPos[1], p[2] - this.lastPos[2]);
      const dot = f[0] * this.lastFwd[0] + f[1] * this.lastFwd[1] + f[2] * this.lastFwd[2];
      hop = (step > J.metres && step > J.rel * Math.max(this.lastStep, 1e-3)) || Math.acos(Math.max(-1, Math.min(1, dot))) > J.turn;
      this.lastStep = step;
    }
    this.lastPos = [p[0], p[1], p[2]];
    this.lastFwd = [f[0], f[1], f[2]];
    return hop;
  }

  /** the jitter the next frame uses, render pixels (Halton 2, 3 about the pixel's centre) */
  private nextJitter(): [number, number] {
    const n = Math.max(1, Math.round(this.params.phases));
    this.index = (this.index % n) + 1;
    return [halton(this.index, 2) - 0.5, halton(this.index, 3) - 0.5];
  }

  // (at the items' place in the run: this frame's matrices have been made with the camera's current jitter)
  private begin() {
    const cam = this.view.camera, P = this.params;
    if (!P.on) { cam.jitter = [0, 0]; this.have = false; this.splatLive = false; return; }
    const w = this.view.width, h = this.view.height;
    // this frame's projection with and without its jitter (Camera.update writes it into the projection)
    _Pj.set(cam.proj); _Pu.set(cam.proj);
    const jx = (cam.jitter[0] * 2) / w, jy = (cam.jitter[1] * 2) / h;
    if (cam.ortho) { _Pu[12] -= jx; _Pu[13] -= jy; } else { _Pu[8] += jx; _Pu[9] += jy; }
    const V = cam.view;
    _R[0] = V[0]; _R[1] = V[1]; _R[2] = V[2];
    _R[3] = V[4]; _R[4] = V[5]; _R[5] = V[6];
    _R[6] = V[8]; _R[7] = V[9]; _R[8] = V[10];
    const px = cam.position[0], py = cam.position[1], pz = cam.position[2];
    const hw = this.hist.a.width, hh = this.hist.a.height;
    // (a camera cut — Camera.cut() — a seam in the picture — Camera.seam() — a jump, or a new output size starts the
    // history over)
    const drop = this.dropNext || !this.have || hw !== this.histSize[0] || hh !== this.histSize[1] || cam.cuts !== this.cuts || cam.seams !== this.seams || this.jumped(cam);
    this.cuts = cam.cuts; this.seams = cam.seams;
    this.histSize[0] = hw; this.histSize[1] = hh;
    const iPj = inv4(_Pj, _iPj);
    mul4(_Pu, iPj, this.toCur);
    if (this.have) {
      // the camera's step: last frame's view times this frame's inverse = [Rp·Rcᵀ | Rp·(pc − pp + shift)]
      const Rp = this.prevR, d = this.shifted;
      const tx = px - this.prevPos[0] + d[0], ty = py - this.prevPos[1] + d[1], tz = pz - this.prevPos[2] + d[2];
      _S.fill(0);
      // (R as stored: column-major 3×3, R[c*3+r]; Rp·Rcᵀ: (r, c) = Σk Rp(r,k)·Rc(c,k))
      for (let r = 0; r < 3; r++) {
        for (let c = 0; c < 3; c++) {
          let v = 0;
          for (let k = 0; k < 3; k++) v += Rp[k * 3 + r] * _R[k * 3 + c];
          _S[c * 4 + r] = v;
        }
        _S[12 + r] = Rp[r] * tx + Rp[3 + r] * ty + Rp[6 + r] * tz;
      }
      _S[15] = 1;
      mul4(this.prevP, mul4(_S, iPj, _SP), this.toPrev);
    } else this.toPrev.set(this.toCur);
    // (the forward splat: on a cut there's no last frame to carry, and past its budget it sleeps)
    const live = this.splat && this.have && !drop && this.splatReady(P.forwardSplat);
    if (live) {
      // (last frame's projection, before it's replaced below)
      taauForwardSplat(this.prevP, _S, _Pj, _fwd, _fwdTo);
      _fwd32.set(_fwd); _fwdTo32.set(_fwdTo);
    }
    this.splatLive = live;
    this.shifted[0] = 0; this.shifted[1] = 0; this.shifted[2] = 0;
    this.prevP.set(_Pu); this.prevR.set(_R);
    this.prevPos[0] = px; this.prevPos[1] = py; this.prevPos[2] = pz;
    const E = typeof P.exposure === 'function' ? P.exposure() : P.exposure;
    this.jitter[0] = cam.jitter[0]; this.jitter[1] = cam.jitter[1];
    _toCur32.set(this.toCur); _toPrev32.set(this.toPrev);
    this.u.set({
      toCur: _toCur32, toPrev: _toPrev32,
      jitter: [cam.jitter[0], cam.jitter[1], drop ? 1 : 0, Math.min(1, Math.max(0, P.sharpen))],
      k: [P.feedback, P.clip, P.antiFlicker, P.debug ? 1 : 0],
      o: [this.velocity ? 1 : 0, E > 0 && isFinite(E) ? E : 1, cam.ortho ? 1 : 0, Math.max(0, P.depthReject)],
      m: [Math.max(0, P.motionMatch), Math.max(0, P.reactive), Math.min(1, Math.max(0, P.reactiveMax)), Math.min(1, Math.max(0, P.stability))],
      iw: [iPj[3], iPj[7], iPj[11], iPj[15]],
      fwd: live ? _fwd32 : _zero16, fwdTo: live ? _fwdTo32 : _zero16,
      sp: [live ? 1 : 0, Math.max(0, P.splatReject), HIST_FAR * 0.9, HIST_FAR * 0.999],
    });
    // (uploaded now: the encoder's commands are submitted after this write)
    this.u.upload();
    this.have = true;
    this.dropNext = false;
    cam.jitter = this.nextJitter();
  }

  // (the splat buffer at this frame's render size: made, grown or let go; false where the splat can't run)
  private splatReady(want: boolean) {
    const src = deref(this.src) as Texture;
    const bytes = want ? taauSplatBytes(src.width, src.height, this.kit.device?.limits) : 0;
    if (!bytes) { this.splatRelease(); return false; }
    if (this.splatBuf && this.splatBuf.size < bytes) this.splatRelease();
    this.splatBuf ??= this.kit.storage({ label: `${this.label}.splat`, size: bytes, usage: ['storage', 'copy-dst'] });
    this.splatBytes = bytes;
    return true;
  }
  private splatRelease() {
    if (this.splatBuf) { this.kit.release(this.splatBuf); this.splatBuf = null; }
    this.splatBytes = 0;
    this.splatLive = false;
  }

  /** the forward splat's buffer, bytes on the GPU now (0: none — no feature, off, asleep) */
  get splatMemory() { return this.splatBuf ? this.splatBuf.size : 0; }

  /** stop it for good: its passes and textures are freed (the camera left unjittered) */
  dispose() {
    this.view.camera.jitter = [0, 0];
    this.splatRelease();
    this.kit.release(this.resolveC, this.sharpC, this.splatC, this.splatNone, this.hist.a, this.hist.b, this.sharp, this.u);
    this.splatC = null; this.splatNone = null;
  }
}
