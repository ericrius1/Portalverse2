// The debug overlay (backquote ` or ?debug): frame stats and the GPU memory the kit holds, the passes that ran with
// on/off switches (ablation — the honest way to price a pass on a tiler) and GPU ms, pipelines and their compile times,
// a viewer for any texture, tweak sliders built from `// @range(…)` annotations in WGSL structs, and every error with
// its file:line. Whatever goes wrong in it is reported, never thrown into the frame.
import type { Kit } from './kit';
import type { UniformBuffer } from './resources';
import { Texture, TexView, isDepthFormat } from './resources';
import type { Draw, RenderPass } from './passes';
import viewerShader from '../shaders/viewer.wgsl';

const css = `
.weft-ov{position:fixed;top:8px;left:8px;z-index:99999;max-height:calc(100dvh - 16px);overflow:auto;width:340px;max-width:calc(100vw - 16px);box-sizing:border-box;
  font:11px/1.35 ui-monospace,SFMono-Regular,Menlo,monospace;color:#dfe6ee;background:rgba(12,14,20,.86);
  border:1px solid rgba(255,255,255,.12);border-radius:8px;padding:8px 10px;backdrop-filter:blur(6px);user-select:none}
.weft-ov h4{margin:8px 0 4px;font-size:10px;letter-spacing:.08em;text-transform:uppercase;color:#8fa3b8;font-weight:600}
.weft-ov table{width:100%;border-collapse:collapse}.weft-ov td{padding:1px 2px;white-space:nowrap}
.weft-ov td.n{text-align:right;color:#9fd3ff}.weft-ov tr.off td{opacity:.4}
.weft-ov input[type=range]{width:120px;height:12px;vertical-align:middle}
.weft-ov select,.weft-ov button{font:inherit;background:#232833;color:#dfe6ee;border:1px solid #3a4150;border-radius:4px;padding:1px 4px}
.weft-ov .row{display:flex;gap:6px;align-items:center;margin:2px 0}.weft-ov .row span.k{flex:1;overflow:hidden;text-overflow:ellipsis}
.weft-err{position:fixed;left:max(8px,env(safe-area-inset-left));right:max(8px,env(safe-area-inset-right));bottom:max(8px,env(safe-area-inset-bottom));z-index:100000;max-width:860px;max-height:65dvh;overflow:auto;box-sizing:border-box;overscroll-behavior:contain;touch-action:pan-y;
  font:11px/1.4 ui-monospace,Menlo,monospace;color:#ffd9d9;background:rgba(60,8,12,.92);border:1px solid #ff6b6b;
  border-radius:8px;padding:8px 10px;white-space:pre-wrap;overflow-wrap:anywhere}
.weft-err b{color:#fff}.weft-err button{font:inherit;background:none;color:#fff;border:1px solid #a85c65;border-radius:5px;cursor:pointer;min-height:44px;padding:6px 10px;touch-action:manipulation}
.weft-err .weft-err-actions{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:8px;white-space:normal}
.weft-err .weft-err-summary{width:100%;text-align:left;border:0}
.weft-err pre{font:inherit;white-space:pre-wrap;overflow-wrap:anywhere;user-select:text;margin:0}`;

export class DebugOverlay {
  open = false;
  private root: HTMLDivElement | null = null;
  private errBox: HTMLDivElement | null = null;
  private disabled = new Set<string>();
  private lastUpdate = 0;
  private cpuMs = 16;
  private lastFrame = performance.now();
  private tweaks: { u: UniformBuffer<any>; label: string }[] = [];
  private stats: { name: string; fn: () => string }[] = [];
  private viewer: { tex: Texture | null; mip: number; layer: number; lo: number; hi: number; channel: number; size: number } = { tex: null, mip: 0, layer: 0, lo: 0, hi: 1, channel: 0, size: 0.32 };
  private viewerPass: RenderPass | null = null;
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  private viewerDraws: Record<string, Draw<any>> = {};
  private viewerU: UniformBuffer<any> | null = null;
  private errorsDismissed = false;
  private errorsExpanded = false;

  /** `toggles`: opened with ` (and by kit.debug); without it (a sibling kit) only its errors ever show */
  constructor(private kit: Kit, toggles = true) {
    if (!toggles) return;
    if (kit.debug) this.open = true;
    addEventListener('keydown', (e) => {
      if (e.code === 'Backquote' && !e.repeat) { this.open = !this.open; this.render(); }
    });
    queueMicrotask(() => this.render());
  }

  isEnabled(label: string) { return !this.disabled.has(label); }
  get viewerActive() { return this.open && !!this.viewer.tex; }

  /** a uniform buffer whose annotated fields get sliders */
  tweak(u: UniformBuffer<any>, label = u.label) { this.tweaks.push({ u, label }); this.render(); }
  /** a custom line in the stats block */
  stat(name: string, fn: () => string) { this.stats.push({ name, fn }); }

  frame(ran: string[]) {
    const now = performance.now();
    this.cpuMs = this.cpuMs * 0.9 + (now - this.lastFrame) * 0.1;
    this.lastFrame = now;
    if (!this.open || !this.root || now - this.lastUpdate < 250) return;
    this.lastUpdate = now;
    this.updateLive(ran);
  }

  errorsChanged() {
    this.errorsDismissed = false;
    this.renderErrors();
  }

  private renderErrors() {
    const errs = [...this.kit.errors.values()];
    if (!errs.length || this.errorsDismissed) { this.errBox?.remove(); this.errBox = null; return; }
    if (!this.errBox) {
      this.ensureStyle();
      this.errBox = document.createElement('div');
      this.errBox.className = 'weft-err';
      this.errBox.setAttribute('aria-label', 'GPU errors');
      // A tap/scroll in diagnostics must not also become a game input.
      for (const event of ['pointerdown', 'pointerup', 'click', 'keydown', 'keyup']) {
        this.errBox.addEventListener(event, (e) => e.stopPropagation());
      }
      document.body.appendChild(this.errBox);
    }
    const prod = (import.meta as unknown as { env?: { PROD?: boolean } }).env?.PROD;
    if (prod && !this.open && !this.errorsExpanded) {
      this.errBox.innerHTML = `<button type="button" class="weft-err-summary" aria-expanded="false">⚠ ${errs.length} GPU error${errs.length > 1 ? 's' : ''} — tap for details</button>`;
      this.errBox.querySelector('button')!.onclick = () => { this.errorsExpanded = true; this.renderErrors(); };
      return;
    }
    const size = this.kit.size;
    const context = `${errs.length} GPU error${errs.length > 1 ? 's' : ''} · ${(1000 / this.cpuMs).toFixed(0)} fps · ${size.render[0]}×${size.render[1]}\n${navigator.userAgent}`;
    const report = context + '\n\n' + errs.map((e) => `${e.kind} · ${e.label}\n${e.message}`).join('\n\n');
    this.errBox.innerHTML = '<div class="weft-err-actions"><button type="button" data-copy>Copy details</button><button type="button" data-dismiss>Close errors</button></div>' +
      `<pre>${esc(report)}</pre>`;
    this.errBox.querySelector<HTMLButtonElement>('[data-dismiss]')!.onclick = () => { this.errorsDismissed = true; this.renderErrors(); };
    this.errBox.querySelector<HTMLButtonElement>('[data-copy]')!.onclick = async (e) => {
      const b = e.currentTarget as HTMLButtonElement;
      try { await navigator.clipboard.writeText(report); b.textContent = 'Copied'; }
      catch { b.textContent = 'Select text to copy'; }
    };
  }

  private ensureStyle() {
    if (document.getElementById('weft-css')) return;
    const s = document.createElement('style');
    s.id = 'weft-css';
    s.textContent = css;
    document.head.appendChild(s);
  }

  private render() {
    this.renderErrors();
    if (!this.open) { this.root?.remove(); this.root = null; return; }
    this.ensureStyle();
    if (!this.root) {
      this.root = document.createElement('div');
      this.root.className = 'weft-ov';
      document.body.appendChild(this.root);
      this.root.addEventListener('pointerdown', (e) => e.stopPropagation());
      this.root.addEventListener('keydown', (e) => e.stopPropagation());
    }
    const r = this.root;
    r.innerHTML = `<div class="row"><b>weft</b><span class="k"></span><button type="button" id="wo-close" aria-label="Close GPU diagnostics" style="min-height:44px;min-width:44px">✕</button></div><div id="wo-stats"></div>
      <div class="row"><span id="wo-mem"></span></div>
      <div id="wo-custom"></div>
      <h4>passes <span style="text-transform:none;font-weight:400">(click to switch off)</span></h4><table id="wo-passes"></table>
      <h4>pipelines</h4><div id="wo-pipes"></div>
      <h4>texture viewer</h4><div class="row"><select id="wo-tex"><option value="">—</option></select>
        <select id="wo-ch"><option value="0">rgb</option><option value="1">r</option><option value="2">g</option><option value="3">b</option><option value="4">a</option></select></div>
      <div class="row">range <input id="wo-lo" type="number" step="0.1" value="${this.viewer.lo}" style="width:54px"> <input id="wo-hi" type="number" step="0.1" value="${this.viewer.hi}" style="width:54px"> mip <input id="wo-mip" type="number" min="0" value="${this.viewer.mip}" style="width:36px"></div>
      <div id="wo-tweaks"></div>`;
    r.querySelector<HTMLButtonElement>('#wo-close')!.onclick = () => { this.open = false; this.render(); };
    const sel = r.querySelector<HTMLSelectElement>('#wo-tex')!;
    const texs = [...this.kit.textures].filter((t) => t.samples === 1 && (t.desc.dimension ?? '2d') === '2d');
    texs.forEach((t, i) => {
      const o = document.createElement('option');
      o.value = String(i);
      o.textContent = `${t.label} ${t.width}×${t.height} ${t.format}`;
      if (t === this.viewer.tex) o.selected = true;
      sel.appendChild(o);
    });
    sel.onchange = () => { this.viewer.tex = sel.value === '' ? null : texs[Number(sel.value)]; this.viewer.mip = 0; };
    const ch = r.querySelector<HTMLSelectElement>('#wo-ch')!;
    ch.value = String(this.viewer.channel);
    ch.onchange = () => { this.viewer.channel = Number(ch.value); };
    const num = (id: string, k: 'lo' | 'hi' | 'mip') => {
      const el = r.querySelector<HTMLInputElement>(id)!;
      el.oninput = () => { this.viewer[k] = Number(el.value); };
    };
    num('#wo-lo', 'lo'); num('#wo-hi', 'hi'); num('#wo-mip', 'mip');
    this.renderTweaks(r.querySelector('#wo-tweaks')!);
    this.updateLive([]);
  }

  private updateLive(ran: string[]) {
    const r = this.root!;
    const p = this.kit.profiler;
    const s = this.kit.size;
    const mem = this.kit.memory();
    r.querySelector('#wo-stats')!.textContent = `${(1000 / this.cpuMs).toFixed(0)} fps · cpu ${this.cpuMs.toFixed(1)} · gpu ${p.frameMs.toFixed(2)} ms · ${s.render[0]}×${s.render[1]}`;
    r.querySelector('#wo-mem')!.textContent = `gpu memory ${mb(mem.total)} (textures ${mb(mem.textures)}, buffers ${mb(mem.buffers)})`;
    const stat = (fn: () => string) => { try { return fn(); } catch (e) { return `⚠ ${(e as Error).message}`; } };
    r.querySelector('#wo-custom')!.innerHTML = this.stats.map((x) => `<div class="row"><span class="k">${esc(x.name)}</span><span>${esc(stat(x.fn))}</span></div>`).join('');
    const names = [...new Set([...ran, ...this.disabled])];
    if (ran.length) {
      const t = r.querySelector('#wo-passes')!;
      t.innerHTML = names.map((n) => `<tr data-n="${esc(n)}" class="${this.disabled.has(n) ? 'off' : ''}" style="cursor:pointer"><td>${this.disabled.has(n) ? '☐' : '☑'} ${esc(n)}</td><td class="n">${p.ms.has(n) && !this.disabled.has(n) ? p.ms.get(n)!.toFixed(2) : ''}</td></tr>`).join('');
      t.querySelectorAll('tr').forEach((tr) => {
        tr.onclick = () => {
          const n = tr.dataset.n!;
          if (this.disabled.has(n)) this.disabled.delete(n); else this.disabled.add(n);
        };
      });
    }
    const pipes = this.kit.pipelines;
    const failed = pipes.filter((x) => x.error).length;
    const distinct = new Set(pipes.map((x) => x.entry ?? x)).size;
    // (the slowest compiles: a record sharing another's compile only waited for it; ×n, the records sharing one)
    const slow = pipes.filter((x) => !x.shared).sort((a, b) => b.ms - a.ms).slice(0, 4);
    const users = (x: (typeof pipes)[number]) => (x.entry && x.entry.users.size > 1 ? ` ×${x.entry.users.size}` : '');
    r.querySelector('#wo-pipes')!.innerHTML = `${pipes.length} pipelines${distinct < pipes.length ? ` (${distinct} distinct)` : ''}${failed ? `, <b style="color:#ff8a8a">${failed} failed</b>` : ''} · slowest: ` +
      slow.map((x) => `${esc(x.label)} ${x.ms.toFixed(0)}ms${users(x)}`).join(', ');
  }

  private renderTweaks(el: HTMLElement) {
    el.innerHTML = '';
    for (const { u, label } of this.tweaks) {
      const fields = u.def.fields.filter((f) => f.range || f.color);
      if (!fields.length) continue;
      const h = document.createElement('h4');
      h.textContent = label;
      el.appendChild(h);
      for (const f of fields) {
        const cur = u.get(f.name);
        const comps = Array.isArray(cur) ? (cur as number[]) : [cur as number];
        if (f.color) {
          const row = document.createElement('div');
          row.className = 'row';
          row.innerHTML = `<span class="k">${esc(f.name)}</span>`;
          const inp = document.createElement('input');
          inp.type = 'color';
          inp.value = '#' + comps.slice(0, 3).map((c) => Math.round(Math.pow(Math.min(1, Math.max(0, c)), 1 / 2.2) * 255).toString(16).padStart(2, '0')).join('');
          inp.oninput = () => {
            const hex = inp.value.slice(1);
            const rgb = [0, 2, 4].map((i) => Math.pow(parseInt(hex.slice(i, i + 2), 16) / 255, 2.2));
            u.set({ [f.name]: rgb });
          };
          row.appendChild(inp);
          el.appendChild(row);
          continue;
        }
        const [lo, hi, step] = f.range!;
        comps.forEach((c, i) => {
          const row = document.createElement('div');
          row.className = 'row';
          row.innerHTML = `<span class="k">${esc(f.name)}${comps.length > 1 ? '.' + 'xyzw'[i] : ''}</span>`;
          const inp = document.createElement('input');
          inp.type = 'range';
          inp.min = String(lo); inp.max = String(hi); inp.step = String(step ?? (hi - lo) / 200);
          inp.value = String(c);
          const out = document.createElement('span');
          out.textContent = Number(c).toFixed(3);
          inp.oninput = () => {
            const v = Number(inp.value);
            out.textContent = v.toFixed(3);
            if (comps.length > 1) { const arr = (u.get(f.name) as number[]).slice(); arr[i] = v; u.set({ [f.name]: arr }); }
            else u.set({ [f.name]: v });
          };
          row.append(inp, out);
          el.appendChild(row);
        });
      }
    }
  }

  // ------------------------------------------------------------ texture viewer
  /** draws the chosen texture over the frame (a texture it can't show is reported and let go) */
  encodeViewer(enc: GPUCommandEncoder) {
    const t = this.viewer.tex;
    if (!t) return;
    if (t.destroyed) { this.viewer.tex = null; return; }
    try { this.viewTexture(enc, t); } catch (e) { this.kit.report('viewer', t.label, (e as Error).message); this.viewer.tex = null; }
  }
  private viewTexture(enc: GPUCommandEncoder, t: Texture) {
    const kind = isDepthFormat(t.format) ? 'depth' : /uint/.test(t.format) ? 'uint' : 'float';
    if (!this.viewerPass) {
      const k = this.kit;
      this.viewerU = k.uniforms(viewerShader.structs.Viewer, 'weft.viewer');
      this.viewerPass = k.pass({
        label: 'weft.viewer', color: [{ target: 'screen', clear: false }],
        viewport: () => {
          const [w, h] = k.size.canvas;
          const vw = Math.round(w * this.viewer.size);
          const vh = Math.round(vw * (this.viewer.tex ? this.viewer.tex.height / this.viewer.tex.width : 1));
          return [w - vw - 8, h - vh - 8, vw, vh];
        },
      });
    }
    const src = t.layers > 1 ? t.layer(0) : t;
    const mip = Math.min(this.viewer.mip, t.mips - 1);
    const bindName = kind === 'depth' ? 'dtex' : kind === 'uint' ? 'utex' : 'tex';
    // (one draw per binding class: depth a depth layout, uint a uint one…)
    const key = kind;
    let d = this.viewerDraws[key];
    const value = src instanceof TexView ? src : mip > 0 ? new TexView(t, { baseMipLevel: 0, mipLevelCount: t.mips }) : t;
    if (!d) {
      d = this.viewerPass.fullscreen(viewerShader, { label: 'weft.viewer.' + key, fragment: 'fs_' + kind, bind: { viewer: this.viewerU!, [bindName]: value } });
      this.viewerDraws[key] = d;
    } else d.set(bindName as never, value);
    for (const [k, dd] of Object.entries(this.viewerDraws)) dd.enabled = k === key;
    this.viewerU!.set({ lo: this.viewer.lo, hi: this.viewer.hi, channel: this.viewer.channel, mip });
    this.viewerU!.upload();
    if (!d.pipe.pipeline) return;
    this.viewerPass.encode(enc);
  }
}

const esc = (s: string) => s.replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]!);
const mb = (bytes: number) => `${(bytes / (1024 * 1024)).toFixed(bytes < 10 * 1024 * 1024 ? 1 : 0)} MB`;
