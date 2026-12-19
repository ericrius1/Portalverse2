// Vite plugin: `import shader from './thing.wgsl'` → a weft Shader (code + reflection), with hot reload.
// Each shader module self-accepts; weft's runtime registry updates the shader object in place, and the kit rebuilds
// only the pipelines made from it, so simulations keep running through a shader edit. Editing an included file updates
// every shader that includes it.
//
//   import { weft } from '@portalverse/weft/vite';
//   export default defineConfig({ plugins: [weft()] });
//
// `#include "weft/…"` always resolves to this package's shader library; `libs` adds more prefixes, each a directory or
// a package name (its shader directory is the package.json's `weft.shaders` field, else `shaders/`).
import type { Plugin, ModuleNode } from 'vite';
import { readdirSync, statSync, readFileSync, mkdirSync, writeFileSync, existsSync, rmSync, renameSync, promises as fsp } from 'node:fs';
import { join, dirname, resolve, isAbsolute, relative, sep } from 'node:path';
import { createHash } from 'node:crypto';
import { fileURLToPath } from 'node:url';
import { createRequire } from 'node:module';
import { availableParallelism } from 'node:os';
import { Worker } from 'node:worker_threads';
import { compileWgsl, writeDeclaration, manifestEntry, buildShaderManifest, type CompiledShader, type CompileOptions, type ShaderManifest, type ShaderManifestEntry } from './wgsl.js';
export { buildShaderManifest, manifestEntry, type ShaderManifest, type ShaderManifestEntry };
import { splitDeclarations } from './lean.js';

export interface WeftOptions {
  /** prefix → a directory, or a package whose shaders `#include "prefix/…"` reaches */
  libs?: Record<string, string>;
  /** the module the generated shader modules import `defineShader` from (default: this package's runtime) */
  runtime?: string;
  /** module specifier the generated .d.wgsl.ts files import types from (default '@portalverse/weft') */
  typesFrom?: string;
  /** write .d.wgsl.ts declarations next to the app's shaders (default true; never inside node_modules) */
  types?: boolean;
  /** import structs declared in project-local included .wgsl files instead of copying them into every .d.wgsl.ts (default false) */
  sharedTypes?: boolean;
  /** the browser given each shader's comment-free code, only what its entry points reach (plugin/lean.ts), so a
   *  change elsewhere in an included file leaves its pipelines in the browser's cache. Default true */
  lean?: boolean;
  /** wrap `@vertex` entry points taking `@builtin(instance_index)` with an override-gated Fibonacci reversed-Z
   *  micro-bias (`override WEFT_INST_BIAS: f32 = 0.0;`) for static non-indirect instanced draws. Default true */
  autoInstanceBias?: boolean;
  /** write a portable ShaderManifest JSON (`version: 1`, expanded WGSL + reflection + line map) on build:
   *  a path resolved from Vite `root` (e.g. `'dist/shaders.manifest.json'`), or `false` (default) */
  manifest?: string | false;
  /** where compiled shaders are kept between runs, keyed by their expanded source (an unchanged shader isn't parsed
   *  again): a directory resolved from Vite `root`, or `false` for none. Default `node_modules/.cache/weft-wgsl`.
   *  The environment's `WEFT_WGSL_CACHE` overrides it (a directory, or `0` for none) */
  cache?: string | false;
}

/** the cache's size kept: past this many entries the oldest half goes */
const CACHE_KEEP = 3000;

/** compile every file, across worker threads when there are enough to share (WEFT_WGSL_WORKERS: how many; 0 for
 *  none): the results by file, a file that doesn't compile left out */
export async function compileAll(files: string[], o: CompileOptions): Promise<Map<string, CompiledShader>> {
  const out = new Map<string, CompiledShader>();
  const want = process.env.WEFT_WGSL_WORKERS !== undefined ? Number(process.env.WEFT_WGSL_WORKERS) : Math.min(8, availableParallelism() - 1);
  const n = Math.min(Math.floor(files.length / 8), want);
  let url: URL | undefined = new URL('./wgsl-worker.js', import.meta.url);
  try { if (url.protocol !== 'file:' || !existsSync(fileURLToPath(url))) url = undefined; } catch { url = undefined; }
  if (!url || !(n >= 2)) {
    for (const f of files) { try { out.set(f, compileWgsl(f, o)); } catch { /* reported when imported */ } }
    return out;
  }
  let next = 0;
  await Promise.all(Array.from({ length: n }, () => new Promise<void>((done) => {
    const w = new Worker(url!, { workerData: o });
    const feed = () => {
      if (next < files.length) w.postMessage(files[next++]);
      else { void w.terminate(); done(); }
    };
    w.on('message', (m: { file: string; s?: CompiledShader }) => { if (m.s) out.set(m.file, m.s); feed(); });
    // (a worker that fails leaves its file to be compiled when it's imported)
    w.on('error', () => done());
    feed();
  })));
  return out;
}

function pruneCache(dir: string) {
  try {
    const names = readdirSync(dir).filter((f) => f.endsWith('.json'));
    if (names.length <= CACHE_KEEP) return;
    const aged = names.map((f) => { const p = join(dir, f); return { p, t: statSync(p).mtimeMs }; }).sort((a, b) => a.t - b.t);
    for (const { p } of aged.slice(0, aged.length - (CACHE_KEEP >> 1))) rmSync(p, { force: true });
  } catch { /* none yet */ }
}

export const PACKAGE = '@portalverse/weft';
/** this package's own shader library (dist/plugin/vite.js → shaders/) */
export const weftShaders = resolve(dirname(fileURLToPath(import.meta.url)), '../../shaders');

/** a lib given as a package name → its shader directory */
export function shaderDir(spec: string, root: string): string {
  if (isAbsolute(spec)) return spec;
  const req = createRequire(join(root, 'package.json'));
  const pkgJson = req.resolve(`${spec}/package.json`);
  const pkg = JSON.parse(readFileSync(pkgJson, 'utf8')) as { weft?: { shaders?: string } };
  return resolve(dirname(pkgJson), pkg.weft?.shaders ?? 'shaders');
}

const SKIP = new Set(['node_modules', 'dist', '.git', '.vercel', 'public', 'shots', '.data']);
function* walk(dir: string): Generator<string> {
  for (const name of readdirSync(dir)) {
    if (SKIP.has(name) || name.startsWith('.')) continue;
    const p = join(dir, name);
    const st = statSync(p);
    if (st.isDirectory()) yield* walk(p);
    else if (name.endsWith('.wgsl')) yield p;
  }
}

/** a path as Vite's module graph keys it: forward slashes. On Windows resolve() (and so an include's path) gives
 *  back-slashes, which never matched the graph's ids or a watcher's file: editing an #included file reloaded nothing */
export const posixPath = (p: string) => p.replace(/\\/g, '/');

/** what a compile depends on besides its sources: this plugin's own compiler (its built files' sizes and times) */
let compilerStamp: string | undefined;
function compilerSig(): string {
  if (compilerStamp !== undefined) return compilerStamp;
  const h = createHash('sha1');
  try {
    const here = dirname(fileURLToPath(import.meta.url));
    for (const f of ['vite.js', 'wgsl.js', 'lean.js', 'reflect.js']) {
      try { const st = statSync(join(here, f)); h.update(`${f}:${st.size}:${st.mtimeMs}|`); } catch { h.update(`${f}:-|`); }
    }
  } catch { /* unknown: a fresh key every run */ h.update(String(Date.now())); }
  return (compilerStamp = h.digest('hex'));
}

/** a dev server's compile kept with the modification time of every file it read (the shader and its includes): still
 *  good while none has changed, so an unchanged shader is neither read nor expanded again — across page loads in memory,
 *  across server starts on the disk (`<cache>/mtime/`) */
interface MtimeMemo { sig: string; stamps: [string, number][]; s: CompiledShader }

export function weft(opts: WeftOptions = {}): Plugin {
  let root = process.cwd();
  let isBuild = false;
  let libs: Record<string, string> = { weft: weftShaders };
  /** an included file (POSIX path) → the shader files (POSIX, as Vite's ids) that include it, directly or not */
  const includers = new Map<string, Set<string>>();
  // (every shader file loaded, and its modification time then: a rebuilt package's dist — files deleted and written
  // again, or renamed into place — can drop the watcher's hold on them, so a page load checks them itself)
  const seen = new Map<string, number>();
  const mtime = (f: string) => { try { return statSync(f).mtimeMs; } catch { return -1; } };
  const typesFrom = opts.typesFrom ?? PACKAGE;
  const runtime = opts.runtime ?? `${PACKAGE}/runtime`;
  let cacheDir: string | undefined;
  const compileOpts = (): CompileOptions => ({ root, libs, lean: opts.lean, autoInstanceBias: opts.autoInstanceBias, cache: cacheDir });
  // (a build compiles each shader once: the start's pass, kept for its load. A dev server compiles again on every load,
  // as files change, from the disk cache when the source is unchanged)
  const memo = new Map<string, CompiledShader>();
  // (a dev server: each compile kept by its files' modification times, in memory and on the disk — see MtimeMemo)
  const devMemo = new Map<string, MtimeMemo>();
  let memoSig = '';
  const memoDir = () => (cacheDir ? join(cacheDir, 'mtime') : undefined);
  const memoFile = (k: string) => join(memoDir()!, createHash('sha1').update(k).digest('hex') + '.json');
  const fresh = (m: MtimeMemo | undefined): m is MtimeMemo =>
    !!m && m.sig === memoSig && m.stamps.length > 0 && m.stamps.every(([f, t]) => t >= 0 && mtime(f) === t);
  const memoRead = (k: string): MtimeMemo | undefined => {
    const m = devMemo.get(k);
    if (m) return m;
    if (!memoDir()) return undefined;
    try { return JSON.parse(readFileSync(memoFile(k), 'utf8')) as MtimeMemo; } catch { return undefined; }
  };
  /** (the warm pass) the same, read without holding the server's event loop */
  const memoReadAsync = async (k: string): Promise<MtimeMemo | undefined> => {
    const m = devMemo.get(k);
    if (m) return m;
    if (!memoDir()) return undefined;
    try { return JSON.parse(await fsp.readFile(memoFile(k), 'utf8')) as MtimeMemo; } catch { return undefined; }
  };
  /** keep a dev compile (`before`: the shader file's time as the compile began; a file saved meanwhile isn't kept) */
  const remember = (file: string, s: CompiledShader, before: number) => {
    const k = posixPath(resolve(file));
    const stamps: [string, number][] = [file, ...s.includes].map((f) => [f, mtime(f)]);
    if (stamps[0][1] !== before || stamps.some(([, t]) => t < 0)) { devMemo.delete(k); return; }
    const m: MtimeMemo = { sig: memoSig, stamps, s };
    devMemo.set(k, m);
    const dir = memoDir();
    if (!dir) return;
    try {
      mkdirSync(dir, { recursive: true });
      const out = memoFile(k), tmp = `${out}.${process.pid}.${Math.random().toString(36).slice(2)}.tmp`;
      writeFileSync(tmp, JSON.stringify(m));
      renameSync(tmp, out);
    } catch { /* kept in memory only */ }
  };
  /** forget a file's dev compile, and every shader's that includes it */
  const forget = (file: string) => {
    const f = posixPath(file);
    devMemo.delete(f);
    for (const entry of includers.get(f) ?? []) devMemo.delete(posixPath(resolve(entry)));
  };
  const compile = (file: string) => {
    if (isBuild) {
      const k = resolve(file);
      const hit = memo.get(k);
      if (hit) return hit;
      const s = compileWgsl(file, compileOpts());
      memo.set(k, s);
      return s;
    }
    const k = posixPath(resolve(file));
    const m = memoRead(k);
    if (fresh(m)) { devMemo.set(k, m); return m.s; }
    const before = mtime(file);
    const s = compileWgsl(file, compileOpts());
    remember(file, s, before);
    return s;
  };
  /** a dev server's start: every shader compiled (from the memo where unchanged) and its declaration written, in the
   *  background once the server's listening — never held up for it (608 files: seconds, the server's start waited on
   *  them) — and a few files at a time, the server's requests answered between them. The memo it leaves makes the
   *  first page load's shader imports reads, not compiles */
  let warming: Promise<void> | null = null;
  const devWarm = () => {
    if (warming || opts.types === false || process.env.WEFT_WGSL_WARM === '0') return warming;
    warming = (async () => {
      const t0 = Date.now();
      if (cacheDir) pruneCache(cacheDir);
      const breathe = () => new Promise<void>((r) => setImmediate(r));
      const files = [...walk(root)];
      const todo: string[] = [];
      let reused = 0, n = 0;
      for (const f of files) {
        const k = posixPath(resolve(f)), m = await memoReadAsync(k);
        if (fresh(m)) {
          devMemo.set(k, m);
          reused++;
          // (unchanged, and so is its declaration: written again only where it's gone)
          if (!existsSync(f.replace(/\.wgsl$/, '.d.wgsl.ts'))) { try { declare(f, m.s); } catch { /* reported when imported */ } }
        } else todo.push(f);
        if (++n % 8 === 0) await breathe();
      }
      const before = new Map(todo.map((f) => [f, mtime(f)]));
      const done = await compileAll(todo, compileOpts());
      n = 0;
      for (const f of todo) {
        const s = done.get(f);
        if (!s) continue;
        remember(f, s, before.get(f)!);
        try { declare(f, s); } catch { /* reported when imported */ }
        if (++n % 8 === 0) await breathe();
      }
      if (process.env.WEFT_WGSL_LOG !== '0') console.log(`[weft] ${files.length} shaders warmed in the background: ${reused} unchanged, ${done.size} compiled (${Date.now() - t0} ms)`);
    })().catch(() => { /* each one reported when imported */ });
    return warming;
  };
  const declare = (file: string, s: CompiledShader, fromLoad = false) => {
    if (opts.types === false || file.includes('/node_modules/') || file.includes('\\node_modules\\')) return;
    // A sibling Vite app owns its declarations. Importing its shaders must
    // not rewrite their source paths every time the two apps build in turn.
    if (s.id.startsWith('../')) return;
    // Pure #include libraries (no entry points, no structs, no bindings) never need a stub unless imported directly.
    if (!fromLoad && !s.reflect.entries.length && !Object.keys(s.reflect.structs).length && !Object.keys(s.reflect.bindings).length) return;
    writeDeclaration(file, s, typesFrom, { file, root, sharedTypes: opts.sharedTypes });
  };
  // Production build deduplication pools: identical reflection StructLayouts and top-level WGSL declarations
  // (e.g. shared #include structs & helper functions) become shared virtual modules so Rollup emits them once.
  const sharedStructs = new Map<string, string>();
  const sharedDecls = new Map<string, string>();
  const manifestMap = new Map<string, ShaderManifestEntry>();
  let buildFailed = false;
  const hashOf = (s: string) => createHash('sha1').update(s).digest('hex').slice(0, 12);
  const STRUCT_MIN = 150;
  const DECL_MIN = 120;
  const V_STRUCT = 'virtual:weft-s/';
  const V_DECL = 'virtual:weft-d/';

  const moduleCode = (s: Omit<CompiledShader, 'includes' | 'structFiles'> & { error?: string }) => {
    if (!isBuild || s.error) {
      return `import { defineShader } from ${JSON.stringify(runtime)};\n` +
        `export default /*#__PURE__*/ defineShader(${JSON.stringify(s)});\n` +
        `if (import.meta.hot) import.meta.hot.accept();\n`;
    }
    const imports: string[] = [`import { defineShader } from ${JSON.stringify(runtime)};`];
    const seenS = new Map<string, string>();
    const seenD = new Map<string, string>();
    let si = 0, di = 0;

    // 1. Deduplicate large StructLayouts in reflect.structs
    const structEntries: string[] = [];
    for (const [name, layout] of Object.entries(s.reflect.structs)) {
      const json = JSON.stringify(layout);
      if (json.length >= STRUCT_MIN) {
        const h = hashOf(json);
        sharedStructs.set(h, json);
        let id = seenS.get(h);
        if (!id) { id = `_s${si++}`; seenS.set(h, id); imports.push(`import ${id} from ${JSON.stringify(V_STRUCT + h)};`); }
        structEntries.push(`${JSON.stringify(name)}:${id}`);
      } else {
        structEntries.push(`${JSON.stringify(name)}:${json}`);
      }
    }

    // 2. Deduplicate large top-level WGSL declarations verbatim (concatenation === s.code)
    const codeExprs: string[] = [];
    let lit = '';
    const flushLit = () => { if (lit) { codeExprs.push(JSON.stringify(lit)); lit = ''; } };
    for (const part of splitDeclarations(s.code)) {
      if (part.length >= DECL_MIN) {
        flushLit();
        const h = hashOf(part);
        sharedDecls.set(h, part);
        let id = seenD.get(h);
        if (!id) { id = `_d${di++}`; seenD.set(h, id); imports.push(`import ${id} from ${JSON.stringify(V_DECL + h)};`); }
        codeExprs.push(id);
      } else {
        lit += part;
      }
    }
    flushLit();
    const codeExpr = codeExprs.length ? codeExprs.join('+') : '""';

    const { structs: _st, ...restReflect } = s.reflect;
    const reflectExpr = `{structs:{${structEntries.join(',')}},bindings:${JSON.stringify(restReflect.bindings)},entries:${JSON.stringify(restReflect.entries)},overrides:${JSON.stringify(restReflect.overrides)}}`;
    return `${imports.join('\n')}\n` +
      `export default /*#__PURE__*/ defineShader({id:${JSON.stringify(s.id)},label:${JSON.stringify(s.label)},code:${codeExpr},files:${JSON.stringify(s.files)},runs:${JSON.stringify(s.runs)},reflect:${reflectExpr}});\n`;
  };

  return {
    name: 'weft-wgsl',
    enforce: 'pre',
    // packages import .wgsl files, which only this plugin understands: keep them out of the dependency pre-bundle
    config: () => ({ optimizeDeps: { exclude: [PACKAGE] } }),
    configResolved(c) {
      root = c.root;
      isBuild = c.command === 'build';
      libs = { weft: weftShaders };
      for (const [k, v] of Object.entries(opts.libs ?? {})) libs[k] = shaderDir(v, root);
      const env = process.env.WEFT_WGSL_CACHE;
      cacheDir = opts.cache === false || env === '0' ? undefined
        : env ? resolve(env) : resolve(root, typeof opts.cache === 'string' ? opts.cache : 'node_modules/.cache/weft-wgsl');
      memoSig = createHash('sha1').update(compilerSig()).update(JSON.stringify({ root: posixPath(root), libs: Object.entries(libs).map(([k, v]) => [k, posixPath(v)]), lean: opts.lean, autoInstanceBias: opts.autoInstanceBias })).digest('hex');
    },
    async buildStart() {
      sharedStructs.clear();
      sharedDecls.clear();
      manifestMap.clear();
      memo.clear();
      buildFailed = false;
      // (a dev server warms its shaders in the background once it's listening: configureServer, devWarm)
      if (!isBuild) return;
      if (opts.types === false) return;
      if (cacheDir) pruneCache(cacheDir);
      const files = [...walk(root)];
      const done = await compileAll(files, compileOpts());
      for (const f of files) {
        const s = done.get(f);
        if (!s) continue;
        if (isBuild) memo.set(resolve(f), s);
        try { declare(f, s); } catch { /* reported when imported */ }
      }
    },
    resolveId(id) {
      if (id.startsWith(V_STRUCT) || id.startsWith(V_DECL)) return `\0${id}`;
      return null;
    },
    load(id) {
      if (id.startsWith(`\0${V_STRUCT}`)) {
        const json = sharedStructs.get(id.slice(V_STRUCT.length + 1));
        return json !== undefined ? `export default ${json};\n` : null;
      }
      if (id.startsWith(`\0${V_DECL}`)) {
        const text = sharedDecls.get(id.slice(V_DECL.length + 1));
        return text !== undefined ? `export default ${JSON.stringify(text)};\n` : null;
      }
      const [file, query] = id.split('?');
      if (!file.endsWith('.wgsl') || (query && /raw|url/.test(query))) return null;
      try {
        const s = compile(file);
        const me = posixPath(file);
        seen.set(me, mtime(file));
        for (const inc of s.includes) {
          const key = posixPath(inc);
          seen.set(key, mtime(inc));
          this.addWatchFile(inc);
          let set = includers.get(key);
          if (!set) includers.set(key, (set = new Set()));
          set.add(me);
        }
        declare(file, s, true);
        if (isBuild && opts.manifest) manifestMap.set(s.id, manifestEntry(s));
        const { includes: _i, structFiles: _sf, ...rest } = s;
        return moduleCode(rest);
      } catch (e) {
        const msg = (e as Error).message;
        if (isBuild) this.error(msg);
        this.warn(msg);
        const id0 = file.startsWith(root) ? file.slice(root.length + 1) : file;
        return moduleCode({ id: id0, label: id0.split('/').pop()!, code: '', files: [id0], runs: [], error: msg,
          reflect: { structs: {}, bindings: {}, entries: [], overrides: {} } });
      }
    },
    buildEnd(err) {
      if (err) buildFailed = true;
    },
    closeBundle(err) {
      if (err || buildFailed || !isBuild || !opts.manifest) return;
      const outPath = resolve(root, opts.manifest);
      const shaders: Record<string, ShaderManifestEntry> = {};
      for (const id of [...manifestMap.keys()].sort()) shaders[id] = manifestMap.get(id)!;
      mkdirSync(dirname(outPath), { recursive: true });
      writeFileSync(outPath, JSON.stringify({ version: 1, shaders } satisfies ShaderManifest, null, 2) + '\n');
    },
    configureServer(server) {
      // (the start's warm pass once the server's up: its first request never waits on 600 compiles)
      const http = server.httpServer;
      if (http && !http.listening) http.once('listening', () => setTimeout(() => void devWarm(), 0));
      else setTimeout(() => void devWarm(), 0);
      server.middlewares.use((req, _res, next) => {
        // (a page load: any shader changed on disk since it was loaded is loaded again, it and what includes it)
        if (req.headers.accept?.includes('text/html')) {
          for (const [f, t] of seen) {
            const now = mtime(f);
            if (now === t) continue;
            seen.set(f, now);
            forget(f);
            for (const file of [f, ...(includers.get(f) ?? [])]) {
              for (const m of server.moduleGraph.getModulesByFile(file) ?? []) server.moduleGraph.invalidateModule(m);
            }
          }
        }
        next();
      });
    },
    handleHotUpdate(ctx) {
      if (!ctx.file.endsWith('.wgsl')) return;
      // (Vite's file is POSIX already; the includers' keys are too, whatever the platform gave the include's path)
      const file = posixPath(ctx.file);
      forget(file);
      seen.set(file, mtime(file));
      const mods = new Set<ModuleNode>(ctx.modules);
      for (const entry of includers.get(file) ?? []) {
        for (const m of ctx.server.moduleGraph.getModulesByFile(entry) ?? []) mods.add(m);
      }
      // (an include no module imports itself and that no loaded shader includes: nothing to update, and no full reload)
      return [...mods];
    },
  };
}
