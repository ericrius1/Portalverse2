// The build-time half of weft: turns a .wgsl file into { code, reflection, line map }.
//
// 1. `#include "path"` is resolved (relative to the including file, or `weft/…` from the kit's shader library), each
//    file once, and every output line remembers where it came from so compile errors point at the real file:line.
// 2. The result is reflected with wgsl_reflect: struct layouts (offsets, sizes, array strides), bindings by variable
//    name, entry points (with the resources each one actually uses and compute workgroup sizes) and overrides. Which
//    bindings and overrides an entry uses is also worked out here from the syntax tree (entryNames), because
//    wgsl_reflect misses a name read only inside an index that follows a member access or another index
//    (`world.levels[i32(u.level.x)]` never counts `u`): the binding fell out of the pipeline layout and the pipeline
//    failed to build, and an override fell out of the constants and silently kept its default. Its parser also kept
//    only two statements of each `case` body; that is corrected below (caseBody) before anything is parsed.
// 3. Struct members can carry tweak annotations in a trailing comment: `// @range(0, 2)`, `// @range(0, 1, 0.01)`,
//    `// @color`. The debug overlay builds sliders from them.
// 4. A `.d.wgsl.ts` declaration is generated next to the shader, so `import s from './x.wgsl'` gives typed struct
//    fields and binding names (TS `allowArbitraryExtensions`).
import { readFileSync, existsSync, writeFileSync, mkdirSync, renameSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { dirname, resolve, relative, sep, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { leanWgsl, stripComments } from './lean.js';
import {
  reflectWgsl, mapLine, normType, WgslError,
  type FieldLayout, type StructLayout, type BindingKind, type BindingInfo, type EntryInfo, type ShaderReflection,
} from './reflect.js';

export {
  reflectWgsl, mapLine, normType, WgslError,
  type FieldLayout, type StructLayout, type BindingKind, type BindingInfo, type EntryInfo, type ShaderReflection,
};

export interface CompiledShader {
  id: string; label: string; code: string;
  files: string[];
  /** contiguous runs of output lines: [firstOutLine, fileIndex, firstSourceLine] … (1-based lines) */
  runs: number[];
  includes: string[];
  /** build-time only: absolute path of the .wgsl file that declared each struct (omitted from runtime bundle) */
  structFiles?: Record<string, string>;
  reflect: ShaderReflection;
}

export interface CompileOptions {
  root: string; libs: Record<string, string>;
  /** the browser given only the comment-free code its entry points reach (lean.ts: a change elsewhere in an included
   *  file then leaves its compiled pipelines in the browser's cache). Default true */
  lean?: boolean;
  /** wrap `@vertex` entry points that take `@builtin(instance_index)` with an override-gated Fibonacci reversed-Z
   *  micro-bias (`override WEFT_INST_BIAS: f32 = 0.0;`), enabled by `passes.ts` only for static non-indirect instanced
   *  opaque draws (constant-folded away when 0.0). Default true */
  autoInstanceBias?: boolean;
  /** a directory for the compile's slow half (reflection and lean code), keyed by a hash of the expanded source and
   *  of this compiler itself: an unchanged shader is read back, not parsed again. Omitted: no cache */
  cache?: string;
}

const INCLUDE = /^\s*#include\s+"([^"]+)"\s*;?\s*(\/\/.*)?$/;
const DIRECTIVE = /^\s*(enable|requires)\s+([^;]+);\s*(\/\/.*)?$/;

function resolveInclude(spec: string, from: string, opts: CompileOptions): string {
  const withExt = spec.endsWith('.wgsl') ? spec : spec + '.wgsl';
  for (const [prefix, dir] of Object.entries(opts.libs)) {
    if (withExt.startsWith(prefix + '/')) return resolve(dir, withExt.slice(prefix.length + 1));
  }
  return resolve(dirname(from), withExt);
}

export function preprocess(entry: string, opts: CompileOptions) {
  const out: string[] = [];
  const files: string[] = [];
  const runs: number[] = [];
  const seen = new Set<string>();
  const dirSeen = new Set<string>();
  const directives: { text: string; fi: number; line: number }[] = [];
  const structFiles: Record<string, string> = {};
  const rel = (p: string) => relative(opts.root, p).split(sep).join('/');
  let lastFile = -1, lastSrc = -2;
  const visit = (abs: string, from?: string, fromLine?: number, spec?: string) => {
    if (seen.has(abs)) return;
    seen.add(abs);
    if (!existsSync(abs)) throw new WgslError(`${from ? rel(from) : '?'}:${fromLine}: #include "${spec}" not found (${rel(abs)})`);
    const fi = files.push(rel(abs)) - 1;
    const lines = readFileSync(abs, 'utf8').split(/\r?\n/);
    let blockComment = 0;
    for (let i = 0; i < lines.length; i++) {
      const line = lines[i];
      if (blockComment === 0) {
        const m = INCLUDE.exec(line);
        if (m) { visit(resolveInclude(m[1], abs, opts), abs, i + 1, m[1]); continue; }
        const dm = DIRECTIVE.exec(line);
        if (dm) {
          const text = `${dm[1]} ${dm[2].trim()};`;
          if (!dirSeen.has(text)) { dirSeen.add(text); directives.push({ text, fi, line: i + 1 }); }
          continue;
        }
        const sm = /^\s*struct\s+(\w+)\b/.exec(line);
        if (sm && !(sm[1] in structFiles)) structFiles[sm[1]] = abs;
      }
      // Update WGSL nested /* ... */ block comment depth (respecting // line comments outside blocks)
      for (let j = 0; j < line.length - 1; j++) {
        const a = line.charCodeAt(j), b = line.charCodeAt(j + 1);
        if (blockComment === 0 && a === 47 && b === 47) break; // //
        if (a === 47 && b === 42) { blockComment++; j++; } // /*
        else if (blockComment > 0 && a === 42 && b === 47) { blockComment--; j++; } // */
      }
      if (fi !== lastFile || i + 1 !== lastSrc + 1) runs.push(out.length + 1, fi, i + 1);
      lastFile = fi; lastSrc = i + 1;
      out.push(line);
    }
  };
  visit(entry);
  if (directives.length) {
    const shift = directives.length;
    for (let k = 0; k < runs.length; k += 3) runs[k] += shift;
    const dirRuns: number[] = [];
    for (let k = 0; k < directives.length; k++) dirRuns.push(k + 1, directives[k].fi, directives[k].line);
    runs.unshift(...dirRuns);
    out.unshift(...directives.map((d) => d.text));
  }
  return { code: out.join('\n'), files, runs, includes: [...seen].filter((f) => f !== entry), structFiles };
}

function stripIoAttrs(s: string): string {
  return s.replace(/@(?:builtin|location|interpolate)\s*\([^)]*\)|@invariant\b/g, ' ').replace(/\s+/g, ' ').trim();
}

function splitTopLevelCommas(s: string): string[] {
  const out: string[] = [];
  let depth = 0, start = 0;
  for (let i = 0; i <= s.length; i++) {
    const c = s[i];
    if (c === '(' || c === '<' || c === '[' || c === '{') depth++;
    else if (c === ')' || c === '>' || c === ']' || c === '}') depth--;
    if (i === s.length || (c === ',' && depth === 0)) {
      const part = s.slice(start, i).trim();
      if (part) out.push(part);
      start = i + 1;
    }
  }
  return out;
}

/**
 * Wrap `@vertex` entry points that read `@builtin(instance_index)` with an override-gated Fibonacci reversed-Z
 * micro-bias (`override WEFT_INST_BIAS: f32 = 0.0;`). Preserves exact line numbers for every original source line so
 * `runs` error mapping stays exact, and leaves shaders without `@builtin(instance_index)` byte-identical.
 */
export function injectInstanceBias(code: string): string {
  if (!code.includes('@vertex') || !code.includes('instance_index') || /\bWEFT_INST_BIAS\b/.test(code)) return code;
  const bare = stripComments(code);

  // Map struct names -> their @builtin(position) and @builtin(instance_index) field names
  const posField = new Map<string, string>();
  const instField = new Map<string, string>();
  for (const m of bare.matchAll(/\bstruct\s+([A-Za-z_]\w*)\s*\{([^}]*)\}/g)) {
    const sName = m[1], body = m[2];
    for (const part of splitTopLevelCommas(body)) {
      const fm = /([A-Za-z_]\w*)\s*:/.exec(stripIoAttrs(part));
      if (!fm) continue;
      if (/@builtin\s*\(\s*position\s*\)/.test(part)) posField.set(sName, fm[1]);
      if (/@builtin\s*\(\s*instance_index\s*\)/.test(part)) instField.set(sName, fm[1]);
    }
  }

  // Scan code while skipping comments so edits apply at exact source offsets
  const n = code.length;
  const skipWsAndComments = (i: number): number => {
    while (i < n) {
      if (/\s/.test(code[i])) { i++; continue; }
      if (code[i] === '/' && code[i + 1] === '/') {
        while (i < n && code[i] !== '\n') i++;
        continue;
      }
      if (code[i] === '/' && code[i + 1] === '*') {
        let d = 1; i += 2;
        while (i < n && d > 0) {
          if (code[i] === '/' && code[i + 1] === '*') { d++; i += 2; }
          else if (code[i] === '*' && code[i + 1] === '/') { d--; i += 2; }
          else i++;
        }
        continue;
      }
      break;
    }
    return i;
  };

  const edits: { start: number; end: number; text: string }[] = [];
  const wrappers: string[] = [];
  let i = 0;
  while (i < n) {
    i = skipWsAndComments(i);
    if (i >= n) break;
    if (code.startsWith('@vertex', i) && !/[A-Za-z0-9_]/.test(code[i + 7] ?? '')) {
      const start = i;
      let j = skipWsAndComments(i + 7);
      if (!code.startsWith('fn', j) || /[A-Za-z0-9_]/.test(code[j + 2] ?? '')) { i = j; continue; }
      j = skipWsAndComments(j + 2);
      const nm = /^[A-Za-z_]\w*/.exec(code.slice(j));
      if (!nm) { i = j; continue; }
      const fnName = nm[0];
      j = skipWsAndComments(j + fnName.length);
      if (code[j] !== '(') { i = j; continue; }
      const pOpen = j;
      let depth = 0;
      for (; j < n; j++) {
        if (code[j] === '/' && code[j + 1] === '/') { while (j < n && code[j] !== '\n') j++; continue; }
        if (code[j] === '/' && code[j + 1] === '*') {
          let cd = 1; j += 2;
          while (j < n && cd > 0) {
            if (code[j] === '/' && code[j + 1] === '*') { cd++; j += 2; }
            else if (code[j] === '*' && code[j + 1] === '/') { cd--; j += 2; }
            else j++;
          }
          j--; continue;
        }
        if (code[j] === '(') depth++;
        else if (code[j] === ')' && --depth === 0) break;
      }
      const pClose = j;
      j = skipWsAndComments(pClose + 1);
      if (!code.startsWith('->', j)) { i = j; continue; }
      const retStart = j + 2;
      let brace = retStart;
      while (brace < n && code[brace] !== '{') {
        if (code[brace] === '/' && code[brace + 1] === '/') { while (brace < n && code[brace] !== '\n') brace++; continue; }
        if (code[brace] === '/' && code[brace + 1] === '*') {
          let cd = 1; brace += 2;
          while (brace < n && cd > 0) {
            if (code[brace] === '/' && code[brace + 1] === '*') { cd++; brace += 2; }
            else if (code[brace] === '*' && code[brace + 1] === '/') { cd--; brace += 2; }
            else brace++;
          }
          continue;
        }
        brace++;
      }
      if (brace >= n) break;
      i = brace + 1;

      const rawParams = stripComments(code.slice(pOpen + 1, pClose)).replace(/\s+/g, ' ').trim();
      const rawRet = stripComments(code.slice(retStart, brace)).replace(/\s+/g, ' ').trim();
      const parts = splitTopLevelCommas(rawParams);
      const strippedParams: string[] = [];
      const argNames: string[] = [];
      let iiExpr: string | null = null;
      let ok = true;
      for (const p of parts) {
        const clean = stripIoAttrs(p);
        const pm = /^([A-Za-z_]\w*)\s*:\s*(.+)$/.exec(clean);
        if (!pm) { ok = false; break; }
        const [, pName, pType] = pm;
        strippedParams.push(`${pName}: ${pType.trim()}`);
        argNames.push(pName);
        if (/@builtin\s*\(\s*instance_index\s*\)/.test(p)) iiExpr = pName;
        else if (instField.has(pType.trim())) iiExpr = `${pName}.${instField.get(pType.trim())}`;
      }
      if (!ok || !iiExpr) continue;

      const isDirect = /@builtin\s*\(\s*position\s*\)/.test(rawRet);
      const strippedRet = stripIoAttrs(rawRet);
      const posProp = !isDirect && /^[A-Za-z_]\w*$/.test(strippedRet) ? posField.get(strippedRet) : undefined;
      if (!isDirect && !posProp) continue;

      const origSpan = code.slice(start, brace);
      const nlCount = (origSpan.match(/\n/g) ?? []).length;
      const origName = `_weft_orig_${fnName}`;
      edits.push({
        start,
        end: brace,
        text: `fn ${origName}(${strippedParams.join(', ')}) -> ${strippedRet} ` + '\n'.repeat(nlCount),
      });
      if (isDirect) {
        wrappers.push(`@vertex fn ${fnName}(${rawParams}) -> ${rawRet} { return _weft_ibias(${origName}(${argNames.join(', ')}), ${iiExpr}); }`);
      } else {
        wrappers.push(`@vertex fn ${fnName}(${rawParams}) -> ${rawRet} { var _wo = ${origName}(${argNames.join(', ')}); _wo.${posProp} = _weft_ibias(_wo.${posProp}, ${iiExpr}); return _wo; }`);
      }
      continue;
    }
    i++;
  }

  if (!edits.length) return code;
  let out = '';
  let at = 0;
  for (const e of edits) {
    out += code.slice(at, e.start) + e.text;
    at = e.end;
  }
  out += code.slice(at);
  out += `\noverride WEFT_INST_BIAS: f32 = 0.0;\n`
    + `fn _weft_ibias(p: vec4f, ii: u32) -> vec4f { if (WEFT_INST_BIAS <= 0.0) { return p; } let h = (ii * 0x9e3779b1u) >> 27u; let z = p.z * (1.0 + f32(h) * WEFT_INST_BIAS); return vec4f(p.x, p.y, select(z, min(z, p.w), p.w > 0.0 && p.z <= p.w), p.w); }\n`
    + wrappers.join('\n') + '\n';
  return out;
}

// (what a cached compile depends on besides its source: this compiler's own code and its parser's, so a changed weft
// never reads back an old reflection)
let compilerHash: string | undefined;
function compilerKey(): string {
  if (compilerHash !== undefined) return compilerHash;
  const h = createHash('sha1');
  try {
    const here = fileURLToPath(import.meta.url);
    h.update(readFileSync(here)).update(readFileSync(join(dirname(here), 'lean.js'))).update(readFileSync(join(dirname(here), 'reflect.js')));
    h.update(readFileSync(fileURLToPath(new URL('./package.json', import.meta.resolve('wgsl_reflect/wgsl_reflect.module.js')))));
    compilerHash = h.digest('hex').slice(0, 16);
  } catch { compilerHash = ''; }
  return compilerHash;
}

interface CachedCompile { reflect: ShaderReflection; code: string; runs: number[] }
function cacheRead(dir: string, key: string): CachedCompile | undefined {
  try { return JSON.parse(readFileSync(join(dir, key + '.json'), 'utf8')) as CachedCompile; } catch { return undefined; }
}
function cacheWrite(dir: string, key: string, v: CachedCompile) {
  // (written beside and renamed into place: several workers, or builds, may write the same key at once)
  try {
    mkdirSync(dir, { recursive: true });
    const tmp = join(dir, `${key}.${process.pid}.${Math.random().toString(36).slice(2)}.tmp`);
    writeFileSync(tmp, JSON.stringify(v));
    renameSync(tmp, join(dir, key + '.json'));
  } catch { /* a cache that can't be written is only slower */ }
}

export function compileWgsl(file: string, opts: CompileOptions): CompiledShader {
  const pre = preprocess(file, opts);
  const srcCode = opts.autoInstanceBias === false ? pre.code : injectInstanceBias(pre.code);
  const id = relative(opts.root, file).split(sep).join('/');
  const label = id.split('/').pop()!.replace(/\.wgsl$/, '');
  const ck = opts.cache ? compilerKey() : '';
  const key = ck ? createHash('sha1').update(ck).update(opts.lean === false ? '|full|' : '|lean|').update(srcCode).update('|').update(pre.runs.join(',')).digest('hex') : '';
  const hit = key ? cacheRead(opts.cache!, key) : undefined;
  if (hit) return { id, label, code: hit.code, files: pre.files, runs: hit.runs, includes: pre.includes, structFiles: pre.structFiles, reflect: hit.reflect };
  let reflect: ShaderReflection;
  try {
    reflect = reflectWgsl(srcCode);
  } catch (e) {
    const msg = (e as Error).message ?? String(e);
    // wgsl_reflect reports `line N` in output coordinates when it can: map it back
    const lm = /line[: ]+(\d+)/i.exec(msg);
    const where = lm ? mapLine(pre.runs, pre.files, Number(lm[1])) : null;
    throw new WgslError(`${where ? `${where.file}:${where.line}: ` : ''}WGSL parse error: ${msg}`);
  }
  // (reflected whole, for the struct layouts and their tweak comments; the browser gets the lean code: lean.ts)
  const lean = opts.lean === false ? { code: srcCode, runs: pre.runs } : leanWgsl(srcCode, pre.runs);
  if (key) cacheWrite(opts.cache!, key, { reflect, code: lean.code, runs: lean.runs });
  return { id, label, code: lean.code, files: pre.files, runs: lean.runs, includes: pre.includes, structFiles: pre.structFiles, reflect };
}

// ---------------------------------------------------------------- generated declarations

export interface DeclarationOptions {
  /** absolute path of the shader file being declared */
  file?: string;
  /** project root; only included shaders inside `root` (and outside `node_modules`) are imported by type */
  root?: string;
  /** import structs declared in project-local included .wgsl files instead of copying them into every .d.wgsl.ts */
  sharedTypes?: boolean;
}

function tsType(t: string, structs: Record<string, StructLayout>, f?: FieldLayout): string {
  if (f?.type === 'struct' && f.struct) return f.struct;
  if (f?.type === 'array' && f.array) {
    if (f.array.elemStruct) return `Partial<${f.array.elemStruct}>[]`;
    return `ArrayLike<number> | ${tsType(f.array.elem, structs)}[]`;
  }
  if (/^(f32|i32|u32|f16|atomic<.+>)$/.test(t)) return 'number';
  if (/^vec2/.test(t)) return 'Vec2';
  if (/^vec3/.test(t)) return 'Vec3';
  if (/^vec4/.test(t)) return 'Vec4';
  if (/^mat3x3/.test(t)) return 'Mat3';
  if (/^mat4x4/.test(t)) return 'Mat4';
  if (/^mat/.test(t)) return 'ArrayLike<number>';
  if (structs[t]) return t;
  return 'unknown';
}

export function declaration(s: CompiledShader, weftImport: string, opts: DeclarationOptions = {}): string {
  const { structs, bindings } = s.reflect;
  const body: string[] = [];
  const sharedByFile = new Map<string, string[]>();
  const canShare = (srcAbs: string | undefined): srcAbs is string => {
    if (!opts.sharedTypes || !opts.file || !srcAbs || resolve(srcAbs) === resolve(opts.file)) return false;
    const norm = srcAbs.split(sep).join('/');
    if (norm.includes('/node_modules/')) return false;
    if (opts.root) {
      const r = relative(opts.root, srcAbs);
      if (r.startsWith('..') || r === '') return false;
    }
    return true;
  };
  for (const st of Object.values(structs)) {
    const srcAbs = s.structFiles?.[st.name];
    if (canShare(srcAbs)) {
      let relSpec = relative(dirname(opts.file!), srcAbs).split(sep).join('/');
      if (!relSpec.startsWith('.')) relSpec = `./${relSpec}`;
      let list = sharedByFile.get(relSpec);
      if (!list) sharedByFile.set(relSpec, (list = []));
      list.push(st.name);
      continue;
    }
    body.push(`export interface ${st.name} {`);
    for (const f of st.fields) body.push(`  ${f.name}: ${tsType(f.type, structs, f)};`);
    body.push('}');
  }
  const sharedImports: string[] = [];
  const sharedExports: string[] = [];
  for (const [spec, names] of [...sharedByFile.entries()].sort((a, b) => a[0].localeCompare(b[0]))) {
    sharedImports.push(`import type { ${names.join(', ')} } from '${spec}';`);
    sharedExports.push(`export type { ${names.join(', ')} };`);
  }
  const structMap = Object.keys(structs).map((n) => `${n}: ${n}`).join('; ');
  const bindingNames = Object.keys(bindings).map((n) => `'${n}'`).join(' | ') || 'never';
  if (sharedExports.length) body.unshift(...sharedExports);
  body.push('', `declare const shader: Shader<{ ${structMap} }, ${bindingNames}>;`, 'export default shader;', '');
  const text = body.join('\n');
  const used = ['Vec2', 'Vec3', 'Vec4', 'Mat3', 'Mat4'].filter((t) => new RegExp(`\\b${t}\\b`).test(text));
  const head = [
    `// generated by weft from ${s.id} — do not edit`,
    `import type { Shader${used.map((t) => ', ' + t).join('')} } from '${weftImport}';`,
    ...sharedImports,
    '',
    text,
  ];
  return head.join('\n');
}

export function writeDeclaration(file: string, s: CompiledShader, weftImport: string, opts: DeclarationOptions = {}) {
  const dts = file.replace(/\.wgsl$/, '.d.wgsl.ts');
  const text = declaration(s, weftImport, { ...opts, file });
  if (existsSync(dts) && readFileSync(dts, 'utf8') === text) return false;
  writeFileSync(dts, text);
  return true;
}

// ---------------------------------------------------------------- portable shader manifest (for native wgpu / tooling)

export interface ShaderManifestEntry {
  id: string;
  label: string;
  /** first 16 hex chars of SHA-256 over `code` */
  sha256: string;
  code: string;
  files: string[];
  runs: number[];
  reflect: ShaderReflection;
}

export interface ShaderManifest {
  version: 1;
  shaders: Record<string, ShaderManifestEntry>;
}

/** Convert a compiled shader into a portable, JSON-serializable manifest entry (expanded WGSL + reflection + line map). */
export function manifestEntry(s: CompiledShader): ShaderManifestEntry {
  const sha256 = createHash('sha256').update(s.code).digest('hex').slice(0, 16);
  return {
    id: s.id,
    label: s.label,
    sha256,
    code: s.code,
    files: s.files,
    runs: s.runs,
    reflect: s.reflect,
  };
}

/** Compile a list of `.wgsl` files into a deterministic, UTF-16-sorted `ShaderManifest` for native engines or offline
 *  audits. Throws at the first file that fails to preprocess or reflect. */
export function buildShaderManifest(files: readonly string[], opts: CompileOptions): ShaderManifest {
  const entries = files.map((f) => manifestEntry(compileWgsl(resolve(opts.root, f), opts)));
  entries.sort((a, b) => (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));
  const shaders: Record<string, ShaderManifestEntry> = {};
  for (const e of entries) shaders[e.id] = e;
  return { version: 1, shaders };
}

