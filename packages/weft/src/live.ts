// Runtime WGSL preprocessing, reflection, GPU validation and live hot-swap for weft.
// Browser- and Node-safe (zero node:fs imports): any weft app can compile and hot-swap agent- or user-authored WGSL
// shaders at runtime while keeping existing buffers, textures and ping-pong state intact.
import { reflectWgsl, mapLine, WgslError, type ShaderReflection } from '../plugin/reflect.js';
import { defineShader, sourceLine, type Shader, type ShaderData } from './shader.js';
import { WEFT_BUILTIN_SHADERS } from './builtin-shaders.js';
import type { Kit } from './kit.js';

export { WEFT_BUILTIN_SHADERS };

export interface LiveWgslOptions {
  /** extra virtual `#include` files keyed by spec with or without `.wgsl` (e.g. `'tearoom/common'`) */
  includes?: Record<string, string>;
  /** display label for profiler / error logs (defaults to basename of `id`) */
  label?: string;
  /** whether to immediately register/hot-swap via `defineShader` (default true; pass false to validate first) */
  commit?: boolean;
}

export interface LiveWgslDiagnostic {
  type: 'error' | 'warning' | 'info';
  message: string;
  file: string;
  line: number;
  col: number;
}

export type LiveWgslCompileResult =
  | { ok: true; data: ShaderData; shader?: Shader }
  | { ok: false; error: string; diagnostics: LiveWgslDiagnostic[] };

export type LiveWgslApplyResult =
  | { ok: true; shader: Shader; data: ShaderData; diagnostics: LiveWgslDiagnostic[] }
  | { ok: false; error: string; diagnostics: LiveWgslDiagnostic[] };

const INCLUDE = /^\s*#include\s+"([^"]+)"\s*;?\s*(\/\/.*)?$/;
const DIRECTIVE = /^\s*(enable|requires)\s+([^;]+);\s*(\/\/.*)?$/;

function lookupInclude(spec: string, fromId: string, extras?: Record<string, string>): { key: string; code: string } | null {
  const clean = spec.replace(/^\.\//, '');
  const noExt = clean.endsWith('.wgsl') ? clean.slice(0, -5) : clean;
  const withExt = noExt + '.wgsl';
  if (extras) {
    if (spec in extras) return { key: spec, code: extras[spec] };
    if (noExt in extras) return { key: noExt, code: extras[noExt] };
    if (withExt in extras) return { key: withExt, code: extras[withExt] };
    // Try relative to the including virtual file's directory
    const slash = fromId.lastIndexOf('/');
    if (slash >= 0 && (spec.startsWith('./') || !spec.includes('/'))) {
      const dir = fromId.slice(0, slash + 1);
      const relNo = dir + noExt;
      const relExt = dir + withExt;
      if (relNo in extras) return { key: relNo, code: extras[relNo] };
      if (relExt in extras) return { key: relExt, code: extras[relExt] };
    }
  }
  if (noExt in WEFT_BUILTIN_SHADERS) return { key: noExt + '.wgsl', code: WEFT_BUILTIN_SHADERS[noExt] };
  if (withExt in WEFT_BUILTIN_SHADERS) return { key: withExt, code: WEFT_BUILTIN_SHADERS[withExt] };
  return null;
}

/** Expand `#include` directives against built-in `weft/*` shaders plus caller-supplied virtual includes. */
export function preprocessLiveWgsl(source: string, id: string, includes?: Record<string, string>) {
  const out: string[] = [];
  const files: string[] = [];
  const runs: number[] = [];
  const seen = new Set<string>();
  const dirSeen = new Set<string>();
  const directives: { text: string; fi: number; line: number }[] = [];
  let lastFile = -1, lastSrc = -2;

  const visit = (key: string, text: string) => {
    if (seen.has(key)) return;
    seen.add(key);
    const fi = files.push(key) - 1;
    const lines = text.split(/\r?\n/);
    let blockComment = 0;
    for (let i = 0; i < lines.length; i++) {
      const line = lines[i];
      if (blockComment === 0) {
        const m = INCLUDE.exec(line);
        if (m) {
          const hit = lookupInclude(m[1], key, includes);
          if (!hit) throw new WgslError(`${key}:${i + 1}: #include "${m[1]}" not found in virtual includes or weft/*`);
          visit(hit.key, hit.code);
          continue;
        }
        const dm = DIRECTIVE.exec(line);
        if (dm) {
          const dText = `${dm[1]} ${dm[2].trim()};`;
          if (!dirSeen.has(dText)) { dirSeen.add(dText); directives.push({ text: dText, fi, line: i + 1 }); }
          continue;
        }
      }
      for (let j = 0; j < line.length - 1; j++) {
        const a = line.charCodeAt(j), b = line.charCodeAt(j + 1);
        if (blockComment === 0 && a === 47 && b === 47) break;
        if (a === 47 && b === 42) { blockComment++; j++; }
        else if (blockComment > 0 && a === 42 && b === 47) { blockComment--; j++; }
      }
      if (fi !== lastFile || i + 1 !== lastSrc + 1) runs.push(out.length + 1, fi, i + 1);
      lastFile = fi; lastSrc = i + 1;
      out.push(line);
    }
  };

  visit(id, source);
  if (directives.length) {
    const shift = directives.length;
    for (let k = 0; k < runs.length; k += 3) runs[k] += shift;
    const dirRuns: number[] = [];
    for (let k = 0; k < directives.length; k++) dirRuns.push(k + 1, directives[k].fi, directives[k].line);
    runs.unshift(...dirRuns);
    out.unshift(...directives.map((d) => d.text));
  }
  return { code: out.join('\n'), files, runs };
}

/** Preprocess and reflect an in-memory WGSL string into weft `ShaderData` (and optionally commit via `defineShader`). */
export function compileLiveWgsl(id: string, source: string, opts: LiveWgslOptions = {}): LiveWgslCompileResult {
  const label = opts.label ?? id.split('/').pop()!.replace(/\.wgsl$/, '');
  let pre: { code: string; files: string[]; runs: number[] };
  try {
    pre = preprocessLiveWgsl(source, id, opts.includes);
  } catch (e) {
    const msg = (e as Error).message ?? String(e);
    return {
      ok: false,
      error: msg,
      diagnostics: [{ type: 'error', message: msg, file: id, line: 1, col: 1 }],
    };
  }
  let reflect: ShaderReflection;
  try {
    reflect = reflectWgsl(pre.code);
  } catch (e) {
    const msg = (e as Error).message ?? String(e);
    const lm = /line[: ]+(\d+)/i.exec(msg);
    const where = lm ? mapLine(pre.runs, pre.files, Number(lm[1])) : { file: id, line: 1 };
    const text = `${where.file}:${where.line}: WGSL parse error: ${msg}`;
    return {
      ok: false,
      error: text,
      diagnostics: [{ type: 'error', message: msg, file: where.file, line: where.line, col: 1 }],
    };
  }
  const data: ShaderData = { id, label, code: pre.code, files: pre.files, runs: pre.runs, reflect };
  if (opts.commit === false) return { ok: true, data };
  const shader = defineShader(data) as Shader;
  return { ok: true, data, shader };
}

/** Validate reflected `ShaderData` on the real GPU device (Tint/WGSL typecheck) without altering any live Shader. */
export async function validateLiveWgsl(kit: Pick<Kit, 'device'>, data: ShaderData): Promise<{ ok: boolean; diagnostics: LiveWgslDiagnostic[] }> {
  kit.device.pushErrorScope('validation');
  const mod = kit.device.createShaderModule({ label: `validate:${data.label}`, code: data.code });
  const info = await mod.getCompilationInfo();
  const gpuErr = await kit.device.popErrorScope();
  const diagnostics: LiveWgslDiagnostic[] = info.messages.map((m) => {
    const loc = sourceLine(data, Math.max(1, m.lineNum));
    return {
      type: m.type,
      message: m.message,
      file: loc.file,
      line: loc.line,
      col: m.linePos || 1,
    };
  });
  if (gpuErr && !diagnostics.some((d) => d.type === 'error')) {
    diagnostics.push({ type: 'error', message: gpuErr.message, file: data.id, line: 1, col: 1 });
  }
  return { ok: !diagnostics.some((d) => d.type === 'error'), diagnostics };
}

/** Atomically compile, GPU-validate, and hot-swap a live WGSL shader into weft without breaking running pipelines. */
export async function applyLiveWgsl(
  kit: Pick<Kit, 'device'>,
  id: string,
  source: string,
  opts: Omit<LiveWgslOptions, 'commit'> = {},
): Promise<LiveWgslApplyResult> {
  const compiled = compileLiveWgsl(id, source, { ...opts, commit: false });
  if (!compiled.ok) return compiled;
  const check = await validateLiveWgsl(kit, compiled.data);
  if (!check.ok) {
    const first = check.diagnostics.find((d) => d.type === 'error') ?? check.diagnostics[0];
    const error = first ? `${first.file}:${first.line}:${first.col}: ${first.message}` : 'WGSL GPU validation failed';
    return { ok: false, error, diagnostics: check.diagnostics };
  }
  const shader = defineShader(compiled.data) as Shader;
  return { ok: true, shader, data: compiled.data, diagnostics: check.diagnostics };
}
