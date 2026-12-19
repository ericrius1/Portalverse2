// Browser- and Node-safe WGSL reflection core (shared between build-time plugin/wgsl.ts and runtime src/live.ts).
// Keeps wgsl_reflect's switch-case parser fix and deep call-graph binding/override reachability in one place.
import { WgslReflect, WgslParser, TokenTypes } from 'wgsl_reflect/wgsl_reflect.module.js';

export interface FieldLayout {
  name: string; offset: number; size: number;
  /** normalised WGSL type: f32 · u32 · i32 · vec3f · mat4x4f · … · 'array' · 'struct' */
  type: string;
  array?: { count: number; stride: number; elem: string; elemStruct?: string };
  struct?: string;
  range?: number[]; color?: boolean;
}
export interface StructLayout { name: string; size: number; align: number; fields: FieldLayout[] }
export type BindingKind = 'uniform' | 'storage' | 'texture' | 'storageTexture' | 'sampler' | 'samplerComparison' | 'externalTexture';
export interface BindingInfo {
  name: string; group: number; binding: number; kind: BindingKind;
  access?: 'read' | 'read_write' | 'write';
  /** the declared type (normalised) */
  type: string;
  struct?: string; elem?: string; elemStruct?: string;
  texture?: { dim: GPUTextureViewDimension; sample: GPUTextureSampleType; multisampled: boolean };
  format?: string;
}
export interface EntryInfo {
  name: string;
  stage: 'vertex' | 'fragment' | 'compute';
  resources: string[];
  overrides: string[];
  workgroupSize?: number[];
  targets?: number;
  targetLocations?: number[];
}
export interface ShaderReflection {
  structs: Record<string, StructLayout>;
  bindings: Record<string, BindingInfo>;
  entries: EntryInfo[];
  overrides: Record<string, { type: string; id?: number }>;
}

export class WgslError extends Error {}

/** maps a 1-based output line back to { file, line } */
export function mapLine(runs: number[], files: string[], line: number) {
  let r = 0;
  for (let i = 0; i < runs.length; i += 3) if (runs[i] <= line) r = i; else break;
  if (!runs.length) return { file: files[0] ?? 'inline.wgsl', line };
  return { file: files[runs[r + 1]], line: runs[r + 2] + (line - runs[r]) };
}

const SUFFIX: Record<string, string> = { f32: 'f', i32: 'i', u32: 'u', f16: 'h' };
export function normType(t: string): string {
  t = t.replace(/\s+/g, '');
  const m = /^(vec[234]|mat[234]x[234])<(f32|i32|u32|f16)>$/.exec(t);
  if (m) return m[1] + SUFFIX[m[2]];
  return t;
}

// trailing-comment annotations on struct members: `name: type, // @range(0, 1)`
function annotations(code: string) {
  const ann: Record<string, { range?: number[]; color?: boolean }> = {};
  let struct: string | null = null, depth = 0;
  for (const line of code.split('\n')) {
    const s = /^\s*struct\s+(\w+)/.exec(line);
    if (s) { struct = s[1]; depth = 0; }
    if (!struct) continue;
    const m = /^\s*(?:@\w+(?:\([^)]*\))?\s+)*(\w+)\s*:[^/]*\/\/(.*)$/.exec(line);
    if (m && m[1] !== 'struct') {
      const a: { range?: number[]; color?: boolean } = {};
      const r = /@range\(([^)]*)\)/.exec(m[2]);
      if (r) a.range = r[1].split(',').map((x) => Number(x.trim()));
      if (/@color\b/.test(m[2])) a.color = true;
      if (a.range || a.color) ann[`${struct}.${m[1]}`] = a;
    }
    const code0 = line.replace(/\/\/.*$/, '');
    for (const ch of code0) {
      if (ch === '{') depth++;
      else if (ch === '}' && --depth <= 0) { struct = null; break; }
    }
  }
  return ann;
}

function texInfo(typeName: string): BindingInfo['texture'] {
  const t = typeName.replace(/\s+/g, '');
  const ms = t.includes('multisampled');
  let dim: GPUTextureViewDimension = '2d';
  if (t.includes('_2d_array')) dim = '2d-array';
  else if (t.includes('_cube_array')) dim = 'cube-array';
  else if (t.includes('_cube')) dim = 'cube';
  else if (t.includes('_3d')) dim = '3d';
  else if (t.includes('_1d')) dim = '1d';
  let sample: GPUTextureSampleType = 'float';
  if (t.includes('depth')) sample = 'depth';
  else if (/<u32>/.test(t)) sample = 'uint';
  else if (/<i32>/.test(t)) sample = 'sint';
  return { dim, sample, multisampled: ms };
}

// eslint-disable-next-line @typescript-eslint/no-explicit-any
type Any = any;

/** How many statements the parser keeps of a `case` body that has three. */
function caseStatements(): number {
  const ast: Any[] = new WgslParser().parse('fn f(m: u32) { var a = 0; switch m { default: { a = 1; a = 2; a = 3; } } }');
  const sw = (ast[0]?.body as Any[] | undefined)?.find((s) => s?.astNodeType === 'switch');
  return sw?.cases?.[0]?.body?.length ?? -1;
}

// wgsl_reflect (1.6.0 and before) keeps only the first two statements of a `case` or `default` body.
if (caseStatements() !== 3) {
  const P = (WgslParser as Any).prototype;
  P._case_body = function caseBody(this: Any): Any[] {
    const body: Any[] = [];
    while (!this._check(TokenTypes.tokens.brace_right) && !this._isAtEnd()) {
      if (this._match(TokenTypes.keywords.fallthrough)) { this._consume(TokenTypes.tokens.semicolon, "Expected ';'"); break; }
      const s = this._statement();
      if (s === null) break;
      if (Array.isArray(s)) body.push(...s); else body.push(s);
    }
    return body;
  };
  if (caseStatements() !== 3) throw new Error('weft: wgsl_reflect\'s switch-case parsing could not be corrected (its parser changed): check plugin/reflect.ts');
}

function fieldOf(m: Any, ann: Record<string, { range?: number[]; color?: boolean }>, structName: string): FieldLayout {
  const f: FieldLayout = { name: m.name, offset: m.offset, size: m.size, type: '' };
  if (m.isArray) {
    const fmt = m.format;
    const elemStruct = fmt?.isStruct ? fmt.name : undefined;
    f.type = 'array';
    f.array = { count: m.count, stride: m.stride, elem: elemStruct ? 'struct' : normType(fmt?.getTypeName?.() ?? fmt?.name ?? '?'), elemStruct };
  } else if (m.isStruct) {
    f.type = 'struct'; f.struct = m.type.name;
  } else {
    f.type = normType(m.type.getTypeName ? m.type.getTypeName() : m.type.name);
  }
  const a = ann[`${structName}.${m.name}`];
  if (a?.range) f.range = a.range;
  if (a?.color) f.color = true;
  return f;
}

/** The module-scope names an entry point's code reads, through every function it calls. */
function entryNames(ast: Any[], entry: string): Set<string> {
  const fns = new Map<string, Any>();
  for (const n of ast) if (n?.astNodeType === 'function') fns.set(n.name, n);
  const names = new Set<string>();
  const done = new Set<string>();
  const todo = [entry];
  while (todo.length) {
    const fn = fns.get(todo.pop()!);
    if (!fn || done.has(fn.name)) continue;
    done.add(fn.name);
    const local = new Set<string>(((fn.args ?? []) as Any[]).map((a) => a.name as string));
    const read: string[] = [];
    const seen = new WeakSet<object>();
    const visit = (n: Any) => {
      if (!n || typeof n !== 'object' || seen.has(n)) return;
      seen.add(n);
      if (Array.isArray(n)) { for (const c of n) visit(c); return; }
      const t = n.astNodeType;
      if ((t === 'let' || t === 'var' || t === 'const') && typeof n.name === 'string') local.add(n.name);
      else if (t === 'varExpr' && typeof n.name === 'string') read.push(n.name);
      else if (t === 'callExpr' && typeof n.name === 'string') todo.push(n.name);
      for (const k in n) if (k !== 'parent' && k !== 'calls') visit(n[k]);
    };
    visit(fn.body);
    for (const name of read) if (!local.has(name)) names.add(name);
  }
  return names;
}

export function reflectWgsl(code: string): ShaderReflection {
  const ast: Any[] = new WgslParser().parse(code);
  const r: Any = new WgslReflect();
  r.updateAST(ast);
  const ann = annotations(code);
  const structs: Record<string, StructLayout> = {};
  for (const s of r.structs as Any[]) {
    structs[s.name] = { name: s.name, size: s.size, align: s.align, fields: s.members.map((m: Any) => fieldOf(m, ann, s.name)) };
  }
  const bindings: Record<string, BindingInfo> = {};
  const add = (v: Any, kind: BindingKind) => {
    const typeName = normType(v.type.getTypeName ? v.type.getTypeName() : v.type.name);
    const b: BindingInfo = { name: v.name, group: v.group, binding: v.binding, kind, type: typeName };
    if (kind === 'uniform' || kind === 'storage') {
      if (v.type.isStruct) b.struct = v.type.name;
      if (v.type.isArray) {
        const fmt = v.type.format;
        if (fmt?.isStruct) b.elemStruct = fmt.name; else b.elem = normType(fmt?.getTypeName?.() ?? fmt?.name ?? '?');
      }
    }
    if (kind === 'storage') b.access = v.access === 'read_write' ? 'read_write' : 'read';
    if (kind === 'storageTexture') {
      b.access = v.access === 'read_write' ? 'read_write' : v.access === 'read' ? 'read' : 'write';
      b.format = v.type.format?.name;
      b.texture = texInfo(typeName);
    }
    if (kind === 'texture') b.texture = texInfo(typeName);
    bindings[v.name] = b;
  };
  for (const v of r.uniforms) add(v, 'uniform');
  for (const v of r.storage) add(v, v.resourceType === 5 ? 'storageTexture' : 'storage');
  for (const v of r.textures) {
    const t = (v.type.getTypeName ? v.type.getTypeName() : v.type.name) as string;
    add(v, t.startsWith('texture_external') ? 'externalTexture' : 'texture');
  }
  for (const v of r.samplers) {
    const t = (v.type.getTypeName ? v.type.getTypeName() : v.type.name) as string;
    add(v, t.includes('comparison') ? 'samplerComparison' : 'sampler');
  }
  const entries: EntryInfo[] = [];
  for (const stage of ['vertex', 'fragment', 'compute'] as const) {
    for (const f of r.entry[stage] as Any[]) {
      const resources = new Set((f.resources as Any[]).map((x) => x.name as string));
      const used = new Set(((f.overrides ?? []) as Any[]).map((x) => x.name as string));
      for (const name of entryNames(ast, f.name)) {
        if (bindings[name]) resources.add(name);
        else if ((r.overrides as Any[]).some((o) => o.name === name)) used.add(name);
      }
      const e: EntryInfo = { name: f.name, stage, resources: [...resources], overrides: [...used] };
      if (stage === 'compute') e.workgroupSize = f.workgroupSize ?? [1, 1, 1];
      if (stage === 'fragment') {
        const locs = (f.outputs as Any[])
          .filter((o) => o.locationType === 'location')
          .map((o) => Number(o.location))
          .filter((n) => Number.isFinite(n) && n >= 0)
          .sort((a, b) => a - b);
        e.targets = locs.length;
        if (locs.length) e.targetLocations = locs;
      }
      entries.push(e);
    }
  }
  const overrides: Record<string, { type: string; id?: number }> = {};
  for (const o of r.overrides as Any[]) overrides[o.name] = { type: normType(o.type?.name ?? 'f32') };
  return { structs, bindings, entries, overrides };
}
