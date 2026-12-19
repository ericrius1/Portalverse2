#!/usr/bin/env node
// Checks registry.json against worlds/ and every room folder against the budgets in scripts/room-budgets.json:
//   - registry: version 1, unique ids, a default room that exists, "local" rooms with a "default" spawn, at most five
//     side portals each with unique ids and real targets
//   - folders: one per registered room (none unregistered), each with an index.ts
//   - files: no symlinks or special files, none over the per-file budget, each room under the per-room budget,
//     PNG and KTX2 textures 1 to `textureEdge` pixels on each side, GLB models without compression extensions
// Prints each room's size and exits 1 on any problem.
import { closeSync, existsSync, lstatSync, openSync, readFileSync, readSync, readdirSync } from 'node:fs';
import { dirname, join, relative } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const budgets = JSON.parse(readFileSync(join(root, 'scripts', 'room-budgets.json'), 'utf8'));
const { roomBytes, fileBytes, textureEdge } = budgets;
const MAX_SIDE_PORTALS = 5;
const ID = /^[a-z0-9][a-z0-9-]*$/;
const errors = [];
const fail = (msg) => errors.push(msg);
const rel = (p) => relative(root, p).split('\\').join('/');
const kib = (n) => `${(n / 1024).toFixed(1)} KiB`;
const isNum = (v) => typeof v === 'number' && Number.isFinite(v);
const isVec3 = (v) => Array.isArray(v) && v.length === 3 && v.every(isNum);

// ---------------------------------------------------------------- registry
let registry;
try {
  registry = JSON.parse(readFileSync(join(root, 'registry.json'), 'utf8'));
} catch (err) {
  console.error(`registry.json: ${err.message}`);
  process.exit(1);
}
if (registry.version !== 1) fail(`registry.json: version must be 1 (got ${JSON.stringify(registry.version)})`);
const worlds = Array.isArray(registry.worlds) ? registry.worlds : [];
if (!worlds.length) fail('registry.json: "worlds" must be a non-empty array');
const ids = new Set();
for (const [i, w] of worlds.entries()) {
  const at = `registry.json worlds[${i}]${w && typeof w.id === 'string' ? ` ("${w.id}")` : ''}`;
  if (!w || typeof w !== 'object') { fail(`${at}: must be an object`); continue; }
  if (typeof w.id !== 'string' || !ID.test(w.id)) fail(`${at}: id must be lowercase letters, digits and dashes`);
  else if (ids.has(w.id)) fail(`${at}: duplicate id`);
  else ids.add(w.id);
  if (w.kind !== 'local') fail(`${at}: kind must be "local"`);
  for (const k of ['name', 'author', 'description', 'accentColor']) if (typeof w[k] !== 'string') fail(`${at}: ${k} must be a string`);
  if (!w.spawns || typeof w.spawns !== 'object' || !w.spawns.default) fail(`${at}: spawns must include "default"`);
  else for (const [k, s] of Object.entries(w.spawns)) {
    if (!s || !isVec3(s.position) || !isNum(s.yaw)) fail(`${at}: spawn "${k}" needs a position [x, y, z] and a yaw`);
  }
}
if (!ids.has(registry.defaultWorldId)) fail(`registry.json: defaultWorldId "${registry.defaultWorldId}" is not a registered room`);
for (const w of worlds) {
  if (!w || w.portals === undefined) continue;
  const at = `registry.json "${w.id}" portals`;
  if (!Array.isArray(w.portals)) { fail(`${at}: must be an array`); continue; }
  if (w.portals.length > MAX_SIDE_PORTALS) fail(`${at}: at most ${MAX_SIDE_PORTALS} side portals (has ${w.portals.length})`);
  const pids = new Set();
  for (const p of w.portals) {
    const pid = p && typeof p.id === 'string' ? p.id : '?';
    if (!ID.test(pid)) fail(`${at}: portal id "${pid}" must be lowercase letters, digits and dashes`);
    else if (pid === 'entrance' || pid === 'exit') fail(`${at}: portal id "${pid}" is reserved`);
    else if (pids.has(pid)) fail(`${at}: duplicate portal id "${pid}"`);
    pids.add(pid);
    if (!p || !isVec3(p.position) || !isNum(p.yaw)) fail(`${at}: portal "${pid}" needs a position [x, y, z] and a yaw`);
    const target = worlds.find((t) => t && t.id === p?.targetWorldId);
    if (!target) fail(`${at}: portal "${pid}" targets unknown room "${p?.targetWorldId}"`);
    else if (p.targetSpawnId !== undefined && !target.spawns?.[p.targetSpawnId]) fail(`${at}: portal "${pid}" targets unknown spawn "${p.targetSpawnId}" of "${target.id}"`);
  }
}

// ---------------------------------------------------------------- folders
const KTX2_VK_FORMATS = new Set([
  37, 43, 97,
  131, 132, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146,
  147, 148, 149, 150, 151, 152,
  157, 158, 161, 162, 165, 166, 171, 172,
]);
const KTX2_MAGIC = Buffer.from([0xab, 0x4b, 0x54, 0x58, 0x20, 0x32, 0x30, 0xbb, 0x0d, 0x0a, 0x1a, 0x0a]);

const worldsDir = join(root, 'worlds');
const folders = existsSync(worldsDir)
  ? readdirSync(worldsDir, { withFileTypes: true }).filter((d) => !d.name.startsWith('.'))
  : [];
for (const d of folders) {
  if (d.isSymbolicLink()) fail(`worlds/${d.name}: symlinks are not allowed`);
  else if (!d.isDirectory()) fail(`worlds/${d.name}: only registered room directories are allowed directly under worlds/`);
  else if (!ids.has(d.name)) fail(`worlds/${d.name}: not in registry.json (add it, or remove the folder)`);
}
for (const id of ids) {
  const dir = join(worldsDir, id);
  if (!existsSync(dir)) fail(`worlds/${id}: registered but has no folder`);
  else if (!existsSync(join(dir, 'index.ts'))) fail(`worlds/${id}: missing index.ts`);
}

// ---------------------------------------------------------------- files
function readHead(file, n) {
  const fd = openSync(file, 'r');
  try {
    const buf = Buffer.alloc(n);
    const got = readSync(fd, buf, 0, n, 0);
    return buf.subarray(0, got);
  } finally { closeSync(fd); }
}

function checkTexture(file, size) {
  const lower = file.toLowerCase();
  let dims = null;
  if (lower.endsWith('.png')) {
    const h = readHead(file, 24);
    if (h.length < 24 || h.readUInt32BE(0) !== 0x89504e47 || h.toString('ascii', 12, 16) !== 'IHDR') { fail(`${rel(file)}: not a valid PNG`); return; }
    dims = [h.readUInt32BE(16), h.readUInt32BE(20)];
  } else if (lower.endsWith('.ktx2')) {
    const h = readHead(file, 48);
    if (h.length < 48 || !h.subarray(0, 12).equals(KTX2_MAGIC)) { fail(`${rel(file)}: not a valid KTX2`); return; }
    const vkFormat = h.readUInt32LE(12);
    const w = h.readUInt32LE(20);
    const ht = Math.max(1, h.readUInt32LE(24));
    const levelCount = h.readUInt32LE(40);
    const supercompression = h.readUInt32LE(44);
    if (!KTX2_VK_FORMATS.has(vkFormat)) fail(`${rel(file)}: unsupported KTX2 vkFormat ${vkFormat} (see AGENTS.md)`);
    if (supercompression !== 0 && supercompression !== 3) {
      fail(`${rel(file)}: unsupported KTX2 supercompression scheme ${supercompression} (use 0=none or 3=zlib; zstd and BasisLZ are not supported)`);
    }
    const expectedMips = w >= 1 && ht >= 1 ? Math.floor(Math.log2(Math.max(w, ht))) + 1 : 1;
    if (levelCount !== expectedMips) {
      fail(`${rel(file)}: KTX2 has ${levelCount} mip level${levelCount === 1 ? '' : 's'} (expected full mip chain of ${expectedMips} for ${w}×${ht})`);
    }
    dims = [w, ht];
  } else if (lower.endsWith('.glb')) {
    if (size < 20) { fail(`${rel(file)}: not a valid GLB`); return; }
    const buf = readFileSync(file);
    if (buf.readUInt32LE(0) !== 0x46546c67 || buf.readUInt32LE(16) !== 0x4e4f534a) { fail(`${rel(file)}: not a valid GLB`); return; }
    try {
      const json = JSON.parse(buf.toString('utf8', 20, 20 + buf.readUInt32LE(12)));
      const used = [...(json.extensionsUsed ?? []), ...(json.extensionsRequired ?? [])];
      const packed = used.filter((e) => /draco|meshopt|basisu|ktx2/i.test(e));
      if (packed.length) fail(`${rel(file)}: compressed GLB (${[...new Set(packed)].join(', ')}): export it uncompressed`);
    } catch { fail(`${rel(file)}: GLB JSON chunk does not parse`); }
    return;
  } else return;
  const [w, h] = dims;
  if (w < 1 || h < 1 || w > textureEdge || h > textureEdge) fail(`${rel(file)}: ${w}×${h} px (each side must be 1–${textureEdge})`);
}

function walkRoom(dir, out) {
  for (const name of readdirSync(dir)) {
    const p = join(dir, name);
    const st = lstatSync(p);
    if (st.isSymbolicLink()) { fail(`${rel(p)}: symlinks are not allowed`); continue; }
    if (st.isDirectory()) { walkRoom(p, out); continue; }
    if (!st.isFile()) { fail(`${rel(p)}: not a regular file`); continue; }
    if (st.size > fileBytes) fail(`${rel(p)}: ${kib(st.size)} is over the ${kib(fileBytes)} per-file budget`);
    checkTexture(p, st.size);
    out.files++;
    out.bytes += st.size;
  }
}

const summary = [];
for (const id of ids) {
  const dir = join(worldsDir, id);
  if (!existsSync(dir) || lstatSync(dir).isSymbolicLink()) continue;
  const tally = { files: 0, bytes: 0 };
  walkRoom(dir, tally);
  if (tally.bytes > roomBytes) fail(`worlds/${id}: ${kib(tally.bytes)} is over the ${kib(roomBytes)} per-room budget`);
  summary.push([id, tally]);
}

const width = Math.max(4, ...summary.map(([id]) => id.length));
console.log(`rooms (budget ${kib(roomBytes)} per room, ${kib(fileBytes)} per file, textures ≤ ${textureEdge} px):`);
for (const [id, t] of summary) {
  const pct = ((t.bytes / roomBytes) * 100).toFixed(1);
  console.log(`  ${id.padEnd(width)}  ${kib(t.bytes).padStart(11)}  ${String(t.files).padStart(4)} file${t.files === 1 ? ' ' : 's'}  ${pct.padStart(5)}%`);
}
if (errors.length) {
  console.error(`\n${errors.length} problem${errors.length === 1 ? '' : 's'}:`);
  for (const e of errors) console.error(`  - ${e}`);
  process.exit(1);
}
console.log(`ok: ${summary.length} room${summary.length === 1 ? '' : 's'}`);
