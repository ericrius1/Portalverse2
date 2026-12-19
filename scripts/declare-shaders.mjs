#!/usr/bin/env node
// Writes the typed `.d.wgsl.ts` declaration beside every .wgsl file in packages/core/src and worlds/ (the Vite plugin
// writes the same files while it runs; this does it without starting Vite, for type checks and CI).
//   node scripts/declare-shaders.mjs                  write what changed
//   node scripts/declare-shaders.mjs --check          fail if any declaration is missing or out of date
//   node scripts/declare-shaders.mjs packages/core    only the shaders under the given folders
import { existsSync, readdirSync, readFileSync, statSync } from 'node:fs';
import { createRequire } from 'node:module';
import { dirname, join, relative, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { compileWgsl, declaration, writeDeclaration } from '@portalverse/weft/wgsl';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const check = process.argv.includes('--check');

const require = createRequire(join(root, 'package.json'));
const weftPkgJson = require.resolve('@portalverse/weft/package.json');
const weftPkg = JSON.parse(readFileSync(weftPkgJson, 'utf8'));
const weftShaders = resolve(dirname(weftPkgJson), weftPkg.weft?.shaders ?? 'shaders');

const SKIP = new Set(['node_modules', 'dist', '.git']);
function* walk(dir) {
  if (!existsSync(dir)) return;
  for (const name of readdirSync(dir)) {
    if (SKIP.has(name) || name.startsWith('.')) continue;
    const p = join(dir, name);
    if (statSync(p).isDirectory()) yield* walk(p);
    else if (name.endsWith('.wgsl')) yield p;
  }
}

const dirs = process.argv.slice(2).filter((a) => !a.startsWith('--'));
const roots = dirs.length ? dirs.map((d) => resolve(root, d)) : [join(root, 'packages', 'core', 'src'), join(root, 'worlds')];
const files = [...new Set(roots.flatMap((d) => [...walk(d)]))].sort();
let changed = 0, stale = 0, failed = 0;
for (const file of files) {
  const rel = relative(root, file).split('\\').join('/');
  try {
    const s = compileWgsl(file, { root, libs: { weft: weftShaders } });
    if (check) {
      const dts = file.replace(/\.wgsl$/, '.d.wgsl.ts');
      const want = declaration(s, '@portalverse/weft', { file, root });
      if (!existsSync(dts) || readFileSync(dts, 'utf8') !== want) { stale++; console.error(`stale: ${rel}`); }
    } else if (writeDeclaration(file, s, '@portalverse/weft', { file, root })) {
      changed++;
      console.log(`wrote ${rel.replace(/\.wgsl$/, '.d.wgsl.ts')}`);
    }
  } catch (err) {
    failed++;
    console.error(`${rel}: ${err instanceof Error ? err.message : String(err)}`);
  }
}
console.log(`${files.length} shader(s): ${check ? `${stale} stale` : `${changed} declaration(s) written`}, ${failed} failed`);
if (failed || stale) process.exit(1);
