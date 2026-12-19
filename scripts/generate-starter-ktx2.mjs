#!/usr/bin/env node
// MIT License — Copyright (c) 2026 Eric Levin
// Procedurally generates the original starter KTX2 texture at worlds/singing-dunes/assets/sandstone.ktx2
// (256x256 rgba8unorm-srgb, full 9-level mip chain, zlib supercompression scheme 3).
// Run after `pnpm run build:weft`:  node scripts/generate-starter-ktx2.mjs
import { mkdirSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { register } from 'node:module';
import { deflateSync } from 'node:zlib';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
register('../packages/weft/test/hooks.mjs', import.meta.url);
const { encodeKtx2, parseKtx2 } = await import('../packages/weft/dist/src/ktx2.js');

const SIZE = 256;

function hash2(x, y) {
  const n = Math.sin(x * 127.1 + y * 311.7) * 43758.5453123;
  return n - Math.floor(n);
}

function tileNoise(u, v, freq) {
  const x = u * freq;
  const y = v * freq;
  const ix = Math.floor(x);
  const iy = Math.floor(y);
  const fx = x - ix;
  const fy = y - iy;
  const sx = fx * fx * (3 - 2 * fx);
  const sy = fy * fy * (3 - 2 * fy);
  const wrap = (a) => ((a % freq) + freq) % freq;
  const a = hash2(wrap(ix), wrap(iy));
  const b = hash2(wrap(ix + 1), wrap(iy));
  const c = hash2(wrap(ix), wrap(iy + 1));
  const d = hash2(wrap(ix + 1), wrap(iy + 1));
  return a + (b - a) * sx + (c - a) * sy + (a - b - c + d) * sx * sy;
}

const top = new Uint8Array(SIZE * SIZE * 4);
for (let y = 0; y < SIZE; y++) {
  const v = y / SIZE;
  for (let x = 0; x < SIZE; x++) {
    const u = x / SIZE;
    const warp = (tileNoise(u, v, 4) - 0.5) * 0.08 + (tileNoise(u, v, 8) - 0.5) * 0.03;
    const strata = 0.5 + 0.5 * Math.sin((v + warp) * Math.PI * 2 * 6);
    const fineBand = 0.5 + 0.5 * Math.sin((v + warp * 1.4) * Math.PI * 2 * 18);
    const grain = tileNoise(u, v, 32) * 0.14 - 0.07;
    const t = Math.max(0, Math.min(1, strata * 0.62 + fineBand * 0.28 + 0.1 + grain));
    const i = (y * SIZE + x) * 4;
    top[i] = Math.round(Math.max(0, Math.min(255, 138 + t * 88)));
    top[i + 1] = Math.round(Math.max(0, Math.min(255, 86 + t * 72)));
    top[i + 2] = Math.round(Math.max(0, Math.min(255, 58 + t * 48)));
    top[i + 3] = 255;
  }
}

const rawMips = [top];
let w = SIZE;
let h = SIZE;
while (w > 1 || h > 1) {
  const prev = rawMips[rawMips.length - 1];
  const nw = Math.max(1, w >> 1);
  const nh = Math.max(1, h >> 1);
  const next = new Uint8Array(nw * nh * 4);
  for (let y = 0; y < nh; y++) {
    for (let x = 0; x < nw; x++) {
      let r = 0, g = 0, b = 0, a = 0;
      for (let dy = 0; dy < 2; dy++) {
        const sy = Math.min(h - 1, y * 2 + dy);
        for (let dx = 0; dx < 2; dx++) {
          const sx = Math.min(w - 1, x * 2 + dx);
          const si = (sy * w + sx) * 4;
          r += prev[si];
          g += prev[si + 1];
          b += prev[si + 2];
          a += prev[si + 3];
        }
      }
      const di = (y * nw + x) * 4;
      next[di] = Math.round(r / 4);
      next[di + 1] = Math.round(g / 4);
      next[di + 2] = Math.round(b / 4);
      next[di + 3] = Math.round(a / 4);
    }
  }
  rawMips.push(next);
  w = nw;
  h = nh;
}

const compressed = rawMips.map((m) => new Uint8Array(deflateSync(m, { level: 9 })));
const rawLengths = rawMips.map((m) => m.byteLength);
const ktxBytes = encodeKtx2({
  format: 'rgba8unorm-srgb',
  width: SIZE,
  height: SIZE,
  levels: compressed,
  supercompression: 3,
  uncompressedByteLengths: rawLengths,
});

const outDir = join(root, 'worlds', 'singing-dunes', 'assets');
const outFile = join(outDir, 'sandstone.ktx2');
mkdirSync(outDir, { recursive: true });
writeFileSync(outFile, ktxBytes);

const check = await parseKtx2(ktxBytes);
console.log(
  `wrote worlds/singing-dunes/assets/sandstone.ktx2: ${ktxBytes.byteLength} B (${rawLengths.reduce((a, b) => a + b, 0)} B raw, ${check.levels.length} mips, ${check.width}x${check.height} ${check.format}, supercompression=${check.supercompression})`,
);
