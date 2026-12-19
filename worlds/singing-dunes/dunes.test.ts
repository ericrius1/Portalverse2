import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { parseKtx2 } from '@portalverse/weft';
import { PORTAL_ENTRANCE_Z, PORTAL_EXIT_Z, duneHeight } from './dunes';

describe('singing-dunes terrain', () => {
  it('stays level at Y = 0 through both portal thresholds', () => {
    expect(Math.abs(duneHeight(0, PORTAL_ENTRANCE_Z))).toBeLessThan(0.01);
    expect(Math.abs(duneHeight(0, PORTAL_EXIT_Z))).toBeLessThan(0.01);
    for (const dx of [-3, -1.5, 0, 1.5, 3]) {
      expect(Math.abs(duneHeight(dx, PORTAL_ENTRANCE_Z))).toBeLessThan(0.01);
      expect(Math.abs(duneHeight(dx, PORTAL_EXIT_Z))).toBeLessThan(0.01);
    }
  });

  it('rises into sculpted dunes outside the central playa', () => {
    const samples: number[] = [];
    for (let z = -30; z <= 30; z += 6) {
      for (let x = -40; x <= 40; x += 8) {
        if (Math.abs(x) >= 16) samples.push(duneHeight(x, z));
      }
    }
    const min = Math.min(...samples);
    const max = Math.max(...samples);
    expect(max - min).toBeGreaterThan(2.5);
  });

  it('is continuous with no NaN or Infinity values', () => {
    for (let z = -120; z <= 120; z += 15) {
      for (let x = -120; x <= 120; x += 15) {
        const h = duneHeight(x, z);
        expect(Number.isFinite(h)).toBe(true);
      }
    }
  });
});

describe('singing-dunes starter KTX2 asset', () => {
  it('decodes cleanly with full mip chain and zlib supercompression', async () => {
    const file = resolve(import.meta.dirname, 'assets', 'sandstone.ktx2');
    const bytes = readFileSync(file);
    const ktx = await parseKtx2(bytes);
    expect(ktx.width).toBe(256);
    expect(ktx.height).toBe(256);
    expect(ktx.format).toBe('rgba8unorm-srgb');
    expect(ktx.supercompression).toBe(3);
    expect(ktx.levels.length).toBe(9);
  });
});
