import {
  MeshBuilder,
  defineRoom,
  type GpuMesh,
  type RoomContext,
} from '@portalverse/core';
import { loadKtx2Texture } from '@portalverse/weft';
import { MONOLITH_PILLARS, duneHeight } from './dunes';
import sandstoneUrl from './assets/sandstone.ktx2?url';
import skyShader from './shaders/sky.wgsl';
import terrainShader from './shaders/terrain.wgsl';
import monolithsShader from './shaders/monoliths.wgsl';

function buildTerrainMesh(): MeshBuilder {
  const mb = new MeshBuilder();
  const segs = 112;
  const half = 180;
  const step = (half * 2) / segs;
  const eps = 0.6;

  mb.setColor([0.92, 0.68, 0.38], 0);
  for (let iz = 0; iz <= segs; iz++) {
    const z = -half + iz * step;
    for (let ix = 0; ix <= segs; ix++) {
      const x = -half + ix * step;
      const y = duneHeight(x, z);
      const hx = duneHeight(x + eps, z) - duneHeight(x - eps, z);
      const hz = duneHeight(x, z + eps) - duneHeight(x, z - eps);
      const nx = -hx;
      const ny = eps * 2;
      const nz = -hz;
      const invLen = 1 / Math.hypot(nx, ny, nz);
      mb.vertex([x, y, z], [nx * invLen, ny * invLen, nz * invLen], [x * 0.05, z * 0.05]);
    }
  }
  const stride = segs + 1;
  for (let iz = 0; iz < segs; iz++) {
    for (let ix = 0; ix < segs; ix++) {
      const a = iz * stride + ix;
      const b = a + stride;
      mb.tri(a, b, a + 1);
      mb.tri(a + 1, b, b + 1);
    }
  }
  return mb;
}

function buildMonolithMesh(): MeshBuilder {
  const mb = new MeshBuilder();
  const stoneColor: [number, number, number] = [0.78, 0.52, 0.32];
  const goldBand: [number, number, number] = [0.95, 0.72, 0.32];

  // Three monumental sandstone gate arches spanning the desert avenue.
  const zRows = [18, 0, -18];
  for (const z of zRows) {
    const pair = MONOLITH_PILLARS.filter((p) => p.z === z);
    const height = pair[0].h;
    const span = pair[1].x - pair[0].x + pair[0].w;
    for (const p of pair) {
      const baseY = duneHeight(p.x, p.z) - 2.0;
      const fullH = height - baseY;
      mb.setColor(stoneColor, 0);
      mb.push().translate(p.x, baseY + fullH * 0.5, p.z).box(p.w, fullH, p.d).pop();
      // Subtle stepped plinth and gilded collar.
      mb.push().translate(p.x, baseY + 2.4, p.z).box(p.w * 1.25, 1.4, p.d * 1.25).pop();
      mb.setColor(goldBand, 1);
      mb.push().translate(p.x, height - 1.35, p.z).box(p.w * 1.08, 0.28, p.d * 1.08).pop();
    }
    // Overhead lintel spanning well above player/portal height.
    mb.setColor(stoneColor, 0);
    mb.push().translate(0, height + 0.9, z).box(span + 1.8, 1.8, pair[0].d * 1.18).pop();
    mb.setColor(goldBand, 1);
    mb.push().translate(0, height + 0.15, z).box(span * 0.72, 0.22, pair[0].d * 1.26).pop();
  }

  // Far horizon sandstone obelisks for depth landmarks.
  const obelisks: [number, number, number, number][] = [
    [-38, -58, 4.5, 32],
    [42, -64, 5.2, 38],
    [-46, 52, 4.0, 26],
    [34, 62, 4.8, 29],
  ];
  for (const [ox, oz, ow, oh] of obelisks) {
    const baseY = duneHeight(ox, oz) - 3;
    mb.setColor(stoneColor, 0);
    mb.push().translate(ox, baseY + oh * 0.5, oz).box(ow, oh, ow).pop();
    mb.setColor(goldBand, 1);
    mb.push().translate(ox, baseY + oh + 1.4, oz).cylinder(ow * 0.58, 2.8, 4, true, 0.08).pop();
  }

  return mb;
}

const terrainBuilder = buildTerrainMesh();
const monolithBuilder = buildMonolithMesh();

export default defineRoom('singing-dunes', {
  async mount(ctx: RoomContext) {
    const { kit } = ctx;
    const passes: Array<{ dispose(): void }> = [];
    const owned: Array<Parameters<typeof kit.release>[number]> = [];
    // Register cleanup first so partial mounts (e.g. a failed texture load) never leak GPU allocations.
    ctx.onDispose(() => {
      for (const p of passes) p.dispose();
      if (owned.length) kit.release(...owned);
    });

    await ctx.breathe();

    ctx.setTerrainHeight((x, z) => duneHeight(x, z));
    ctx.setWalkBounds({ minX: -140, maxX: 140, minZ: -140, maxZ: 140, minY: -12, maxY: 75 });
    ctx.setCollider({
      move(from, to, radius) {
        let x = to[0];
        let z = to[2];
        for (const p of MONOLITH_PILLARS) {
          if (from[1] > p.h) continue;
          const halfW = p.w * 0.5 + radius;
          const halfD = p.d * 0.5 + radius;
          const dx = x - p.x;
          const dz = z - p.z;
          if (Math.abs(dx) < halfW && Math.abs(dz) < halfD) {
            const penX = halfW - Math.abs(dx);
            const penZ = halfD - Math.abs(dz);
            if (penX < penZ) x = p.x + Math.sign(dx || 1) * halfW;
            else z = p.z + Math.sign(dz || 1) * halfD;
          }
        }
        return [x, z];
      },
    });

    const terrainMesh: GpuMesh = terrainBuilder.upload(kit, 'singing-dunes.terrain', { separateCoplanar: false });
    owned.push(terrainMesh.vertices, terrainMesh.indices);
    await ctx.breathe();
    const monolithMesh: GpuMesh = monolithBuilder.upload(kit, 'singing-dunes.monoliths', { separateCoplanar: false });
    owned.push(monolithMesh.vertices, monolithMesh.indices);
    const stoneTex = await loadKtx2Texture(kit, sandstoneUrl, { label: 'singing-dunes.sandstone' });
    owned.push(stoneTex);

    const pass = kit.pass({
      label: 'singing-dunes',
      color: [{ target: ctx.target.color, clear: { r: 0.45, g: 0.30, b: 0.18, a: 1 } }],
      depth: { target: ctx.target.depth, clear: 0 },
    });
    passes.push(pass);

    pass.fullscreen(skyShader, { label: 'singing-dunes.sky' });
    pass.draw(terrainShader, {
      label: 'singing-dunes.terrain',
      bind: { verts: terrainMesh.vertices },
      indices: { buffer: terrainMesh.indices, format: 'uint32' },
      count: terrainMesh.count,
      cull: 'back',
    });
    pass.draw(monolithsShader, {
      label: 'singing-dunes.monoliths',
      bind: { verts: monolithMesh.vertices, stoneTex },
      indices: { buffer: monolithMesh.indices, format: 'uint32' },
      count: monolithMesh.count,
      cull: 'back',
    });

    ctx.setRender(() => [pass]);
  },
});
