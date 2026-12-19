import {
  MeshBuilder,
  defineRoom,
  seededRandom,
  type GpuMesh,
  type RoomContext,
} from '@portalverse/core';
import skyShader from './shaders/sky.wgsl';
import groveShader from './shaders/grove.wgsl';
import sporesShader from './shaders/spores.wgsl';

interface TrunkSpec {
  x: number;
  z: number;
  r: number;
  h: number;
}

const SPORE_COUNT = 220;

function generateLayout() {
  const rng = seededRandom(0x51a7b3);
  const trunks: TrunkSpec[] = [];

  // Cathedral rows flanking the clear portal-to-portal corridor (|X| >= 6.5).
  for (let i = -3; i <= 3; i++) {
    const zBase = i * 11.2;
    for (const side of [-1, 1]) {
      trunks.push({
        x: side * (7.2 + rng() * 1.4),
        z: zBase + (rng() - 0.5) * 2.4,
        r: 1.05 + rng() * 0.45,
        h: 26 + rng() * 10,
      });
    }
  }
  // Outer grove ring for depth and silhouette.
  for (let i = 0; i < 28; i++) {
    const angle = (i / 28) * Math.PI * 2 + (rng() - 0.5) * 0.14;
    const dist = 20 + rng() * 24;
    const x = Math.cos(angle) * dist;
    const z = Math.sin(angle) * dist * 1.15;
    if (Math.abs(x) < 6.8 && Math.abs(z) < 42) continue;
    trunks.push({ x, z, r: 1.2 + rng() * 0.9, h: 30 + rng() * 16 });
  }

  const mb = new MeshBuilder();

  // Ground plane level at Y = 0 (strictly flat along the entire corridor).
  mb.setColor([0.08, 0.14, 0.13], 0);
  mb.push().translate(0, -0.02, 0).box(160, 0.04, 160).pop();

  // Fluted redwood trunks & tiered canopy discs.
  for (const t of trunks) {
    mb.setColor([0.14, 0.07, 0.04], 1);
    // Flared buttress root base.
    mb.push().translate(t.x, 1.4, t.z).cylinder(t.r * 1.42, 2.8, 12, true, t.r * 0.98).pop();
    mb.push().translate(t.x, t.h * 0.5, t.z).cylinder(t.r, t.h, 12, false, t.r * 0.58).pop();

    // Layered dark emerald canopy crowns high overhead.
    mb.setColor([0.03, 0.11, 0.09], 2);
    for (let layer = 0; layer < 3; layer++) {
      const ly = t.h * (0.58 + layer * 0.16);
      const lr = t.r * (4.4 - layer * 0.85);
      mb.push().translate(t.x, ly, t.z).cylinder(lr, 1.8, 10, true, lr * 0.32).pop();
    }
  }

  // Bioluminescent mushroom clusters lining the path borders (|X| in 3.8..5.6).
  const palette: [number, number, number][] = [
    [0.14, 1.35, 0.88],
    [0.18, 1.05, 1.55],
    [0.56, 0.42, 1.48],
  ];
  for (let i = -9; i <= 9; i++) {
    for (const side of [-1, 1]) {
      const cx = side * (3.9 + rng() * 1.8);
      const cz = i * 3.7 + (rng() - 0.5) * 1.1;
      if (Math.abs(cz) > 34.5) continue;
      const count = 2 + Math.floor(rng() * 3);
      for (let m = 0; m < count; m++) {
        const mx = cx + (rng() - 0.5) * 1.1;
        const mz = cz + (rng() - 0.5) * 1.1;
        const h = 0.25 + rng() * 0.68;
        const capR = 0.16 + rng() * 0.28;
        mb.setColor([0.22, 0.26, 0.28], 1);
        mb.push().translate(mx, h * 0.5, mz).cylinder(capR * 0.22, h, 7, false, capR * 0.15).pop();
        mb.setColor(palette[Math.floor(rng() * palette.length)], 3);
        mb.push().translate(mx, h, mz).cylinder(capR, capR * 0.52, 9, true, capR * 0.18).pop();
      }
    }
  }

  // Spore storage buffer: 8 floats (32 bytes) per instance.
  const sporeData = new Float32Array(SPORE_COUNT * 8);
  for (let i = 0; i < SPORE_COUNT; i++) {
    const o = i * 8;
    sporeData[o + 0] = (rng() - 0.5) * 32;
    sporeData[o + 1] = 0.9 + rng() * 11.5;
    sporeData[o + 2] = (rng() - 0.5) * 74;
    sporeData[o + 3] = 0.6 + rng() * 2.2;
    sporeData[o + 4] = rng() * Math.PI * 2;
    sporeData[o + 5] = 0.25 + rng() * 0.65;
    sporeData[o + 6] = 0.045 + rng() * 0.08;
    sporeData[o + 7] = rng();
  }

  return { trunks, meshBuilder: mb, sporeData };
}

const layout = generateLayout();

export default defineRoom('biolum-grove', {
  async mount(ctx: RoomContext) {
    const { kit } = ctx;
    const passes: Array<{ dispose(): void }> = [];
    const owned: Array<Parameters<typeof kit.release>[number]> = [];
    // Register cleanup first so partial mounts never leak GPU allocations.
    ctx.onDispose(() => {
      for (const p of passes) p.dispose();
      if (owned.length) kit.release(...owned);
    });

    await ctx.breathe();

    ctx.setTerrainHeight(() => 0);
    ctx.setWalkBounds({ minX: -52, maxX: 52, minZ: -52, maxZ: 52, minY: -2, maxY: 48 });
    ctx.setCollider({
      move(from, to, radius) {
        let x = to[0];
        let z = to[2];
        for (const t of layout.trunks) {
          if (from[1] > t.h) continue;
          const dx = x - t.x;
          const dz = z - t.z;
          const trunkRadius = from[1] < 2.8 ? t.r * 1.42 : t.r;
          const minD = trunkRadius + radius;
          const d = Math.hypot(dx, dz);
          if (d < minD) {
            if (d > 1e-4) {
              x = t.x + (dx / d) * minD;
              z = t.z + (dz / d) * minD;
            } else {
              x = t.x + minD;
            }
          }
        }
        return [x, z];
      },
    });

    const mesh: GpuMesh = layout.meshBuilder.upload(kit, 'biolum-grove.mesh', { separateCoplanar: false });
    owned.push(mesh.vertices, mesh.indices);
    await ctx.breathe();

    const sporeBuffer = kit.storage({ label: 'biolum-grove.spores', data: layout.sporeData, stride: 32 });
    owned.push(sporeBuffer);
    const params = kit.uniforms(groveShader.structs.GroveParams, 'biolum-grove.params');
    owned.push(params);
    params.set({ playerPos: [0, 0, 0, 0] });

    const pass = kit.pass({
      label: 'biolum-grove',
      color: [{ target: ctx.target.color, clear: { r: 0.01, g: 0.03, b: 0.04, a: 1 } }],
      depth: { target: ctx.target.depth, clear: 0 },
    });
    passes.push(pass);

    pass.fullscreen(skyShader, { label: 'biolum-grove.sky' });
    pass.draw(groveShader, {
      label: 'biolum-grove.world',
      bind: { verts: mesh.vertices, params },
      indices: { buffer: mesh.indices, format: 'uint32' },
      count: mesh.count,
      cull: 'back',
    });
    pass.draw(sporesShader, {
      label: 'biolum-grove.spores',
      bind: { seeds: sporeBuffer },
      count: 6,
      instances: SPORE_COUNT,
      cull: 'none',
      blend: 'add',
      depthWrite: false,
      depthCompare: 'greater-equal',
    });

    ctx.onUpdate(() => {
      const p = ctx.player?.position;
      if (p) {
        params.set({ playerPos: [p[0], p[1], p[2], 1] });
      } else {
        params.set({ playerPos: [0, 0, 0, 0] });
      }
    });

    ctx.setRender(() => [pass]);
  },
});
