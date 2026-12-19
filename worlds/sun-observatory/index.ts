import {
  MeshBuilder,
  NO_GROUND,
  defineRoom,
  type GpuMesh,
  type RoomContext,
  type V3,
} from '@portalverse/core';
import skyShader from './shaders/sky.wgsl';
import cloudsShader from './shaders/clouds.wgsl';
import observatoryShader from './shaders/observatory.wgsl';

const IDENTITY = new Float32Array([
  1, 0, 0, 0,
  0, 1, 0, 0,
  0, 0, 1, 0,
  0, 0, 0, 1,
]);

function writeRotationMatrix(
  out: Float32Array,
  cx: number,
  cy: number,
  cz: number,
  ax: number,
  ay: number,
  az: number,
): Float32Array {
  const cxr = Math.cos(ax), sxr = Math.sin(ax);
  const cyr = Math.cos(ay), syr = Math.sin(ay);
  const czr = Math.cos(az), szr = Math.sin(az);

  // R = Ry * Rx * Rz (column-major)
  out[0] = cyr * czr + syr * sxr * szr;
  out[1] = cxr * szr;
  out[2] = -syr * czr + cyr * sxr * szr;
  out[3] = 0;

  out[4] = -cyr * szr + syr * sxr * czr;
  out[5] = cxr * czr;
  out[6] = syr * szr + cyr * sxr * czr;
  out[7] = 0;

  out[8] = syr * cxr;
  out[9] = -sxr;
  out[10] = cyr * cxr;
  out[11] = 0;

  out[12] = cx;
  out[13] = cy;
  out[14] = cz;
  out[15] = 1;
  return out;
}

function addTorusRing(mb: MeshBuilder, radius: number, tubeRadius: number, majorSeg = 64, minorSeg = 12) {
  const base = mb.vertexCount;
  const indices: number[] = [];
  for (let i = 0; i <= majorSeg; i++) {
    const u = (i / majorSeg) * Math.PI * 2;
    const cu = Math.cos(u), su = Math.sin(u);
    for (let j = 0; j <= minorSeg; j++) {
      const v = (j / minorSeg) * Math.PI * 2;
      const cv = Math.cos(v), sv = Math.sin(v);
      const r = radius + tubeRadius * cv;
      const p: V3 = [r * cu, tubeRadius * sv, r * su];
      const n: V3 = [cv * cu, sv, cv * su];
      mb.vertex(p, n, [i / majorSeg, j / minorSeg]);
    }
  }
  const stride = minorSeg + 1;
  for (let i = 0; i < majorSeg; i++) {
    for (let j = 0; j < minorSeg; j++) {
      const a = base + i * stride + j;
      const b = a + stride;
      indices.push(a, a + 1, b, b, a + 1, b + 1);
    }
  }
  for (let k = 0; k < indices.length; k += 3) {
    mb.tri(indices[k], indices[k + 1], indices[k + 2]);
  }
}

interface PillarPos {
  x: number;
  z: number;
  r: number;
}

const PILLARS: PillarPos[] = [];
for (let i = -3; i <= 3; i++) {
  const z = i * 10;
  if (Math.abs(z) < 4) continue;
  PILLARS.push({ x: -4.25, z, r: 0.58 }, { x: 4.25, z, r: 0.58 });
}

function buildStaticMesh(): MeshBuilder {
  const mb = new MeshBuilder();
  const marble: [number, number, number] = [0.92, 0.88, 0.82];
  const brass: [number, number, number] = [0.94, 0.71, 0.25];
  const glow: [number, number, number] = [1.0, 0.86, 0.55];

  // Main marble promenade deck (level at Y = 0 from Z = +39 to Z = -39).
  mb.setColor(marble, 0).push().translate(0, -0.45, 0).box(9.6, 0.9, 78).pop();
  // Underside stepped brass trim molding.
  mb.setColor(brass, 1).push().translate(0, -1.05, 0).box(8.8, 0.35, 77.2).pop();
  mb.setColor(marble, 0).push().translate(0, -1.55, 0).box(7.2, 0.65, 75.5).pop();

  // Central celestial plaza widening (still strictly level at Y = 0).
  mb.setColor(marble, 0).push().translate(0, -0.46, 0).cylinder(7.6, 0.92, 40, true).pop();
  mb.setColor(brass, 1).push().translate(0, -0.96, 0).cylinder(7.85, 0.22, 40, true).pop();

  // Low stone balustrades flanking the walkway outside the central plaza.
  for (const side of [-1, 1]) {
    const x = side * 4.45;
    for (const segZ of [-22, 22]) {
      mb.setColor(marble, 0).push().translate(x, 0.42, segZ).box(0.36, 0.84, 24).pop();
      mb.setColor(brass, 1).push().translate(x, 0.9, segZ).box(0.52, 0.14, 24.2).pop();
    }
  }

  // Colonnade pillars and warm tripod lanterns.
  for (const p of PILLARS) {
    mb.setColor(marble, 0).push().translate(p.x, 0.28, p.z).box(1.15, 0.56, 1.15).pop();
    mb.setColor(marble, 0).push().translate(p.x, 3.05, p.z).cylinder(0.34, 5.0, 14, true, 0.29).pop();
    mb.setColor(brass, 1).push().translate(p.x, 5.65, p.z).box(0.95, 0.26, 0.95).pop();
    mb.setColor(glow, 2).push().translate(p.x, 6.18, p.z).sphere(0.28, 12, 8).pop();
    mb.setColor(brass, 1).push().translate(p.x, 6.52, p.z).cylinder(0.08, 0.28, 8, true, 0.02).pop();
  }

  return mb;
}

function buildCloudMesh(): MeshBuilder {
  const mb = new MeshBuilder();
  const segs = 72;
  const extent = 260;
  const y = -15.5;
  mb.setColor([1, 1, 1], 0);
  for (let iz = 0; iz <= segs; iz++) {
    const vz = iz / segs;
    const z = (vz * 2 - 1) * extent;
    for (let ix = 0; ix <= segs; ix++) {
      const vx = ix / segs;
      const x = (vx * 2 - 1) * extent;
      mb.vertex([x, y, z], [0, 1, 0], [vx, vz]);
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

function buildArmillaryRingMesh(radius: number, tube: number): MeshBuilder {
  const mb = new MeshBuilder();
  mb.setColor([0.96, 0.72, 0.26], 1);
  addTorusRing(mb, radius, tube, 72, 12);
  // Decorative meridian ticks around the ring.
  for (let i = 0; i < 12; i++) {
    const a = (i / 12) * Math.PI * 2;
    mb.push()
      .rotateY(a)
      .translate(radius, 0, 0)
      .sphere(tube * 1.65, 8, 6)
      .pop();
  }
  return mb;
}

const staticBuilder = buildStaticMesh();
const cloudBuilder = buildCloudMesh();
const ringBuilders = [
  buildArmillaryRingMesh(18.5, 0.42),
  buildArmillaryRingMesh(13.8, 0.34),
  buildArmillaryRingMesh(9.4, 0.26),
];

export default defineRoom('sun-observatory', {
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

    ctx.setTerrainHeight((x, z) => {
      const onDeck = Math.abs(x) <= 4.8 && Math.abs(z) <= 39;
      const onPlaza = Math.hypot(x, z) <= 7.6;
      return onDeck || onPlaza ? 0 : NO_GROUND;
    });
    ctx.setWalkBounds({ minX: -40, maxX: 40, minZ: -45, maxZ: 45, minY: -12, maxY: 65 });
    ctx.setCollider({
      move(from, to, radius) {
        let x = to[0];
        let z = to[2];
        // Allow free flight above the pillars.
        if (from[1] > 6.6) return [x, z];
        for (const p of PILLARS) {
          const dx = x - p.x;
          const dz = z - p.z;
          const minD = p.r + radius;
          const d = Math.hypot(dx, dz);
          if (d < minD) {
            if (d > 1e-4) {
              x = p.x + (dx / d) * minD;
              z = p.z + (dz / d) * minD;
            } else {
              x = p.x + minD;
            }
          }
        }
        // Balustrade segments flanking the walkway outside the central plaza.
        if (from[1] < 1.1) {
          for (const side of [-1, 1]) {
            const bx = side * 4.45;
            const halfW = 0.22 + radius;
            for (const bz of [-22, 22]) {
              const halfD = 12.0 + radius;
              const dx = x - bx;
              const dz = z - bz;
              if (Math.abs(dx) < halfW && Math.abs(dz) < halfD) {
                const penX = halfW - Math.abs(dx);
                const penZ = halfD - Math.abs(dz);
                if (penX < penZ) x = bx + Math.sign(dx || -side) * halfW;
                else z = bz + Math.sign(dz || 1) * halfD;
              }
            }
          }
        }
        return [x, z];
      },
    });

    const staticMesh: GpuMesh = staticBuilder.upload(kit, 'sun-obs.static');
    owned.push(staticMesh.vertices, staticMesh.indices);
    await ctx.breathe();
    const cloudMesh: GpuMesh = cloudBuilder.upload(kit, 'sun-obs.clouds', { separateCoplanar: false });
    owned.push(cloudMesh.vertices, cloudMesh.indices);
    const ringMeshes: GpuMesh[] = ringBuilders.map((b, idx) => {
      const m = b.upload(kit, `sun-obs.ring${idx}`, { separateCoplanar: false });
      owned.push(m.vertices, m.indices);
      return m;
    });

    const staticUniform = kit.uniforms(observatoryShader.structs.RingParams, 'sun-obs.static.params');
    owned.push(staticUniform);
    staticUniform.set({ model: IDENTITY, emissive: [3.2, 1.9, 0.72, 1] });

    const ringUniforms = ringMeshes.map((_, idx) => {
      const u = kit.uniforms(observatoryShader.structs.RingParams, `sun-obs.ring${idx}.params`);
      owned.push(u);
      u.set({ model: IDENTITY, emissive: [2.4, 1.5, 0.6, 1] });
      return u;
    });
    const ringMats = [new Float32Array(16), new Float32Array(16), new Float32Array(16)];

    const pass = kit.pass({
      label: 'sun-observatory',
      color: [{ target: ctx.target.color, clear: { r: 0.08, g: 0.05, b: 0.12, a: 1 } }],
      depth: { target: ctx.target.depth, clear: 0 },
    });
    passes.push(pass);

    pass.fullscreen(skyShader, { label: 'sun-obs.sky' });
    pass.draw(cloudsShader, {
      label: 'sun-obs.clouds',
      bind: { verts: cloudMesh.vertices },
      indices: { buffer: cloudMesh.indices, format: 'uint32' },
      count: cloudMesh.count,
      cull: 'none',
      backFaceBias: false,
    });
    pass.draw(observatoryShader, {
      label: 'sun-obs.static',
      bind: { verts: staticMesh.vertices, params: staticUniform },
      indices: { buffer: staticMesh.indices, format: 'uint32' },
      count: staticMesh.count,
      cull: 'back',
    });
    ringMeshes.forEach((mesh, idx) => {
      pass.draw(observatoryShader, {
        label: `sun-obs.ring${idx}`,
        bind: { verts: mesh.vertices, params: ringUniforms[idx] },
        indices: { buffer: mesh.indices, format: 'uint32' },
        count: mesh.count,
        cull: 'back',
      });
    });

    ctx.onUpdate((_dt, elapsed) => {
      ringUniforms[0].set({
        model: writeRotationMatrix(ringMats[0], 0, 23.4, 0, elapsed * 0.11 + 0.35, elapsed * 0.16, 0.18),
      });
      ringUniforms[1].set({
        model: writeRotationMatrix(ringMats[1], 0, 23.4, 0, -elapsed * 0.19 + 0.8, elapsed * 0.08, elapsed * 0.14),
      });
      ringUniforms[2].set({
        model: writeRotationMatrix(ringMats[2], 0, 23.4, 0, elapsed * 0.25, -elapsed * 0.28, 0.65),
      });
    });

    ctx.setRender(() => [pass]);
  },
});
