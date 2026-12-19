// Draws the active room's portals: the arch and the aperture showing the live view through each one. Geometry is
// built once and shared; each portal slot has its own uniforms.
import { MeshBuilder, Ref, type Draw, type GpuMesh, type Kit, type RenderPass, type Texture, type UniformBuffer } from '@portalverse/weft';
import portalShader, { type PortalUniforms } from './shaders/portalArch.wgsl';
import { PORTAL_CENTER_Y, PORTAL_RADIUS } from './layout';
import type { PortalEndpoint } from './types';

/** Entrance, exit and up to five side portals. */
export const MAX_PORTALS = 7;

export interface PortalInstance {
  endpoint: PortalEndpoint;
  /** This frame's view through the portal, or null for the idle swirl. */
  live: Texture | null;
}

/** '#rgb' / '#rrggbb' to linear RGB (white for anything else). */
export function linearColor(hex: string): [number, number, number] {
  let h = (hex ?? '').trim().replace(/^#/, '');
  if (h.length === 3) h = h.split('').map((c) => c + c).join('');
  if (!/^[0-9a-fA-F]{6}$/.test(h)) return [1, 1, 1];
  const lin = (c: number) => (c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4));
  return [0, 2, 4].map((i) => lin(parseInt(h.slice(i, i + 2), 16) / 255)) as [number, number, number];
}

function phaseOf(id: string) {
  let h = 2166136261;
  for (let i = 0; i < id.length; i++) h = Math.imul(h ^ id.charCodeAt(i), 16777619);
  return ((h >>> 0) / 4294967296) * Math.PI * 2;
}

const STONE = [0.56, 0.52, 0.47, 1];
const STONE_DARK = [0.38, 0.35, 0.32, 1];
const BRONZE = [0.62, 0.43, 0.22, 1];
const ENERGY = [1, 1, 1, 1];
const SEG = 96;

/** The arch, in portal space: the opening in the XY plane centred at (0, PORTAL_CENTER_Y, 0), -Z into the room. */
function buildArch(): MeshBuilder {
  const R = PORTAL_RADIUS, CY = PORTAL_CENTER_Y;
  const b = new MeshBuilder();
  // stone frame: a lathe about the opening's axis, its profile in (radius, depth), counter-clockwise for outward
  // normals, corners doubled so they stay crisp (all but the first: a doubled first point has no direction, so no normal)
  const stone: [number, number][] = [
    [R + 0.2, -0.3],
    [R + 0.82, -0.3], [R + 0.82, -0.3],
    [R + 0.95, -0.17], [R + 0.95, -0.17],
    [R + 0.95, 0.17], [R + 0.95, 0.17],
    [R + 0.82, 0.3], [R + 0.82, 0.3],
    [R + 0.2, 0.3], [R + 0.2, 0.3],
    [R + 0.2, -0.3],
  ];
  b.push().translate(0, CY, 0).rotateX(Math.PI / 2);
  b.setColor(STONE, 0).lathe(stone, SEG);
  // a raised band on each face
  for (const z of [-0.3, 0.3]) {
    const s = Math.sign(z);
    b.setColor(STONE_DARK, 0).lathe(s < 0
      ? [[R + 0.45, z], [R + 0.45, z - 0.04], [R + 0.45, z - 0.04], [R + 0.6, z - 0.04], [R + 0.6, z - 0.04], [R + 0.6, z]]
      : [[R + 0.6, z], [R + 0.6, z + 0.04], [R + 0.6, z + 0.04], [R + 0.45, z + 0.04], [R + 0.45, z + 0.04], [R + 0.45, z]], SEG);
  }
  // bronze trim lining the opening
  const trim: [number, number][] = [
    [R + 0.05, -0.36],
    [R + 0.24, -0.36], [R + 0.24, -0.36],
    [R + 0.24, 0.36], [R + 0.24, 0.36],
    [R + 0.05, 0.36], [R + 0.05, 0.36],
    [R + 0.05, -0.36],
  ];
  b.setColor(BRONZE, 1).lathe(trim, SEG);
  b.pop();
  // the energy edge: a tube round the opening
  const ring: [number, number, number][] = [];
  for (let i = 0; i < SEG; i++) {
    const a = (i / SEG) * Math.PI * 2;
    ring.push([Math.cos(a) * (R + 0.04), CY + Math.sin(a) * (R + 0.04), 0]);
  }
  b.setColor(ENERGY, 2).tube(ring, 0.07, 10, true);
  // keystone and side blocks
  b.setColor(STONE, 0).push().translate(0, CY + R + 0.62, 0).box(0.72, 0.95, 0.86).pop();
  b.setColor(BRONZE, 1).push().translate(0, CY + R + 1.12, 0).box(0.84, 0.08, 0.96).pop();
  for (const s of [-1, 1]) {
    b.setColor(STONE, 0).push().translate(s * (R + 0.62), CY, 0).box(0.9, 0.62, 0.84).pop();
    b.setColor(BRONZE, 1).push().translate(s * (R + 1.1), CY, 0).box(0.08, 0.72, 0.94).pop();
  }
  return b;
}

/** The aperture: the opening's disc (mat 0) and a shallow well behind it (mat 1). */
function buildAperture(): MeshBuilder {
  const R = PORTAL_RADIUS + 0.02, CY = PORTAL_CENTER_Y, DEPTH = 0.6;
  const b = new MeshBuilder();
  const disc = (z: number, mat: number) => {
    b.setColor(ENERGY, mat);
    const c = b.vertex([0, CY, z], [0, 0, -1], [0.5, 0.5]);
    const first = b.vertexCount;
    for (let i = 0; i < SEG; i++) {
      const a = (i / SEG) * Math.PI * 2;
      b.vertex([Math.cos(a) * R, CY + Math.sin(a) * R, z], [0, 0, -1], [0.5 + Math.cos(a) * 0.5, 0.5 + Math.sin(a) * 0.5]);
    }
    for (let i = 0; i < SEG; i++) b.tri(c, first + i, first + ((i + 1) % SEG));
  };
  disc(0, 0);
  disc(DEPTH, 1);
  b.setColor(ENERGY, 1);
  const first = b.vertexCount;
  for (let i = 0; i < SEG; i++) {
    const a = (i / SEG) * Math.PI * 2, x = Math.cos(a), y = Math.sin(a);
    b.vertex([x * R, CY + y * R, 0], [-x, -y, 0], [i / SEG, 0]);
    b.vertex([x * R, CY + y * R, DEPTH], [-x, -y, 0], [i / SEG, 1]);
  }
  for (let i = 0; i < SEG; i++) {
    const a = first + i * 2, n = first + ((i + 1) % SEG) * 2;
    b.tri(a, a + 1, n + 1).tri(a, n + 1, n);
  }
  return b;
}

/** A portal's model matrix: its yaw about Y, then its position. */
export function portalModel(position: readonly number[], yaw: number, out = new Float32Array(16)) {
  const c = Math.cos(yaw), s = Math.sin(yaw);
  out.set([c, 0, -s, 0, 0, 1, 0, 0, s, 0, c, 0, position[0], position[1], position[2], 1]);
  return out;
}

export class PortalRenderer {
  readonly pass: RenderPass;
  private readonly arch: GpuMesh;
  private readonly aperture: GpuMesh;
  private readonly dummy: Texture;
  private readonly uniforms: UniformBuffer<PortalUniforms>[] = [];
  private readonly live: (Texture | null)[] = [];
  private readonly draws: Draw[] = [];
  private readonly model = new Float32Array(16);
  private count = 0;
  private disposed = false;

  constructor(private readonly kit: Kit, color: Ref, depth: Ref) {
    this.arch = buildArch().upload(kit, 'portal.arch', { separateCoplanar: false });
    this.aperture = buildAperture().upload(kit, 'portal.aperture', { separateCoplanar: false });
    this.dummy = kit.texture({ label: 'portal.noLive', format: 'rgba16float', size: [1, 1], usage: ['sample', 'copy-dst'] });
    this.pass = kit.pass({ label: 'portals', color: [{ target: color, clear: false }], depth: { target: depth, clear: false } });
    for (let i = 0; i < MAX_PORTALS; i++) {
      const u = kit.uniforms(portalShader.structs.PortalUniforms, `portal${i}`);
      this.uniforms.push(u);
      this.live.push(null);
      const enabled = () => i < this.count;
      const liveTex = new Ref(() => this.live[i] ?? this.dummy, `portal${i}.live`);
      this.draws.push(this.pass.draw(portalShader, {
        label: `portal${i}.arch`, vertex: 'vs_portal', fragment: 'fs_ring', cull: 'none', backFaceBias: false,
        bind: { verts: this.arch.vertices, portal: u }, indices: { buffer: this.arch.indices, format: 'uint32' },
        count: this.arch.count, enabled,
      }) as unknown as Draw);
      this.draws.push(this.pass.draw(portalShader, {
        label: `portal${i}.aperture`, vertex: 'vs_portal', fragment: 'fs_aperture', cull: 'none', backFaceBias: false,
        bind: { verts: this.aperture.vertices, portal: u, liveTex }, indices: { buffer: this.aperture.indices, format: 'uint32' },
        count: this.aperture.count, enabled,
      }) as unknown as Draw);
    }
  }

  /** The portals the next run of `pass` draws (at most MAX_PORTALS; the rest are left out). */
  set(portals: readonly PortalInstance[]) {
    if (this.disposed) return;
    this.count = Math.min(portals.length, MAX_PORTALS);
    for (let i = 0; i < MAX_PORTALS; i++) {
      const p = i < this.count ? portals[i] : null;
      this.live[i] = p?.live ?? null;
      if (!p) continue;
      const e = p.endpoint;
      const [r, g, b] = linearColor(e.color);
      this.uniforms[i].set({
        model: portalModel(e.position, e.yaw, this.model),
        accent: [r, g, b, p.live ? 1 : 0],
        params: [PORTAL_RADIUS, PORTAL_CENTER_Y, phaseOf(e.id), p.live ? 1 : 0.8],
      });
    }
  }

  dispose() {
    if (this.disposed) return;
    this.disposed = true;
    this.pass.dispose();
    this.kit.release(this.arch.vertices, this.arch.indices, this.aperture.vertices, this.aperture.indices, this.dummy, ...this.uniforms);
  }
}
