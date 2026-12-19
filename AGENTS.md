# Portalverse2 — Agent & Authoring Guide

Portalverse2 is a clean, minimal **pure-WebGPU + WGSL** portal metaverse built on `@portalverse/weft`. This guide gives humans and AI coding agents everything needed to add fast, crisp, leak-free rooms.

## 1. Add a New Room

1. Create `worlds/<room-id>/index.ts` exporting `defineRoom('<room-id>', { mount(ctx) { ... } })`.
2. Add a matching `"kind": "local"` entry to [registry.json](registry.json). Catalog order defines the circular portal promenade loop automatically.
3. Put WGSL shaders in `worlds/<room-id>/shaders/*.wgsl` and commit the generated `.d.wgsl.ts` declarations produced by `pnpm run declare:shaders` (so `pnpm run typecheck` succeeds on a clean checkout).
4. Run `node scripts/declare-shaders.mjs --check`, `pnpm run check:rooms`, `pnpm run build`, and `pnpm test`.

### Minimal Pure-Weft Room

```ts
import { MeshBuilder, defineRoom, type GpuMesh, type RoomContext } from '@portalverse/core';
import roomShader from './shaders/room.wgsl';

function buildMesh(): MeshBuilder {
  const mb = new MeshBuilder();
  mb.setColor([0.85, 0.82, 0.78], 0);
  mb.push().translate(0, -0.5, 0).box(12, 1.0, 78).pop();
  return mb;
}

const staticBuilder = buildMesh();

export default defineRoom('my-room', {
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
    const mesh: GpuMesh = staticBuilder.upload(kit, 'my-room.static');
    owned.push(mesh.vertices, mesh.indices);

    const pass = kit.pass({
      label: 'my-room',
      color: [{ target: ctx.target.color, clear: { r: 0.05, g: 0.07, b: 0.12, a: 1 } }],
      depth: { target: ctx.target.depth, clear: 0 },
    });
    passes.push(pass);

    pass.draw(roomShader, {
      label: 'my-room.floor',
      bind: { verts: mesh.vertices },
      indices: { buffer: mesh.indices, format: 'uint32' },
      count: mesh.count,
      cull: 'back',
    });

    ctx.setRender(() => [pass]);
  },
});
```

### Shader Conventions

- Always include `#include "weft/frame"` — it reserves **`@group(0)`** (`frame` uniform and shared samplers `samp_linear`, `samp_repeat`, `samp_nearest`, `samp_shadow`).
- Place room bindings at **`@group(1)`** and above.
- Use `clipAt(worldPos)` from `weft/frame` for camera-relative reversed-Z projection.
- Depth is **reversed-Z** (`0` is far infinity, `1` is near plane): clear depth to `0` and use `depthCompare: 'greater-equal'` (the default).
- Fullscreen sky passes use `pass.fullscreen(skyShader)` (which draws with `depthWrite: false, depthCompare: 'always'`) and reconstruct world rays with `viewRay(i.uv)` from `weft/frame`.
- **Oblique portal views:** live portal previews use an oblique reversed-Z projection matrix. `linearDepth`, `frame.near`, and `worldFromDepth` do not give valid distances there; compute distances from world positions instead (`viewRay` and `clipAt` remain exact).

## 2. Portal Alignment & Player Contract

- The engine places every room's **entrance** at `(0, 0, +36.25)` (`yaw = 0`, facing `-Z` into the room) and **exit** at `(0, 0, -36.25)` (`yaw = π`, facing `+Z` into the room).
- Keep a clear, unobstructed walkable path between the two portals, **strictly level at `Y = 0`** around both thresholds (at least a ~5 m radius).
- Use `ctx.setTerrainHeight((x, z, fromY) => ...)` for terrain elevation (return `NO_GROUND` where nothing is underfoot).
- Use `ctx.setCollider({ move(from, to, radius, height) { ... } })` for walls, pillars, and trunks so players slide smoothly along obstacles.
- Use `ctx.setWalkBounds({ minX, maxX, minZ, maxZ, minY, maxY })` to expand or tighten room bounds (default is `X, Z ∈ [-95, 95]` and `Y ∈ [-50, 120]`; falling below `minY` returns the player to where they entered the room).
- Read `ctx.player` inside `ctx.onUpdate` (`null` while the room is mounted in `'preview'` mode through a neighbor's portal).
- Register browser listeners or audio handles inside `ctx.onActivate(...)` and return a cleanup function.

## 3. Asset Compression & Texture Guidelines

1. **Procedural first.** Prefer `MeshBuilder` geometry and analytical WGSL shading for lightweight, resolution-independent rooms.
2. **Use KTX2 v2.0 for local textures.** Keep committed assets inside `worlds/<room-id>/assets/` and import them via Vite (`import texUrl from './assets/my_tex.ktx2?url'`).
   - **Baseline-universal color textures (albedo/emissive):** `rgba8unorm-srgb` with supercompression scheme `0` (none) or `3` (zlib). Because the engine opens WebGPU with `{ portable: true }`, hardware block-compressed formats (BC7, ASTC, ETC2) are **not guaranteed** on every device. Only use BC/ASTC/ETC2 when guarded with `supportsTextureFormat` or `loadCompressedOrImageTexture` fallback.
   - **Data textures (normals/roughness/AO):** linear formats (`rgba8unorm`) — never sRGB.
   - **Supercompression:** only scheme `0` (none) or `3` (zlib) are supported by the loader. **zstd (scheme 2, produced by `toktx --zcmp`) and BasisLZ (scheme 1) are rejected** by both the loader and `check:rooms`.
   - **Always include a full mip chain** down to `1×1` (enforced by `check:rooms`; avoids aliasing and shimmering through portals).
   - **Power-of-two sizes:** prefer **`256×256` to `1024×1024`** for detail/tile textures (hard CI limit is **`2048 px` per edge**).
   - **Encoding example:** see `scripts/generate-starter-ktx2.mjs`, which uses `@portalverse/weft`'s `encodeKtx2` with Node `zlib.deflateSync` to build `worlds/singing-dunes/assets/sandstone.ktx2` (256×256, 9 mips, zlib supercompressed from 341 KiB raw down to 73 KiB).
   - **Load cleanly with `@portalverse/weft`:**
     ```ts
     import { loadKtx2Texture } from '@portalverse/weft';
     import stoneUrl from './assets/stone.ktx2?url';

     const stoneTex = await loadKtx2Texture(kit, stoneUrl, { label: 'my-room.stone' });
     // ...bind as stoneTex in pass.draw(...)
     ctx.onDispose(() => {
       kit.release(stoneTex);
     });
     ```
   - See `worlds/singing-dunes/` for the working starter KTX2 example (`assets/sandstone.ktx2`: 256×256, 9 mips, zlib supercompressed from 341 KiB raw down to 73 KiB).
3. **Keep textures local and license-clean.** Do not hotlink external CDNs, commit raw uncompressed BMP/TGA/HDR files, or add unlicensed third-party binaries.
4. **If adding 3D assets later:** prefer compact, low-poly meshes with indexed buffers, shared texture atlases, and compressed textures; avoid embedding oversized uncompressed 4K maps.

## 4. Polycount, Draw Call & Frame Budgets

Because rooms render both in the **main view** and inside **live neighbor portal windows** (up to 2 portals per frame), keep per-room GPU cost lean:

| Metric | Target | Hard Guidance |
| --- | --- | --- |
| Triangles per room view | 5,000 – 40,000 | Stay ≤ 100,000 – 150,000 |
| Draw calls per room view | 3 – 15 | Stay ≤ 30 (merge static geometry, instance repeats) |
| Render passes per room | 1 main pass | Avoid extra full-screen passes unless justified |
| Texture memory per room | ≤ 2 – 8 MiB VRAM | Prefer ≤ 1024² mipped KTX2 |
| Single synchronous mount step | ≤ 6 ms | Yield with `await ctx.breathe()` between steps |

### Performance Best Practices

- **Keep small static CPU geometry at module scope** and reuse the `MeshBuilder` across remounts; upload GPU buffers inside `mount(ctx)`. Keep module-level generation fast and lightweight (it is not split up by `breathe()`).
- **Batch static props into one `MeshBuilder`** instead of creating one draw call per pillar, lamp, or rock.
- **Instance repeated dynamic objects** (particles, spores, foliage blades) with `instances: N` and a compact storage buffer (see `worlds/biolum-grove/shaders/spores.wgsl`).
- **Pass `{ separateCoplanar: false }`** to `builder.upload(...)` for single-surface terrain grids or clean non-overlapping geometry to skip coplanar tie-breaking work during mount.
- **Keep shaders branch-light and ALU-friendly** for laptops and integrated GPUs.

## 5. GPU Resource Lifetime & Cleanup

A room can be mounted as a preview, activated, deactivated, disposed when evicted from the neighbor window, and remounted later. Leaks accumulate quickly:

- Every `kit.pass(...)` must call `pass.dispose()` in `ctx.onDispose(...)`.
- Every `StorageBuffer`, `UniformBuffer`, `Texture`, and `GpuMesh`'s `vertices` and `indices` buffers created in `mount` must be passed to `kit.release(...)` in `ctx.onDispose(...)`.
- Register `ctx.onDispose(...)` at the top of `mount` backed by arrays that grow as resources are allocated, so a partial failure partway through `mount` never leaks GPU memory.
- Never keep mutable GPU handles or active event listeners at module scope.
- Return a teardown function from `ctx.onActivate(...)` for any active-only listeners or audio.

## 6. Static CI Limits

Enforced automatically by `scripts/check-rooms.mjs` and `scripts/roomBuildBudget.ts` (configured in `scripts/room-budgets.json`):

- **12 MiB** max per room folder (`worlds/<id>/`)
- **12 MiB** max per room production bundle beyond app startup
- **4 MiB** max per single file or output chunk
- **2048 px** max edge length for standalone PNG and KTX2 textures
- Every folder under `worlds/` must have a matching `"kind": "local"` entry in `registry.json` and an `index.ts` file (no symlinks or special files).
- Maximum **5 side portals** per room in `registry.json`.

## 7. Verification Commands

Run before opening a PR or committing:

```bash
pnpm run declare:shaders
node scripts/declare-shaders.mjs --check
pnpm run check:rooms
pnpm run typecheck
pnpm run build
pnpm test
```

## 8. Submitting a Room

Portalverse2 is a static site with no server. To add a room, fork the repository, build in `worlds/<room-id>/`, pass the checks above, and open a pull request against `main`. CI (`.github/workflows/ci.yml`) runs the same checks; once the maintainer merges, `main` is published to GitHub Pages.

In the dev server, `window.portalverse` is the running `PortalEngine` (for example `portalverse.warpTo('singing-dunes')`), which is handy for scripted checks and screenshots.

## 9. License

All code and assets contributed to Portalverse2 are licensed under the [MIT License](LICENSE) (`Copyright (c) 2026 Eric Levin`).
