# Portalverse2 — Agent & Authoring Guide

Portalverse2 is a world of rooms joined by portals, drawn by our own WebGPU + WGSL renderer, `@portalverse/weft` (`packages/weft`). This guide gives humans and AI coding agents everything needed to add fast, crisp, leak-free rooms, and to improve the renderer when a room needs something it can't do yet.

Before you finish, a room must pass `pnpm run build`, `pnpm test` and `pnpm run gate`: the Room Gate (section 6) loads it in a real browser and fails it if it draws too much, loads too slowly, or leaves anything behind.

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

Rooms render both in the **main view** and inside **live portal views** from neighbouring rooms (up to 2 per frame), so keep each room lean. The hard limits are enforced by the Room Gate (section 6) and live in `scripts/room-budgets.json` under `runtime`:

| Metric | Aim for | Room Gate limit |
| --- | --- | --- |
| Triangles per frame | 5,000 – 40,000 | 150,000 |
| Draw calls per frame | 3 – 15 | 30 (merge static geometry, instance repeats) |
| GPU memory held | ≤ 8 MiB | 32 MiB (prefer ≤ 1024² mipped KTX2) |
| Load time (code, setup, shaders ready) | well under 2 s | 8 s |
| Longest main-thread block while loading | ≤ 6 ms | 100 ms (yield with `await ctx.breathe()`) |
| Room CPU per frame (update + render + recording draws) | ≤ 1 ms | 4 ms |
| Render passes | 1 main pass | (reported, not limited) |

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

## 6. Checks: static limits and the Room Gate

All limits are in `scripts/room-budgets.json`. CI (`.github/workflows/ci.yml`) runs every check on every push and pull request.

**Static limits**, checked at build time by `scripts/check-rooms.mjs` and `scripts/roomBuildBudget.ts`:

- **12 MiB** max per room folder (`worlds/<id>/`)
- **12 MiB** max per room production bundle beyond app startup
- **4 MiB** max per single file or output chunk
- **2048 px** max edge for standalone PNG and KTX2 textures; KTX2 must be uncompressed or zlib, with a full mip chain
- Every folder under `worlds/` must have a matching `"kind": "local"` entry in `registry.json` and an `index.ts` file (no symlinks or special files).
- Maximum **5 side portals** per room in `registry.json`.

**The Room Gate** (`pnpm run gate`, after `pnpm run build`) checks what a room costs when it runs. `scripts/room-gate.mjs` opens `gate.html` (`app/gate/`) in headless Chrome, which for each room:

1. Loads its code and mounts it on its own, timing it until its shaders are compiled, and noting any main-thread block of 50 ms or more.
2. Walks a camera through four poses (arriving, the middle, near the exit looking back, across the room) and counts the draw calls and triangles it records, by watching the WebGPU calls themselves (render bundles and instancing included).
3. Measures the GPU memory it holds and its CPU time per frame (and its GPU time, on a real GPU).
4. Unloads it and checks that every texture, buffer and pipeline it made is gone, then loads it again to make sure it still works.

The counts don't depend on the machine: the gate uses the real GPU when there is one, and Chrome's built-in software GPU otherwise (CI uses `--software`). Useful options: `--room <id>` checks one room; `--url http://127.0.0.1:5173/` checks a running dev server instead of `dist/`. You can also open `/gate.html?room=<id>` in a browser to watch it.

If a room fails, the report names the check and the measured value. Typical fixes: merge static meshes into one `MeshBuilder` (draw calls), lower mesh resolution or instance repeats (triangles), shrink textures (memory), add `await ctx.breathe()` in long setup loops (main-thread block), and release everything in `ctx.onDispose` (left behind after unload).

## 7. Verification Commands

Run before opening a PR or committing:

```bash
pnpm run declare:shaders
node scripts/declare-shaders.mjs --check
pnpm run check:rooms
pnpm run typecheck
pnpm run build
pnpm test
pnpm run gate
```

## 8. Improving the Renderer

`packages/weft` is part of this project, not a vendored dependency. When a room needs something the renderer can't do well yet (a new lighting technique, GPU culling, a texture format, a faster way to draw many things), build it into Weft so every room benefits, rather than working around it inside one room:

- Keep the change general and documented, with a test in `packages/weft/test/` (Node's test runner: `node --test packages/weft/test/*.test.mjs`).
- Run the Room Gate before and after: a renderer change should keep every room within its limits, and ideally lower their numbers.
- Note the change and why in `CHANGELOG.md`.

## 9. Submitting a Room

Portalverse2 is a static site with no server. To add a room, fork the repository, build in `worlds/<room-id>/`, pass the checks above, and open a pull request against `main`. CI runs the same checks; once the maintainer merges, `main` is published to GitHub Pages.

In the dev server, `window.portalverse` is the running `PortalEngine` (for example `portalverse.warpTo('singing-dunes')`), which is handy for scripted checks and screenshots.

## 10. License

All code and assets contributed to Portalverse2 are licensed under the [MIT License](LICENSE) (`Copyright (c) 2026 Eric Levin`).
