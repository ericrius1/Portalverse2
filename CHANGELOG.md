# Changelog

All notable changes to Portalverse2 are documented here. Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [0.2.0] - 2026-12-19

### Added
- **The Room Gate** (`pnpm run gate`): `scripts/room-gate.mjs` serves the built site and drives `gate.html` (`app/gate/`) in headless Chrome. Each room is loaded on its own, walked through four camera poses, unloaded, and loaded again. It fails a room over the runtime limits now in `scripts/room-budgets.json` (`runtime`): draw calls, triangles, GPU memory, load time, longest main-thread block, CPU per frame, anything left behind after unloading, and errors.
- Unit tests for the gate's verdict and counters (`app/gate/limits.test.ts`).
- A Room Gate step in `.github/workflows/ci.yml`, on Chrome's software GPU.

### Changed
- README now leads with the renderer: Weft is part of the project and grows with the rooms. AGENTS.md documents the gate, its limits, and how to improve the renderer.
- GitHub Actions moved to their current major versions (Node 24 runtimes).

### Design decisions
- The gate counts what reaches the GPU by wrapping the WebGPU encoder methods (passes, draws, render bundles, dispatches) rather than trusting what a room or the engine reports. Leaks are measured both from the kit's own resource sets and from every GPU buffer and texture created, so a room's raw WebGPU calls are caught too.
- Only main-thread blocks that start while a room loads are charged to it (collected with `takeRecords()`, since the browser reports them late): a block already running when the load began belongs to the page.
- Counts are the same on any GPU, so CI enforces them on Chrome's software GPU (SwiftShader) with no graphics card and no network. GPU time depends on the hardware, so it is reported on real GPUs but never enforced.
- Limits are deliberately loose against the starter rooms (6 draw calls and about 25,000 triangles at most) so there is room to build, and tight enough to catch a room that would stutter or leak.

## [0.1.0] - 2026-12-19

### Added
- Fresh MIT-licensed workspace built directly on **WebGPU + WGSL** via first-party `@portalverse/weft`.
- `Camera.projOverride` in `@portalverse/weft` (with `snapshot()`/`restore()` preservation and tests) for exact oblique reversed-Z portal projections.
- `@portalverse/core`: minimal portal engine, rigid portal transforms, Lengyel oblique reversed-Z projection math, circular promenade registry, pure first-person/flight player controller, portal arch/aperture renderer, ACES tonemapper, lifecycle host, and unit tests.
- Three lightweight starter rooms:
  - `sun-observatory`: Golden Cloud Observatory (procedural sunset sky, animated cloud sea, marble promenade, counter-rotating brass armillary rings).
  - `biolum-grove`: Bioluminescent Grove (auroras, glowing mycelial veins, redwood collision, proximity-reactive mushrooms, instanced spores).
  - `singing-dunes`: Singing Dunes (analytical sharp-crested dunes, monolith arches, and a starter zlib-supercompressed mipmapped `sandstone.ktx2` texture).
- Static room checks and Vite bundle budget plugin (`scripts/check-rooms.mjs`, `scripts/roomBuildBudget.ts`, `scripts/room-budgets.json`) plus a CI workflow (`.github/workflows/ci.yml`) that checks every push and pull request and publishes `main` to GitHub Pages.
- Agent-focused authoring documentation (`AGENTS.md`) covering pure-Weft room conventions, KTX2 compression guidelines, polycount/draw-call targets, and GPU cleanup rules.

### Design Decisions
- Kept the core engine intentionally small, explicit, and free of heavy runtime dependencies so future milestones (runtime performance gates, automated visual checks) can layer on cleanly.
- Shipped as a static site on GitHub Pages: everything runs in the browser, so there is no server to host, and contributors add rooms through pull requests.
- Kept assets self-contained in the repository using procedural WGSL and a small starter `.ktx2` texture instead of introducing external asset hosting early.
