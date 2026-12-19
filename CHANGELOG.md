# Changelog

All notable changes to Portalverse2 are documented here. Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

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
