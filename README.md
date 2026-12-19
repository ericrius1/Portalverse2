# Portalverse2

An open-source **WebGPU + WGSL portal metaverse** built on [Weft](packages/weft/README.md) — a thin, explicit pass-based rendering kit. Rooms connect seamlessly through live oblique-clipped portal doorways, so you can walk straight from one world into another with no loading cut.

**Live:** https://ericrius1.github.io/Portalverse2/

Point an AI coding agent at this repository with an idea and read [AGENTS.md](AGENTS.md) to build and validate a new room in minutes.

Portalverse2 is a static site: everything runs in the browser, so there is no server to run or deploy. A push to `main` is built, checked and published to GitHub Pages by `.github/workflows/ci.yml`.

## Quickstart

Requires **Node.js 22+** and **pnpm 12+** (or `corepack pnpm`), plus a WebGPU-capable browser (Chrome, Edge, or Arc).

```bash
pnpm install
pnpm dev            # starts Vite dev server with hot-reloading WGSL shaders
pnpm run build      # builds Weft, runs check:rooms, typechecks, and bundles dist/
pnpm test           # runs Weft Node tests and Vitest unit tests
pnpm run check:rooms
```

Open `/?world=<room-id>` to jump directly into any room. Press **`M`** to open the room switcher, **`F`** to toggle flight, and click (or drag) the canvas to look around.

## Workspace Layout

```text
Portalverse2/
├── app/                     # Minimal browser shell, room loader, and HUD
├── packages/
│   ├── weft/                # First-party WebGPU kit + typed .wgsl Vite plugin
│   └── core/                # Portal engine, math, player controller, room contract
├── worlds/
│   ├── sun-observatory/     # Golden Cloud Observatory (procedural marble & armillary)
│   ├── biolum-grove/        # Bioluminescent Grove (auroras, reactive mushrooms, spores)
│   └── singing-dunes/       # Singing Dunes (heightfield erg + starter KTX2 texture)
├── scripts/
│   ├── room-budgets.json    # Static room size and texture limits
│   ├── check-rooms.mjs      # Registry, folder, file-size, and texture checks
│   └── roomBuildBudget.ts   # Vite plugin enforcing per-room bundle budgets
├── registry.json            # Ordered room catalog defining the portal loop
└── .github/workflows/
    └── ci.yml               # Checks every push and PR; publishes main to GitHub Pages
```

## Starter Rooms

All three starter rooms are authored directly in TypeScript and WGSL:

| Room ID | Title | Highlights |
| --- | --- | --- |
| `sun-observatory` | Golden Cloud Observatory | Sunset sky, animated cloud sea, inlaid marble deck, counter-rotating brass armillary rings |
| `biolum-grove` | Bioluminescent Grove | Aurora canopy, pulsing mycelial veins, redwood collision, proximity-reactive mushrooms, instanced spores |
| `singing-dunes` | Singing Dunes | Analytical sharp-crested dunes, sandstone gate arches, compressed starter `.ktx2` detail texture |

## Room Budgets (Static CI Checks)

`scripts/check-rooms.mjs` and `scripts/roomBuildBudget.ts` enforce these limits on every build:

| Check | Limit |
| --- | --- |
| Room folder total (`worlds/<id>/`) | 12 MiB |
| Bundled room chunks beyond app startup | 12 MiB |
| Any single file (source, asset, or chunk) | 4 MiB |
| Standalone PNG / KTX2 texture dimensions | 2048 px per edge |

Runtime performance budgets (triangle counts, draw calls, frame-time telemetry, and GPU leak checks) are documented as target guidelines in [AGENTS.md](AGENTS.md) and provide a clean next milestone for automated runtime gates.

## Add Your Own Room

Anyone can add a room:

1. Fork this repository and build your room in `worlds/<your-room-id>/` (see [AGENTS.md](AGENTS.md)).
2. Run `pnpm run build` and `pnpm test`.
3. Open a pull request. CI checks it automatically, and once it's merged your room goes live in the portal loop.

See [CONTRIBUTING.md](CONTRIBUTING.md) for the details. All contributions are submitted under the MIT License.

## License

This project is licensed under the **MIT License**.

Copyright (c) 2026 Eric Levin. See [LICENSE](LICENSE) for the full text.
