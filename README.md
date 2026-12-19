# Portalverse2

**Worlds joined by portals, and the fast WebGPU renderer built to draw them.**

**Live:** https://ericrius1.github.io/Portalverse2/

Portalverse2 is two things built together in one repository:

1. **A world of rooms.** Each room is its own place, joined to the next in a loop by round portals you can see through and walk through, with no loading screen. Anyone can add a room: point an AI coding agent at this repository with an idea, and [AGENTS.md](AGENTS.md) tells it how to build one that fits.
2. **A renderer made for exactly this.** Rooms are drawn by [Weft](packages/weft/README.md), our own lean WebGPU + WGSL renderer in `packages/weft`. It is built to draw many small worlds at once (the room you're in, plus live views into the rooms beyond its portals), load and unload them as you walk, and stay smooth on laptops and phones as well as desktop GPUs.

The renderer grows with the rooms. When a room needs something new, such as a lighting technique, a faster way to draw thousands of things, or a new texture format, it goes into Weft, so every room after it gets it too. Building rooms and making the renderer faster and more capable are the same work.

## Why its own renderer

General-purpose 3D engines carry a lot that a portal world doesn't need, and hide the costs that matter most here. Weft keeps everything explicit:

- **A frame is a list of passes you can read.** Each room hands the engine its passes, in order. There is no scene graph and no hidden work, so what a room costs is what it asks for.
- **WGSL is the only definition of the data.** Shaders are plain `.wgsl` files. The Vite plugin reads them and writes typed TypeScript declarations, so buffer layouts and bindings can't drift out of sync.
- **Built for portals.** Each portal view is drawn with an oblique, reversed-Z projection clipped exactly at the doorway, so the room beyond lines up perfectly as you walk through.
- **No stutters from shader compiles.** Pipelines compile in the background while a neighbouring room loads, before you reach it.
- **Every GPU resource is tracked.** The renderer knows every texture, buffer and pipeline a room makes, which is what lets the Room Gate prove a room cleans up after itself.

## Fast by rule: room checks and the Room Gate

Every push and pull request runs two kinds of checks (`.github/workflows/ci.yml`), with all limits in [scripts/room-budgets.json](scripts/room-budgets.json).

**Static checks**, at build time (`scripts/check-rooms.mjs`, `scripts/roomBuildBudget.ts`):

| Check | Limit |
| --- | --- |
| Room folder (`worlds/<id>/`) | 12 MiB |
| Room's production bundle beyond the app | 12 MiB |
| Any single file | 4 MiB |
| PNG / KTX2 texture edge | 2048 px |
| KTX2 textures | Uncompressed or zlib, full mip chain |

**The Room Gate**, at run time (`pnpm run gate`). It loads each room on its own in headless Chrome, walks a camera through it, then unloads it and loads it again. It counts what the room actually sends to the GPU by watching the WebGPU calls themselves, so the numbers are the same on any machine:

| Check | Limit |
| --- | --- |
| Draw calls per frame | 30 |
| Triangles per frame | 150,000 |
| GPU memory held | 32 MiB |
| Load time (code, setup and shaders ready) | 8 s |
| Longest block of the main thread while loading | 100 ms |
| CPU time per frame | 4 ms |
| Textures, buffers or pipelines left after unloading | none |
| Loads again after unloading, without errors | yes |

The gate uses the machine's GPU when there is one, and Chrome's built-in software GPU when there isn't (as on CI), so it needs no network and no graphics card. On a real GPU it also reports each room's GPU time. You can watch it run at [/gate.html](https://ericrius1.github.io/Portalverse2/gate.html) in any WebGPU browser.

## Quickstart

Requires **Node.js 22+**, **pnpm 12** (`corepack pnpm` works), and a WebGPU browser (Chrome, Edge, or Safari 26+).

```bash
pnpm install
pnpm dev             # dev server, with hot-reloading WGSL shaders
pnpm run build       # builds Weft, runs the static room checks, typechecks, bundles dist/
pnpm test            # Weft's tests and the Vitest suite
pnpm run gate        # the Room Gate on the built site (after pnpm run build)
```

Open `/?world=<room-id>` to jump straight into a room. Press **M** for the room list and **F** to fly, and click or drag to look around.

Portalverse2 is a static site: everything runs in the browser, and there is no server. A push to `main` is published to GitHub Pages.

## Workspace

```text
Portalverse2/
├── packages/
│   ├── weft/                # The renderer: WebGPU kit + typed .wgsl Vite plugin
│   └── core/                # Portal engine, portal maths, player, the room contract
├── worlds/                  # One folder per room
│   ├── sun-observatory/
│   ├── biolum-grove/
│   └── singing-dunes/
├── app/
│   ├── main.ts              # The browser app: room loader and HUD
│   └── gate/                # The Room Gate page: GPU counters and limit checks
├── scripts/
│   ├── room-budgets.json    # Every static and runtime limit
│   ├── check-rooms.mjs      # Registry, folders, file sizes, textures
│   ├── roomBuildBudget.ts   # Per-room bundle size
│   └── room-gate.mjs        # Runs the Room Gate in headless Chrome
├── registry.json            # The rooms, in portal-loop order
└── .github/workflows/ci.yml # Checks every push and PR; publishes main to GitHub Pages
```

## Starter rooms

All three are written directly in TypeScript and WGSL, with procedural geometry and one small compressed texture.

| Room | What's there |
| --- | --- |
| `sun-observatory`: Golden Cloud Observatory | Sunset sky, a moving sea of clouds, a marble promenade, counter-rotating brass armillary rings |
| `biolum-grove`: Bioluminescent Grove | Aurora sky, glowing mycelium, giant trees you can't walk through, mushrooms that react as you pass, drifting spores |
| `singing-dunes`: Singing Dunes | Sharp-crested dunes, sandstone gate arches, a starter `.ktx2` texture (256², full mips, zlib) |

## Add your own room

1. Fork this repository and build your room in `worlds/<your-room-id>/` (see [AGENTS.md](AGENTS.md)).
2. Run `pnpm run build`, `pnpm test` and `pnpm run gate`.
3. Open a pull request. CI runs the same checks, and once it's merged your room goes live in the portal loop.

Improvements to the renderer are just as welcome. See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

[MIT](LICENSE). Copyright (c) 2026 Eric Levin. All contributions are accepted under the same license.
