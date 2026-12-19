# Contributing to Portalverse2

Thank you for contributing to Portalverse2! Everything in this repository is licensed under the [MIT License](LICENSE) (`Copyright (c) 2026 Eric Levin`), and contributions are accepted under the same license.

## Getting Started

1. Install dependencies: `pnpm install`
2. Run the dev server: `pnpm dev`
3. Read [AGENTS.md](AGENTS.md) for the room contract, KTX2 texture compression rules, polycount/draw-call targets, and GPU cleanup checklist.

## Submitting a Room

1. Fork the repository and create a branch named `<your-handle>/<room-id>`.
2. Build your room in `worlds/<room-id>/` and add it to [registry.json](registry.json).
3. Run the checks below until they pass.
4. Open a pull request against `main`. CI runs the same checks. When the maintainer merges it, `main` is published to GitHub Pages and your room joins the portal loop.

## Room Ownership & Workflow

- Keep room code, shaders, tests, and local assets inside `worlds/<room-id>/`. Don't change someone else's room without their OK.
- Register your room in [registry.json](registry.json) with `"kind": "local"` and a unique `id`.
- Keep changes to `packages/core/`, `packages/weft/`, and `app/` focused, minimal, and backed by unit tests. Renderer improvements in `packages/weft/` are welcome: see AGENTS.md section 8.
- Commit generated `.d.wgsl.ts` files alongside every `.wgsl` file so `tsc --noEmit` passes on a clean clone.

## Required Checks

GitHub Actions (`.github/workflows/ci.yml`) runs these checks on every push and pull request:

```bash
pnpm run build   # builds weft, runs check:rooms, typechecks, bundles dist/
pnpm test        # runs weft Node tests and Vitest suite
pnpm run gate    # the Room Gate: loads every room in headless Chrome and checks its runtime limits
```

The Room Gate needs Chrome, Chromium or Edge installed (or `CHROME_PATH` set). It needs no network and no graphics card: without a GPU it uses Chrome's built-in software GPU.

All starter assets must be original or explicitly compatible with the MIT License, kept compact and compressed (prefer procedural geometry/shading or small mipmapped `.ktx2` textures), and stored locally inside the room folder.
