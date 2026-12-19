# @portalverse/weft

A thin WebGPU kit: **a frame is an explicit, ordered list of passes over named resources, and WGSL is the single definition of the data.**

Part of the Portalverse2 workspace and licensed under the [MIT License](LICENSE).

## Core Principles

1. **Passes are the unit of work**, run in the order you list them (`kit.run([...])`). No scene graph, no hidden scheduling.
2. **WGSL is the single definition.** The Vite plugin (`@portalverse/weft/vite`) resolves `#include`s, reflects each shader (struct layouts, bindings, entry points, overrides), and writes a `.d.wgsl.ts` declaration beside it.
3. **Pipelines compile eagerly and asynchronously.** Wait for all pipelines with `await kit.ready()` or specific ones with `await kit.ready(pass)`.
4. **Resources own their lifetimes.** Render-relative textures follow render size, bind groups track resource versions, and `kit.release(...)` / `dispose()` free GPU resources explicitly.
5. **Group 0 is the frame** (`#include "weft/frame"`): camera matrices, time, viewport resolution, mouse, `user` vec4, and shared samplers.
6. **Camera projection overrides.** `Camera.projOverride` allows external callers (such as oblique portal clipping passes) to supply an exact reversed-Z projection matrix while keeping `snapshot()` / `restore()` exact.

## Usage

```ts
// vite.config.ts
import { defineConfig } from 'vite';
import { weft } from '@portalverse/weft/vite';

export default defineConfig({
  plugins: [weft()],
  build: { target: 'es2022' },
});
```

```ts
import { createKit } from '@portalverse/weft';
import post from './post.wgsl';

const kit = await createKit(canvas, { portable: true });
const out = kit.pass({ color: [{ target: 'screen' }] });
out.fullscreen(post);
await kit.ready();
kit.loop(() => kit.run([out]));
```

## Exports

- `@portalverse/weft` — core kit (`createKit`, `Kit`, `View`, `Camera`, `MeshBuilder`, resources, passes, math)
- `@portalverse/weft/vite` — Vite plugin for typed, hot-reloading `.wgsl` imports
- `@portalverse/weft/wgsl` — WGSL compiler (include resolution, reflection, `.d.wgsl.ts` generation)
- `@portalverse/weft/runtime` — shader registry used by generated shader modules
- `@portalverse/weft/live` — browser-side runtime WGSL compilation
- `@portalverse/weft/coplanar` — coplanar triangle separation helpers
- `@portalverse/weft/client` — fallback `.wgsl` module typings

## License

MIT License — Copyright (c) 2026 Eric Levin. See [LICENSE](LICENSE).
