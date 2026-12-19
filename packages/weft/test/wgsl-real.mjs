// For a test that needs a module's shaders as the app gets them (Taau's passes declared against their real
// reflection): each .wgsl compiled by the built plugin, as the Vite plugin would, `#include "weft/..."` from shaders/.
import { fileURLToPath, pathToFileURL } from 'node:url';
import { resolve } from 'node:path';

const root = resolve(fileURLToPath(import.meta.url), '../..');
const { compileWgsl } = await import(pathToFileURL(resolve(root, 'dist/plugin/wgsl.js')).href);
const runtime = pathToFileURL(resolve(root, 'dist/src/shader.js')).href;

export async function load(url, context, next) {
  if (url.endsWith('.wgsl')) {
    const s = compileWgsl(fileURLToPath(url), { root, libs: { weft: resolve(root, 'shaders') } });
    return { format: 'module', shortCircuit: true, source: `import { defineShader } from ${JSON.stringify(runtime)};\nexport default defineShader(${JSON.stringify(s)});\n` };
  }
  return next(url, context);
}
