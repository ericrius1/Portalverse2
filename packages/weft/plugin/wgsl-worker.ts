// A worker of the Vite plugin's start (vite.ts compileAll): compiles the shader files it is sent, one at a time, and
// sends each back. A file that doesn't compile comes back without a result: its error is reported when it's imported.
import { parentPort, workerData } from 'node:worker_threads';
import { compileWgsl, type CompileOptions, type CompiledShader } from './wgsl.js';

const opts = workerData as CompileOptions;
parentPort!.on('message', (file: string) => {
  let s: CompiledShader | undefined;
  try { s = compileWgsl(file, opts); } catch { s = undefined; }
  parentPort!.postMessage({ file, s });
});
