// The Room Gate from the command line: serves the built site (dist/), opens its gate page (gate.html) in headless
// Chrome, prints each room's measurements against the runtime limits in scripts/room-budgets.json, and exits 1 if
// any room is over them.
//
//   pnpm run build && pnpm run gate          every room
//   pnpm run gate -- --room singing-dunes    one room
//   pnpm run gate -- --url http://127.0.0.1:5173/   a running dev server instead of dist/
//   pnpm run gate -- --software              force Chrome's software GPU (what CI machines without a GPU use)
//
// It tries the machine's GPU first and falls back to Chrome's built-in software GPU (SwiftShader) when there is none,
// so it runs the same on a laptop, a desktop with no network, and CI. Set CHROME_PATH to choose the browser.
import { spawn } from 'node:child_process';
import { existsSync, mkdtempSync, readFileSync, rmSync, statSync } from 'node:fs';
import { createServer } from 'node:http';
import { tmpdir } from 'node:os';
import { delimiter, extname, join, normalize, resolve, sep } from 'node:path';

const root = resolve(import.meta.dirname, '..');
const args = process.argv.slice(2);
const arg = (name) => {
  const i = args.indexOf(name);
  return i >= 0 ? args[i + 1] : undefined;
};
const onlyRoom = arg('--room');
const externalUrl = arg('--url');
const forceSoftware = args.includes('--software');
const TIMEOUT_MS = 240_000;

const MIME = {
  '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.json': 'application/json',
  '.svg': 'image/svg+xml', '.png': 'image/png', '.wasm': 'application/wasm', '.ktx2': 'image/ktx2',
};

/** dist/ on 127.0.0.1, on a free port */
function serveDist() {
  const dist = join(root, 'dist');
  if (!existsSync(join(dist, 'gate.html'))) {
    console.error('room-gate: dist/gate.html not found. Run `pnpm run build` first.');
    process.exit(1);
  }
  const server = createServer((req, res) => {
    const path = decodeURIComponent(new URL(req.url, 'http://x').pathname);
    const file = normalize(join(dist, path.endsWith('/') ? `${path}index.html` : path));
    if (!file.startsWith(dist + sep) || !existsSync(file) || !statSync(file).isFile()) {
      res.writeHead(404).end('not found');
      return;
    }
    res.writeHead(200, { 'content-type': MIME[extname(file)] ?? 'application/octet-stream' });
    res.end(readFileSync(file));
  });
  return new Promise((ok) => server.listen(0, '127.0.0.1', () => ok(server)));
}

function findChrome() {
  if (process.env.CHROME_PATH) return process.env.CHROME_PATH;
  const fixed = {
    win32: [
      `${process.env['PROGRAMFILES']}\\Google\\Chrome\\Application\\chrome.exe`,
      `${process.env['PROGRAMFILES(X86)']}\\Google\\Chrome\\Application\\chrome.exe`,
      `${process.env.LOCALAPPDATA}\\Google\\Chrome\\Application\\chrome.exe`,
      `${process.env['PROGRAMFILES(X86)']}\\Microsoft\\Edge\\Application\\msedge.exe`,
    ],
    darwin: [
      '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
      '/Applications/Chromium.app/Contents/MacOS/Chromium',
      '/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge',
    ],
  }[process.platform] ?? [];
  for (const p of fixed) if (existsSync(p)) return p;
  for (const name of ['google-chrome', 'google-chrome-stable', 'chromium', 'chromium-browser', 'microsoft-edge']) {
    for (const dir of (process.env.PATH ?? '').split(delimiter)) {
      if (dir && existsSync(join(dir, name))) return join(dir, name);
    }
  }
  return null;
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

/** Chrome, headless, with WebGPU on; `software`: on Chrome's built-in software GPU */
async function launch(chromePath, software) {
  const profile = mkdtempSync(join(tmpdir(), 'room-gate-'));
  const flags = [
    '--headless=new', '--no-first-run', '--no-default-browser-check', '--disable-extensions', '--mute-audio',
    '--remote-debugging-port=0', `--user-data-dir=${profile}`, '--window-size=1280,900',
    '--enable-unsafe-webgpu', '--ignore-gpu-blocklist', '--disable-background-timer-throttling',
    '--disable-renderer-backgrounding', '--disable-backgrounding-occluded-windows',
  ];
  if (process.platform === 'linux') flags.push('--enable-features=Vulkan');
  if (software) flags.push('--use-webgpu-adapter=swiftshader', '--enable-unsafe-swiftshader', '--use-vulkan=swiftshader', '--use-angle=swiftshader');
  // (Linux CI runners don't allow Chrome's sandbox)
  if (process.platform === 'linux' && process.env.CI) flags.push('--no-sandbox');
  const proc = spawn(chromePath, [...flags, 'about:blank'], { stdio: 'ignore' });
  const portFile = join(profile, 'DevToolsActivePort');
  for (let i = 0; i < 200 && !existsSync(portFile); i++) await sleep(100);
  if (!existsSync(portFile)) {
    proc.kill();
    throw new Error(`Chrome did not start (${chromePath})`);
  }
  await sleep(100);
  const port = readFileSync(portFile, 'utf8').split('\n')[0].trim();
  const close = () => {
    proc.kill();
    setTimeout(() => { try { rmSync(profile, { recursive: true, force: true }); } catch { /* still closing */ } }, 500);
  };
  return { port, close };
}

/** a page over the Chrome DevTools Protocol: evaluate, and the console's errors */
async function openPage(port) {
  let target;
  for (let i = 0; i < 50 && !target; i++) {
    try {
      const list = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json();
      target = list.find((t) => t.type === 'page');
    } catch { /* not up yet */ }
    if (!target) await sleep(100);
  }
  if (!target) throw new Error('no page in Chrome');
  const ws = new WebSocket(target.webSocketDebuggerUrl);
  await new Promise((ok, fail) => { ws.onopen = ok; ws.onerror = () => fail(new Error('DevTools connection failed')); });
  let id = 0;
  const pending = new Map();
  const consoleErrors = [];
  ws.onmessage = (e) => {
    const msg = JSON.parse(e.data);
    if (msg.id && pending.has(msg.id)) {
      pending.get(msg.id)(msg);
      pending.delete(msg.id);
    } else if (msg.method === 'Runtime.exceptionThrown') {
      const d = msg.params.exceptionDetails;
      consoleErrors.push(d.exception?.description ?? d.text);
    } else if (msg.method === 'Runtime.consoleAPICalled' && msg.params.type === 'error') {
      consoleErrors.push(msg.params.args.map((a) => a.value ?? a.description).join(' '));
    }
  };
  const send = (method, params = {}) => new Promise((ok) => {
    const i = ++id;
    pending.set(i, ok);
    ws.send(JSON.stringify({ id: i, method, params }));
  });
  await send('Runtime.enable');
  await send('Page.enable');
  const evaluate = async (expression) => (await send('Runtime.evaluate', { expression, returnByValue: true })).result?.result?.value;
  return { send, evaluate, consoleErrors, close: () => ws.close() };
}

async function runGate(chromePath, baseUrl, software) {
  const chrome = await launch(chromePath, software);
  try {
    const page = await openPage(chrome.port);
    const url = new URL('gate.html', baseUrl);
    if (onlyRoom) url.searchParams.set('room', onlyRoom);
    await page.send('Page.navigate', { url: url.href });
    const start = Date.now();
    let last = '';
    for (;;) {
      await sleep(500);
      const s = await page.evaluate('window.__gate ? JSON.stringify(window.__gate) : null');
      const gate = s ? JSON.parse(s) : null;
      const status = await page.evaluate("document.getElementById('status')?.textContent ?? ''");
      if (status && status !== last) { console.log(`  ${status}`); last = status; }
      if (gate && gate.status !== 'running') { page.close(); return { gate, consoleErrors: page.consoleErrors }; }
      if (Date.now() - start > TIMEOUT_MS) {
        page.close();
        return { gate: { status: 'error', reason: `timed out after ${TIMEOUT_MS / 1000} s`, rooms: gate?.rooms ?? [] }, consoleErrors: page.consoleErrors };
      }
    }
  } finally {
    chrome.close();
  }
}

function printReport(gate) {
  for (const room of gate.rooms) {
    console.log(`\n${room.ok ? '✓' : '✗'} ${room.name} (${room.id})`);
    for (const c of room.checks) {
      console.log(`    ${c.ok ? ' ' : '✗'} ${c.name.padEnd(28)} ${c.value.padEnd(30)} ${c.limit}`);
    }
    const m = room.measurement;
    const info = [`${m.renderPasses} render pass${m.renderPasses === 1 ? '' : 'es'}`];
    if (m.computePasses) info.push(`${m.computePasses} compute`);
    if (m.gpuMs !== null) info.push(`GPU ${m.gpuMs.toFixed(3)} ms at 640×360`);
    console.log(`      ${info.join(' · ')}`);
  }
}

const chromePath = findChrome();
if (!chromePath) {
  console.error('room-gate: no Chrome, Chromium or Edge found. Install one, or set CHROME_PATH.');
  process.exit(1);
}
const server = externalUrl ? null : await serveDist();
const baseUrl = externalUrl ?? `http://127.0.0.1:${server.address().port}/`;
console.log(`Room Gate: ${baseUrl}gate.html in ${chromePath}`);

let result;
try {
  result = await runGate(chromePath, baseUrl, forceSoftware);
  if (result.gate.status === 'unavailable' && !forceSoftware) {
    console.log(`  No WebGPU on this machine's GPU (${result.gate.reason}). Trying Chrome's software GPU.`);
    result = await runGate(chromePath, baseUrl, true);
  }
} finally {
  server?.close();
}

const { gate, consoleErrors } = result;
if (gate.adapter) console.log(`  Adapter: ${gate.adapter.description}${gate.adapter.software ? ' (software)' : ''}`);
printReport(gate);
if (gate.status !== 'done') {
  console.error(`\nroom-gate: ${gate.status === 'unavailable' ? 'WebGPU is unavailable' : 'the gate failed'}: ${gate.reason}`);
  for (const e of consoleErrors.slice(0, 10)) console.error(`  console: ${e}`);
  process.exit(1);
}
const failed = gate.rooms.filter((r) => !r.ok);
if (failed.length) {
  console.error(`\nroom-gate: ${failed.length} room${failed.length === 1 ? ' is' : 's are'} over the runtime limits in scripts/room-budgets.json: ${failed.map((r) => r.id).join(', ')}`);
  process.exit(1);
}
console.log(`\nroom-gate: all ${gate.rooms.length} rooms are within the runtime limits.`);
process.exit(0);
