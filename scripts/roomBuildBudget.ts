// Vite plugin: after a production build, charges each room's lazily loaded chunk — plus every chunk and asset it pulls
// in that the app's own entry doesn't already load — to that room, and fails the build if a room or a file is over
// budget (scripts/room-budgets.json).
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import type { Plugin, Rollup } from 'vite';

export interface RoomBudgets {
  roomBytes: number;
  fileBytes: number;
}

/** A room's entry module, on any platform: …/worlds/<room-id>/index.ts */
export const ROOM_ENTRY = /[\\/]worlds[\\/]([^\\/]+)[\\/]index\.ts$/;

function loadBudgets(): RoomBudgets {
  const file = fileURLToPath(new URL('./room-budgets.json', import.meta.url));
  const b = JSON.parse(readFileSync(file, 'utf8')) as RoomBudgets;
  return { roomBytes: b.roomBytes, fileBytes: b.fileBytes };
}

const kib = (n: number) => `${(n / 1024).toFixed(1)} KiB`;

function sizeOf(item: Rollup.OutputChunk | Rollup.OutputAsset): number {
  if (item.type === 'chunk') return Buffer.byteLength(item.code, 'utf8');
  return typeof item.source === 'string' ? Buffer.byteLength(item.source, 'utf8') : item.source.byteLength;
}

export function roomBuildBudget(overrides: Partial<RoomBudgets> = {}): Plugin {
  return {
    name: 'portalverse:room-build-budget',
    apply: 'build',
    enforce: 'post',
    generateBundle(_options, bundle) {
      const budgets = { ...loadBudgets(), ...overrides };
      const chunks = new Map<string, Rollup.OutputChunk>();
      for (const item of Object.values(bundle)) if (item.type === 'chunk') chunks.set(item.fileName, item);

      // what the page loads up front (its entries and their static imports) is shared by every room: not charged
      const bootstrap = new Set<string>();
      const visit = (name: string) => {
        if (bootstrap.has(name)) return;
        bootstrap.add(name);
        for (const dep of chunks.get(name)?.imports ?? []) visit(dep);
      };
      for (const c of chunks.values()) if (c.isEntry) visit(c.fileName);

      const rooms = new Map<string, Rollup.OutputChunk>();
      for (const c of chunks.values()) {
        const m = c.facadeModuleId ? ROOM_ENTRY.exec(c.facadeModuleId) : null;
        if (m) rooms.set(m[1], c);
      }
      if (!rooms.size) {
        this.warn('no room chunks found (rooms are expected to be loaded with import())');
        return;
      }
      const roomChunkNames = new Set([...rooms.values()].map((c) => c.fileName));

      const problems: string[] = [];
      const lines: string[] = [];
      for (const [id, entry] of [...rooms].sort((a, b) => a[0].localeCompare(b[0]))) {
        // the room's chunk, what it imports (now or later) that the page hasn't loaded, and their assets and CSS
        const files = new Set<string>();
        const walk = (name: string) => {
          if (files.has(name) || bootstrap.has(name)) return;
          if (name !== entry.fileName && roomChunkNames.has(name)) return;
          const c = chunks.get(name);
          if (!c) return;
          files.add(name);
          for (const a of c.viteMetadata?.importedAssets ?? []) files.add(a);
          for (const a of c.viteMetadata?.importedCss ?? []) files.add(a);
          for (const dep of c.imports) walk(dep);
          for (const dep of c.dynamicImports) walk(dep);
        };
        walk(entry.fileName);
        let total = 0;
        for (const name of files) {
          const item = bundle[name];
          if (!item) continue;
          const size = sizeOf(item);
          total += size;
          if (size > budgets.fileBytes) problems.push(`${id}: ${name} is ${kib(size)}, over the ${kib(budgets.fileBytes)} per-file budget`);
        }
        if (total > budgets.roomBytes) problems.push(`${id}: ${kib(total)} in ${files.size} files, over the ${kib(budgets.roomBytes)} per-room budget`);
        lines.push(`  ${id.padEnd(24)} ${kib(total).padStart(11)}  ${files.size} file${files.size === 1 ? '' : 's'}`);
      }
      console.log(`\n[room-budget] production bundle per room (budget ${kib(budgets.roomBytes)}):\n${lines.join('\n')}`);
      if (problems.length) this.error(`room budget exceeded:\n  - ${problems.join('\n  - ')}`);
    },
  };
}
