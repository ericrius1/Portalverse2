import './styles.css';
import {
  PortalEngine,
  WebGPUUnavailable,
  validateRegistry,
  type RoomManifest,
  type RoomModule,
} from '@portalverse/core';
import registryJson from '../registry.json';

const registry = validateRegistry(registryJson);
const roomModules = import.meta.glob<RoomModule>('../worlds/*/index.ts');

function loadRoom(worldId: string): Promise<RoomModule> {
  const loader = roomModules[`../worlds/${worldId}/index.ts`];
  if (!loader) {
    return Promise.reject(new Error(`Unknown room "${worldId}"`));
  }
  return loader();
}

function getInitialWorldId(): string {
  const param = new URLSearchParams(window.location.search).get('world');
  if (param && registry.worlds.some((w) => w.id === param)) return param;
  return registry.defaultWorldId;
}

function createHud(
  root: HTMLElement,
  worlds: readonly RoomManifest[],
  onSelect: (id: string) => void,
  onToggleFlight: () => boolean,
) {
  let menuOpen = false;

  const badge = document.createElement('div');
  badge.className = 'pv-badge';
  const titleEl = document.createElement('div');
  titleEl.className = 'pv-title';
  const metaEl = document.createElement('div');
  metaEl.className = 'pv-meta';
  badge.append(titleEl, metaEl);

  const actions = document.createElement('div');
  actions.className = 'pv-actions';
  const flightBtn = document.createElement('button');
  flightBtn.className = 'pv-btn';
  flightBtn.type = 'button';
  flightBtn.textContent = 'Walk (F)';
  const menuBtn = document.createElement('button');
  menuBtn.className = 'pv-btn';
  menuBtn.type = 'button';
  menuBtn.textContent = 'Rooms (M)';
  actions.append(flightBtn, menuBtn);

  const menu = document.createElement('div');
  menu.className = 'pv-menu hidden';
  const menuHeader = document.createElement('div');
  menuHeader.className = 'pv-menu-header';
  menuHeader.textContent = 'Portalverse2 Rooms';
  menu.append(menuHeader);

  const buttons = new Map<string, HTMLButtonElement>();
  for (const w of worlds) {
    const item = document.createElement('button');
    item.className = 'pv-menu-item';
    item.type = 'button';
    const dot = document.createElement('span');
    dot.className = 'pv-dot';
    dot.style.background = w.accentColor;
    const textWrap = document.createElement('div');
    const name = document.createElement('div');
    name.className = 'pv-item-name';
    name.textContent = w.name;
    const desc = document.createElement('div');
    desc.className = 'pv-item-desc';
    desc.textContent = w.description;
    textWrap.append(name, desc);
    item.append(dot, textWrap);
    item.addEventListener('click', () => {
      setMenuOpen(false);
      onSelect(w.id);
    });
    buttons.set(w.id, item);
    menu.append(item);
  }

  const hint = document.createElement('div');
  hint.className = 'pv-hint';
  hint.textContent = 'WASD move · Click or drag to look · Shift sprint · Space jump · F fly · M rooms';

  root.append(badge, actions, menu, hint);

  function setMenuOpen(open: boolean) {
    menuOpen = open;
    menu.classList.toggle('hidden', !open);
    if (open && document.pointerLockElement) {
      document.exitPointerLock();
    }
  }

  menuBtn.addEventListener('click', () => setMenuOpen(!menuOpen));
  flightBtn.addEventListener('click', () => {
    onToggleFlight();
  });

  window.addEventListener('keydown', (e) => {
    if (
      e.ctrlKey ||
      e.metaKey ||
      e.altKey ||
      e.repeat ||
      e.target instanceof HTMLInputElement ||
      e.target instanceof HTMLTextAreaElement ||
      e.target instanceof HTMLSelectElement ||
      (e.target instanceof HTMLElement && e.target.isContentEditable)
    ) return;
    if (e.code === 'KeyM') {
      e.preventDefault();
      setMenuOpen(!menuOpen);
    } else if (e.code === 'Escape' && menuOpen) {
      setMenuOpen(false);
    }
  });

  return {
    setWorld(manifest: RoomManifest) {
      titleEl.textContent = manifest.name;
      metaEl.textContent = `by ${manifest.author}`;
      badge.style.borderLeftColor = manifest.accentColor;
      for (const [id, btn] of buttons) {
        btn.classList.toggle('active', id === manifest.id);
      }
      const url = new URL(window.location.href);
      url.searchParams.set('world', manifest.id);
      window.history.replaceState(null, '', url);
    },
    setFlying(flying: boolean) {
      flightBtn.dataset.flying = String(flying);
      flightBtn.textContent = flying ? 'Flying (F)' : 'Walk (F)';
    },
    showError(title: string, detail: string) {
      const card = document.createElement('div');
      card.className = 'pv-error';
      const h = document.createElement('h1');
      h.textContent = title;
      const p = document.createElement('p');
      p.textContent = detail;
      card.append(h, p);
      root.replaceChildren(card);
    },
  };
}

async function boot() {
  const canvas = document.getElementById('canvas') as HTMLCanvasElement | null;
  const hudRoot = document.getElementById('hud');
  if (!canvas || !hudRoot) throw new Error('Missing #canvas or #hud element');

  let engine: PortalEngine | null = null;
  const hud = createHud(
    hudRoot,
    registry.worlds,
    (id) => {
      void engine?.warpTo(id);
    },
    () => {
      const flying = engine?.toggleFlight() ?? false;
      hud.setFlying(flying);
      return flying;
    },
  );

  const initialWorldId = getInitialWorldId();
  try {
    engine = await PortalEngine.create({
      canvas,
      registry,
      loadRoom,
      initialWorldId,
      onWorldChange(manifest) {
        hud.setWorld(manifest);
      },
      onError(err) {
        console.error('[portalverse2]', err);
      },
    });
    hud.setWorld(engine.currentWorld);
    hud.setFlying(engine.player.flying);
    // (dev only: lets agents and headless captures drive the engine from the console)
    if (import.meta.env.DEV) (window as unknown as { portalverse: PortalEngine }).portalverse = engine;
    window.addEventListener('keydown', (e) => {
      if (e.code === 'KeyF') {
        queueMicrotask(() => {
          if (engine) hud.setFlying(engine.player.flying);
        });
      }
    });
    window.addEventListener('beforeunload', () => engine?.dispose(), { once: true });
  } catch (err) {
    if (err instanceof WebGPUUnavailable) {
      const missing = err.missing.length ? ` Missing: ${err.missing.join(', ')}.` : '';
      hud.showError(
        'WebGPU Unavailable',
        `${err.message}${missing} Open Portalverse2 in a WebGPU-capable browser such as Chrome, Edge, or Arc.`,
      );
      return;
    }
    const msg = err instanceof Error ? err.message : String(err);
    hud.showError('Failed to start Portalverse2', msg);
    console.error(err);
  }
}

void boot();
