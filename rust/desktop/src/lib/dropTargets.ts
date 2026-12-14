// Native (Tauri) file drops arrive once for the whole window with a position, not as DOM drop events.
// A panel that takes drops of its own (e.g. the Manga Studio image list) registers its element here;
// the window-level handler routes a drop that lands inside it to the panel instead of the library import.

export type DropHandler = (paths: string[]) => void;

interface Target {
  el: HTMLElement;
  handler: DropHandler;
}

const targets: Target[] = [];

/** Register `el` as a drop target; returns the unregister function. */
export function registerDropTarget(el: HTMLElement, handler: DropHandler): () => void {
  const t: Target = { el, handler };
  targets.push(t);
  return () => {
    const i = targets.indexOf(t);
    if (i >= 0) targets.splice(i, 1);
  };
}

/**
 * Hand a native drop to the registered target under `position` (physical pixels, as Tauri reports it).
 * Returns true when a target took it; false means the caller should do its default import.
 */
export function routeNativeDrop(paths: string[], position?: { x: number; y: number }): boolean {
  if (!position || typeof window === "undefined") return false;
  const scale = window.devicePixelRatio || 1;
  const x = position.x / scale;
  const y = position.y / scale;
  for (let i = targets.length - 1; i >= 0; i--) {
    const t = targets[i];
    if (!t.el.isConnected) continue;
    const r = t.el.getBoundingClientRect();
    if (r.width > 0 && r.height > 0 && x >= r.left && x <= r.right && y >= r.top && y <= r.bottom) {
      t.handler(paths);
      return true;
    }
  }
  return false;
}
