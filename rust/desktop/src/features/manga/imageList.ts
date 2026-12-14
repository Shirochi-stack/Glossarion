// The Manga Studio image list (port of PySide6's manga Files list, manga_integration.py _add_files /
// _add_folder / _remove_selected / _clear_all / drop handling). Pure helpers, kept apart for tests.
import type { Api } from "../../lib/api";

/** Image types PySide6's manga Files list accepts (_add_files filter, _add_folder, _manga_drop_local_paths). */
export const MANGA_IMAGE_EXTENSIONS = ["png", "jpg", "jpeg", "gif", "bmp", "webp"] as const;
/** Comic archives the list unpacks into their page images (PySide6: .cbz). */
export const MANGA_ARCHIVE_EXTENSIONS = ["cbz"] as const;

/** Config key the list is stored under, so it survives restarts. */
export const MANGA_IMAGE_LIST_KEY = "manga_image_list";

export function extOf(path: string): string {
  const base = basename(path);
  const dot = base.lastIndexOf(".");
  return dot > 0 ? base.slice(dot + 1).toLowerCase() : "";
}

export function basename(path: string): string {
  const parts = path.split(/[\\/]/);
  return parts[parts.length - 1] || path;
}

export const isMangaImage = (path: string) => (MANGA_IMAGE_EXTENSIONS as readonly string[]).includes(extOf(path));
export const isMangaArchive = (path: string) => (MANGA_ARCHIVE_EXTENSIONS as readonly string[]).includes(extOf(path));

const collator = new Intl.Collator(undefined, { numeric: true, sensitivity: "base" });
/** Natural order (page_2 before page_10), the same order PySide6 sorts a folder in. */
export const naturalCompare = (a: string, b: string) => collator.compare(a.replace(/\\/g, "/"), b.replace(/\\/g, "/"));

const pathKey = (p: string) => (/^[a-zA-Z]:[\\/]/.test(p) || p.includes("\\") ? p.replace(/\\/g, "/").toLowerCase() : p);

/** Append `add` to `list`, skipping paths already in it (case-insensitive on Windows paths). */
export function appendUnique(list: string[], add: string[]): string[] {
  const seen = new Set(list.map(pathKey));
  const out = [...list];
  for (const p of add) {
    const k = pathKey(p);
    if (seen.has(k)) continue;
    seen.add(k);
    out.push(p);
  }
  return out;
}

/** Move every selected entry one step up (-1) or down (+1); a selected block moves together. */
export function moveSelected(list: string[], selected: ReadonlySet<string>, dir: -1 | 1): string[] {
  const out = [...list];
  if (dir === -1) {
    for (let i = 1; i < out.length; i++) {
      if (selected.has(out[i]) && !selected.has(out[i - 1])) [out[i - 1], out[i]] = [out[i], out[i - 1]];
    }
  } else {
    for (let i = out.length - 2; i >= 0; i--) {
      if (selected.has(out[i]) && !selected.has(out[i + 1])) [out[i + 1], out[i]] = [out[i], out[i + 1]];
    }
  }
  return out;
}

/** Move the entry at `from` so it ends up at index `to`. */
export function moveTo(list: string[], from: number, to: number): string[] {
  if (from === to || from < 0 || from >= list.length) return list;
  const out = [...list];
  const [item] = out.splice(from, 1);
  out.splice(Math.max(0, Math.min(to, out.length)), 0, item);
  return out;
}

/**
 * Turn picked or dropped paths into image paths, in order: images are kept as they are; anything else
 * (a folder or a .cbz) is expanded through the engine's page discovery, which returns the folder's (or the
 * unpacked archive's) images in natural order. Unsupported files add nothing.
 */
export async function expandMangaPaths(api: Api, paths: string[]): Promise<string[]> {
  const out: string[] = [];
  for (const p of paths) {
    if (isMangaImage(p)) {
      out.push(p);
      continue;
    }
    // The engine would unpack a .zip too, but PySide6's list does not take one (only .cbz); other file
    // types come back with no pages, so a folder whose name has a dot (e.g. "Vol.1") still works.
    if (extOf(p) === "zip") continue;
    try {
      const res = await api.mangaPages(p);
      out.push(...res.pages.map((pg) => pg.path).filter(isMangaImage));
    } catch {
      /* not a folder the engine can read */
    }
  }
  return out;
}
