import { create } from "zustand";
import { Api, type BackupInfo, type StateMap, type Taxonomy } from "../lib/api";
import { getConnection } from "../lib/platform";
import { flatten, getPath, setPath, type FlatSetting } from "../lib/settings";

export type SaveStatus = "idle" | "saving" | "saved" | "error";

interface SettingsStore {
  api: Api | null;
  loading: boolean;
  error: string | null;
  taxonomy: Taxonomy | null;
  flat: FlatSetting[];
  config: Record<string, unknown>;
  state: StateMap;
  backup: BackupInfo | null;
  saveStatus: SaveStatus;
  saveError: string | null;
  category: string;
  subtab: string;
  query: string;
  focusKey: string | null;
  init: (api?: Api) => Promise<void>;
  setCategory: (id: string, subtab?: string) => void;
  setSubtab: (title: string) => void;
  setQuery: (q: string) => void;
  goTo: (key: string) => void;
  setValue: (key: string, value: unknown) => void;
  flushNow: () => Promise<void>;
  resetCategory: (id: string) => Promise<void>;
  restoreBackup: () => Promise<void>;
  valueOf: (meta: { key: string; default: unknown }) => unknown;
}

const SAVE_DEBOUNCE_MS = 350;
let pending: Record<string, unknown> = {};
let timer: ReturnType<typeof setTimeout> | null = null;

export const useSettings = create<SettingsStore>((set, get) => ({
  api: null,
  loading: true,
  error: null,
  taxonomy: null,
  flat: [],
  config: {},
  state: {},
  backup: null,
  saveStatus: "idle",
  saveError: null,
  category: "general",
  subtab: "",
  query: "",
  focusKey: null,

  async init(injected) {
    set({ loading: true, error: null });
    try {
      const api = injected ?? new Api(await getConnection());
      const [taxonomy, view, backups] = await Promise.all([api.taxonomy(), api.config(), api.backups()]);
      const first = taxonomy.categories[0];
      set({
        api,
        taxonomy,
        flat: flatten(taxonomy),
        config: view.config,
        state: view.state,
        backup: backups.backups[0] ?? null,
        loading: false,
        category: first.id,
        subtab: first.subtabs[0]?.title ?? "",
      });
    } catch (e) {
      set({ loading: false, error: e instanceof Error ? e.message : String(e) });
    }
  },

  setCategory(id, subtab) {
    const cat = get().taxonomy?.categories.find((c) => c.id === id);
    if (!cat) return;
    set({ category: id, subtab: subtab ?? cat.subtabs[0]?.title ?? "", query: "" });
  },
  setSubtab: (title) => set({ subtab: title }),
  setQuery: (query) => set({ query }),

  goTo(key) {
    const meta = get().flat.find((s) => s.key === key);
    if (!meta) return;
    set({ category: meta.category, subtab: meta.subtab, query: "", focusKey: key });
    setTimeout(() => set({ focusKey: null }), 1800);
  },

  valueOf(meta) {
    const v = getPath(get().config, meta.key);
    return v === undefined ? meta.default : v;
  },

  setValue(key, value) {
    set((s) => ({ config: setPath(s.config, key, value), saveStatus: "saving", saveError: null }));
    pending[key] = value;
    if (timer) clearTimeout(timer);
    timer = setTimeout(() => void get().flushNow(), SAVE_DEBOUNCE_MS);
  },

  async flushNow() {
    const { api } = get();
    if (timer) clearTimeout(timer);
    timer = null;
    if (!api || !Object.keys(pending).length) return;
    const batch = pending;
    pending = {};
    try {
      const res = await api.patch(batch);
      // Take the server's coerced values so the UI never shows something that was not saved.
      let config = get().config;
      for (const [k, v] of Object.entries(res.applied)) if (!(k in pending)) config = setPath(config, k, v);
      set({ config, state: res.state, backup: res.backup ?? get().backup, saveStatus: "saved", saveError: null });
    } catch (e) {
      set({ saveStatus: "error", saveError: e instanceof Error ? e.message : String(e) });
    }
  },

  async resetCategory(id) {
    const { api } = get();
    if (!api) return;
    await get().flushNow();
    await api.resetCategory(id);
    const [view, backups] = await Promise.all([api.config(), api.backups()]);
    set({ config: view.config, state: view.state, backup: backups.backups[0] ?? null, saveStatus: "saved" });
  },

  async restoreBackup() {
    const { api } = get();
    if (!api) return;
    await api.restore();
    const [view, backups] = await Promise.all([api.config(), api.backups()]);
    set({ config: view.config, state: view.state, backup: backups.backups[0] ?? null, saveStatus: "saved" });
  },
}));
