import { useCallback, useEffect, useMemo, useState } from "react";
import { Check, Plus, Save, X } from "lucide-react";
import { ConfirmModal, SelectDropdown } from "../../components/controls";
import { Modal } from "../../components/Modal";
import type { Api, PlaceholderEditorItem } from "../../lib/api";
import { useSettings } from "../../state/settings";
import {
  II_PLACEHOLDER_TEXTS_KEY,
  II_REFERENCE_LINE_KEY,
  nextUnusedCondition,
  placeholderStatus,
  resetPlaceholder,
  savePlaceholder,
  setInteractivePlaceholderText,
} from "./placeholderTexts";

function omit<T>(obj: Record<string, T>, key: string): Record<string, T> {
  const next = { ...obj };
  delete next[key];
  return next;
}

type Confirm = { title: string; message: string; label: string; run: () => void } | null;

/**
 * PySide6's "Placeholder Text" dialog (GlossaryManager_GUI._open_placeholder_text_dialog): pick an
 * editable glossary prompt placeholder, edit its text and the conditions under which it is sent,
 * then Save, Reset to Default or Reset All to Defaults. Unsaved edits are kept per placeholder while
 * the dialog is open; closing with unsaved edits asks first.
 *
 * `kind="interactive"`: the Interactive Images placeholder texts (interactive_images_gui.py
 * PlaceholderTextDialog): no conditions; Reset to Default puts the built-in text in the editor
 * (Save stores it); the texts are stored as PySide6 stores them.
 */
export function PlaceholderTextModal({ api, onClose, kind = "glossary" }: {
  api: Api;
  onClose: () => void;
  kind?: "glossary" | "interactive";
}) {
  const interactive = kind === "interactive";
  const { config, setValue, flushNow } = useSettings();
  const [items, setItems] = useState<PlaceholderEditorItem[]>([]);
  const [name, setName] = useState<string>("");
  const [textDrafts, setTextDrafts] = useState<Record<string, string>>({});
  const [conditionDrafts, setConditionDrafts] = useState<Record<string, string[]>>({});
  const [flash, setFlash] = useState<string>("");
  const [error, setError] = useState<string>("");
  const [confirm, setConfirm] = useState<Confirm>(null);

  const load = useCallback(
    async (drafts: Record<string, string[]>) => {
      try {
        const res = interactive ? await api.interactivePlaceholders() : await api.glossaryPlaceholders(drafts);
        setItems(res.items);
        setName((cur) => cur || res.items[0]?.name || "");
        setError("");
      } catch (err) {
        setError(err instanceof Error ? err.message : String(err));
      }
    },
    [api, interactive],
  );

  useEffect(() => {
    void load(conditionDrafts);
  }, [load, conditionDrafts]);

  const names = useMemo(() => items.map((i) => i.name), [items]);
  const item = items.find((i) => i.name === name);
  const text = item ? textDrafts[item.name] ?? item.text : "";
  const conditions = item?.conditions ?? [];
  const unsaved = item ? text !== item.text || item.name in conditionDrafts : false;
  const anyUnsaved = Object.keys(textDrafts).length > 0 || Object.keys(conditionDrafts).length > 0;

  const setText = (value: string) => {
    if (!item) return;
    setTextDrafts((d) => {
      const next = { ...d };
      if (value === item.text) delete next[item.name];
      else next[item.name] = value;
      return next;
    });
  };

  const setConditions = (list: string[]) => {
    if (!item) return;
    setConditionDrafts((d) => {
      const next = { ...d };
      const same = list.length === item.saved_conditions.length && list.every((c, i) => c === item.saved_conditions[i]);
      if (same) delete next[item.name];
      else next[item.name] = list;
      return next;
    });
  };

  const showFlash = (msg: string) => {
    setFlash(msg);
    setTimeout(() => setFlash(""), 1800);
  };

  const store = async (value: Record<string, unknown>) => {
    setValue("glossary_placeholder_texts", value);
    await flushNow();
  };

  const save = async () => {
    if (!item) return;
    if (interactive) {
      const [key, value] = setInteractivePlaceholderText(config[II_PLACEHOLDER_TEXTS_KEY], names, item, text);
      setValue(key, value);
      await flushNow();
    } else {
      await store(savePlaceholder(config.glossary_placeholder_texts, names, item, text, conditions));
    }
    const restText = omit(textDrafts, item.name);
    const restCond = omit(conditionDrafts, item.name);
    setTextDrafts(restText);
    setConditionDrafts(restCond);
    await load(restCond);
    showFlash("Saved!");
  };

  const reset = () => {
    if (!item) return;
    if (interactive) {
      setText(item.default);
      return;
    }
    setConfirm({
      title: "Placeholder Text",
      message: `Reset {${item.name}} to the built-in default text and conditions?\n\nYour saved text and conditions and any unsaved changes for this placeholder will be removed.`,
      label: "Reset to Default",
      run: async () => {
        await store(resetPlaceholder(config.glossary_placeholder_texts, names, item.name));
        const restText = omit(textDrafts, item.name);
        const restCond = omit(conditionDrafts, item.name);
        setTextDrafts(restText);
        setConditionDrafts(restCond);
        await load(restCond);
        showFlash("Reset!");
      },
    });
  };

  const resetAll = () => {
    if (interactive) {
      setConfirm({
        title: "Reset Placeholder Texts",
        message: "Reset every placeholder text to its default?",
        label: "Reset All to Defaults",
        run: async () => {
          setValue(II_PLACEHOLDER_TEXTS_KEY, {});
          setValue(II_REFERENCE_LINE_KEY, items.find((i) => i.name === "reference_line")?.default ?? "");
          await flushNow();
          setTextDrafts({});
          await load({});
          showFlash("All Reset!");
        },
      });
      return;
    }
    setConfirm({
      title: "Placeholder Text",
      message: `Reset all ${names.length} placeholder texts and conditions to their built-in defaults?\n\nEvery saved text and condition and every unsaved change in this window will be removed.`,
      label: "Reset All to Defaults",
      run: async () => {
        await store({});
        setTextDrafts({});
        setConditionDrafts({});
        await load({});
        showFlash("All Reset!");
      },
    });
  };

  const close = () => {
    if (!anyUnsaved) {
      onClose();
      return;
    }
    setConfirm({
      title: "Placeholder Text",
      message: "Discard the unsaved placeholder text changes?",
      label: "Discard",
      run: onClose,
    });
  };

  const optionValues = (item?.options ?? []).map((o) => o.value);
  const statusText = placeholderStatus({
    stored: !!item?.stored,
    conditionsEdited: item ? JSON.stringify(item.saved_conditions) !== JSON.stringify(item.default_conditions) : false,
    unsaved,
  });
  const activeSomewhere = item?.status.some((s) => s.active) ?? false;
  const btn = "inline-flex items-center gap-1.5 rounded-[7px] border border-hairline bg-card px-3 py-1.5 text-[12.5px] font-medium text-fg hover:bg-card-hover disabled:opacity-40";

  return (
    <Modal onClose={close} label="Placeholder Text" maxWidth={760} className="rounded-[14px] p-5 shadow-2xl surface-card">
      <div className="mb-3 flex items-center justify-between">
        <h2 className="text-[15.5px] font-semibold tracking-[-0.015em] text-fg">Placeholder Text</h2>
        <button type="button" aria-label="Close placeholder text dialog" onClick={close} className="rounded-[6px] p-1 text-muted hover:bg-card-hover hover:text-fg">
          <X size={15} />
        </button>
      </div>
      {error && <div className="mb-2 text-[12px] text-danger">{error}</div>}
      <div className="min-h-0 flex-1 space-y-3 overflow-y-auto">
        <div className="flex items-center gap-2 text-[12.5px] text-fg">
          <span>Placeholder:</span>
          <SelectDropdown
            label="Placeholder"
            value={name}
            onChange={setName}
            options={items.map((i) => ({
              value: i.name,
              label: `{${i.name}}${interactive || i.status.some((s) => s.active) ? "" : " (inactive)"}`,
            }))}
            className="w-80"
          />
        </div>
        {item && (
          <>
            <p className="text-[11.5px] leading-relaxed text-muted" data-testid="placeholder-note">{item.note}</p>
            {!interactive && (<>
            <div className="text-[12px] text-fg">Active when all of these hold (no condition: always active):</div>
            <div className="space-y-1.5">
              {conditions.map((c, idx) => {
                const locked = item.locked.includes(c);
                return (
                  <div key={`${c}-${idx}`} className="flex items-center gap-2">
                    <SelectDropdown
                      label="Condition"
                      value={c}
                      disabled={locked}
                      onChange={(v) => {
                        const next = [...conditions];
                        next[idx] = v;
                        setConditions(next);
                      }}
                      options={item.options.map((o) => ({ value: o.value, label: o.label }))}
                      className="w-80"
                    />
                    {locked ? (
                      <span className="text-[11px] text-muted" title="Always required: the relations column is only read while the Relations Tracker is on.">Always required</span>
                    ) : (
                      <button
                        type="button"
                        aria-label="Remove this condition"
                        title="Remove this condition"
                        onClick={() => setConditions(conditions.filter((_, i) => i !== idx))}
                        className="rounded-[6px] border border-hairline px-2 py-1 text-[12px] text-fg hover:bg-card-hover"
                      >
                        ✕
                      </button>
                    )}
                  </div>
                );
              })}
            </div>
            <button
              type="button"
              className={btn}
              onClick={() => {
                const next = nextUnusedCondition(optionValues, conditions);
                if (next) setConditions([...conditions, next]);
              }}
            >
              <Plus size={12} /> Add condition
            </button>
            <p className={`text-[11.5px] ${activeSomewhere ? "text-ok" : "text-warn"}`} data-testid="placeholder-live">
              Right now:{" "}
              {item.status
                .map((s) => (s.active ? `${s.label}: active` : `${s.label}: inactive (not met: ${s.unmet.join(", ")})`))
                .join(" · ")}
            </p>
            </>)}
            <textarea
              aria-label="Placeholder text"
              rows={10}
              spellCheck={false}
              value={text}
              onChange={(e) => setText(e.target.value)}
              className="w-full resize-y rounded-[8px] border border-hairline bg-field px-3 py-2 font-mono text-[12px] leading-relaxed text-fg outline-none focus:border-accent"
            />
            <p className="text-[11.5px] text-muted" data-testid="placeholder-status">{statusText}</p>
          </>
        )}
      </div>
      <div className="mt-3 flex flex-wrap items-center gap-2">
        <button type="button" className={btn} disabled={!item} onClick={() => void save()}
          title={interactive ? "Save this placeholder's text" : undefined}>
          {flash === "Saved!" ? <Check size={12} className="text-ok" /> : <Save size={12} />} {flash === "Saved!" ? "Saved!" : "Save"}
        </button>
        <button type="button" className={btn} disabled={!item} onClick={reset}>
          {flash === "Reset!" ? "Reset!" : "Reset to Default"}
        </button>
        <button type="button" className={btn} disabled={!item} onClick={resetAll}>
          {flash === "All Reset!" ? "All Reset!" : "Reset All to Defaults"}
        </button>
        <span className="flex-1" />
        <button type="button" className={btn} onClick={close}>Close</button>
      </div>
      <ConfirmModal
        open={confirm !== null}
        title={confirm?.title ?? ""}
        message={confirm?.message ?? ""}
        confirmLabel={confirm?.label}
        onCancel={() => setConfirm(null)}
        onConfirm={() => {
          const run = confirm?.run;
          setConfirm(null);
          if (run) void run();
        }}
      />
    </Modal>
  );
}
