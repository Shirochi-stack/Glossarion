import { useMemo, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { Check, FileText, Pencil, Plus, Trash2, X } from "lucide-react";
import { ConfirmModal, Toggle } from "../../components/controls";
import { HelpText } from "../../components/HelpTip";
import { Modal, useEscape } from "../../components/Modal";
import { SHORT_HINTS } from "../../lib/shortDescriptions";
import { useSettings } from "../../state/settings";

export const AUTO_REDACTION_WORDS_KEY = "auto_redaction_words";
export const AUTO_REDACTION_ENABLED_KEY = "auto_redaction_enabled";

/** A word or phrase as it is stored: one line, single spaces (`auto_redaction.clean_word`). */
export function cleanWord(text: string): string {
  return text.replace(/\ufeff/g, "").trim().split(/\s+/).join(" ");
}

const same = (a: string, b: string) => a.toLowerCase() === b.toLowerCase();

/** Add one word or phrase per line. Upper and lower case count as the same word (`merge_word_lines`). */
export function mergeWordLines(words: string[], lines: string[]): { words: string[]; added: number; skipped: number } {
  const known = new Set(words.map((w) => w.toLowerCase()));
  const out = [...words];
  let skipped = 0;
  for (const line of lines) {
    const word = cleanWord(line);
    if (!word) continue;
    if (known.has(word.toLowerCase())) skipped += 1;
    else {
      known.add(word.toLowerCase());
      out.push(word);
    }
  }
  return { words: out, added: out.length - words.length, skipped };
}

/** Put whole lines of a book at the top of the words (`auto_redaction.add_lines`). */
export function addLines(value: unknown, lines: string[]): { words: string[]; added: number } {
  const words = storedWords(value);
  const merged = mergeWordLines(words, lines);
  return { words: [...merged.words.slice(words.length), ...words], added: merged.added };
}

/** What the reader says after it (`auto_redaction.added_message`). */
export function addedMessage(lines: string[], added: number, enabled: boolean): string {
  const real = lines.map(cleanWord).filter(Boolean);
  if (!real.length) return "There is no text here to add";
  const chars = [...real[0]];
  const line = chars.length <= 60 ? real[0] : `${chars.slice(0, 59).join("")}\u2026`;
  if (!added) return real.length === 1 ? `Already in the redaction list: ${line}` : "Already in the redaction list";
  const text = added === 1 && real.length === 1 ? `Added to auto redaction: ${line}` : `Added ${added} line${added === 1 ? "" : "s"} to auto redaction`;
  return enabled ? text : `${text} (Auto Redaction is off in Settings)`;
}

/** The lines of a paragraph (cut at <br>, without furigana readings), each with the end of its part of `textContent`. */
export function blockLines(el: Element): { text: string; end: number }[] {
  const lines: { text: string; end: number }[] = [];
  let text = "";
  let at = 0;
  const finish = () => {
    if (cleanWord(text)) lines.push({ text: cleanWord(text), end: at });
    text = "";
  };
  const walk = (node: Node, reading: boolean) => {
    for (const child of Array.from(node.childNodes)) {
      if (child.nodeType === Node.TEXT_NODE) {
        at += child.nodeValue?.length ?? 0;
        if (!reading) text += child.nodeValue ?? "";
      } else if (child.nodeType === Node.ELEMENT_NODE) {
        const tag = child.nodeName.toUpperCase();
        if (tag === "BR") finish();
        else walk(child, reading || tag === "RT" || tag === "RP");
      }
    }
  };
  walk(el, false);
  finish();
  return lines;
}

const SPACED = "0-9A-Za-z\u00c0-\u024f\u0370-\u052f\u1e00-\u1eff";

/** The pattern of the words a reader marks (`auto_redaction.compile_words`); null while Auto Redaction is off. */
export function redactionPattern(config: Record<string, unknown>): RegExp | null {
  if (!config[AUTO_REDACTION_ENABLED_KEY]) return null;
  const spaced = new RegExp(`[${SPACED}]`);
  const parts = storedWords(config[AUTO_REDACTION_WORDS_KEY])
    .sort((a, b) => b.length - a.length)
    .map((word) => {
      const body = word.split(" ").map((part) => part.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("\\s+");
      return `${spaced.test(word[0]) ? `(?<![${SPACED}])` : ""}${body}${spaced.test(word[word.length - 1]) ? `(?![${SPACED}])` : ""}`;
    });
  try {
    return parts.length ? new RegExp(parts.join("|"), "gi") : null;
  } catch {
    return null; // a WebKit without lookbehind
  }
}

/** The look of a mark on a page of colour `page` (#rrggbb): its inverse under the page's colour
 * (`auto_redaction.mark_colours`; a middle grey's inverse is itself: black or white there). */
export function markStyle(page: string): { backgroundColor: string; color: string } {
  const rgb = [1, 3, 5].map((i) => parseInt(page.slice(i, i + 2), 16));
  const light = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2];
  const back = Math.abs(255 - 2 * light) < 90 ? rgb.map(() => (light > 127 ? 0 : 255)) : rgb.map((part) => 255 - part);
  return { backgroundColor: `#${back.map((part) => part.toString(16).padStart(2, "0")).join("")}`, color: page };
}

/** `text` cut at the redacted words; `readings` are the furigana parts, which a word reaches over. */
export function redactedParts(text: string, pattern: RegExp | null, readings: [number, number][] = []): { text: string; hidden: boolean }[] {
  if (!pattern) return [{ text, hidden: false }];
  const at: number[] = []; // the place in `text` of every character that is no reading
  for (let i = 0; i < text.length; i += 1) if (!readings.some(([start, end]) => i >= start && i < end)) at.push(i);
  const parts: { text: string; hidden: boolean }[] = [];
  let last = 0;
  for (const match of at.map((i) => text[i]).join("").matchAll(pattern)) {
    if (!match[0]) continue;
    const start = at[match.index];
    const end = at[match.index + match[0].length - 1] + 1;
    if (start > last) parts.push({ text: text.slice(last, start), hidden: false });
    parts.push({ text: text.slice(start, end), hidden: true });
    last = end;
  }
  if (last < text.length || !parts.length) parts.push({ text: text.slice(last), hidden: false });
  return parts;
}

/** The furigana readings in an element's `textContent`: [start, end]. */
export function readingRanges(el: Element): [number, number][] {
  const out: [number, number][] = [];
  let at = 0;
  const walk = (node: Node) => {
    for (const child of Array.from(node.childNodes)) {
      const size = child.textContent?.length ?? 0;
      if (/^(RT|RP)$/i.test(child.nodeName)) out.push([at, at + size]);
      else if (child.nodeType === Node.ELEMENT_NODE) { walk(child); continue; }
      at += size;
    }
  };
  walk(el);
  return out;
}

/** The words of the config, cleaned and without repeats. */
export function storedWords(value: unknown): string[] {
  return mergeWordLines([], Array.isArray(value) ? value.filter((w): w is string => typeof w === "string") : []).words;
}

/** The lines of a word list file (UTF-8, or UTF-16 as Notepad saves "Unicode"). */
export function wordFileLines(data: Uint8Array): string[] {
  const encoding = data[0] === 0xff && data[1] === 0xfe ? "utf-16le" : data[0] === 0xfe && data[1] === 0xff ? "utf-16be" : "utf-8";
  return new TextDecoder(encoding, { fatal: true }).decode(data).split(/\r\n|\r|\n/);
}

/** The brown button in Response Handling (PySide6 other_settings.py). */
export function AutoRedactionButton() {
  const enabled = useSettings((s) => Boolean(s.config[AUTO_REDACTION_ENABLED_KEY]));
  const [open, setOpen] = useState(false);
  return (
    <>
      <button
        type="button"
        onClick={() => setOpen(true)}
        className="rounded-[7px] border border-[#4a2d19] bg-[#6b4226] px-3.5 py-1.5 text-[12.5px] font-semibold text-white transition-colors hover:bg-[#855432] active:bg-[#452a18]"
      >
        🖍️ Auto Redaction management ({enabled ? "Enabled" : "Disabled"})
      </button>
      {/* outside the settings row, which clips what it draws (.row-cv) */}
      {open && createPortal(<AutoRedactionModal onClose={() => setOpen(false)} />, document.body)}
    </>
  );
}

/** PySide6's Auto Redaction management window: the switch, the word list and Save. */
export function AutoRedactionModal({ onClose }: { onClose: () => void }) {
  const { config, setValue, flushNow } = useSettings();
  const stored = useMemo(() => storedWords(config[AUTO_REDACTION_WORDS_KEY]), [config]);
  const storedOn = Boolean(config[AUTO_REDACTION_ENABLED_KEY]);
  const [words, setWords] = useState(stored);
  const [on, setOn] = useState(storedOn);
  const [draft, setDraft] = useState("");
  const [selected, setSelected] = useState<Set<string>>(new Set());
  const [editing, setEditing] = useState<{ word: string; text: string } | null>(null);
  const [message, setMessage] = useState("");
  const [saved, setSaved] = useState(false);
  const [confirm, setConfirm] = useState<{ title: string; message: string; label: string; run: () => void } | null>(null);
  const fileRef = useRef<HTMLInputElement>(null);

  const unsaved = on !== storedOn || JSON.stringify(words) !== JSON.stringify(stored);

  const add = () => {
    const word = cleanWord(draft);
    if (!word) return;
    if (words.some((w) => same(w, word))) {
      setMessage(`"${word}" is already listed`);
      return;
    }
    setWords([word, ...words]);
    setDraft("");
    setMessage("");
  };

  const finishEdit = () => {
    if (!editing) return;
    const word = cleanWord(editing.text);
    if (word && !words.some((w) => w !== editing.word && same(w, word))) {
      setWords(words.map((w) => (w === editing.word ? word : w)));
      setSelected(new Set([...selected].filter((w) => w !== editing.word)));
    }
    setEditing(null);
  };

  const remove = () => {
    const count = selected.size;
    setConfirm({
      title: "Confirm Deletion",
      message: `Delete ${count} word(s)?`,
      label: "Delete",
      run: () => {
        setWords(words.filter((w) => !selected.has(w)));
        setSelected(new Set());
      },
    });
  };

  const loadFile = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (!file) return;
    try {
      const merged = mergeWordLines(words, wordFileLines(new Uint8Array(await file.arrayBuffer())));
      setWords(merged.words);
      setMessage(`Loaded ${merged.added} new, ${merged.skipped} skipped`);
    } catch (err) {
      setMessage(`Failed to load file: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  const save = async () => {
    setValue(AUTO_REDACTION_WORDS_KEY, words);
    setValue(AUTO_REDACTION_ENABLED_KEY, on);
    await flushNow();
    setSaved(true);
    setTimeout(() => setSaved(false), 1800);
  };

  const close = () => {
    if (!unsaved) onClose();
    else setConfirm({ title: "Auto Redaction management", message: "Discard the unsaved changes?", label: "Discard", run: onClose });
  };

  useEscape("Auto Redaction management", close);

  const toggleSelected = (word: string) => {
    const next = new Set(selected);
    if (!next.delete(word)) next.add(word);
    setSelected(next);
  };

  const btn = "inline-flex items-center gap-1.5 rounded-[7px] border border-hairline bg-card px-3 py-1.5 text-[12.5px] font-medium text-fg hover:bg-card-hover disabled:opacity-40";
  const field = "rounded-[8px] border border-hairline bg-field px-3 py-1.5 text-[12.5px] text-fg outline-none focus:border-accent";

  return (
    <Modal onClose={close} label="Auto Redaction management" maxWidth={680} maxHeight={640} fill className="rounded-[14px] p-5 shadow-2xl surface-card">
      <div className="mb-2 flex items-center justify-between">
        <div>
          <HelpText name="Auto Redaction" short={SHORT_HINTS.auto_redaction}
            label={<h2 className="text-[15.5px] font-semibold tracking-[-0.015em] text-fg">Auto Redaction Management</h2>}
            full={"Words and phrases to hide from the AI. Each one is sent as a placeholder such as <Context_0001>, and your own word is put back in the reply. Only the words below are redacted (case-insensitive). The glossary is not redacted."} />
        </div>
        <button type="button" aria-label="Close Auto Redaction management" onClick={close} className="rounded-[6px] p-1 text-muted hover:bg-card-hover hover:text-fg">
          <X size={15} />
        </button>
      </div>
      <div className="mb-3 flex flex-wrap items-center gap-2 text-[12.5px] text-fg">
        <Toggle checked={on} onChange={setOn} label="Enable Auto Redaction" />
        <span>Enable Auto Redaction</span>
        <span className="flex-1" />
        <button type="button" className={btn} title="Add words from a text file (one word or phrase per line)" onClick={() => fileRef.current?.click()}>
          <FileText size={12} /> Load Words
        </button>
        <input ref={fileRef} type="file" accept=".txt,text/plain" aria-label="Word list file" className="hidden" onChange={(e) => void loadFile(e)} />
      </div>
      <div className="mb-2 flex gap-2">
        <input
          aria-label="New word or phrase"
          placeholder="Add a word or phrase"
          value={draft}
          onChange={(e) => setDraft(e.target.value)}
          onKeyDown={(e) => e.key === "Enter" && !e.nativeEvent.isComposing && add()}
          className={`${field} min-w-0 flex-1`}
        />
        <button type="button" className={btn} disabled={!cleanWord(draft)} onClick={add}>
          <Plus size={12} /> Add Word
        </button>
      </div>
      <ul className="min-h-0 flex-1 overflow-y-auto rounded-[8px] border border-hairline bg-field" aria-label="Redacted words">
        {!words.length && <li className="px-3 py-8 text-center text-[12.5px] text-muted">No words yet.</li>}
        {words.map((word) => (
          <li key={word} className="flex items-center gap-2.5 border-b border-hairline px-3 py-1.5 text-[12.5px] text-fg last:border-b-0">
            <input type="checkbox" aria-label={`Select ${word}`} checked={selected.has(word)} onChange={() => toggleSelected(word)} />
            {editing?.word === word ? (
              <input
                autoFocus
                aria-label={`Edit ${word}`}
                value={editing.text}
                onChange={(e) => setEditing({ word, text: e.target.value })}
                onBlur={finishEdit}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && !e.nativeEvent.isComposing) finishEdit();
                  if (e.key === "Escape") {
                    e.stopPropagation();
                    setEditing(null);
                  }
                }}
                className={`${field} min-w-0 flex-1`}
              />
            ) : (
              <span className="min-w-0 flex-1 break-words" onDoubleClick={() => setEditing({ word, text: word })}>{word}</span>
            )}
            <button type="button" aria-label={`Edit the word ${word}`} title="Edit" onClick={() => setEditing({ word, text: word })} className="rounded-[6px] p-1 text-muted hover:bg-card-hover hover:text-fg">
              <Pencil size={12} />
            </button>
          </li>
        ))}
      </ul>
      <div className="mt-1.5 text-[11.5px] text-muted" role="status">
        {words.length} word{words.length === 1 ? "" : "s"}
        {selected.size > 0 && ` · ${selected.size} selected`}
        {message && ` · ${message}`}
      </div>
      <div className="mt-3 flex flex-wrap items-center gap-2">
        <button type="button" className={btn} disabled={!selected.size} onClick={remove}>
          <Trash2 size={12} /> Delete Selected
        </button>
        <button
          type="button"
          className={btn}
          disabled={!words.length}
          onClick={() =>
            setConfirm({ title: "Clear All", message: "Remove every word from the list?", label: "Clear All", run: () => { setWords([]); setSelected(new Set()); } })
          }
        >
          Clear All
        </button>
        <span className="flex-1" />
        <button type="button" className={btn} onClick={() => void save()}>
          {saved ? <Check size={12} className="text-ok" /> : "💾"} {saved ? "Saved!" : "Save"}
        </button>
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
          run?.();
        }}
      />
    </Modal>
  );
}
