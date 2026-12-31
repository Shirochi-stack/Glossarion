import { memo, useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { useVirtualizer } from "@tanstack/react-virtual";
import { ImagePlus, RotateCcw, Search, Trash2, X } from "lucide-react";
import { HelpText } from "../../components/HelpTip";
import { Modal } from "../../components/Modal";
import { ConfirmModal, type Question, QuestionModal, SelectDropdown, Toggle } from "../../components/controls";
import type {
  Api, CropBox, InteractiveCharacter, InteractiveExpandedReference, InteractiveGalleryItem, InteractivePick, InteractivePickFrequency, InteractivePicture,
  InteractivePrompt, InteractiveReferences, InteractiveReplaceArt,
  InteractiveStylePicture, InteractiveStyles, JobInfo,
} from "../../lib/api";
import { isTauri, openFile, pickPaths } from "../../lib/platform";
import { SHORT_HINTS } from "../../lib/shortDescriptions";
import { useSettings } from "../../state/settings";
import { adoptExpandedPicture, CREATE_SHEET_JOB, EXPAND_STYLE_JOB, useWorkspace } from "../../state/workspace";
import { PlaceholderTextModal } from "../glossary/PlaceholderTextModal";
import { HALGAKOS_ICON, HalgakosLoading } from "../progress/UpdateEpubTab";
import { CROP_LABEL, CROP_TIP, CropImageModal } from "./InteractiveCropImage";
import { EXPANDED_GALLERY_LABEL, expandedCountText, ExpandedReferencesModal, removedText } from "./InteractiveExpandedReferences";
import { FIX_GIF, FIX_LABEL, FIX_TOOLTIP, FIX_WORKING, FixImageModal } from "./InteractiveFixImage";
import {
  FIX_SELECTED_LABEL, galleryDeleteConfirmation, type GalleryJob, InteractiveGalleryModal, pictureDeleteConfirmation,
  REGENERATE_SELECTED_LABEL, regenerateSelectedQuestion, TILE_THUMB,
} from "./InteractiveGallery";
import {
  CARD_SHEET_CROP_HINT, CARD_SHEET_CROP_TITLE, CARD_SHEET_LABEL, CARD_SHEET_TIP, CARD_SHEET_TITLE, cardSheetQuestion, CREATE_SHEET_LABEL, CREATE_SHEET_TIP, CREATE_SHEET_TITLE, CREATE_SHEET_WORKING, createSheetDone, createSheetQuestion,
  EXPAND_STYLE_COUNT, EXPAND_STYLE_DONE, EXPAND_STYLE_LABEL, EXPAND_STYLE_QUESTION, EXPAND_STYLE_TIP, EXPAND_STYLE_TITLE, expandStyleWorking, GENERATE_REFERENCES_TITLE,
  generateReferencesQuestion, type ReferenceChoice, REFERENCE_CHOICES, regenerateSelectedCharactersQuestion,
} from "./interactiveQuestions";
import { actionClass, MENU_ITEM, PictureViewer, type PictureAction, savePicture, type ViewerItem } from "./InteractivePictureViewer";

const BTN =
  "flex items-center gap-1.5 rounded-[7px] border border-hairline bg-card px-3 py-1.5 text-[12.5px] font-medium text-fg hover:bg-card-hover disabled:opacity-40";
/** Create Reference sheet and Expand Art style reference: side by side in the narrow column too. */
const STYLE_BTN =
  "rounded-[7px] border border-hairline bg-card px-2 py-1.5 text-[11.5px] font-medium whitespace-nowrap text-fg hover:bg-card-hover disabled:opacity-40";
/** The card's own buttons: small, so its art row and its version row each stay on one line. */
const CARD_BTN =
  "rounded-[6px] border border-hairline bg-card px-2 py-0.5 text-[11.5px] font-medium whitespace-nowrap text-fg hover:bg-card-hover disabled:opacity-40";
/** The reduced copies of the folded card's picture and of the picture strips. */
const CARD_THUMB = 256;
const STRIP_THUMB = 320;
const FIELD = "w-full rounded-[7px] border border-hairline bg-field px-2.5 py-1.5 text-[12.5px] text-fg";
/** The character card's Narrator box tooltip (PySide6 interactive_images_gui.py, verbatim). */
const NARRATOR_TIP =
  "Tick when this character tells the story in the first person: its profile also reads the paragraphs " +
  "where \"I\" describes their own looks or clothes (\"I threw on my lab coat\"). One narrator per book.";
/** PySide6 interactive_images_gui.PLACEHOLDER_TEXT_MENU_ACTION (verbatim). */
const PLACEHOLDER_TEXT_MENU_ACTION = "Edit placeholder text…";
/** The card's profile line suffix (PySide6 interactive_images_core.profile_state_text, verbatim). */
export const NO_APPEARANCE_NOTE = " · no appearance given";

/** PySide6 interactive_images_core.entry_preview: the first 2 lines, at most 240 characters, "…" when cut. */
export function entryPreview(text: string, lines = 2, chars = 240): [string, boolean] {
  let short = text.split("\n").slice(0, lines).join("\n");
  if (short.length > chars) short = short.slice(0, chars).trimEnd();
  if (short === text) return [text, false];
  return [`${short.trimEnd()}…`, true];
}

/** A card's glossary text, cut to a couple of lines behind Read more (a merged character has a line per name). */
function CardEntry({ name, text }: { name: string; text: string }) {
  const [open, setOpen] = useState(false);
  const [shown, setShown] = useState(text);
  if (shown !== text) {   // a new text starts cut (an effect also ran after the first render and undid an early click)
    setShown(text);
    setOpen(false);
  }
  if (!text || text === name) return null;
  const [short, cut] = entryPreview(text);
  return (
    <div className="mt-0.5 text-[11.5px] leading-snug text-muted">
      <p className="whitespace-pre-wrap" data-testid={`entry-${name}`}>{open ? text : short}</p>
      {cut && (
        <button type="button" className="text-[11.5px] text-accent hover:underline" onClick={() => setOpen((o) => !o)}>
          {open ? "Show less" : "Read more"}
        </button>
      )}
    </div>
  );
}
const IMAGE_FILTERS =[{ name: "Images", extensions: ["png", "jpg", "jpeg", "webp"] }];

/** A prompt is customised when its saved text differs from the built-in one. */
export function promptIsCustom(p: InteractivePrompt, saved: unknown): boolean {
  const text = typeof saved === "string" ? saved : p.value;
  return text !== p.default;
}

/** The book to edit: the active book of the library (same reference the glossary views use). */
function useBookRef(): string {
  return useWorkspace((s) => s.activeBookPath);
}

function Section({ title, children, hint, short }: { title: string; hint?: string; short?: string; children: React.ReactNode }) {
  return (
    <section className="surface-card mb-4 rounded-[12px] px-5 py-3.5">
      <HelpText label={title} full={hint} short={short} labelClass="text-[13.5px] font-medium tracking-[-0.01em] text-fg" />
      <div className="mt-2.5 space-y-2.5">{children}</div>
    </section>
  );
}

function Thumb({ src, label, tip, onRemove, removeLabel, active, onClick, drag, shaped = false }: {
  src: string; label: string; onRemove?: () => void; removeLabel?: string; active?: boolean; onClick?: () => void;
  /** As wide as the picture's own shape makes it (the art style pictures). */
  shaped?: boolean;
  /** The tooltip, when it says more than the label ("Click to open"). */
  tip?: string;
  /** A card picture: dragged within the strip, right-click for its menu. */
  drag?: {
    onDragStart: () => void; onDragEnd: () => void; onDrop: () => void; onContextMenu: (e: React.MouseEvent) => void; dragging: boolean;
  };
}) {
  return (
    <div className={`relative h-24 ${shaped ? "min-w-10 max-w-56" : "w-20"} overflow-hidden rounded-[7px] border ${active ? "border-accent" : "border-hairline"} ${drag?.dragging ? "opacity-40" : ""}`}
      draggable={!!drag} onDragStart={drag ? (e) => { if (e.dataTransfer) e.dataTransfer.effectAllowed = "move"; drag.onDragStart(); } : undefined}
      onDragOver={drag ? (e) => { e.preventDefault(); if (e.dataTransfer) e.dataTransfer.dropEffect = "move"; } : undefined}
      onDrop={drag ? (e) => { e.preventDefault(); drag.onDrop(); } : undefined}
      onDragEnd={drag?.onDragEnd}
      onContextMenu={drag?.onContextMenu}>
      <img src={src} alt={label} title={tip ?? label} draggable={false} loading="lazy" decoding="async" className={`h-full ${shaped ? "w-auto" : "w-full"} object-cover ${onClick ? "cursor-pointer" : ""}`} onClick={onClick} />
      {onRemove && (
        <button type="button" aria-label={removeLabel ?? `Remove ${label}`} title={removeLabel} onClick={onRemove}
          className="absolute top-1 right-1 rounded-full bg-black/60 p-0.5 text-white hover:text-danger">
          <X size={12} />
        </button>
      )}
    </div>
  );
}

/** The card picture strip's order after dropping `from` on `to`: it takes that picture's place. */
export function movedOrder(rels: string[], from: string, to: string): string[] {
  const i = rels.indexOf(from);
  const j = rels.indexOf(to);
  if (i < 0 || j < 0 || i === j) return rels;
  const out = rels.filter((r) => r !== from);
  out.splice(j, 0, from);
  return out;
}

/** A card's pictures in its order (the server's list; an older server: your own images, then the drawn ones). */
export function cardPictures(c: InteractiveCharacter): InteractivePicture[] {
  if (c.pictures) return c.pictures;
  const rels = [...c.user_images.map((rel) => [rel, false] as const), ...c.drawn_images.map((rel) => [rel, true] as const)];
  return rels.map(([rel, drawn], i) => {
    const label = drawn ? (c.drawn_sheets?.[c.drawn_images.indexOf(rel)] || "reference sheet") : "your image";
    return {
      rel, drawn, label, name: "", title: `${c.name} — ${label} (${i + 1} / ${rels.length})`, first_sheet: false, parent: null,
      parent_choices: [], can_left: i > 0, can_right: i < rels.length - 1,
    };
  });
}

/** A card picture's tooltip: the sheet it is (when the character has several, or you named it), then the file. */
export function pictureTooltip(p: InteractivePicture, drawnCount: number): string {
  if (!p.drawn) return p.name ? `${p.name}\n${p.rel}` : p.rel;
  const sheet = drawnCount > 1 || p.name ? p.label : "";
  return `${sheet && sheet !== "reference sheet" ? `Reference sheet: ${sheet}\n` : ""}${p.rel} (drawn)`;
}

/**
 * The card head's art versions (PySide6 core PREVIOUS_VERSION_LABEL / NEXT_VERSION_LABEL / VIEW_VERSIONS_LABEL /
 * USE_VERSION_LABEL, verbatim): every art change is a version, none is ever dropped; ◀ / ▶ step through them, View
 * versions opens the gallery on them.
 */
export const PREVIOUS_VERSION_LABEL = "◀ Previous";
export const NEXT_VERSION_LABEL = "Next ▶";
export const VIEW_VERSIONS_LABEL = "🖼 View versions";
/** The unfolded card's 🗑 Delete. */
export const DELETE_CHARACTER_LABEL = "🗑 Delete";
export const DELETE_CHARACTER_TIP = "Remove this character's reference images and profile";
export const VIEW_VERSIONS_TIP = "Open the Gallery on this character's art versions; pick one there with Use this version";
export const USE_VERSION_LABEL = "✔ Use this version";
/** The gallery viewer's 🔄 Regenerate image of a chapter picture (the server sends the same texts). */
export const REGENERATE_IMAGE_LABEL = "🔄 Regenerate image";
export const REGENERATE_IMAGE_TIP =
  "Draw this picture again from its own prompt, ratio and reference images; the old picture is kept as a version";
export const REGENERATE_IMAGE_GIF =
  "a GIF is made by the video model and cannot be redrawn with the image model; rebuild its chapter";
/** The viewer while Regenerate image runs on its picture. */
export const REGENERATE_IMAGE_WORKING = "Drawing this picture again…";
/** The gallery viewer's 📄 Go to chapter and 🗑 Delete of a chapter picture (PySide6 ImageViewerDialog, verbatim). */
export const GO_TO_CHAPTER_LABEL = "📄 Go to chapter";
export const GO_TO_CHAPTER_TIP = "Open the chapter file";
export const DELETE_IMAGE_LABEL = "🗑 Delete";
export const DELETE_IMAGE_TIP = "Delete this image and its figure in the chapter";
/** "v2 / 3": a chapter picture's version and how many it has. */
export function pictureVersionText(index: number, count: number): string {
  return `v${index + 1} / ${count}`;
}
/** Regenerate art ▾ (PySide6 core REGENERATE_VERSIONS_LABEL / _TIP, verbatim). */
export const REGENERATE_VERSIONS_LABEL = "Versions to draw";
export const REGENERATE_VERSIONS_TIP =
  "Draw this many new versions of the art at once (in parallel, as Batch mode and the image key pool allow); each is kept as its own version, the current one stays until you pick";
/** An input guard only (not a design limit). */
export const MAX_REGENERATE_VERSIONS = 99;
/** The Versions to draw box's value as a count: 1 to MAX_REGENERATE_VERSIONS (anything else: 1). */
export function versionsToDraw(value: string | number): number {
  const n = Math.floor(Number(value));
  return Number.isFinite(n) ? Math.min(MAX_REGENERATE_VERSIONS, Math.max(1, n)) : 1;
}
/** The card's 🖼 Replace art button (PySide6, verbatim) and its menu (the server sends the choices too). */
export const REPLACE_ART_LABEL = "🖼 Replace art";
export const REPLACE_ART_TIP =
  "Use your own picture, one of the book's own pictures or one Interactive Images already made instead of the one Glossarion drew: the drawn pictures of this character are removed, the picked ones are added";
export const REPLACE_ART_ARROW_TIP = "Choose where the picture comes from";
export const REPLACE_ART_CHOICES: InteractiveReplaceArt["choices"] = [
  { value: "own", label: "Your own image…", tip: "Pick a picture file of your own" },
  { value: "book", label: "From the book's images…", tip: "Pick one of the pictures inside the book's own source file" },
  {
    value: "generated", label: "From generated images…",
    tip: "Pick one of the pictures Interactive Images already made for this book (the Gallery's chapter pictures and reference sheets)",
  },
];
/** The shared picker's title (PySide6 core REPLACE_ART_PICKER_TITLES). */
export function replaceArtPickerTitle(source: "book" | "generated", name: string): string {
  return (source === "book" ? "Replace {name}'s art: the book's images" : "Replace {name}'s art: generated images").replace("{name}", name);
}
/** A clickable art style picture's tooltip. */
export const CLICK_TO_OPEN = "Click to open";
/** Art style reference › Generated image: the button that picks the picture, the picker's title and the empty text. */
export const STYLE_GENERATED_CHOOSE = "🖼 Choose picture…";
export const STYLE_GENERATED_PICKER_TITLE = "Art style: generated images";
export const STYLE_GENERATED_NONE = "This book has no generated images";

/**
 * What the picture viewer shows: a card's pictures (from `rel`), the gallery's shown list (from `id`), or a fixed
 * set (the art style's pictures).
 */
type ViewerState =
  | { mode: "card"; name: string; rel: string; index: number }
  | { mode: "gallery"; items: InteractiveGalleryItem[]; id: string; index: number; versionsOf?: string }
  | { mode: "pictures"; items: ViewerItem[]; index: number };

const ACCENT_BTN =
  "rounded-[6px] bg-accent px-2 py-0.5 text-[11.5px] font-semibold whitespace-nowrap text-white hover:opacity-95 disabled:opacity-40";
const MENU_BOX = "rounded-[10px] border border-[var(--hairline-strong)] bg-popover p-1.5 shadow-[var(--shadow)]";

/** A click outside the open menu closes it (and never reaches the card row, which would fold the card). */
function MenuBackdrop({ onClose }: { onClose: () => void }) {
  return <div className="fixed inset-0 z-20" onMouseDown={onClose} onClick={(e) => e.stopPropagation()} />;
}

/**
 * **Regenerate art ▾** (a card with art): the button draws one new version as before; ▾ opens Versions to draw (a
 * number) and Generate, which draws that many versions at once, each kept as its own version.
 */
export function RegenerateArtSplit({ name, label, title, disabled, onGenerate }: {
  name: string; label: string; title: string; disabled: boolean; onGenerate: (versions: number) => void;
}) {
  const [open, setOpen] = useState(false);
  const [count, setCount] = useState("2");
  return (
    <div className="relative flex" onClick={(e) => e.stopPropagation()}>
      <button type="button" className={`${ACCENT_BTN} rounded-r-none`} disabled={disabled} title={title}
        data-testid={`generate-art-${name}`} onClick={() => onGenerate(1)}>
        {label}
      </button>
      <button type="button" className={`${ACCENT_BTN} rounded-l-none border-l border-white/30 px-1.5`} disabled={disabled}
        title={REGENERATE_VERSIONS_TIP} aria-label={`Draw several versions of ${name}'s art`} aria-haspopup="menu" aria-expanded={open}
        data-testid={`regenerate-menu-${name}`} onClick={() => setOpen((o) => !o)}>
        ▾
      </button>
      {open && (
        <>
          <MenuBackdrop onClose={() => setOpen(false)} />
          <div role="menu" aria-label="Regenerate art" className={`absolute top-full left-0 z-30 mt-1 w-72 ${MENU_BOX} p-2.5`}>
            <label className="flex items-center gap-2 text-[12.5px] text-fg" title={REGENERATE_VERSIONS_TIP}>
              {REGENERATE_VERSIONS_LABEL}
              <input type="number" min={1} max={MAX_REGENERATE_VERSIONS} step={1} value={count} aria-label={REGENERATE_VERSIONS_LABEL}
                data-testid={`regenerate-count-${name}`}
                className="w-16 rounded-[7px] border border-hairline bg-card px-2 py-1 text-[12.5px] text-fg"
                onChange={(e) => setCount(e.target.value)}
                onKeyDown={(e) => { if (e.key === "Enter") { setOpen(false); onGenerate(versionsToDraw(count)); } }} />
            </label>
            <div className="mt-1.5 text-[11.5px] leading-snug text-muted">{REGENERATE_VERSIONS_TIP}</div>
            <div className="mt-2 flex justify-end">
              <button type="button" className={ACCENT_BTN} data-testid={`regenerate-go-${name}`}
                onClick={() => { setOpen(false); onGenerate(versionsToDraw(count)); }}>
                Generate
              </button>
            </div>
          </div>
        </>
      )}
    </div>
  );
}

/**
 * **✨ Generate all missing ▾**: the button writes the missing profiles and draws the missing art, ▾ only one of them;
 * while this page's job runs it is ⏹ Stop generating.
 */
function GenerateReferencesSplit({ running, stopping, disabled, onGenerate, onStop }: {
  running: boolean; stopping: boolean; disabled: boolean; onGenerate: (choice: ReferenceChoice) => void; onStop: () => void;
}) {
  const [open, setOpen] = useState(false);
  if (running) {
    return <button type="button" className={`${BTN} whitespace-nowrap`} disabled={stopping} data-testid="references-stop" onClick={onStop}>⏹ Stop generating</button>;
  }
  return (
    <div className="relative flex">
      <button type="button" className={`${BTN} rounded-r-none whitespace-nowrap`} disabled={disabled} data-testid="generate-references"
        title={REFERENCE_CHOICES[2].tip} onClick={() => onGenerate("both")}>
        ✨ Generate all missing
      </button>
      <button type="button" className={`${BTN} rounded-l-none border-l-0 px-2`} disabled={disabled} aria-haspopup="menu" aria-expanded={open}
        aria-label="Choose what to generate" title="Choose what to generate: profiles only, art from profiles, or both" onClick={() => setOpen((o) => !o)}>
        ▾
      </button>
      {open && (
        <>
          <MenuBackdrop onClose={() => setOpen(false)} />
          <div role="menu" aria-label="Choose what to generate" className={`absolute top-full right-0 z-30 mt-1 w-64 ${MENU_BOX}`}>
            {REFERENCE_CHOICES.map((c) => (
              <button key={c.id} type="button" role="menuitem" title={c.tip}
                className={MENU_ITEM}
                onClick={() => { setOpen(false); onGenerate(c.id); }}>
                {c.label}
              </button>
            ))}
          </div>
        </>
      )}
    </div>
  );
}

/**
 * **🖼 Replace art ▾** (the unfolded card): Your own image… / From the book's images… / From generated images…; a
 * choice with no pictures is off and the note under the menu says why.
 */
export function ReplaceArtSplit({ name, replace, disabled, onChoose }: {
  name: string; replace: InteractiveReplaceArt | undefined; disabled: boolean;
  onChoose: (source: "own" | "book" | "generated") => void;
}) {
  const [open, setOpen] = useState(false);
  const choices = replace?.choices?.length ? replace.choices : REPLACE_ART_CHOICES;
  const off = (v: string) => (v === "book" && replace?.has_book === false) || (v === "generated" && replace?.has_generated === false);
  return (
    <div className="relative flex">
      <button type="button" className={`${BTN} rounded-r-none`} disabled={disabled} title={REPLACE_ART_TIP}
        data-testid={`replace-art-${name}`} aria-haspopup="menu" aria-expanded={open} onClick={() => setOpen((o) => !o)}>
        {REPLACE_ART_LABEL}
      </button>
      <button type="button" className={`${BTN} rounded-l-none border-l-0 px-1.5`} disabled={disabled} title={REPLACE_ART_ARROW_TIP}
        aria-label={`${REPLACE_ART_ARROW_TIP} (${name})`} data-testid={`replace-art-menu-${name}`} onClick={() => setOpen((o) => !o)}>
        ▾
      </button>
      {open && (
        <>
          <MenuBackdrop onClose={() => setOpen(false)} />
          <div role="menu" aria-label="Replace art" className={`absolute bottom-full left-0 z-30 mb-1 w-64 ${MENU_BOX}`}>
            {choices.map((ch) => (
              <button key={ch.value} type="button" role="menuitem" disabled={off(ch.value)} title={ch.tip}
                data-testid={`replace-art-${ch.value}-${name}`}
                className={MENU_ITEM}
                onClick={() => { setOpen(false); onChoose(ch.value); }}>
                {ch.label}
              </button>
            ))}
            {replace?.note && (
              <div className="mt-1 border-t border-hairline px-2.5 pt-1.5 text-[11.5px] whitespace-pre-line text-muted" data-testid={`replace-art-note-${name}`}>
                {replace.note}
              </div>
            )}
          </div>
        </>
      )}
    </div>
  );
}

/**
 * The shared picture picker (Replace art's From the book's images… and From generated images…, and the Art style's
 * Generated image): tick one or several pictures (`single`: one), then Use; a double-click uses that one at once.
 * `initial`: the pictures ticked when it opens.
 */
export function ReplaceArtPicker({ title, items, onPick, onClose, single = false, initial = [] }: {
  title: string; items: Array<{ rel: string; src: string; caption: string }>;
  onPick: (rels: string[]) => void; onClose: () => void;
  single?: boolean; initial?: string[];
}) {
  const [picked, setPicked] = useState<string[]>(() => initial.filter((r) => items.some((it) => it.rel === r)));
  const toggle = (rel: string) => setPicked((p) => (single ? [rel] : p.includes(rel) ? p.filter((r) => r !== rel) : [...p, rel]));
  return (
    <Modal onClose={onClose} label={title} maxWidth={900} maxHeight={760} fill
      className="rounded-[12px] border border-[var(--hairline-strong)] bg-popover p-5 shadow-[var(--shadow)]">
      <div className="flex items-center gap-2">
        <h3 className="flex-1 text-[15px] font-semibold tracking-[-0.015em] text-fg">{title}</h3>
        <button type="button" className={BTN} aria-label="Close the picker" onClick={onClose}><X size={13} /></button>
      </div>
      <div className="mt-1 text-[12px] text-muted">
        {single ? "Click the picture to use; double-click uses it at once." : "Click the pictures to use (one or several); double-click uses that one at once."}
      </div>
      <div className="mt-3 min-h-0 flex-1 overflow-y-auto" data-testid="replace-art-picker">
        <div className="grid grid-cols-[repeat(auto-fill,minmax(140px,1fr))] gap-3">
          {items.map((it) => (
            <button key={it.rel} type="button" title={`${it.caption}\n${it.rel}`} aria-pressed={picked.includes(it.rel)}
              data-testid={`replace-pick-${it.rel}`}
              className={`rounded-[8px] border p-1.5 text-left ${picked.includes(it.rel) ? "border-accent bg-card-hover" : "border-hairline"}`}
              onClick={() => toggle(it.rel)} onDoubleClick={() => onPick([it.rel])}>
              <img src={it.src} alt={it.caption} loading="lazy" decoding="async" className="h-36 w-full rounded-[6px] object-contain" />
              <div className="mt-1 truncate text-[11.5px] text-fg">{it.caption}</div>
            </button>
          ))}
        </div>
      </div>
      <div className="mt-3 flex items-center justify-end gap-2">
        <span className="flex-1 text-[12px] text-muted">{picked.length ? `${picked.length} picked` : ""}</span>
        <button type="button" className={BTN} onClick={onClose}>Cancel</button>
        <button type="button" className={ACCENT_BTN} disabled={picked.length === 0} data-testid="replace-art-use" onClick={() => onPick(picked)}>
          Use
        </button>
      </div>
    </Modal>
  );
}

/** A card picture's right-click menu (Regenerate sheet from… opens its choices below). */
function PictureMenu({ actions, at, onClose }: { actions: PictureAction[]; at: { x: number; y: number }; onClose: () => void }) {
  const [sub, setSub] = useState<string | null>(null);
  return (
    <div className="fixed inset-0 z-40" onMouseDown={onClose}>
      <div role="menu" aria-label="Picture menu" className="absolute w-56 rounded-[10px] border border-[var(--hairline-strong)] bg-popover p-1.5 shadow-[var(--shadow)]"
        style={{ left: at.x, top: at.y }} onMouseDown={(e) => e.stopPropagation()}>
        {actions.map((a) => (
          <div key={a.label}>
            <button type="button" role="menuitem" disabled={a.disabled} title={a.title}
              className={`${MENU_ITEM}${actionClass(a)}`} aria-haspopup={a.items ? "menu" : undefined}
              onClick={() => { if (a.items) { setSub((s) => (s === a.label ? null : a.label)); return; } onClose(); a.onClick?.(); }}>
              {a.label}{a.items ? " ▸" : ""}
            </button>
            {a.items && sub === a.label && (
              <div role="menu" className="ml-3 border-l border-hairline pl-1.5">
                {a.items.map((s) => (
                  <button key={s.label} type="button" role="menuitem" className={MENU_ITEM} onClick={() => { onClose(); s.onClick(); }}>{s.label}</button>
                ))}
              </div>
            )}
          </div>
        ))}
      </div>
    </div>
  );
}

/** Rename sheet… / Rename image…: an empty name brings the sheet label back (PySide6 MAX_PICTURE_NAME). */
const MAX_PICTURE_NAME = 120;
function RenamePictureModal({ pic, onSave, onClose }: { pic: InteractivePicture; onSave: (text: string) => void; onClose: () => void }) {
  return (
    <NameModal title={pic.drawn ? "Rename sheet" : "Rename image"} label="Picture name" initial={pic.name || pic.label} maxLength={MAX_PICTURE_NAME} saveLabel="Rename"
      hint="The name shows on the card, in the viewer and the gallery, and names this picture to the model. Leave it empty for the default name."
      onSave={onSave} onClose={onClose} />
  );
}

/** A small window that asks for a name (`required`: an empty one cannot be saved). */
function NameModal({ title, hint, label, initial = "", maxLength, saveLabel, required = false, onSave, onClose }: {
  title: string; hint: string; label: string; initial?: string; maxLength?: number; saveLabel: string; required?: boolean;
  onSave: (text: string) => void; onClose: () => void;
}) {
  const [text, setText] = useState(initial);
  const name = text.trim();
  const save = () => { if (name || !required) onSave(name); };
  return (
    <Modal onClose={onClose} label={title} maxWidth={420} scroll className="rounded-[12px] border border-[var(--hairline-strong)] bg-popover p-5 shadow-[var(--shadow)]">
      <h3 className="text-[15px] font-semibold tracking-[-0.015em] text-fg">{title}</h3>
      <p className="mt-1.5 text-[12.5px] text-muted">{hint}</p>
      <input autoFocus aria-label={label} value={text} maxLength={maxLength}
        onChange={(e) => setText(e.target.value)} onKeyDown={(e) => { if (e.nativeEvent.isComposing) return; if (e.key === "Enter") save(); if (e.key === "Escape") onClose(); }}
        className="mt-3 w-full rounded-[7px] border border-hairline bg-card px-2.5 py-1.5 text-[13px] text-fg" />
      <div className="mt-5 flex justify-end gap-2">
        <button type="button" onClick={onClose} className="rounded-[7px] border border-hairline bg-card px-3.5 py-1.5 text-[12.5px] font-medium text-fg hover:bg-card-hover">Cancel</button>
        <button type="button" onClick={save} disabled={required && !name} className="rounded-[7px] bg-accent px-3.5 py-1.5 text-[12.5px] font-semibold text-white hover:opacity-95 disabled:opacity-40">{saveLabel}</button>
      </div>
    </Modal>
  );
}

/** How long the character search waits after the last key before it filters the cards. */
const SEARCH_DELAY_MS = 150;
export const ADD_CHARACTER_LABEL = "+ Add character…";
export const ADD_CHARACTER_TIP = "Add a character that is not in the glossary";

/** Whether `c` has every word of `search` (any order, any case) in its name or its original (raw) name. */
export function characterMatches(c: Pick<InteractiveCharacter, "name" | "raw_name">, search: string): boolean {
  const names = `${c.name}\n${c.raw_name ?? ""}`.toLowerCase();
  return search.toLowerCase().split(/\s+/).every((word) => names.includes(word));
}

/** The search field above the cards. It keeps what is typed itself, so the cards wait for a pause; Ctrl+F focuses it, Esc clears it. */
export function CharacterSearch({ value, onSearch }: { value: string; onSearch: (text: string) => void }) {
  const [text, setText] = useState(value);
  const box = useRef<HTMLInputElement>(null);
  // the search last asked for: `value` follows it later, when more may be typed already
  const sent = useRef(value);
  useEffect(() => {
    // cleared from outside (Clear search, a card to go to)
    if (value || !sent.current) return;
    sent.current = "";
    setText("");
  }, [value]);
  useEffect(() => {
    if (text === sent.current) return;
    const timer = setTimeout(() => { sent.current = text; onSearch(text); }, SEARCH_DELAY_MS);
    return () => clearTimeout(timer);
  }, [text, onSearch]);
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (!(e.metaKey || e.ctrlKey) || e.key.toLowerCase() !== "f" || document.querySelector(".modal-panel")) return;
      // a second Ctrl+F goes on to the settings' own search
      if (!box.current || document.activeElement === box.current) return;
      e.preventDefault();
      e.stopImmediatePropagation();
      box.current.focus();
      box.current.select();
    };
    window.addEventListener("keydown", onKey, true);
    return () => window.removeEventListener("keydown", onKey, true);
  }, []);
  const clear = () => { sent.current = ""; setText(""); onSearch(""); };
  return (
    <div className="relative min-w-40 flex-1">
      <Search size={13} className="pointer-events-none absolute top-1/2 left-2.5 -translate-y-1/2 text-muted" />
      <input ref={box} aria-label="Search characters" className={`${FIELD} pr-7 pl-7`} placeholder="Search characters…" value={text}
        onChange={(e) => setText(e.target.value)}
        onKeyDown={(e) => { if (e.key === "Escape" && text && !e.nativeEvent.isComposing) { e.stopPropagation(); clear(); } }} />
      {text && (
        <button type="button" aria-label="Clear the character search" title="Clear search" onClick={() => { clear(); box.current?.focus(); }}
          className="absolute top-1/2 right-2 -translate-y-1/2 text-muted hover:text-fg">
          <X size={13} />
        </button>
      )}
    </div>
  );
}

/** Editable prompt texts (verbatim built-ins; "Reset" puts the built-in text back). */
export function InteractivePromptsEditor({ api }: { api: Api }) {
  const { config, setValue } = useSettings();
  const [prompts, setPrompts] = useState<InteractivePrompt[]>([]);
  const [placeholdersOpen, setPlaceholdersOpen] = useState(false);
  useEffect(() => {
    api.interactivePrompts().then((r) => setPrompts(r.prompts)).catch(() => setPrompts([]));
  }, [api]);
  return (
    <Section title="Prompts" short={SHORT_HINTS.interactive_prompts} hint="The texts sent to the planner, the image model and the profile writer. The {placeholders} are filled in for each request.">
      <div>
        <button type="button" className={BTN} onClick={() => setPlaceholdersOpen(true)}>{PLACEHOLDER_TEXT_MENU_ACTION}</button>
      </div>
      {placeholdersOpen && <PlaceholderTextModal api={api} kind="interactive" onClose={() => setPlaceholdersOpen(false)} />}
      {prompts.map((p) => {
        const saved = config[p.key];
        const text = typeof saved === "string" ? saved : p.value;
        return (
          <div key={p.key}>
            <div className="mb-1 flex items-center justify-between gap-2">
              <label htmlFor={`prompt-${p.key}`} className="text-[12.5px] font-medium text-fg">{p.label}</label>
              <button type="button" className={BTN} disabled={!promptIsCustom(p, saved)} onClick={() => setValue(p.key, p.default)}>
                <RotateCcw size={12} /> Reset
              </button>
            </div>
            <textarea id={`prompt-${p.key}`} className={`${FIELD} min-h-[110px] font-mono`} value={text}
              onChange={(e) => setValue(p.key, e.target.value)} />
            {p.placeholders.length > 0 && (
              <div className="mt-0.5 text-[11.5px] text-muted">Placeholders: {p.placeholders.map((x) => `{${x}}`).join(" ")}</div>
            )}
          </div>
        );
      })}
    </Section>
  );
}

/** PySide6 InteractiveStylesDialog's status line while "New from prompt" waits (verbatim). */
export const STYLE_WRITING_TEXT = "✨ Writing the style: asking the text model for a stylesheet…";

/**
 * The interactive styles (CSS presets): pick, preview, write one from a prompt, view the CSS, save as your own,
 * delete your own.
 */
export function InteractiveStylesEditor({ api }: { api: Api }) {
  const { setValue } = useSettings();
  const [styles, setStyles] = useState<InteractiveStyles | null>(null);
  const [draft, setDraft] = useState("");
  const [name, setName] = useState("");
  const [msg, setMsg] = useState("");
  const [preview, setPreview] = useState("");
  // "New from prompt": the description box, then (while the text model writes) the status line with Cancel
  const [asking, setAsking] = useState(false);
  const [request, setRequest] = useState("");
  const [writing, setWriting] = useState(false);
  const requestId = useRef(0);
  const show = useCallback((s: InteractiveStyles) => {
    setStyles(s);
    const active = s.presets.find((p) => p.name === s.active);
    setDraft(active?.css ?? "");
    setName(active && !active.builtin ? active.name : "");
  }, []);
  useEffect(() => {
    api.interactiveStyles().then(show).catch((e) => setMsg(String(e)));
  }, [api, show]);
  const activeCss = styles?.presets.find((p) => p.name === styles.active)?.css;
  useEffect(() => {
    if (activeCss === undefined) return;
    let live = true;
    api.interactiveStylePreview(activeCss).then((r) => live && setPreview(r.html)).catch(() => live && setPreview(""));
    return () => { live = false; };
  }, [api, activeCss]);
  if (!styles) return null;
  const active = styles.presets.find((p) => p.name === styles.active);
  const writeStyle = async () => {
    const text = request.trim();
    if (!text) return;
    const id = ++requestId.current;
    setAsking(false);
    setRequest("");
    setWriting(true);
    setMsg("");
    try {
      const written = await api.generateInteractiveStyle(text);
      if (id !== requestId.current) return; // cancelled: the reply is dropped
      const s = await api.saveInteractiveStyle(written.name, written.css);
      setValue("interactive_css_preset", written.name);
      // the new style shows in the preview; the CSS box stays as it was (PySide6 _on_style_written)
      setStyles(s);
      const warnings = [...(written.warnings ?? []), ...(s.warnings ?? [])];
      setMsg(warnings.length ? warnings.join("\n") : `Wrote "${written.name}".`);
    } catch (e) {
      if (id === requestId.current) setMsg(e instanceof Error ? e.message : String(e));
    } finally {
      if (id === requestId.current) setWriting(false);
    }
  };
  const cancelWriting = () => {
    requestId.current += 1;
    setWriting(false);
  };
  const pick = (v: string) => {
    setValue("interactive_css_preset", v);
    show({ ...styles, active: v });
  };
  const save = async () => {
    try {
      const s = await api.saveInteractiveStyle(name.trim(), draft);
      setValue("interactive_css_preset", name.trim());
      show(s);
      setMsg(s.warnings?.length ? s.warnings.join("\n") : `Saved "${name.trim()}".`);
    } catch (e) {
      setMsg(e instanceof Error ? e.message : String(e));
    }
  };
  const remove = async () => {
    if (!active || active.builtin) return;
    try {
      show(await api.deleteInteractiveStyle(active.name));
      setMsg(`Deleted "${active.name}".`);
    } catch (e) {
      setMsg(e instanceof Error ? e.message : String(e));
    }
  };
  return (
    <Section title="Interactive styles" short={SHORT_HINTS.interactive_styles} hint="CSS only: every rule is scoped under a .glx- class. The planner may give paragraphs the classes the chosen style defines.">
      <div className="flex flex-wrap items-center gap-2">
        <SelectDropdown label="Style preset" value={styles.active} onChange={pick} className="w-60"
          options={styles.presets.map((p) => ({ value: p.name, label: p.builtin ? p.name : `${p.name} (yours)` }))} />
        <button type="button" className={BTN} disabled={!active || active.builtin} onClick={() => void remove()}>
          <Trash2 size={12} /> Delete
        </button>
        <button type="button" className={BTN} disabled={writing} title="Describe a style; the text model writes the CSS"
          onClick={() => setAsking((a) => !a)}>
          ✨ New from prompt…
        </button>
      </div>
      {asking && (
        <div className="space-y-2" data-testid="style-request">
          <textarea aria-label="Describe the style" className={`${FIELD} min-h-[64px]`} value={request} autoFocus
            placeholder="Describe the style you want (it becomes {user_request} in the CSS prompt)"
            onChange={(e) => setRequest(e.target.value)} />
          <div className="flex items-center gap-2">
            <button type="button" className={BTN} disabled={!request.trim()} onClick={() => void writeStyle()}>Write the style</button>
            <button type="button" className={BTN} onClick={() => { setAsking(false); setRequest(""); }}>Cancel</button>
          </div>
        </div>
      )}
      {writing && (
        <div className="flex items-center gap-2" data-testid="style-writing">
          <span className="text-[12px] text-accent">{STYLE_WRITING_TEXT}</span>
          <span className="flex-1" />
          <button type="button" className={BTN} title="Stop waiting for this style (the reply is dropped)" onClick={cancelWriting}>
            Cancel
          </button>
        </div>
      )}
      {active && active.classes.length > 0 && (
        <div className="text-[11.5px] text-muted">Classes: {active.classes.join(", ")}</div>
      )}
      {preview && (
        <iframe title="Style preview" sandbox="" srcDoc={preview}
          className="h-[320px] w-full rounded-[7px] border border-hairline bg-white" />
      )}
      <textarea aria-label="Style CSS" className={`${FIELD} min-h-[160px] font-mono`} value={draft} onChange={(e) => setDraft(e.target.value)} />
      <div className="flex flex-wrap items-center gap-2">
        <input aria-label="Style name" className={`${FIELD} w-60`} placeholder="Name for your style" value={name} onChange={(e) => setName(e.target.value)} />
        <button type="button" className={BTN} disabled={!name.trim() || !draft.trim()} onClick={() => void save()}>Save as my style</button>
      </div>
      {msg && <div className="whitespace-pre-line text-[12px] text-muted">{msg}</div>}
    </Section>
  );
}

type PoolEntry = InteractivePick["pool"][number];
/** The gender dropdown's first and last items (PySide6 interactive_images_gui.PICK_GENDER_TEXTS). */
export const PICK_GENDER_TEXTS = ["All genders", "Unknown"] as const;
const UNKNOWN_GENDER = "\u0000unknown";
const genderValue = (g?: string) => g || UNKNOWN_GENDER;

/** A Pick characters row: "Name (Gender)" when the glossary gives one, else the name. */
export function pickLabel(p: PoolEntry): string {
  return p.gender ? `${p.name} (${p.gender})` : p.name;
}

/** The gender dropdown: all, each gender with its count (most used first, ties A-Z), then Unknown when some have none. */
export function pickGenderOptions(pool: PoolEntry[]): Array<{ value: string; label: string }> {
  const counts = new Map<string, number>();
  let unknown = 0;
  for (const p of pool) {
    if (p.gender) counts.set(p.gender, (counts.get(p.gender) ?? 0) + 1);
    else unknown += 1;
  }
  const genders = [...counts].sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]));
  return [
    { value: "", label: `${PICK_GENDER_TEXTS[0]} (${pool.length})` },
    ...genders.map(([g, n]) => ({ value: g, label: `${g} (${n})` })),
    ...(unknown ? [{ value: UNKNOWN_GENDER, label: `${PICK_GENDER_TEXTS[1]} (${unknown})` }] : []),
  ];
}

/** The sort dropdown (PySide6 core.PICK_SORT_TEXTS): Most frequent (the default) / Glossary order. */
export const PICK_SORT_TEXTS = ["Most frequent", "Glossary order"] as const;
/** The note beside it while the mentions are counted. */
export const PICK_COUNTING_TEXT = "Counting names…";
/** A longer list draws only the rows in view. */
const PICK_VIRTUAL_ROWS = 150;
const PICK_SORT_TOOLTIP =
  "Most frequent: the entries the book's source text mentions most come first (every spelling and alias of an " +
  "entry counts). Glossary order: the order of the glossary file.";

const NO_POOL: PoolEntry[] = [];

/** The last mention counts of each book (by its folder), shown at once when Pick characters opens again. */
const pickCountsSeen = new Map<string, InteractivePickFrequency>();

/** A row with its mention count: "Dr. Geum (Female) · 412" (PySide6 core.pick_row_label). */
export function pickCountLabel(p: PoolEntry, count?: number): string {
  return count === undefined ? pickLabel(p) : `${pickLabel(p)} · ${count.toLocaleString("en-US")}`;
}

/** The tooltip of a blue row (PySide6 core.pick_link_tooltip). */
export const pickLinkTooltip = (main: string) =>
  `The same character as ${main} (linked in the relations diagram): ticked together, one reference sheet.`;

/** One Pick characters row; `linked`: one of the names of one character (blue, one tick for all). */
const PickRow = memo(function PickRow({ p, on, count, showKind, linked, onTick }: {
  p: PoolEntry; on: boolean; count: number | undefined; showKind: boolean; linked: boolean;
  onTick: (name: string, on: boolean) => void;
}) {
  return (
    <label title={p.main ? pickLinkTooltip(p.main) : undefined} className={`flex h-7 cursor-pointer items-center gap-2 rounded-[6px] pr-1.5 text-[13px] text-fg hover:bg-card-hover ${p.main ? "pl-7" : "pl-1.5"}`}>
      <input type="checkbox" className="accent-[var(--accent)]" checked={on} onChange={(e) => onTick(p.main ?? p.name, e.target.checked)} />
      <span className={`min-w-0 flex-1 truncate ${linked ? "text-[#5aa9ff]" : ""}`}>{p.main ? "↳ " : ""}{pickCountLabel(p, count)}</span>
      {showKind && p.kind !== "character" && <span className="text-[11px] text-muted">{p.kind}</span>}
    </label>
  );
});

/** The rows of the list; a long one (a glossary of a thousand entries) draws only those in view. */
function PickRows({ shown, ticked, counts, showKind, empty, onTick }: {
  shown: PoolEntry[]; ticked: Set<string>; counts: Record<string, number> | undefined; showKind: boolean; empty: string;
  onTick: (name: string, on: boolean) => void;
}) {
  const box = useRef<HTMLDivElement>(null);
  const long = shown.length > PICK_VIRTUAL_ROWS;
  const rows = useVirtualizer({ count: long ? shown.length : 0, getScrollElement: () => box.current, estimateSize: () => 28, overscan: 8 });
  const mains = useMemo(() => new Set(shown.map((p) => p.main).filter(Boolean)), [shown]);
  const row = (p: PoolEntry) => (
    <PickRow p={p} on={ticked.has(p.main ?? p.name)} count={counts?.[p.name]} showKind={showKind}
      linked={Boolean(p.main) || mains.has(p.name)} onTick={onTick} />
  );
  return (
    <div ref={box} className="mt-2 min-h-0 flex-1 overflow-y-auto rounded-[8px] border border-hairline p-2" data-testid="pick-list">
      {shown.length === 0 && <p className="px-1 py-1 text-[12.5px] text-muted">{empty}</p>}
      {long ? (
        <div className="relative w-full" style={{ height: rows.getTotalSize() }}>
          {rows.getVirtualItems().map((v) => (
            <div key={shown[v.index].name} className="absolute top-0 left-0 w-full" style={{ transform: `translateY(${v.start}px)` }}>{row(shown[v.index])}</div>
          ))}
        </div>
      ) : shown.map((p) => <div key={p.name}>{row(p)}</div>)}
    </div>
  );
}

/**
 * ☑ Pick characters… (PySide6 / Flet): every glossary entry of any type, with a search box, an entry-type, a gender
 * and a sort dropdown above the list. Select all / Select none change only the entries shown; ticks on hidden ones are
 * kept. Most frequent (the default) needs the mention counts (`loadCounts`, counted by the engine off the UI thread
 * and cached): until they come the list stays in glossary order with "Counting names…", then each name shows its count and
 * the list re-sorts. Ticks are kept by name, so a re-sort never loses one.
 */
export function PickCharactersModal({ pool: loaded, error = "", onSave, onClose, loadCounts, remembered }: {
  /** The glossary entries; undefined while they are read (the window is open at once, without a Save). */
  pool: InteractivePick["pool"] | undefined;
  error?: string;
  onSave: (names: string[]) => void;
  onClose: () => void;
  loadCounts?: () => Promise<InteractivePickFrequency>;
  /** The counts of an earlier opening: shown at once (no "Counting names…"), replaced if the engine's answer differs. */
  remembered?: InteractivePickFrequency;
}) {
  const pool = loaded ?? NO_POOL;
  // what you ticked or unticked yourself, over the list's own ticks (which may arrive after the window opened)
  const [changed, setChanged] = useState<Map<string, boolean>>(() => new Map());
  const ticked = useMemo(() => new Set(pool.filter((p) => changed.get(p.name) ?? p.ticked).map((p) => p.name)), [pool, changed]);
  const onTick = useCallback((name: string, on: boolean) => setChanged((c) => new Map(c).set(name, on)), []);
  const [query, setQuery] = useState("");
  const [kind, setKind] = useState("");
  const [gender, setGender] = useState("");
  const [sort, setSort] = useState<string>(PICK_SORT_TEXTS[0]);
  const [frequency, setFrequency] = useState<InteractivePickFrequency | null>(remembered ?? null);
  const [counting, setCounting] = useState(Boolean(loadCounts) && !remembered);
  useEffect(() => {
    if (!loadCounts) return;
    let live = true;
    loadCounts()
      .then((f) => live && setFrequency(f))
      .catch(() => undefined)   // a book that cannot be read: glossary order, no counts
      .finally(() => live && setCounting(false));
    return () => { live = false; };
  }, [loadCounts]);
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);
  // Most frequent: the engine's order (names it does not list keep glossary order after them)
  const ordered = useMemo(() => {
    if (sort !== PICK_SORT_TEXTS[0] || !frequency) return pool;
    const rank = new Map(frequency.order.map((n, i) => [n, i]));
    const at = (e: { p: PoolEntry; i: number }) => rank.get(e.p.main ?? e.p.name) ?? pool.length + e.i;
    return pool
      .map((p, i) => ({ p, i }))
      .sort((a, b) => at(a) - at(b) || a.i - b.i)   // the other names of an entry stay under it
      .map(({ p }) => p);
  }, [pool, sort, frequency]);
  const counts = new Map<string, number>();
  for (const p of pool) counts.set(p.kind, (counts.get(p.kind) ?? 0) + 1);
  const kindOptions = [
    { value: "", label: `All types (${pool.length})` },
    ...[...counts].map(([k, n]) => ({ value: k, label: `${k.charAt(0).toUpperCase()}${k.slice(1)} (${n})` })),
  ];
  const genderOptions = useMemo(() => pickGenderOptions(pool), [pool]);
  const q = query.trim().toLowerCase();
  // the search reads the name only, never the "(Female)" after it
  const matches = (p: PoolEntry) => (!kind || p.kind === kind) && (!gender || genderValue(p.gender) === gender)
    && (!q || p.name.toLowerCase().includes(q));
  // the names of one character are shown together when one of them matches
  const found = new Set(ordered.filter(matches).map((p) => p.main ?? p.name));
  const shown = ordered.filter((p) => found.has(p.main ?? p.name));
  const setShown = (on: boolean) =>
    setChanged((c) => {
      const n = new Map(c);
      for (const p of shown) n.set(p.main ?? p.name, on);
      return n;
    });
  return (
    <Modal onClose={onClose} label="Pick characters" maxWidth={620} maxHeight={680} fill
      className="rounded-[12px] border border-[var(--hairline-strong)] bg-popover p-5 shadow-[var(--shadow)]">
      <h3 className="text-[15px] font-semibold tracking-[-0.015em] text-fg">Pick characters</h3>
      <p className="mt-1.5 text-[12.5px] leading-relaxed text-muted">
        Tick the glossary entries that get a profile and a reference picture in this book{loaded ? ` (${pool.length} entries of every type)` : ""}.
      </p>
      <div className="relative mt-3">
        <Search size={13} className="pointer-events-none absolute top-1/2 left-2.5 -translate-y-1/2 text-muted" />
        <input aria-label="Search names" className={`${FIELD} pl-7`} placeholder="Search names…" value={query}
          onChange={(e) => setQuery(e.target.value)} />
      </div>
      <div className="mt-2 grid grid-cols-3 items-center gap-2">
        <SelectDropdown label="Entry type" value={kind} onChange={setKind} options={kindOptions} className="w-full min-w-0" />
        <SelectDropdown label="Gender" value={gender} onChange={setGender} options={genderOptions} className="w-full min-w-0" />
        <div className="min-w-0" title={PICK_SORT_TOOLTIP}>
          <SelectDropdown label="Sort" value={sort} onChange={setSort} className="w-full min-w-0"
            options={PICK_SORT_TEXTS.map((t) => ({ value: t, label: t }))} />
        </div>
      </div>
      {/* while the engine counts: a grey note under the sort dropdown (the list keeps glossary order) */}
      <div className="mt-1 flex h-5 items-center justify-end gap-1.5 text-[11.5px] text-muted">
        {counting && loaded && (
          <>
            <img src={HALGAKOS_ICON} alt="" aria-hidden="true" className="h-5 w-auto animate-[spin_2.4s_linear_infinite]" />
            <span data-testid="pick-counting">{PICK_COUNTING_TEXT}</span>
          </>
        )}
      </div>
      {loaded ? (
        <PickRows shown={shown} ticked={ticked} counts={frequency?.counts} showKind={!kind} onTick={onTick}
          empty={pool.length ? "No matches" : "No glossary entries: this book has no glossary in use."} />
      ) : (
        <div className="mt-2 flex min-h-0 flex-1 rounded-[8px] border border-hairline p-2" data-testid="pick-loading">
          {error ? <p className="text-[12.5px] text-danger">{error}</p> : <HalgakosLoading text="Loading characters…" />}
        </div>
      )}
      <p className="mt-2 text-[11.5px] leading-relaxed text-muted">
        Characters added with + Add character… are always included. Unticking a character keeps the profile and pictures it already has.
      </p>
      <div className="mt-3 flex items-center gap-2">
        <button type="button" className={BTN} onClick={() => setShown(true)}>Select all</button>
        <button type="button" className={BTN} onClick={() => setShown(false)}>Select none</button>
        <div className="flex-1" />
        <button type="button" className={BTN} onClick={onClose}>Cancel</button>
        <button type="button" className="rounded-[7px] bg-accent px-3.5 py-1.5 text-[12.5px] font-semibold text-white hover:opacity-95 disabled:opacity-40"
          disabled={!loaded} title={loaded ? undefined : "The list is still loading"}
          onClick={() => onSave(pool.filter((p) => !p.main && ticked.has(p.name)).map((p) => p.name))}>
          💾 Save
        </button>
      </div>
    </Modal>
  );
}

const CHEVRON_TIPS = { folded: "Show the profile, the pictures and the other buttons", open: "Fold this character" };
/** A card's profile box is saved this long after the typing stops (PySide6 PROFILE_AUTOSAVE_MS). */
export const PROFILE_AUTOSAVE_MS = 800;
/** The profile box tooltip (PySide6 PROFILE_BOX_TOOLTIP, without the Qt-only undo note). */
const PROFILE_BOX_TIP =
  "Saved as your own a moment after you stop typing (the model will not overwrite it unless you regenerate it).";
/** The "Not a visible thing" mark, its button and its tooltip (the engine sends them; PySide6 core.NOT_VISIBLE_*). */
export const NOT_VISIBLE_LABEL = "Not a visible thing";
export const NOT_VISIBLE_CLEAR_LABEL = "Ask again";
export const NOT_VISIBLE_TOOLTIP =
  "The profile reply said this is not something that can be seen, so Auto Expand Profiles makes no sheet for it " +
  "and its glossary line stays text. Ask again clears the mark.";
/** The tooltip of a card's profile type (PySide6 CharacterCard.kind). */
export const PROFILE_TYPE_TOOLTIP =
  "The profile's type: Character (an entry type with the gender field), Object (a thing that can be drawn) or " +
  `Other (it cannot be drawn: "${NOT_VISIBLE_LABEL}")`;
/** The card's Priority slider tooltip (PySide6 PRIORITY_TOOLTIP, verbatim). */
export const PRIORITY_TOOLTIP =
  "Priority 0-5 (this book): the planner lists higher-priority characters first and is asked to " +
  "show those above 0 in more pictures; Auto keeps them first when its limit cuts the mentioned " +
  "characters.";
/** The most a Priority slider goes to (PySide6 core.MAX_PRIORITY). */
const MAX_PRIORITY = 5;

/** The card's profile line (PySide6 core.profile_state_text, or "profile: unsaved changes"). */
export function profileStateText(c: InteractiveCharacter, draft?: string): string {
  if (draft !== undefined && draft !== c.profile) return "profile: unsaved changes";
  const base = c.profile_source ? `Profile: ${c.profile_source}${c.profile_updated ? ` · ${c.profile_updated}` : ""}` : "No profile yet";
  return `${base}${c.appearance_unspecified ? NO_APPEARANCE_NOTE : ""}`;
}

/** What a card's Generate buttons do (the engine's CardStep). */
export type GenerateStep = "profile" | "art" | "both" | "additional";

const foldName = (name: string) => name.replace(/\s+/g, " ").trim().toLowerCase();

/** `selected` names that are still in `order` (the cards' order), in that order, each once (PySide6 core.selection_in_order). */
export function selectionInOrder(order: string[], selected: Iterable<string>): string[] {
  const wanted = new Set([...selected].map(foldName));
  const seen = new Set<string>();
  const out: string[] = [];
  for (const name of order) {
    const key = foldName(name);
    if (wanted.has(key) && !seen.has(key)) {
      seen.add(key);
      out.push(name);
    }
  }
  return out;
}

/** The names from `anchor` to `target` in `order`, both included, either direction: a Shift click (PySide6 core.range_selection). */
export function rangeSelection(order: string[], anchor: string, target: string): string[] {
  if (!order.includes(target)) return [];
  if (!order.includes(anchor)) return [target];
  const [low, high] = [order.indexOf(anchor), order.indexOf(target)].sort((a, b) => a - b);
  return order.slice(low, high + 1);
}

/** The `names` whose profile is your own text (a Generate profile replaces it only after you agree). */
export function editedProfileNames(characters: InteractiveCharacter[], names: string[]): string[] {
  return names.filter((n) => {
    const c = characters.find((x) => x.name === n);
    return !!c && !!c.profile.trim() && c.profile_source === "edited";
  });
}

/** A card button's label while `count` entries are selected (1 or less: its own label; PySide6 core.batch_button_text). */
export function batchButtonText(base: string, count: number): string {
  return count <= 1 ? base : `${base} (${count})`;
}

/** The question before a card's Generate profile replaces your own text (PySide6 generate). */
export function regenerateProfileQuestion(name: string): string {
  return `${name}'s profile is your own text. Replace it with a new one?`;
}

/** A card's Generate buttons' tooltips (PySide6 CharacterCard._art_tip / _show_button_labels). */
function generateTips(drawn: boolean, count: number): { profile: string; art: string } {
  if (count > 1) {
    return {
      profile: `Write the profile of the ${count} selected entries, in parallel with batch mode (one request each)`,
      art: `Draw the reference sheets of the ${count} selected entries, in parallel with batch mode (one request each)`,
    };
  }
  return {
    profile: "",
    art: drawn
      ? "Draw the reference sheets again (one per outfit and accessory variant, up to Reference sheets per character); the pictures Glossarion drew before are replaced, yours stay"
      : "Draw the reference sheets from the profile (one per outfit and accessory variant, up to Reference sheets per character)",
  };
}

/** The card button that draws the planned sheets not drawn yet, else one more (PySide6 ADDITIONAL_ART_LABEL). */
export const ADDITIONAL_ART_LABEL = "Add additional art";
/** The card's status line while its job runs (PySide6's card status). */
export const CARD_WORKING_TEXT = "working…";
/** How often a card's job is checked while it runs. */
export const JOB_POLL_MS = 1000;
/** The Art style reference choice Expand Art style reference makes. */
const STYLE_EXPANDED = "expanded";
/** The most Reference sheets per character (PySide6 / Rust MAX_REFERENCE_SHEETS). */
const MAX_REFERENCE_SHEETS = 12;

/** Reference sheets per character as the setting shows it now (1..12, default 4). */
export function referenceSheetsSetting(value: unknown): number {
  const n = typeof value === "number" ? value : typeof value === "string" ? parseInt(value, 10) : NaN;
  return Number.isFinite(n) ? Math.min(MAX_REFERENCE_SHEETS, Math.max(1, Math.round(n))) : 4;
}

/** The planned sheets of `c` not drawn yet with Reference sheets per character `cap` (core.planned_additions). */
export function additionalArtCount(c: InteractiveCharacter, cap: number): number {
  return c.additional_sheets?.[cap - 1] ?? 0;
}

/** The Add additional art tooltip (PySide6 core.additional_art_tooltip, verbatim). */
export function additionalArtTooltip(count: number): string {
  if (count > 0) {
    return `Draw the ${count} more reference ${count === 1 ? "sheet" : "sheets"} this profile plans (outfits and accessories), from the first sheet.`;
  }
  return "Draw one more reference sheet of this character and add it; the pictures on the card stay.";
}

/** A card's own job: Add additional art (`stopping` once Stop was pressed). */
export interface CardJob {
  name: string;
  /** Every card of a batch job (Generate profile / art of the selected cards); absent for a one-card job. */
  names?: string[];
  id: string;
  stopping: boolean;
  /** 🔄 Regenerate / 🛠 Fix of chapter pictures: each file with its stamp from before (no card works). */
  pictures?: Record<string, string>;
  /** The pictures' job is a Fix (else a Regenerate). */
  fix?: boolean;
  /** ✨ Expand Art style reference / 📋 Create Reference sheet: its job kind (no card works). */
  style?: string;
  /** 📋 Create reference sheet… of the card's own pictures. */
  sheet?: boolean;
}

/** The job kinds that redraw chosen chapter pictures. */
const PICTURE_JOB_KINDS = ["interactive_images_fix_image", "interactive_images_regenerate_image", "interactive_images_fix_images", "interactive_images_regenerate_images"];

/** What a job step changes on a card (its art; for profiles alone, the profile): differs from before = this card got it. */
const cardMark = (c: InteractiveCharacter, step?: GenerateStep) =>
  (step === "profile" ? `${c.profile_updated}|${c.profile}` : `${c.version_count ?? 1}|${c.version_text ?? ""}`);

/** The last references of each book: a page opened again shows them at once while they are read anew. */
const refsSeen = new WeakMap<Api, Map<string, InteractiveReferences>>();

/** `next` with every character (and the big lists) that did not change kept as the same object, so only changed cards draw again. */
export function shareRefs(old: InteractiveReferences | null, next: InteractiveReferences): InteractiveReferences {
  if (!old) return next;
  const same = <T,>(a: T, b: T): T => (JSON.stringify(a) === JSON.stringify(b) ? a : b);
  const known = new Map(old.characters.map((c) => [c.name, c]));
  return {
    ...next,
    replace_art: same(old.replace_art, next.replace_art),
    pick: same(old.pick, next.pick),
    characters: next.characters.map((c) => { const k = known.get(c.name); return k ? same(k, c) : c; }),
  };
}

/** How many cards are built at a time, so a book with hundreds of them never blocks the window. */
const CARD_SLICE = 10;
/** The selection bar's jobs over every ticked character (PySide6's bar). */
const BATCH_BUTTONS: Array<{ step: GenerateStep; label: string; tip: string }> = [
  { step: "profile", label: "Regenerate profiles", tip: "Write the profile of every selected character again" },
  { step: "art", label: "Regenerate art", tip: "Draw the reference art of every selected character again (the art they have stays available as a version)" },
  { step: "both", label: "Regenerate both", tip: "Write the profiles, then draw the art from them" },
];

/** The folded card's one picture, in a 16:9 box a reference sheet fills (a portrait shows whole inside it); the webview loads and decodes it off the page's thread. */
function CardPicture({ src, count }: { src: string; count: number }) {
  // a new picture remounts this (key = src), so the state starts over without an effect racing onLoad
  const [state, setState] = useState<"loading" | "shown" | "missing">("loading");
  const box = "box-content flex aspect-video h-16 shrink-0 items-center justify-center overflow-hidden rounded-[6px] text-[10.5px] text-muted";
  if (!src) {
    return <div className={`${box} border border-dashed border-hairline`} title="Add your own image, or let a run draw one">No art</div>;
  }
  return (
    <div className={`${box} relative border border-hairline`} title={`${count} picture${count === 1 ? "" : "s"}: unfold the card to see them all`}>
      {state !== "shown" && <span className="absolute">{state === "missing" ? "missing" : "…"}</span>}
      {state !== "missing" && (
        <img src={src} alt="" loading="lazy" decoding="async" className={`h-full w-full object-contain ${state === "shown" ? "" : "opacity-0"}`}
          onLoad={() => setState("shown")} onError={() => setState("missing")} />
      )}
    </div>
  );
}

interface CardProps {
  c: InteractiveCharacter;
  open: boolean;
  draft: string | undefined;
  bookRef: string;
  onToggle: (name: string) => void;
  /** `text` undefined drops the draft; with `ifText`, only while the draft is still that text. */
  onDraft: (name: string, text: string | undefined, ifText?: string) => void;
  /** One references edit; true once stored (an error shows above the cards). */
  edit: (body: Parameters<Api["editInteractiveReferences"]>[0]) => Promise<boolean>;
  addPicture: (name: string, path: string) => Promise<void>;
  pic: (rel: string, version?: string, thumb?: number) => string;
  /** A card picture: opened in the viewer, its menu (right-click), or Delete… (asks first). */
  onPicture: (name: string, rel: string, how: "open" | "menu" | "delete", at?: { x: number; y: number }) => void;
  /** The strip's dragged order. */
  onReorder: (name: string, rels: string[]) => void;
  /** ◀ Previous / Next ▶, and View versions (the gallery on this character's versions). */
  onArt: (name: string, step: "previous" | "next" | "view") => void;
  /** Replace art's choices and their state (the server's), and a choice picked from the card's menu. */
  replaceArt: InteractiveReplaceArt | undefined;
  onReplaceArt: (name: string, source: "own" | "book" | "generated", typedPath: string) => unknown;
  /** Reference sheets per character as shown now. */
  sheets: number;
  /** This card's job ("working…" and Stop), or undefined. */
  job: CardJob | undefined;
  /** A job runs (this card's or any other): the job buttons are off. */
  busy: boolean;
  /** The card's status line ('' = none). */
  status: string;
  onAdditionalArt: (name: string) => void;
  onStop: () => void;
  /** This card is ticked for a batch action; `selectedCount`: how many are ticked (0 when none or this one is not). */
  selected: boolean;
  selectedCount: number;
  /** A Ctrl / Meta click or the checkbox ticks the card; a Shift click ticks the range from the last one. */
  onSelect: (name: string, how: "toggle" | "range") => void;
  /** Generate profile / Generate art: this card, or every selected card when it is one of them (`versions` above 1:
   * Regenerate art ▾ draws that many versions). */
  onGenerate: (name: string, step: GenerateStep, versions?: number) => void;
  /** The words of the "Not a visible thing" mark, its Ask again button and its tooltip. */
  notVisibleLabel: string;
  notVisibleClear: string;
  notVisibleTip: string;
}

/**
 * One character (PySide6 CharacterCard): a folded row with the first picture, the name, the glossary gender and
 * text, the profile state, the Priority slider and the Narrator box. A click on the row unfolds it: every picture,
 * the profile (saved by itself a moment after the typing stops), Add own image, Replace art and 🗑 Delete.
 * The unfolded part is only built while it is open.
 */
const CharacterCard = memo(function CharacterCard({ c, open, draft, bookRef, onToggle, onDraft, edit, addPicture, pic, onPicture,
  onReorder, onArt, replaceArt, onReplaceArt, sheets, job, busy, status, onAdditionalArt, onStop, selected, selectedCount, onSelect,
  onGenerate, notVisibleLabel, notVisibleClear, notVisibleTip }: CardProps) {
  // Add additional art: shown with a picture; it draws the planned sheets not drawn yet, else one more
  const hasProfile = !!c.profile.trim();
  const extra = additionalArtCount(c, sheets);
  // every picture in the card's order; with more than one drawn picture each tooltip names its reference sheet
  const pictures = cardPictures(c);
  const drawnCount = pictures.filter((p) => p.drawn).length;
  const priority = c.priority ?? 0;
  const thumbSrc = c.thumb ? pic(c.thumb, c.thumb_version ?? "", CARD_THUMB) : "";
  const toggle = (e: React.MouseEvent) => {
    if ((e.target as HTMLElement).closest("button, input, label, a, textarea")) return;
    // Ctrl / Meta click ticks the card, Shift click ticks the range; a plain click folds it
    if (e.ctrlKey || e.metaKey) onSelect(c.name, "toggle");
    else if (e.shiftKey) onSelect(c.name, "range");
    else onToggle(c.name);
  };
  const count = selected ? selectedCount : 0;
  const tips = generateTips(c.has_drawn_art || c.drawn_images.length > 0, count);
  const hasArt = c.has_drawn_art || c.drawn_images.length > 0;
  // the art versions: shown once there is art or more than one version
  const versionIndex = c.version_index ?? 0;
  const versionCount = c.version_count ?? 1;
  const showVersions = !!c.version_text || versionCount > 1;
  return (
    <div className={`rounded-[8px] border px-2.5 py-2 ${selected ? "border-accent bg-card-hover" : "border-hairline"}`}>
      <div className="flex cursor-pointer items-start gap-2" onClick={toggle} data-testid={`card-row-${c.name}`}
        onMouseDown={(e) => { if (e.shiftKey) e.preventDefault(); }}>
        <input type="checkbox" className="mt-1 accent-[var(--accent)]" aria-label={`Select ${c.name}`} checked={selected}
          title="Select this character for Regenerate profiles / Regenerate art above the cards (Ctrl click a card ticks it, Shift click a range)"
          data-testid={`select-${c.name}`} onChange={() => undefined}
          onClick={(e) => onSelect(c.name, e.shiftKey ? "range" : "toggle")} />
        <button type="button" className="mt-0.5 w-4 shrink-0 text-[12px] text-muted hover:text-fg" aria-expanded={open}
          aria-label={`${open ? "Fold" : "Unfold"} ${c.name}`} title={open ? CHEVRON_TIPS.open : CHEVRON_TIPS.folded}
          onClick={() => onToggle(c.name)}>
          {open ? "▾" : "▸"}
        </button>
        <CardPicture key={thumbSrc} src={thumbSrc} count={pictures.length} />
        <div className="min-w-0 flex-1">
          <div className="flex flex-wrap items-center gap-x-2 gap-y-0.5">
            <span className="text-[13px] font-semibold text-fg">{c.name}</span>
            {c.gender && <span className="text-[12px] text-muted" data-testid={`gender-${c.name}`}>{c.gender}</span>}
            <span className="flex-1" />
            <span className="text-[11.5px] text-muted" data-testid={`profile-state-${c.name}`}>{profileStateText(c, draft)}</span>
            {(c.profile_type === "Character" || c.profile_type === "Object") && !c.not_visible && (
              <span className="text-[11.5px] text-muted" data-testid={`profile-type-${c.name}`}
                title={PROFILE_TYPE_TOOLTIP}>
                {c.profile_type}
              </span>
            )}
            {c.not_visible && (
              <>
                <span className="rounded-[6px] border border-hairline px-1.5 py-0.5 text-[11.5px] text-accent"
                  title={c.not_visible_comment ? `${notVisibleTip}\n\n${c.not_visible_comment}` : notVisibleTip}
                  data-testid={`not-visible-${c.name}`}>
                  {notVisibleLabel}
                </span>
                {c.not_visible_comment && (
                  <span className="max-w-[260px] truncate text-[11.5px] text-muted" title={c.not_visible_comment}
                    data-testid={`not-visible-comment-${c.name}`}>
                    {c.not_visible_comment}
                  </span>
                )}
                <button type="button" className={BTN} disabled={busy} data-testid={`ask-again-${c.name}`}
                  title={`Clear the "${notVisibleLabel}" mark: the next Auto Expand Profiles or Generate profile asks the text model about this entry again`}
                  onClick={() => void edit({ folder: bookRef, action: "clear_not_visible", name: c.name })}>
                  {notVisibleClear}
                </button>
              </>
            )}
            <label className="flex items-center gap-1.5 text-[11.5px] text-muted" title={PRIORITY_TOOLTIP}>
              Priority
              <input type="range" min={0} max={MAX_PRIORITY} step={1} className="w-[72px] accent-[var(--accent)]"
                aria-label={`Priority of ${c.name}`} value={priority}
                onChange={(e) => void edit({ folder: bookRef, action: "set_priority", name: c.name, value: Number(e.target.value) })} />
              <span className="w-2.5 text-fg" data-testid={`priority-${c.name}`}>{priority}</span>
            </label>
            <label className="flex cursor-pointer items-center gap-1.5 text-[12px] text-fg" title={NARRATOR_TIP}>
              <input type="checkbox" className="accent-[var(--accent)]" aria-label={`Narrator of ${c.name}`} checked={!!c.narrator}
                onChange={(e) => void edit(e.target.checked
                  ? { folder: bookRef, action: "set_narrator", name: c.name }
                  : { folder: bookRef, action: "set_narrator" })} />
              Narrator (&quot;I&quot;)
            </label>
          </div>
          <div className="mt-1.5 flex flex-wrap items-center gap-x-3 gap-y-1">
            <div className="flex flex-wrap items-center gap-1" data-testid={`card-art-row-${c.name}`}>
              <button type="button" className={ACCENT_BTN} disabled={busy} title={tips.profile}
                data-testid={`generate-profile-${c.name}`} onClick={() => onGenerate(c.name, "profile")}>
                {batchButtonText(hasProfile ? "Regenerate profile" : "Generate profile", count)}
              </button>
              {hasArt ? (
                <RegenerateArtSplit name={c.name} label={batchButtonText("Regenerate art", count)} title={tips.art} disabled={busy}
                  onGenerate={(versions) => onGenerate(c.name, "art", versions)} />
              ) : (
                <button type="button" className={ACCENT_BTN}
                  disabled={busy} title={tips.art} data-testid={`generate-art-${c.name}`} onClick={() => onGenerate(c.name, "art")}>
                  {batchButtonText("Generate art", count)}
                </button>
              )}
              {pictures.length > 0 && (
                <button type="button" className={ACCENT_BTN}
                  disabled={busy} title={additionalArtTooltip(extra)}
                  data-testid={`additional-art-${c.name}`} onClick={() => onAdditionalArt(c.name)}>
                  {batchButtonText(ADDITIONAL_ART_LABEL, count)}
                </button>
              )}
              {job && (
                <button type="button" className={CARD_BTN} disabled={job.stopping} title="Stop this character's job"
                  data-testid={`stop-${c.name}`} onClick={onStop}>
                  Stop
                </button>
              )}
            </div>
            {showVersions && (
              <div className="flex items-center gap-1 whitespace-nowrap" data-testid={`card-version-row-${c.name}`}>
                <button type="button" className={`${CARD_BTN} [font-variant-emoji:text]`} disabled={versionIndex <= 0 || busy}
                  title={c.previous_version_tip || "This is the first version"}
                  data-testid={`previous-version-${c.name}`} onClick={() => onArt(c.name, "previous")}>
                  {PREVIOUS_VERSION_LABEL}
                </button>
                <span className="px-0.5 text-[11.5px] text-muted tabular-nums" data-testid={`version-${c.name}`}
                  title="The art version shown on the card, of all the versions kept">
                  {c.version_text || `v${versionIndex + 1} / ${versionCount}`}
                </span>
                <button type="button" className={`${CARD_BTN} [font-variant-emoji:text]`} disabled={versionIndex >= versionCount - 1 || busy}
                  title={c.next_version_tip || "This is the last version"}
                  data-testid={`next-version-${c.name}`} onClick={() => onArt(c.name, "next")}>
                  {NEXT_VERSION_LABEL}
                </button>
                <button type="button" className={CARD_BTN} title={VIEW_VERSIONS_TIP} data-testid={`view-versions-${c.name}`}
                  onClick={() => onArt(c.name, "view")}>
                  {VIEW_VERSIONS_LABEL}
                </button>
              </div>
            )}
          </div>
          {status && <div className="text-[11.5px] text-accent" data-testid={`card-status-${c.name}`}>{status}</div>}
          <CardEntry name={c.name} text={c.entry ?? ""} />
        </div>
      </div>
      {open && <CardDetails c={c} draft={draft} bookRef={bookRef} pictures={pictures} drawnCount={drawnCount} onDraft={onDraft} edit={edit}
        addPicture={addPicture} pic={pic} onPicture={onPicture} onReorder={onReorder} replaceArt={replaceArt} onReplaceArt={onReplaceArt}
        busy={busy} />}
    </div>
  );
});

/**
 * The unfolded part of a card: every picture, the profile box, Add own image and 🗑 Delete. The profile saves
 * itself PROFILE_AUTOSAVE_MS after the typing stops (and at once when the card folds); the head shows
 * "profile: unsaved changes" only while a save is pending.
 */
function CardDetails({ c, draft, bookRef, pictures, drawnCount, onDraft, edit, addPicture, pic, onPicture, onReorder, replaceArt,
  onReplaceArt, busy }: Omit<CardProps,
  "open" | "onToggle" | "sheets" | "job" | "status" | "onAdditionalArt" | "onStop" | "onArt" | "selected" | "selectedCount"
  | "onSelect" | "onGenerate" | "notVisibleLabel" | "notVisibleClear" | "notVisibleTip"> & {
  pictures: InteractivePicture[];
  drawnCount: number;
}) {
  const [path, setPath] = useState("");
  // the picture being dragged within the strip
  const [dragging, setDragging] = useState<string | null>(null);
  const [confirmRemove, setConfirmRemove] = useState(false);
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);
  // the latest text and the save, for the timer and the fold (unmount) flush
  const latest = useRef({ draft, name: c.name, bookRef, edit, onDraft });
  latest.current = { draft, name: c.name, bookRef, edit, onDraft };
  const flush = useCallback(() => {
    if (timer.current === null) return;
    clearTimeout(timer.current);
    timer.current = null;
    const { draft: text, name, bookRef: folder, edit: save, onDraft: drop } = latest.current;
    if (text === undefined) return;
    // the draft goes once this text is stored, unless the user typed on meanwhile
    void save({ folder, action: "set_profile", name, text }).then((ok) => { if (ok) drop(name, undefined, text); });
  }, []);
  useEffect(() => flush, [flush]);
  const text = draft ?? c.profile;
  const type = (value: string) => {
    if (timer.current !== null) clearTimeout(timer.current);
    timer.current = null;
    if (value === c.profile) {
      onDraft(c.name, undefined); // back to the stored text: nothing to save
      return;
    }
    onDraft(c.name, value);
    timer.current = setTimeout(flush, PROFILE_AUTOSAVE_MS);
  };
  const remove = () => {
    setConfirmRemove(false);
    if (timer.current !== null) clearTimeout(timer.current); // the profile being typed goes too
    timer.current = null;
    onDraft(c.name, undefined);
    void edit({ folder: bookRef, action: "remove_character", name: c.name });
  };
  return (
    <div className="mt-2 space-y-2 pl-6">
      <div className="flex flex-wrap items-center gap-2">
        {pictures.length === 0 && (
          <div className="flex h-24 w-20 items-center justify-center rounded-[7px] border border-dashed border-hairline text-center text-[11px] text-muted">
            No art yet
          </div>
        )}
        {pictures.map((p) => (
          <Thumb key={p.rel} src={pic(p.rel, p.stamp, STRIP_THUMB)} label={pictureTooltip(p, drawnCount)} onClick={() => onPicture(c.name, p.rel, "open")}
            removeLabel={`Delete ${p.rel}…`}
            onRemove={() => onPicture(c.name, p.rel, "delete")}
            drag={{
              dragging: dragging === p.rel,
              onDragStart: () => setDragging(p.rel),
              onDragEnd: () => setDragging(null),
              onDrop: () => {
                const from = dragging;
                setDragging(null);
                if (!from || from === p.rel) return;
                onReorder(c.name, movedOrder(pictures.map((x) => x.rel), from, p.rel));
              },
              onContextMenu: (e) => { e.preventDefault(); onPicture(c.name, p.rel, "menu", { x: e.clientX, y: e.clientY }); },
            }} />
        ))}
      </div>
      {pictures.length > 1 && (
        <div className="text-[11px] text-muted">Drag the pictures to reorder them (Sheets sent per character takes the first ones); right-click a picture for its menu.</div>
      )}
      <textarea aria-label={`Profile of ${c.name}`} className={`${FIELD} min-h-[64px]`} value={text} title={PROFILE_BOX_TIP}
        placeholder="No profile yet: a run writes one from the translated chapters, or type your own"
        onChange={(e) => type(e.target.value)} />
      <div className="flex items-center gap-2">
        <input aria-label={`Picture path ${c.name}`} className={`${FIELD} flex-1`} placeholder={isTauri() ? "Browse… or paste a file path" : "Paste a file path"}
          value={path} onChange={(e) => setPath(e.target.value)} />
        <ReplaceArtSplit name={c.name} replace={replaceArt} disabled={busy}
          onChoose={(source) => { const p = path; if (source === "own") setPath(""); onReplaceArt(c.name, source, p); }} />
        <button type="button" className={BTN} onClick={() => { const p = path; setPath(""); void addPicture(c.name, p); }}>
          <ImagePlus size={12} /> Add own image…
        </button>
        <button type="button" className={`${BTN} whitespace-nowrap text-danger`} aria-label={`Delete ${c.name}`} title={DELETE_CHARACTER_TIP}
          onClick={() => setConfirmRemove(true)}>
          {DELETE_CHARACTER_LABEL}
        </button>
      </div>
      <ConfirmModal open={confirmRemove} title="Remove character" danger confirmLabel="Remove"
        message={`Remove ${c.name}'s reference images and profile from this book?`}
        onConfirm={remove} onCancel={() => setConfirmRemove(false)} />
    </div>
  );
}

/** The Which Characters settings rows (rendered by the settings page) for the settings column. */
export interface WhichCharacters {
  title: string;
  rows: React.ReactNode;
}

/** The box that scrolls `el`: itself or the nearest ancestor whose content overflows a scrolling overflow-y. */
function scrollBox(el: HTMLElement): HTMLElement | null {
  for (let p: HTMLElement | null = el; p; p = p.parentElement) {
    const o = getComputedStyle(p).overflowY;
    if ((o === "auto" || o === "scroll") && p.scrollHeight > p.clientHeight) return p;
  }
  return null;
}

/**
 * Keeps the visible card where it is while cards change height (PySide6 ReferencesEditor's scroll anchor): the card
 * under the pointer, else the first card whose top is in view, keeps its top on screen when a status line, a
 * picture or a refreshed list changes the heights above it. The browser's own scroll anchoring is off for the list
 * (WebKit has none, so every platform behaves the same). A new `search` starts at the top instead. Returns `goTo`: scroll
 * the card of a name into the middle (false: it is not in the list).
 */
function useCardScrollAnchor(list: React.RefObject<HTMLDivElement | null>, shown: boolean, search: string) {
  const anchor = useRef<{ name: string; top: number } | null>(null);
  const pointer = useRef<{ x: number; y: number } | null>(null);
  const cards = useCallback(() => Array.from(list.current?.querySelectorAll<HTMLElement>(":scope > [data-card]:not([hidden])") ?? []), [list]);
  const pick = useCallback(() => {
    const el = list.current;
    if (!el) return;
    const box = scrollBox(el);
    const view = box ? box.getBoundingClientRect() : { top: 0, bottom: window.innerHeight };
    const all = cards();
    const p = pointer.current;
    let chosen = p ? all.find((c) => {
      const r = c.getBoundingClientRect();
      return r.top <= p.y && p.y < r.bottom && r.left <= p.x && p.x < r.right;
    }) : undefined;
    chosen ??= all.find((c) => {
      const top = c.getBoundingClientRect().top;
      return top >= view.top && top < view.bottom;
    });
    anchor.current = chosen ? { name: chosen.dataset.card ?? "", top: chosen.getBoundingClientRect().top } : null;
  }, [list, cards]);
  const restore = useCallback(() => {
    const el = list.current;
    const a = anchor.current;
    if (el && a) {
      const card = cards().find((c) => c.dataset.card === a.name);
      const shift = card ? card.getBoundingClientRect().top - a.top : 0;
      const box = shift ? scrollBox(el) : null;
      if (box) box.scrollTop += shift;
    }
    pick();
  }, [list, cards, pick]);
  // after every render of the list (statuses, a refreshed list, an unfolded card)
  const searched = useRef(search);
  useLayoutEffect(() => {
    if (searched.current === search) {
      restore();
      return;
    }
    searched.current = search;
    if (list.current) list.current.scrollTop = 0;
    pick();
  });
  useEffect(() => {
    const el = list.current;
    if (!el) return;
    const onScroll = () => pick();
    const onMove = (e: MouseEvent) => {
      pointer.current = { x: e.clientX, y: e.clientY };
      // the pointer went onto another card: that card is the anchor now
      const over = (e.target as HTMLElement | null)?.closest?.<HTMLElement>("[data-card]");
      if (over && over.parentElement === el && over.dataset.card !== anchor.current?.name) pick();
    };
    const onLeave = () => { pointer.current = null; };
    // scroll does not bubble: listen in the capture phase for the list's own box and the page around it
    document.addEventListener("scroll", onScroll, true);
    el.addEventListener("mousemove", onMove);
    el.addEventListener("mouseleave", onLeave);
    // a card's own change (a picture loading, Read more) does not render the list: watch the card sizes too
    const observer = typeof ResizeObserver === "undefined" ? null : new ResizeObserver(() => restore());
    // (the cards a search hides too: they may show again without a change of the list)
    const watch = () => { observer?.disconnect(); for (const c of el.querySelectorAll(":scope > [data-card]")) observer?.observe(c); };
    watch();
    const mutations = typeof MutationObserver === "undefined" ? null : new MutationObserver(watch);
    mutations?.observe(el, { childList: true });
    return () => {
      document.removeEventListener("scroll", onScroll, true);
      el.removeEventListener("mousemove", onMove);
      el.removeEventListener("mouseleave", onLeave);
      observer?.disconnect();
      mutations?.disconnect();
    };
  }, [list, cards, pick, restore, shown]);
  return useCallback((name: string) => {
    const card = cards().find((c) => c.dataset.card === name);
    if (!card || !list.current) return false;
    const box = scrollBox(list.current);
    if (box) {
      const [view, at] = [box.getBoundingClientRect(), card.getBoundingClientRect()];
      box.scrollTop += at.top - view.top - Math.max(0, (view.height - at.height) / 2);
    }
    // the end of the cards' own box may be below the window's edge
    card.scrollIntoView?.({ block: "nearest" });
    pick();
    return true;
  }, [list, cards, pick]);
}

/** Character references of the active book: profiles, the user's own pictures, drawn sheets, the book's art-style picture. */
export function InteractiveReferencesEditor({ api, bookRef, whichCharacters }: {
  api: Api; bookRef: string; whichCharacters?: WhichCharacters;
}) {
  const { config, setValue } = useSettings();
  const [refs, setRefs] = useState<InteractiveReferences | null>(() => refsSeen.get(api)?.get(bookRef) ?? null);
  // the list was read since the page opened (Pick characters is not saved from a remembered one)
  const [fresh, setFresh] = useState(false);
  const takeRefs = useCallback((next: InteractiveReferences) => {
    const books = refsSeen.get(api) ?? new Map<string, InteractiveReferences>();
    refsSeen.set(api, books.set(bookRef, next));
    setRefs((old) => shareRefs(old, next));
    setFresh(true);
  }, [api, bookRef]);
  // a list read while an edit is stored may be from before it: it is dropped and read again after the edit
  const edits = useRef({ count: 0, running: 0, missed: false });
  // (each finished card reads the list: an answer that comes after a newer one is dropped)
  const reads = useRef({ asked: 0, shown: 0 });
  const readRefs = useCallback(() => {
    const at = edits.current.count;
    const turn = ++reads.current.asked;
    api.interactiveReferences(bookRef).then((next) => {
      if (turn < reads.current.shown) return;
      reads.current.shown = turn;
      if (edits.current.running) edits.current.missed = true;
      else if (edits.current.count !== at) readRefs();
      else takeRefs(next);
    }).catch((e) => setError(e instanceof Error ? e.message : String(e)));
  }, [api, bookRef, takeRefs]);
  // the cards built so far, by name (a slice at a time)
  const [built, setBuilt] = useState<ReadonlySet<string>>(() => new Set());
  // the character search hides the other cards; `goTo`: the card to scroll to once it is built
  const [query, setQuery] = useState("");
  const search = query.trim();
  const [goTo, setGoTo] = useState("");
  const [adding, setAdding] = useState(false);
  const [error, setError] = useState("");
  const [drafts, setDrafts] = useState<Record<string, string>>({});
  const [pathInput, setPathInput] = useState<Record<string, string>>({});
  const [picking, setPicking] = useState(false);
  // Pick characters' mention counts (counted by the engine once per book and glossary, then cached there too)
  const loadPickCounts = useCallback(async () => {
    const found = await api.interactivePickFrequency(bookRef);
    pickCountsSeen.set(bookRef, found);
    return found;
  }, [api, bookRef]);
  // the unfolded cards, by name (another book is another editor: `key`)
  const [expanded, setExpanded] = useState<Set<string>>(() => new Set());
  // the picture viewer (a card's pictures, or the gallery's shown list), the card picture menu, Rename…, Delete…
  const [viewer, setViewer] = useState<ViewerState | null>(null);
  const [menu, setMenu] = useState<{ name: string; rel: string; x: number; y: number } | null>(null);
  const [renaming, setRenaming] = useState<{ name: string; pic: InteractivePicture } | null>(null);
  const [deleting, setDeleting] = useState<Array<{ name: string; rel: string; label: string }> | null>(null);
  // the gallery viewer's chapter picture: 🛠 Fix this image…'s window, 🗑 Delete's question
  // (one picture, or the gallery's ticked ones)
  const [fixing, setFixing] = useState<InteractiveGalleryItem[] | null>(null);
  const [deletingImages, setDeletingImages] = useState<InteractiveGalleryItem[] | null>(null);
  const [galleryOpen, setGalleryOpen] = useState(false);
  // View versions: the gallery on one character's art versions ('' = the whole gallery)
  const [versionsOf, setVersionsOf] = useState("");
  // Replace art's shared picker (From the book's images… / From generated images…)
  const [replacing, setReplacing] = useState<{ name: string; source: "book" | "generated" } | null>(null);
  // 📋 Create reference sheet…: each picture is cropped or kept whole, one after another, then all are sent
  const [sheeting, setSheeting] = useState<{ name: string; rels: string[]; boxes: Array<CropBox | null> } | null>(null);
  // Art style reference › Generated image: the same picker, one picture
  const [choosingStyle, setChoosingStyle] = useState(false);
  // the cards ticked for a batch Generate (Ctrl / Shift click, or the checkbox), and the last one ticked (a Shift click's start)
  const [selected, setSelected] = useState<Set<string>>(() => new Set());
  const selectedRef = useRef(selected);
  selectedRef.current = selected;
  const anchor = useRef("");
  // the shown cards for a Shift click's range
  const shownRef = useRef<ReadonlySet<string>>(new Set());
  // the one question before paid work (Yes / No)
  const [question, setQuestion] = useState<Question | null>(null);
  // Expand Art style reference / Create Reference sheet: why it was not done, or where the sheet is ('' = nothing to say)
  const [styleNote, setStyleNote] = useState("");
  // the note is about a new picture: it links to the gallery
  const [styleDrawn, setStyleDrawn] = useState(false);
  // the Expanded references: the pictures, their gallery and what its last change did
  const [expandedItems, setExpandedItems] = useState<InteractiveExpandedReference[]>([]);
  const [expandedOpen, setExpandedOpen] = useState(false);
  const [expandedNote, setExpandedNote] = useState("");

  useEffect(() => {
    if (bookRef) readRefs();
  }, [bookRef, readRefs]);
  const allNames = useMemo(() => (refs?.characters ?? []).map((c) => c.name), [refs]);
  // the names the search shows, in the cards' order
  const shownNames = useMemo(() => new Set(search ? (refs?.characters ?? []).filter((c) => characterMatches(c, search)).map((c) => c.name) : allNames),
    [refs, allNames, search]);
  shownRef.current = shownNames;
  // the next cards to build: the one to go to, then the shown ones, then the rest
  const slice = useMemo(() => {
    const wanted = allNames.filter((n) => !built.has(n));
    return wanted.sort((a, b) => Number(b === goTo) - Number(a === goTo) || Number(shownNames.has(b)) - Number(shownNames.has(a))).slice(0, CARD_SLICE);
  }, [allNames, built, shownNames, goTo]);
  useEffect(() => {
    if (!slice.length) return;
    const timer = setTimeout(() => setBuilt((b) => new Set([...b, ...slice])), 0);
    return () => clearTimeout(timer);
  }, [slice]);

  /** One references edit; its answer, or null (the error shows above the cards). */
  const editRefs = useCallback(async (body: Parameters<Api["editInteractiveReferences"]>[0]) => {
    edits.current.count += 1;
    edits.current.running += 1;
    try {
      const next = await api.editInteractiveReferences(body);
      takeRefs(next);
      setError("");
      return next;
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
      return null;
    } finally {
      edits.current.running -= 1;
      if (edits.current.missed && !edits.current.running) {
        edits.current.missed = false;
        readRefs();
      }
    }
  }, [api, takeRefs, readRefs]);
  const edit = useCallback(async (body: Parameters<typeof editRefs>[0]) => !!(await editRefs(body)), [editRefs]);
  const addPicture = useCallback(async (name: string, typed: string) => {
    let path = typed.trim();
    if (!path && isTauri()) path = (await pickPaths({ title: "Add a reference picture", filters: IMAGE_FILTERS }))[0] ?? "";
    if (!path) return;
    await edit({ folder: bookRef, action: "add_image", name: name || undefined, path });
  }, [bookRef, edit]);
  const toggleCard = useCallback((name: string) => setExpanded((s) => {
    const n = new Set(s);
    if (!n.delete(name)) n.add(name);
    return n;
  }), []);
  const setDraft = useCallback((name: string, text: string | undefined, ifText?: string) => setDrafts((d) => {
    if (text === undefined && ifText !== undefined && d[name] !== ifText) return d; // typed on since that save
    const n = { ...d };
    if (text === undefined) delete n[name];
    else n[name] = text;
    return n;
  }), []);
  const cardPic = useCallback((rel: string, version = "", thumb = 0) => api.interactivePictureUrl(bookRef, rel, false, version, thumb), [api, bookRef]);
  // the latest references for the stable card callbacks
  const refsRef = useRef(refs);
  refsRef.current = refs;
  const findPicture = useCallback((name: string, rel: string) => {
    const c = refsRef.current?.characters.find((x) => x.name === name);
    return c ? cardPictures(c).find((p) => p.rel === rel) : undefined;
  }, []);
  const onPicture = useCallback((name: string, rel: string, how: "open" | "menu" | "delete", at?: { x: number; y: number }) => {
    if (how === "open") {
      // its place: what is shown there once this picture is replaced
      const c = refsRef.current?.characters.find((x) => x.name === name);
      setViewer({ mode: "card", name, rel, index: Math.max(0, c ? cardPictures(c).findIndex((p) => p.rel === rel) : 0) });
    } else if (how === "menu") {
      setMenu({ name, rel, x: at?.x ?? 0, y: at?.y ?? 0 });
    } else {
      const p = findPicture(name, rel);
      if (p) setDeleting([{ name, rel, label: p.label }]);
    }
  }, [findPicture]);
  const onReorder = useCallback((name: string, rels: string[]) => {
    void edit({ folder: bookRef, action: "set_picture_order", name, rels });
  }, [bookRef, edit]);

  // a card's own job (Add additional art): "working…" and Stop on its card, every job button off meanwhile;
  // it is a job like any other, so the Stop Translation button stops it too and another job keeps it off
  const currentJob = useWorkspace((s) => s.currentJob);
  const [cardJob, setCardJob] = useState<CardJob | null>(null);
  const [jobProgress, setJobProgress] = useState<JobInfo["progress"] | null>(null);
  // from the job's events and from the polling, whichever is further
  const takeProgress = useCallback((now: JobInfo["progress"] | undefined) => {
    if (now?.total) setJobProgress((p) => (p && p.total === now.total && (p.completed ?? 0) >= (now.completed ?? 0) ? p : now));
  }, []);
  // the jobs seen to end (their last event may come later)
  const endedJobs = useRef(new Set<string>());
  const [statuses, setStatuses] = useState<Record<string, string>>({});
  const setStatus = useCallback((name: string, text: string) => setStatuses((m) => ({ ...m, [name]: text })), []);
  // the worked cards as they were when the job started: a finished one says done, whatever becomes of the others
  const before = useRef<{ step?: GenerateStep; marks: Map<string, string> }>({ marks: new Map() });
  const cardStatus = (c: InteractiveCharacter) => {
    const text = statuses[c.name] ?? "";
    const { step, marks } = before.current;
    return text && step && step !== "additional" && marks.has(c.name) && marks.get(c.name) !== cardMark(c, step) ? "done" : text;
  };
  const otherJob = !!currentJob && currentJob.id !== cardJob?.id && ["queued", "running", "waiting", "stopping"].includes(currentJob.state);
  const busy = !!cardJob || otherJob;
  const cardsRef = useRef<HTMLDivElement>(null);
  const showCard = useCardScrollAnchor(cardsRef, !!bookRef && !!refs, search);
  useLayoutEffect(() => {
    if (goTo && showCard(goTo)) setGoTo("");
  });
  /** The card of `name` scrolled into view, also when the search hides it. */
  const goToCard = (name: string) => {
    if (!shownRef.current.has(name)) setQuery("");
    setGoTo(name);
  };
  /** + Add character…: a name that has a card (also its original name or an alias, which the engine knows) goes to that card. */
  const addCharacter = async (name: string) => {
    setAdding(false);
    const cards = (refsRef.current?.characters ?? []).map((c) => c.name);
    const card = cards.find((n) => foldName(n) === foldName(name))
      ?? (await editRefs({ folder: bookRef, action: "add_character", name }))?.character;
    if (!card) return;
    if (!cards.includes(card)) setQuery("");   // a new one shows whatever was searched
    goToCard(card);
  };
  // a card's job: Add additional art, Regenerate sheet (from…)
  const startCardJob = useCallback(async (names: string[], start: () => Promise<JobInfo>, pictures?: InteractiveGalleryItem[], fix?: boolean, style?: string, step?: GenerateStep, sheet?: boolean) => {
    // the clicked button turns off while the job runs: focus parks on the list first, so nothing scrolls to
    // wherever the focus would go next (PySide6 ReferencesEditor.park_focus)
    cardsRef.current?.focus({ preventScroll: true });
    for (const n of names) setStatus(n, CARD_WORKING_TEXT);
    before.current = { step, marks: new Map((refsRef.current?.characters ?? []).filter((c) => names.includes(c.name)).map((c) => [c.name, cardMark(c, step)])) };
    try {
      // the job reads Reference sheets per character from the stored settings
      const flush = useSettings.getState().flushNow;
      if (typeof flush === "function") await flush();
      const job = await start();
      setJobProgress(null);
      setCardJob({
        name: names[0] ?? "", names: names.length > 1 ? names : undefined, id: job.id, stopping: false, fix, style, sheet,
        pictures: pictures && Object.fromEntries(pictures.map((p) => [p.file, p.stamp ?? ""])),
      });
      setError("");
      return "";
    } catch (e) {
      for (const n of names) setStatus(n, "");
      const message = e instanceof Error ? e.message : String(e);
      setError(message);
      return message;
    }
  }, [setStatus]);
  /** The entries a card's Generate button works on: every selected card when it is one of them, else just it. */
  const generateNames = useCallback((name: string) => {
    const order = (refsRef.current?.characters ?? []).map((c) => c.name);
    const picked = selectionInOrder(order, selectedRef.current);
    return picked.length > 1 && picked.includes(name) ? picked : [name];
  }, []);
  /** One job for all `names`: one request each, in parallel with batch mode, each result saved as it arrives. */
  const runGenerate = useCallback((names: string[], step: GenerateStep, versions = 1) => {
    if (step === "profile" || step === "both") {
      setDrafts((d) => { const n = { ...d }; for (const x of names) delete n[x]; return n; });
    }
    // Regenerate art ▾ with several versions: each drawn at once and kept as its own version
    void startCardJob(names, () => (versions > 1
      ? api.interactiveGenerate(bookRef, names, step, versions)
      : api.interactiveGenerate(bookRef, names, step)), undefined, false, undefined, step);
  }, [api, bookRef, startCardJob]);
  /** Several ticked characters: one question (the number, and how many profiles are your own text), then one job. */
  const askRegenerate = useCallback((names: string[], step: GenerateStep, versions = 1) => {
    const edited = step === "art" ? [] : editedProfileNames(refsRef.current?.characters ?? [], names);
    setQuestion({ ...regenerateSelectedCharactersQuestion(step, names.length, edited, versions), onYes: () => runGenerate(names, step, versions) });
  }, [runGenerate]);
  const onGenerate = useCallback((name: string, step: GenerateStep, versions = 1) => {
    const names = generateNames(name);
    if (names.length > 1) askRegenerate(names, step, versions);
    else if (step === "profile" && editedProfileNames(refsRef.current?.characters ?? [], names).length) {
      setQuestion({ title: "Regenerate profile", message: regenerateProfileQuestion(name), onYes: () => runGenerate(names, step) });
    } else runGenerate(names, step, versions);
  }, [generateNames, runGenerate, askRegenerate]);
  const onSelect = useCallback((name: string, how: "toggle" | "range") => {
    const order = [...shownRef.current];
    setSelected((s) => {
      if (how === "range") {
        const range = rangeSelection(order, anchor.current, name);
        if (!order.includes(anchor.current)) anchor.current = name;
        return new Set([...s, ...range]);
      }
      const n = new Set(s);
      if (!n.delete(name)) n.add(name);
      anchor.current = name;
      return n;
    });
  }, []);
  const startAdditionalArt = useCallback((name: string) => {
    const names = generateNames(name);
    if (names.length > 1) runGenerate(names, "additional");
    else void startCardJob([name], () => api.interactiveAdditionalArt(bookRef, name));
  }, [api, bookRef, startCardJob, generateNames, runGenerate]);
  /** Regenerate sheet: the drawn sheet `rel` again (from `parent`, which becomes its parent: Regenerate sheet from…). */
  const startSheetJob = useCallback((name: string, rel: string, parent?: string) => {
    void startCardJob([name], () => api.interactiveRegenerateSheet(bookRef, name, rel, parent));
  }, [api, bookRef, startCardJob]);
  const onArt = useCallback((name: string, step: "previous" | "next" | "view") => {
    if (step === "view") {
      setVersionsOf(name);
      setGalleryOpen(true);
      return;
    }
    // the button may turn off: park the focus first (PySide6 park_focus)
    cardsRef.current?.focus({ preventScroll: true });
    void edit({ folder: bookRef, action: step === "previous" ? "previous_version" : "next_version", name });
  }, [bookRef, edit]);
  // the open gallery reads its list again (it also does so by itself while any job runs)
  const [galleryTick, setGalleryTick] = useState(0);
  const refreshGallery = useCallback(() => setGalleryTick((n) => n + 1), []);
  const galleryRefresh = useMemo(() => ({ refs, galleryTick }), [refs, galleryTick]);
  /** The gallery's list was read again: the open viewer shows the new pictures and their versions. */
  const onGalleryItems = useCallback((items: InteractiveGalleryItem[]) => {
    const now = new Map(items.map((i) => [i.id, i]));
    setViewer((v) => (v?.mode === "gallery" ? { ...v, items: v.items.map((it) => now.get(it.id) ?? it) } : v));
  }, []);
  /** 🔄 Regenerate image: the chapter picture drawn again as a job (the viewer shows it working). */
  const startPictureJob = useCallback((item: InteractiveGalleryItem) => {
    void startCardJob([], () => api.interactiveRegenerateImage(bookRef, item.file), [item]);
  }, [api, bookRef, startCardJob]);
  /** 🔄 Regenerate selected: one job, several pictures at once. */
  const startRegenerate = useCallback((items: InteractiveGalleryItem[]) => {
    void startCardJob([], () => api.interactiveRedrawImages(bookRef, items.map((i) => i.file)), items);
  }, [api, bookRef, startCardJob]);
  /** 🛠 Fix…'s Fix: the pictures sent back with the window's text as one job ('' = started). */
  const startFixJob = useCallback((items: InteractiveGalleryItem[], prompt: string, preset: string) =>
    startCardJob([], () => (items.length > 1
      ? api.interactiveRedrawImages(bookRef, items.map((i) => i.file), { prompt, preset })
      : api.interactiveFixImage(bookRef, items[0].file, prompt, preset)), items, true), [api, bookRef, startCardJob]);
  /** 🗑 Delete of chapter pictures (asked first): their figures, files, records and versions; the viewer shows the next one. */
  const deleteChapterPictures = useCallback(async (list: InteractiveGalleryItem[]) => {
    try {
      const r = await api.interactiveDeleteImages(bookRef, list.map(({ key, file }) => ({ key, file })));
      setError(r.skipped.length
        ? `${r.skipped.length} image(s) were kept: ${r.skipped.slice(0, 3).map((s) => `${s.file}: ${s.reason}`).join("; ")}`
        : "");
      if (r.deleted > 0) {
        const kept = new Set(r.skipped.map((s) => s.file));
        const gone = new Set(list.filter((i) => !kept.has(i.file)).map((i) => i.id));
        setViewer((v) => (v && v.mode === "gallery" ? { ...v, items: v.items.filter((it) => !gone.has(it.id)) } : v));
      }
      refreshGallery();
      readRefs();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  }, [api, bookRef, readRefs, refreshGallery]);
  /** ◀ Previous / Next ▶ of a chapter picture. */
  const switchPictureVersion = useCallback(async (file: string, index: number) => {
    try {
      await api.interactivePictureVersion(bookRef, file, index);
      refreshGallery();
      setError("");
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  }, [api, bookRef, refreshGallery]);
  /** ✔ Use this version (the versions gallery and its viewer). */
  const pickVersion = useCallback((name: string, index: number) => {
    void edit({ folder: bookRef, action: "use_version", name, index });
  }, [bookRef, edit]);
  /** 📋 Create reference sheet…: asked first, then the crop window on each picture. */
  const askCardSheet = useCallback((name: string, rels: string[]) => {
    if (rels.length) setQuestion({ title: CARD_SHEET_TITLE, message: cardSheetQuestion(name, rels.length), onYes: () => setSheeting({ name, rels, boxes: [] }) });
  }, []);
  /** The next picture's part (null = all of it); after the last one the sheets are drawn as the card's job. */
  const takeSheetCrop = async (box: CropBox | null) => {
    if (!sheeting) return "";
    const { name, rels } = sheeting;
    const boxes = [...sheeting.boxes, box];
    setSheeting(boxes.length < rels.length ? { name, rels, boxes } : null);
    if (boxes.length === rels.length) {
      void startCardJob([name], () => api.interactiveCardSheet(bookRef, name, rels.map((rel, i) => ({ rel, box: boxes[i] }))),
        undefined, false, undefined, undefined, true);
    }
    return "";
  };
  /** Replace art (its own source or the picker's), then the question to make reference sheets of the new pictures. */
  const replaceArt = useCallback(async (name: string, from: { source: "own"; paths: string[] } | { source: "book" | "generated"; rels: string[] }) => {
    const next = await editRefs({ folder: bookRef, action: "replace_art", name, ...from });
    if (next) askCardSheet(name, next.added ?? []);
  }, [bookRef, editRefs, askCardSheet]);
  /** Replace art ▾: your own image (picked, or the typed path), or the shared picker on the book's / generated pictures. */
  const onReplaceArt = useCallback(async (name: string, source: "own" | "book" | "generated", typedPath: string) => {
    if (source !== "own") {
      setReplacing({ name, source });
      return;
    }
    let paths = typedPath.trim() ? [typedPath.trim()] : [];
    if (!paths.length && isTauri()) {
      paths = await pickPaths({ title: `Replace ${name}'s art`, filters: IMAGE_FILTERS, multiple: true });
    }
    if (!paths.length) {
      setError("Paste the path of a picture of your own first, then choose Your own image…");
      return;
    }
    await replaceArt(name, { source: "own", paths });
  }, [replaceArt]);
  const cardJobRef = useRef(cardJob);
  cardJobRef.current = cardJob;
  const stopCardJob = useCallback(() => {
    const j = cardJobRef.current;
    if (!j || j.stopping) return;
    setCardJob({ ...j, stopping: true });
    // the requests under way are dropped, what is finished is kept (PySide6's Stop)
    void api.stopJob(j.id, true).catch(() => undefined);
  }, [api]);
  useEffect(() => {
    if (!cardJob) return;
    const { id } = cardJob;
    let live = true;
    const tick = async () => {
      let job;
      try {
        const snap = await api.jobs();
        job = snap.current?.id === id ? snap.current : snap.history.find((j) => j.id === id);
      } catch {
        return;
      }
      if (!live || !job) return;
      if (!["done", "failed", "stopped"].includes(job.state)) {
        takeProgress(job.progress);
        return;
      }
      live = false;
      const mine = cardJobRef.current?.id === id ? cardJobRef.current : cardJob;
      const { pictures, fix } = mine;
      const worked = pictures ? [] : (mine.names ?? [mine.name]).filter(Boolean);
      endedJobs.current.add(id);
      setCardJob(null);
      for (const n of worked) setStatus(n, job.state === "done" ? "done" : job.state === "stopped" ? "stopped" : "failed (see the log)");
      if (mine.sheet) {
        // the engine's own line: what was drawn, what left its picture as it was (the ended job's phase)
        for (const n of worked) setStatus(n, (job.state === "failed" ? job.error : job.phase) || job.state);
        if (job.state === "failed") setError(`${CARD_SHEET_TITLE}: ${job.error || "failed (see the log)"}`);
      }
      if (pictures) {
        refreshGallery();
        const several = (job.progress?.total ?? Object.keys(pictures).length) > 1;
        const label = fix ? (several ? FIX_SELECTED_LABEL : FIX_LABEL) : several ? REGENERATE_SELECTED_LABEL : REGENERATE_IMAGE_LABEL;
        if (job.state === "failed") setError(`${label}: ${job.error || "failed (see the log)"}`);
      }
      if (mine.style) {
        const sheet = mine.style === CREATE_SHEET_JOB;
        // (a Stop that came after its picture: "stopped", with the picture)
        if (job.outputs?.length) {
          void adoptExpandedPicture(api, mine.style)
            .then((items) => { setStyleDrawn(true); setStyleNote(sheet ? createSheetDone(items.length === 1)
              : job.phase?.includes("in your expanded references") ? job.phase : EXPAND_STYLE_DONE); })
            .catch((e) => { setStyleDrawn(false); setStyleNote(e instanceof Error ? e.message : String(e)); });
        } else if (job.state === "stopped") setStyleNote(sheet ? "Stopped; no reference sheet was created." : "Stopped; the art style reference is unchanged.");
        else setStyleNote(`${sheet ? "The reference sheet was not created" : "The art style reference was not expanded"}: ${job.error || "failed (see the log)"}`);
      } else if (!pictures && !worked.length && job.state === "failed") setError(job.error || "failed (see the log)");
      readRefs();
    };
    const timer = setInterval(() => void tick(), JOB_POLL_MS);
    return () => { live = false; clearInterval(timer); };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [api, bookRef, cardJob?.id]);
  // a job of this page that already runs (this page was left, or it was started elsewhere): its progress, Stop and end show here too
  // (another book's job only keeps the buttons off)
  const books = useWorkspace((s) => s.books);
  useEffect(() => {
    if (cardJob || !currentJob || endedJobs.current.has(currentJob.id) || !currentJob.kind.startsWith("interactive_images_")) return;
    const folder = currentJob.inputs[0];
    if (folder !== bookRef && !books.some((b) => b.output_folder === folder && [b.id, b.path, b.source_path].includes(bookRef))) return;
    setJobProgress(null);
    setCardJob({ name: "", id: currentJob.id, stopping: currentJob.state === "stopping",
      pictures: PICTURE_JOB_KINDS.includes(currentJob.kind) ? {} : undefined, fix: currentJob.kind.includes("_fix_"),
      style: [EXPAND_STYLE_JOB, CREATE_SHEET_JOB].find((kind) => kind === currentJob.kind) });
  }, [cardJob, currentJob, books, bookRef]);
  // any other job (a run) may have written profiles and art: the cards are read again when it ends
  const runningId = useRef<string | undefined>(undefined);
  useEffect(() => {
    const was = runningId.current;
    runningId.current = currentJob?.id;
    if (was && was !== currentJob?.id && was !== cardJobRef.current?.id && !endedJobs.current.has(was) && bookRef) readRefs();
  }, [currentJob?.id, bookRef, readRefs]);
  useEffect(() => {
    if (cardJob && currentJob?.id === cardJob.id) takeProgress(currentJob.progress);
  }, [cardJob, currentJob, takeProgress]);
  // each finished card shows its new profile and art at once
  const cardsJob = cardJob && !cardJob.pictures && !cardJob.style ? cardJob : null;
  const cardsDone = cardsJob ? jobProgress?.completed ?? 0 : 0;
  useEffect(() => { if (cardsDone) readRefs(); }, [cardsDone, readRefs]);
  const galleryJob = useMemo<GalleryJob | null>(() => {
    if (!cardJob?.pictures) return null;
    const now = jobProgress;
    const total = now?.total ?? Object.keys(cardJob.pictures).length;
    const text = total > 1
      ? `${cardJob.fix ? "Fixing" : "Regenerating"} the pictures: ${now?.completed ?? 0} of ${total} done`
      : cardJob.fix ? FIX_WORKING : REGENERATE_IMAGE_WORKING;
    return { text, stopping: cardJob.stopping, files: cardJob.pictures, onStop: stopCardJob };
  }, [cardJob, jobProgress, stopCardJob]);

  // the art style picture the choice stands for, and its crop
  const choice = typeof config.interactive_images_style_reference === "string" ? config.interactive_images_style_reference : refs?.style_reference ?? "none";
  const expandedList = config.interactive_images_style_reference_expanded;
  const hasExpanded = (Array.isArray(expandedList) && expandedList.length > 0) || !!config.interactive_images_style_reference_expanded_path;
  const expandedKey = JSON.stringify([expandedList, config.interactive_images_style_reference_expanded_path]);
  useEffect(() => {
    if (!hasExpanded) {
      setExpandedItems([]);
      return;
    }
    let live = true;
    api.interactiveExpandedReferences().then((r) => { if (live) setExpandedItems(r.items); }).catch(() => undefined);
    return () => { live = false; };
  }, [api, hasExpanded, expandedKey]);
  /** One change of the Expanded references, saved at once; `note` when it is done. */
  const changeExpanded = async (change: Parameters<Api["interactiveExpandedReferences"]>[0], note = "") => {
    try {
      const { items, settings, refused = [] } = await api.interactiveExpandedReferences(change);
      setExpandedItems(items);
      useSettings.setState((s) => ({ config: { ...s.config, ...settings } }));
      setExpandedNote(refused.length ? `Not a PNG, JPEG or WebP picture: ${refused.join(", ")}` : note);
    } catch (e) {
      setExpandedNote(e instanceof Error ? e.message : String(e));
    }
  };
  const addExpanded = async () => {
    if (!isTauri()) {
      setExpandedNote("Picture files are picked in the desktop app.");
      return;
    }
    const paths = await pickPaths({ title: "Add pictures", filters: IMAGE_FILTERS, multiple: true });
    if (paths.length) await changeExpanded({ action: "add", paths });
  };
  const stylePath = typeof config.interactive_images_style_reference_path === "string" ? config.interactive_images_style_reference_path : "";
  const [stylePicture, setStylePicture] = useState<{ choice: string; found: InteractiveStylePicture } | null>(null);
  // ✂ Crop…: of the art style picture, or of one of the Expanded references (its choice is `expanded:<path>`)
  const [cropping, setCropping] = useState<{ choice: string; found: InteractiveStylePicture } | null>(null);
  const styleLoaded = !!refs;
  useEffect(() => {
    if (!styleLoaded || choice === "none") return;
    let live = true;
    // your own image: once the path is typed (the server reads it from the stored settings)
    const timer = setTimeout(() => {
      void (async () => {
        try {
          if (choice === "custom") await useSettings.getState().flushNow();
          const found = await api.interactiveStylePicture(bookRef, choice);
          if (live) setStylePicture({ choice, found });
        } catch {
          if (live) setStylePicture(null);
        }
      })();
    }, choice === "custom" ? 400 : 0);
    return () => { live = false; clearTimeout(timer); };
  }, [api, bookRef, styleLoaded, choice, stylePath, expandedKey, refs?.style_book, refs?.style_generated]);
  const styleFound = stylePicture?.choice === choice && stylePicture.found.available ? stylePicture.found : null;
  /** The art style picture's URL: `plain` unless it is cropped (then only that part shows). */
  const styleSrc = (plain: string, thumb = 0) => (styleFound?.box
    ? api.interactiveStylePictureUrl(bookRef, choice, true, `${styleFound.stamp ?? ""}|${styleFound.box.join(",")}`, thumb)
    : plain);
  const saveCrop = async (of: string, box: CropBox | null) => {
    try {
      const found = await api.interactiveStyleCrop(bookRef, of, box);
      if (of === choice) setStylePicture({ choice, found });
      if (hasExpanded) {
        // the same picture may show in both places
        setExpandedItems((await api.interactiveExpandedReferences()).items);
        if (of !== choice && choice === STYLE_EXPANDED) setStylePicture({ choice, found: await api.interactiveStylePicture(bookRef, choice) });
      }
      return "";
    } catch (e) {
      return e instanceof Error ? e.message : String(e);
    }
  };
  /** The art style's pictures in the in-app viewer (the built-in picture, the book's chosen one, your art-style pictures). */
  const openStylePictures = (items: ViewerItem[], index: number) => setViewer({ mode: "pictures", items, index });
  // Expanded reference: listed as soon as there is one
  const styleOptions = [...(refs?.style_reference_options ?? [])];
  if ((hasExpanded || choice === STYLE_EXPANDED) && !styleOptions.some((o) => o.value === STYLE_EXPANDED)) styleOptions.push({ value: STYLE_EXPANDED, label: "Expanded reference" });
  const styleLabel = styleOptions.find((o) => o.value === choice)?.label ?? choice;
  /** The note was about the picture before. */
  const startStyleNote = () => { setStyleNote(""); setStyleDrawn(false); };
  const openGallery = () => { setExpandedNote(""); setExpandedOpen(true); };
  const askExpand = () => setQuestion({
    title: EXPAND_STYLE_TITLE, message: EXPAND_STYLE_QUESTION, count: EXPAND_STYLE_COUNT,
    onYes: (count) => {
      startStyleNote();
      void startCardJob([], () => api.interactiveExpandStyle(bookRef, count), undefined, false, EXPAND_STYLE_JOB).then(setStyleNote);
    },
  });
  const askSheet = async () => {
    if (!isTauri()) {
      setStyleNote("The picture is picked in the desktop app.");
      return;
    }
    const path = (await pickPaths({ title: CREATE_SHEET_TITLE, filters: IMAGE_FILTERS }))[0];
    if (!path) return;
    setQuestion({
      title: CREATE_SHEET_TITLE, message: createSheetQuestion(path.split(/[\\/]/).pop() ?? path),
      onYes: () => {
        startStyleNote();
        void startCardJob([], () => api.interactiveCreateSheet(bookRef, path), undefined, false, CREATE_SHEET_JOB).then(setStyleNote);
      },
    });
  };
  const expandedChoice = (item: InteractiveExpandedReference) => `${STYLE_EXPANDED}:${item.path}`;
  const expandedSrc = (item: InteractiveExpandedReference, thumb = 0) =>
    api.interactiveStylePictureUrl(bookRef, expandedChoice(item), true, `${item.stamp ?? ""}|${item.box?.join(",") ?? ""}`, thumb);
  /** The viewer on `item`, ◀ / ▶ through the Expanded references. */
  const openExpanded = (item: InteractiveExpandedReference) => {
    const there = expandedItems.filter((i) => i.available);
    openStylePictures(there.map((i, n) => ({ id: i.path, src: expandedSrc(i), title: `${i.name} (${n + 1} / ${there.length})`, file: i.name })), there.indexOf(item));
  };
  const askReferences = (step: ReferenceChoice) => setQuestion({
    title: GENERATE_REFERENCES_TITLE, message: generateReferencesQuestion(step),
    onYes: () => void startCardJob([], () => api.interactiveGenerateMissing(bookRef, step)),
  });
  const sheets = referenceSheetsSetting(config.interactive_images_reference_sheets);
  // the ticked cards that are still in the list, in the cards' order
  const selectedNames = selectionInOrder(allNames, selected);
  const selectedSet = new Set(selectedNames);
  const hiddenTicks = selectedNames.filter((n) => !shownNames.has(n)).length;

  // the settings column's first box: Pick characters (once the book's references are loaded), then the settings
  const whichBox = (pickRow?: React.ReactNode) => (pickRow || whichCharacters) && (
    <section className="surface-card mb-5 overflow-hidden rounded-[12px]" data-testid="which-characters">
      {whichCharacters && (
        <h3 className="border-b border-hairline px-5 py-2.5 text-[12.5px] font-semibold tracking-[-0.01em] text-fg/85">
          {whichCharacters.title}
        </h3>
      )}
      <div className="divide-y divide-[var(--hairline)]">
        {pickRow && <div className="px-5 py-2">{pickRow}</div>}
        {whichCharacters?.rows}
      </div>
    </section>
  );
  if (!bookRef || (error && !refs)) {
    return (
      <>
        {whichBox()}
        <Section title="Character references">
          {bookRef ? <p className="text-[12.5px] text-danger">{error}</p> : <p className="text-[12.5px] text-muted">Open a book in the library first.</p>}
        </Section>
      </>
    );
  }
  // Pick characters opens at once, also while the list is still read
  const pickButton = <button type="button" className={BTN} onClick={() => setPicking(true)}>☑ Pick characters…</button>;
  const picker = picking && (
    <PickCharactersModal pool={fresh ? refs?.pick.pool : undefined} error={fresh ? "" : error} onClose={() => setPicking(false)}
      loadCounts={loadPickCounts} remembered={pickCountsSeen.get(bookRef)}
      onSave={(names) => { setPicking(false); void edit({ folder: bookRef, action: "set_pick", names }); }} />
  );
  if (!refs) {
    return (
      <>
        <div className="@container" data-testid="characters-layout">
          <div className="grid grid-cols-1 gap-x-5 @4xl:grid-cols-[minmax(380px,2fr)_minmax(0,3fr)] @4xl:items-start">
            <div className="min-w-0">{whichBox(pickButton)}</div>
            <section className="surface-card mb-5 flex min-h-[420px] min-w-0 rounded-[12px] p-5" data-testid="interactive-loading">
              <HalgakosLoading text="Loading characters…" />
            </section>
          </div>
        </div>
        {picker}
      </>
    );
  }
  const pic = (rel: string, version = "", thumb = 0) => api.interactivePictureUrl(bookRef, rel, false, version, thumb);
  const findPic = (name: string, rel: string) => {
    const c = refs.characters.find((x) => x.name === name);
    return c ? cardPictures(c).find((p) => p.rel === rel) : undefined;
  };
  const moveBy = async (name: string, rel: string, delta: number) => {
    const moved = await edit({ folder: bookRef, action: "move_picture", name, rel, delta });
    // the viewer's place moves along: a sheet that replaces the picture shows there
    if (moved) setViewer((v) => (v?.mode === "card" && v.rel === rel ? { ...v, index: v.index + delta } : v));
  };
  // a picture's menu (card right-click) and the viewer's buttons (PySide6 card picture menu)
  const pictureActions = (name: string, p: InteractivePicture, inViewer: boolean): PictureAction[] => {
    const out: PictureAction[] = [];
    if (!inViewer) out.push({ label: "🔍 Open", onClick: () => onPicture(name, p.rel, "open") });
    if (p.drawn) {
      const why = busy ? "A job is running" : "";
      out.push({
        label: "🔄 Regenerate sheet", disabled: busy,
        title: why || "Draw this sheet again from the sheet it is drawn from (the first sheet from the art style); it keeps its name and place",
        onClick: () => startSheetJob(name, p.rel),
      });
      if (!p.first_sheet && p.parent_choices.length > 0) {
        out.push({
          label: "Regenerate sheet from…", disabled: busy,
          title: why || "Draw this sheet again from another of this character's sheets, which becomes the sheet it is drawn from",
          items: p.parent_choices.map((ch) => ({ label: ch.label, onClick: () => startSheetJob(name, p.rel, ch.rel) })),
        });
      }
    }
    if (!p.drawn) {
      out.push({
        label: CARD_SHEET_LABEL, disabled: busy, title: busy ? "A job is running" : CARD_SHEET_TIP,
        onClick: () => askCardSheet(name, [p.rel]),
      });
    }
    out.push({ label: p.drawn ? "✏ Rename sheet…" : "✏ Rename image…", onClick: () => setRenaming({ name, pic: p }) });
    out.push({ label: "◀ Move left", disabled: !p.can_left, title: p.can_left ? "Alt+←" : "This is the first picture", onClick: () => void moveBy(name, p.rel, -1) });
    out.push({ label: "Move right ▶", disabled: !p.can_right, title: p.can_right ? "Alt+→" : "This is the last picture", onClick: () => void moveBy(name, p.rel, 1) });
    out.push({
      label: p.drawn ? "🗑 Delete sheet…" : "🗑 Delete image…", danger: true, title: "Delete",
      onClick: () => setDeleting([{ name, rel: p.rel, label: p.label }]),
    });
    return out;
  };
  // the viewer's own keys on a card picture: Alt+← / Alt+→ move it, Delete deletes it (asks first)
  const pictureKeys = (name: string, p: InteractivePicture) => (e: KeyboardEvent) => {
    if (e.altKey && (e.key === "ArrowLeft" || e.key === "ArrowRight")) {
      const delta = e.key === "ArrowLeft" ? -1 : 1;
      if (delta < 0 ? p.can_left : p.can_right) void moveBy(name, p.rel, delta);
      return true;
    }
    if (e.key === "Delete") {
      setDeleting([{ name, rel: p.rel, label: p.label }]);
      return true;
    }
    return false;
  };
  // the viewer's set: a card's pictures in their order (↑ / ↓ the other characters), or the gallery's shown list
  let viewerView: React.ReactNode = null;
  if (viewer) {
    let items: ViewerItem[] = [];
    let index = 0;
    let current: { name: string; pic: InteractivePicture } | null = null;
    let onIndex: (i: number) => void = () => {};
    let onGroup: ((d: -1 | 1) => void) | undefined;
    let versionActions: PictureAction[] = [];
    let viewerStatus = "";
    let viewerKeys: ((e: KeyboardEvent) => boolean) | undefined;
    if (viewer.mode === "card") {
      const c = refs.characters.find((x) => x.name === viewer.name);
      const pics = c ? cardPictures(c) : [];
      index = pics.findIndex((p) => p.rel === viewer.rel);
      if (index < 0) index = Math.min(viewer.index, pics.length - 1);
      items = pics.map((p) => ({ id: p.rel, src: cardPic(p.rel, p.stamp), thumb: cardPic(p.rel, p.stamp, STRIP_THUMB), title: p.title }));
      if (pics[index]) current = { name: viewer.name, pic: pics[index] };
      onIndex = (i) => setViewer({ mode: "card", name: viewer.name, rel: pics[i].rel, index: i });
      onGroup = (d) => {
        const withPics = refs.characters.filter((x) => cardPictures(x).length > 0);
        const next = withPics[withPics.findIndex((x) => x.name === viewer.name) + d];
        if (next) setViewer({ mode: "card", name: next.name, rel: cardPictures(next)[0].rel, index: 0 });
      };
    } else if (viewer.mode === "pictures") {
      // the art style's pictures (no actions)
      items = viewer.items;
      index = Math.min(viewer.index, items.length - 1);
      onIndex = (i) => setViewer({ ...viewer, index: i });
    } else if (viewer.versionsOf) {
      // View versions: every version's pictures; ✔ Use this version on a picture of another version
      const who = viewer.versionsOf;
      const live = viewer.items;
      index = live.findIndex((it) => it.id === viewer.id);
      if (index < 0) index = Math.min(viewer.index, live.length - 1);
      items = live.map((it, i) => ({
        id: it.id, src: api.interactiveVersionPictureUrl(bookRef, who, it.file, it.stamp), width: it.width, height: it.height,
        thumb: api.interactiveVersionPictureUrl(bookRef, who, it.file, it.stamp, TILE_THUMB), title: `${it.caption} (${i + 1} / ${live.length})`,
      }));
      const it = live[index];
      if (it && typeof it.version === "number") {
        const c = refs.characters.find((x) => x.name === who);
        const isCurrent = (c?.version_index ?? (it.current ? it.version : -1)) === it.version;
        versionActions = [{
          label: USE_VERSION_LABEL, disabled: isCurrent || busy,
          title: isCurrent ? "This version is the card's art" : `Make v${it.version + 1} the card's art (no version is removed)`,
          onClick: () => pickVersion(who, it.version as number),
        }];
      }
      onIndex = (i) => setViewer({ ...viewer, id: live[i].id, index: i });
    } else {
      // a sheet deleted meanwhile leaves the set; a renamed one shows its new label
      const live = viewer.items.filter((it) => it.kind !== "sheet" || findPic(it.characters[0], it.file));
      index = live.findIndex((it) => it.id === viewer.id);
      if (index < 0) index = Math.min(viewer.index, live.length - 1);
      items = live.map((it, i) => {
        const p = it.kind === "sheet" ? findPic(it.characters[0], it.file) : undefined;
        const title = p ? `${it.characters[0]} — ${p.label}` : it.caption;
        return {
          id: it.id, src: pic(it.file, it.stamp), thumb: pic(it.file, it.stamp, TILE_THUMB), width: it.width, height: it.height,
          title: `${title} (${i + 1} / ${live.length})`,
        };
      });
      const it = live[index];
      const p = it?.kind === "sheet" ? findPic(it.characters[0], it.file) : undefined;
      if (it && p) current = { name: it.characters[0], pic: p };
      if (it?.kind === "image") {
        // a chapter picture (PySide6's order): 📄 Go to chapter, 🛠 Fix this image…, 🔄 Regenerate image, 🗑 Delete,
        // and its versions once it has more than one
        const gif = it.file.toLowerCase().endsWith(".gif");
        // its job runs (`mine`); it is still being drawn until its file changes
        const mine = cardJob?.pictures?.[it.file] !== undefined;
        // a job taken over: which pictures it draws is not known, so none is deleted under it
        const kept = mine || (!!cardJob?.pictures && Object.keys(cardJob.pictures).length === 0);
        const drawing = mine && cardJob?.pictures?.[it.file] === (it.stamp ?? "");
        const chapterPath = it.chapter_path ?? "";
        versionActions = [{
          label: GO_TO_CHAPTER_LABEL, disabled: !chapterPath || !isTauri(),
          title: !chapterPath ? "This picture has no chapter file" : !isTauri() ? "Opens the chapter file in the desktop app" : GO_TO_CHAPTER_TIP,
          onClick: () => void openFile(chapterPath),
        }, {
          label: FIX_LABEL, disabled: busy || gif,
          title: gif ? FIX_GIF : busy ? "A job is running" : FIX_TOOLTIP,
          onClick: () => setFixing([it]),
        }, {
          label: REGENERATE_IMAGE_LABEL, disabled: busy || gif,
          title: gif ? REGENERATE_IMAGE_GIF : busy ? "A job is running" : REGENERATE_IMAGE_TIP,
          onClick: () => startPictureJob(it),
        }, {
          label: DELETE_IMAGE_LABEL, danger: true, disabled: kept,
          title: mine ? "A job is working on this picture" : kept ? "A job is running" : DELETE_IMAGE_TIP,
          onClick: () => setDeletingImages([it]),
        }];
        // the Delete key asks to delete it (PySide6)
        viewerKeys = (e) => {
          if (e.key !== "Delete" || e.altKey || e.ctrlKey || e.metaKey) return false;
          if (!kept) setDeletingImages([it]);
          return true;
        };
        if (mine) versionActions.push({ label: "⏹ Stop", disabled: cardJob?.stopping, onClick: stopCardJob });
        const count = it.picture_versions ?? 1;
        if (count > 1) {
          const at = Math.min(it.picture_version ?? count - 1, count - 1);
          versionActions.push(
            { label: PREVIOUS_VERSION_LABEL, disabled: at <= 0 || busy, onClick: () => void switchPictureVersion(it.file, at - 1) },
            { label: pictureVersionText(at, count), text: true },
            { label: NEXT_VERSION_LABEL, disabled: at >= count - 1 || busy, onClick: () => void switchPictureVersion(it.file, at + 1) },
          );
        }
        if (drawing) viewerStatus = cardJob?.fix ? FIX_WORKING : REGENERATE_IMAGE_WORKING;
      }
      onIndex = (i) => setViewer({ ...viewer, id: live[i].id, index: i });
    }
    if (items.length === 0) {
      queueMicrotask(() => setViewer(null));   // its last picture was deleted
    } else {
      viewerView = (
        <PictureViewer items={items} index={index} onIndex={onIndex} onGroup={onGroup} onClose={() => setViewer(null)}
          onSave={(item) => savePicture(api, item)}
          paused={!!renaming || !!deleting || !!menu || !!question || !!sheeting || !!fixing || !!deletingImages} status={viewerStatus}
          actions={current ? pictureActions(current.name, current.pic, true) : versionActions}
          onKey={current ? pictureKeys(current.name, current.pic) : viewerKeys} />
      );
    }
  }
  const menuPic = menu ? findPic(menu.name, menu.rel) : undefined;
  const pictureRow = (key: string) => (
    <div className="flex items-center gap-2">
      <input aria-label={`Picture path ${key || "art style"}`} className={`${FIELD} flex-1`} placeholder={isTauri() ? "Browse… or paste a file path" : "Paste a file path"}
        value={pathInput[key] ?? ""} onChange={(e) => setPathInput((m) => ({ ...m, [key]: e.target.value }))} />
      <button type="button" className={BTN}
        onClick={() => { const typed = pathInput[key] ?? ""; setPathInput((m) => ({ ...m, [key]: "" })); void addPicture(key, typed); }}>
        <ImagePlus size={12} /> Add picture
      </button>
    </div>
  );
  const pickRow = (
    <div className="space-y-1.5">
      <div className="flex flex-wrap items-center gap-2">
        {pickButton}
        {refs.pick.picked && (
          <button type="button" className={BTN} onClick={() => void edit({ folder: bookRef, action: "clear_pick" })}>
            ↺ Use Max characters again
          </button>
        )}
      </div>
      <div className="text-[12px] text-muted" data-testid="pick-state">{refs.pick.state}</div>
    </div>
  );
  // Wide (the panel at least 56rem): the settings and the art style on the left, the cards on the right with
  // their own scroll filling the window's height (PySide6's Characters splitter); narrow: one column.
  return (
    <>
    <div className="@container" data-testid="characters-layout">
    <div className="grid grid-cols-1 gap-x-5 @4xl:grid-cols-[minmax(380px,2fr)_minmax(0,3fr)] @4xl:items-start">
    <div className="min-w-0" data-testid="characters-settings-column">
      {whichBox(pickRow)}
      <Section title="Art style" short={SHORT_HINTS.interactive_art_style} hint={refs.style_reference_hint}>
        <div className="flex flex-wrap items-center gap-3">
          <SelectDropdown label="Art style reference" value={choice} className="w-64"
            options={styleOptions} onChange={(v) => { startStyleNote(); setValue("interactive_images_style_reference", v); }} />
          {!["none", "book", "generated", "custom", STYLE_EXPANDED].includes(choice) && (
            <Thumb shaped src={styleSrc(api.builtinStylePictureUrl(choice), STRIP_THUMB)} label={styleLabel}
              tip={`${styleLabel}\n${CLICK_TO_OPEN}`}
              onClick={() => openStylePictures([{ id: choice, src: styleSrc(api.builtinStylePictureUrl(choice)), title: styleLabel, file: styleFound?.name ?? `${choice}.jpg` }], 0)} />
          )}
          {(choice === "custom" || choice === STYLE_EXPANDED) && styleFound && (() => {
            const label = choice === "custom" ? styleFound.name ?? "Your own image" : styleLabel;
            const url = (thumb = 0) => api.interactiveStylePictureUrl(bookRef, choice, true, `${styleFound.stamp ?? ""}|${styleFound.box?.join(",") ?? ""}`, thumb);
            return (
              <Thumb shaped src={url(STRIP_THUMB)} label={label} tip={`${styleFound.name ?? label}\n${CLICK_TO_OPEN}`}
                onClick={() => {
                  // the first of those that take turns, ◀ / ▶ through the gallery
                  const used = choice === STYLE_EXPANDED ? expandedItems.find((i) => i.available && i.key === styleFound.key) : undefined;
                  if (used) openExpanded(used);
                  else openStylePictures([{ id: choice, src: url(), title: label, file: styleFound.name }], 0);
                }} />
            );
          })()}
          {choice !== "none" && (
            <div className="flex flex-col items-start gap-1">
              <button type="button" className={BTN} disabled={!styleFound} title={styleFound ? CROP_TIP : "There is no picture to crop"} onClick={() => styleFound && setCropping({ choice, found: styleFound })}>
                {CROP_LABEL}
              </button>
              {styleFound?.box && <span className="px-0.5 text-[11.5px] text-muted" data-testid="style-cropped">Cropped</span>}
            </div>
          )}
        </div>
        {choice === "generated" && (() => {
          // the picture used (the picked one while it exists, else the first), the others through the shared picker
          const generated = refs.replace_art?.generated ?? [];
          const used = refs.style_generated ?? null;
          if (!used || generated.length === 0) {
            return <p className="text-[12.5px] text-muted" data-testid="style-generated-none">{refs.style_generated_none ?? STYLE_GENERATED_NONE}</p>;
          }
          const at = Math.max(0, generated.findIndex((g) => g.rel === used));
          const caption = generated[at]?.caption ?? used;
          return (
            <div className="flex flex-wrap items-center gap-3" data-testid="style-generated">
              <Thumb shaped src={styleSrc(pic(used, generated[at]?.stamp, STRIP_THUMB), STRIP_THUMB)} active label={caption} tip={`${caption}\n${used}\n${CLICK_TO_OPEN}`}
                onClick={() => openStylePictures(generated.map((g) => ({
                  id: g.rel, src: g.rel === used ? styleSrc(pic(g.rel, g.stamp)) : pic(g.rel, g.stamp), title: g.caption, file: g.rel.split("/").pop(),
                })), at)} />
              <button type="button" className={BTN} data-testid="style-generated-choose"
                title="Pick the generated picture used as the art style" onClick={() => setChoosingStyle(true)}>
                {STYLE_GENERATED_CHOOSE}
              </button>
            </div>
          );
        })()}
        {choice === "custom" && (
          <input aria-label="Art style picture path" className={FIELD} placeholder="Path to your art-style picture"
            value={typeof config.interactive_images_style_reference_path === "string" ? config.interactive_images_style_reference_path : ""}
            onChange={(e) => setValue("interactive_images_style_reference_path", e.target.value)} />
        )}
        {choice === "book" && (
          refs.book_images.length === 0
            ? <p className="text-[12.5px] text-muted">This book has no pictures of its own.</p>
            : <div className="flex flex-wrap gap-2">
                {refs.book_images.map((rel, i) => (
                  // the chosen picture opens in the viewer; another one becomes the chosen one
                  <Thumb shaped key={rel} src={refs.style_book === rel
                    ? styleSrc(api.interactivePictureUrl(bookRef, rel, true, "", STRIP_THUMB), STRIP_THUMB)
                    : api.interactivePictureUrl(bookRef, rel, true, "", STRIP_THUMB)} active={refs.style_book === rel} label={rel}
                    tip={refs.style_book === rel ? `${rel}\n${CLICK_TO_OPEN}` : `${rel}\nClick to use this picture`}
                    onClick={() => (refs.style_book === rel
                      ? openStylePictures(refs.book_images.map((r) => ({
                        id: r, src: r === rel ? styleSrc(api.interactivePictureUrl(bookRef, r, true)) : api.interactivePictureUrl(bookRef, r, true), title: r, file: r.split("/").pop(),
                      })), i)
                      : void edit({ folder: bookRef, action: "set_style_book", rel }))} />
                ))}
              </div>
        )}
        {(hasExpanded || choice === STYLE_EXPANDED) && (
          <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5">
            <button type="button" className={BTN} data-testid="expanded-open" onClick={openGallery}
              title="The pictures that take turns as the art style">
              {EXPANDED_GALLERY_LABEL}
            </button>
            <span className="text-[12px] text-muted" data-testid="expanded-summary">{expandedCountText(expandedItems)}</span>
          </div>
        )}
        <div className="flex flex-wrap items-center gap-1.5">
          {cardJob?.style === CREATE_SHEET_JOB ? (
            <button type="button" className={STYLE_BTN} disabled={cardJob.stopping} data-testid="style-sheet-stop" onClick={stopCardJob}>⏹ Stop</button>
          ) : (
            <button type="button" className={STYLE_BTN} disabled={busy} data-testid="style-sheet" onClick={() => void askSheet()}
              title={busy ? "A job is running" : CREATE_SHEET_TIP}>
              {CREATE_SHEET_LABEL}
            </button>
          )}
          {cardJob?.style === EXPAND_STYLE_JOB ? (
            <button type="button" className={STYLE_BTN} disabled={cardJob.stopping} data-testid="style-expand-stop" onClick={stopCardJob}>⏹ Stop</button>
          ) : (
            <button type="button" className={STYLE_BTN} disabled={!styleFound || busy} data-testid="style-expand" onClick={askExpand}
              title={busy ? "A job is running" : styleFound ? EXPAND_STYLE_TIP : "There is no picture to expand"}>
              {EXPAND_STYLE_LABEL}
            </button>
          )}
          {cardJob?.style
            ? <span className="text-[12px] text-accent" data-testid="style-expand-note">{cardJob.style === CREATE_SHEET_JOB ? CREATE_SHEET_WORKING : expandStyleWorking(jobProgress?.total ?? 1)}</span>
            : styleNote && <span className={`text-[12px] ${styleDrawn || styleNote.startsWith("Stopped;") ? "text-muted" : "text-danger"}`} data-testid="style-expand-note">
              {styleNote}
              {styleDrawn && <> <button type="button" className="text-accent hover:underline" onClick={openGallery}>Open the gallery</button></>}
            </span>}
        </div>
        <div>
          <div className="mb-1 text-[12.5px] font-medium text-fg">Your art-style pictures</div>
          <div className="mb-2 flex flex-wrap gap-2">
            {refs.style.map((rel, i) => (
              <Thumb shaped key={rel} src={pic(rel, "", STRIP_THUMB)} label={rel} tip={`${rel}\n${CLICK_TO_OPEN}`} onRemove={() => void edit({ folder: bookRef, action: "remove_image", rel })}
                onClick={() => openStylePictures(refs.style.map((r) => ({ id: r, src: pic(r), title: r })), i)} />
            ))}
          </div>
          {pictureRow("")}
        </div>
      </Section>
    </div>
    <section className="surface-card mb-5 flex min-w-0 flex-col rounded-[12px] p-5 @4xl:sticky @4xl:top-0 @4xl:z-10 @4xl:h-[calc(100vh-170px)] @4xl:min-h-[420px]"
      data-testid="characters-cards-column">
        <div className="flex flex-wrap items-center gap-2">
          <div className="flex-1 whitespace-nowrap">
            <HelpText label="Character references" short={SHORT_HINTS.interactive_references} labelClass="text-[13.5px] font-medium tracking-[-0.01em] text-fg"
              full="Profiles and pictures the image model gets for each character. Drawn reference sheets are kept here too." />
          </div>
          <GenerateReferencesSplit running={!!cardsJob} stopping={!!cardsJob?.stopping} disabled={busy} onGenerate={askReferences} onStop={stopCardJob} />
          <button type="button" className={BTN} title="The book's pictures and, under Reference sheets, the characters' pictures"
            onClick={() => setGalleryOpen(true)}>
            🖼 Gallery…
          </button>
        </div>
        {refs.glossary_note && <div className="mt-0.5 text-[11.5px] text-muted" data-testid="glossary-note">{refs.glossary_note}</div>}
        <div className="mt-3 flex flex-wrap items-center gap-2">
          <CharacterSearch value={query} onSearch={setQuery} />
          {search && <span className="text-[12px] text-muted tabular-nums" data-testid="search-count">{shownNames.size} of {allNames.length}</span>}
          <button type="button" className={`${BTN} whitespace-nowrap`} title={ADD_CHARACTER_TIP} onClick={() => setAdding(true)}>
            {ADD_CHARACTER_LABEL}
          </button>
        </div>
        {error && <p className="mt-2 text-[12.5px] text-danger">{error}</p>}
        <div className="mt-3 flex flex-wrap items-center gap-1.5 text-[12px] text-fg" data-testid="selection-bar">
          <button type="button" className={CARD_BTN} disabled={!shownNames.size}
            onClick={() => setSelected(new Set([...selected, ...shownNames]))}>Select all</button>
          <button type="button" className={CARD_BTN} disabled={!selectedNames.length} onClick={() => setSelected(new Set())}>Select none</button>
          <span className="px-1 text-muted tabular-nums" data-testid="selection-text" title="Ctrl click ticks a card, Shift click a range">
            {selectedNames.length} selected{hiddenTicks > 0 && ` (${hiddenTicks} hidden)`}
          </span>
          {BATCH_BUTTONS.map(({ step, label, tip }) => (
            <button key={step} type="button" className={ACCENT_BTN} disabled={busy || !selectedNames.length} title={tip}
              data-testid={`selected-${step}`} onClick={() => askRegenerate(selectedNames, step)}>
              {label} ({selectedNames.length})
            </button>
          ))}
          {cardsJob && (
            <span className="px-1 text-accent" data-testid="cards-job">
              {(cardsJob.names?.length ?? 0) > 1 ? `Working on ${cardsJob.names?.length} selected characters…`
                : cardsJob.name ? `Working on ${cardsJob.name}…` : "Generating…"}
              {(jobProgress?.total ?? 0) > 1 && ` ${jobProgress?.completed ?? 0} of ${jobProgress?.total} done`}
            </span>
          )}
        </div>
        {/* the cards' own scroll on wide windows; focusable only so a card button that turns off can park the focus */}
        <div ref={cardsRef} tabIndex={-1} className="mt-3 min-h-0 flex-1 space-y-1.5 outline-none [overflow-anchor:none] @4xl:overflow-y-auto @4xl:pr-1"
          data-testid="character-cards">
          {search && allNames.length > 0 && shownNames.size === 0 && (
            <div className="flex flex-wrap items-center gap-2 py-4 text-[12.5px] text-muted" data-testid="search-none">
              No character matches &quot;{search}&quot;
              <button type="button" className={BTN} onClick={() => setQuery("")}>Clear search</button>
            </div>
          )}
          {/* a card the search leaves out is only hidden: it keeps its state and costs no new drawing */}
          {refs.characters.filter((c) => built.has(c.name) || slice.includes(c.name)).map((c) => (
            <div key={c.name} hidden={!shownNames.has(c.name)} data-testid={`card-${c.name}`} data-card={c.name} data-selected={selectedSet.has(c.name)}>
              <CharacterCard c={c} open={expanded.has(c.name)} draft={drafts[c.name]} bookRef={bookRef}
                onToggle={toggleCard} onDraft={setDraft} edit={edit} addPicture={addPicture} pic={cardPic}
                onPicture={onPicture} onReorder={onReorder} onArt={onArt} replaceArt={refs.replace_art}
                onReplaceArt={onReplaceArt}
                sheets={sheets} job={cardJob && (cardJob.names ?? [cardJob.name]).includes(c.name) ? cardJob : undefined} busy={busy}
                status={cardStatus(c)} onAdditionalArt={startAdditionalArt} onStop={stopCardJob}
                selected={selectedSet.has(c.name)} selectedCount={selectedSet.has(c.name) ? selectedNames.length : 0} onSelect={onSelect}
                onGenerate={onGenerate} notVisibleLabel={refs.not_visible_label ?? NOT_VISIBLE_LABEL}
                notVisibleClear={refs.not_visible_clear_label ?? NOT_VISIBLE_CLEAR_LABEL}
                notVisibleTip={refs.not_visible_tooltip ?? NOT_VISIBLE_TOOLTIP} />
            </div>
          ))}
        </div>
        {adding && (
          <NameModal title="Add character" hint={`${ADD_CHARACTER_TIP}.`} label="Character name" saveLabel="Add" required
            onSave={(name) => void addCharacter(name)} onClose={() => setAdding(false)} />
        )}
        {galleryOpen && (
          <InteractiveGalleryModal api={api} bookRef={bookRef} refresh={galleryRefresh} onItems={onGalleryItems} versionsOf={versionsOf}
            onClose={() => { setGalleryOpen(false); setVersionsOf(""); }}
            onUseVersion={(item) => { if (typeof item.version === "number") pickVersion(versionsOf, item.version); }}
            busy={busy} job={galleryJob} notice={error} onFix={setFixing}
            onRegenerate={(items) => { if (items.length > 1) setQuestion({ title: "Regenerate images", message: regenerateSelectedQuestion(items.length), onYes: () => startRegenerate(items) }); else startRegenerate(items); }}
            onOpen={(items: InteractiveGalleryItem[], index: number) => setViewer({
              mode: "gallery", items, id: items[index]?.id ?? "", index, versionsOf: versionsOf || undefined,
            })}
            onDelete={(items) => {
              const images = items.filter((i) => i.kind === "image");
              if (images.length) setDeletingImages(images);
              else setDeleting(items.map((i) => ({ name: i.characters[0], rel: i.file, label: i.label })));
            }}
            onRename={(item) => {
              const p = findPic(item.characters[0], item.file);
              if (p) setRenaming({ name: item.characters[0], pic: p });
            }} />
        )}
        {expandedOpen && (
          <ExpandedReferencesModal items={expandedItems} src={(item) => expandedSrc(item, TILE_THUMB)} note={expandedNote}
            onOpen={openExpanded} onAdd={() => void addExpanded()} onClose={() => setExpandedOpen(false)}
            onTick={(items, on) => void changeExpanded({ action: "set_on", paths: items.map((i) => i.path), on })}
            onCrop={(item) => setCropping({ choice: expandedChoice(item), found: item })}
            onRemove={(item) => void changeExpanded({ action: "remove", paths: [item.path] }, removedText(item))} />
        )}
        {viewerView}
        {choosingStyle && (
          <ReplaceArtPicker title={STYLE_GENERATED_PICKER_TITLE} single initial={refs.style_generated ? [refs.style_generated] : []}
            items={(refs.replace_art?.generated ?? []).map((g) => ({ rel: g.rel, src: pic(g.rel, g.stamp, STRIP_THUMB), caption: g.caption }))}
            onClose={() => setChoosingStyle(false)}
            onPick={(rels) => {
              setChoosingStyle(false);
              if (rels[0]) void edit({ folder: bookRef, action: "set_style_generated", rel: rels[0] });
            }} />
        )}
        {replacing && (
          <ReplaceArtPicker title={replaceArtPickerTitle(replacing.source, replacing.name)}
            items={replacing.source === "book"
              ? refs.book_images.map((rel) => ({ rel, src: api.interactivePictureUrl(bookRef, rel, true, "", STRIP_THUMB), caption: rel.split("/").pop() ?? rel }))
              : (refs.replace_art?.generated ?? []).map((g) => ({ rel: g.rel, src: pic(g.rel, g.stamp, STRIP_THUMB), caption: g.caption }))}
            onClose={() => setReplacing(null)}
            onPick={(rels) => {
              const { name, source } = replacing;
              setReplacing(null);
              void replaceArt(name, { source, rels });
            }} />
        )}
        {menu && menuPic && (
          <PictureMenu actions={pictureActions(menu.name, menuPic, false)} at={menu} onClose={() => setMenu(null)} />
        )}
        {renaming && (
          <RenamePictureModal pic={renaming.pic} onClose={() => setRenaming(null)}
            onSave={(text) => {
              const { name, pic: p } = renaming;
              setRenaming(null);
              void edit({ folder: bookRef, action: "rename_picture", name, rel: p.rel, text });
            }} />
        )}
        <QuestionModal question={question} onClose={() => setQuestion(null)} />
        {fixing && (
          <FixImageModal api={api} file={fixing[0].file} count={fixing.length}
            caption={fixing.slice(0, 4).map((f) => f.caption).join(", ") + (fixing.length > 4 ? "…" : "")}
            thumb={pic(fixing[0].file, fixing[0].stamp, STRIP_THUMB)}
            onClose={() => setFixing(null)} onFix={(text, preset) => startFixJob(fixing, text, preset)} />
        )}
        {cropping && (
          <CropImageModal src={api.interactiveStylePictureUrl(bookRef, cropping.choice, false, cropping.found.stamp ?? "")} name={cropping.found.name ?? ""}
            width={cropping.found.width} height={cropping.found.height} box={cropping.found.box ?? null}
            onSave={(box) => saveCrop(cropping.choice, box)} onClose={() => setCropping(null)} />
        )}
        {sheeting && (() => {
          const { name, rels, boxes } = sheeting;
          const rel = rels[boxes.length];
          const place = rels.length > 1 ? ` (${boxes.length + 1} / ${rels.length})` : "";
          return (
            <CropImageModal key={rel} src={pic(rel, findPic(name, rel)?.stamp)} name={`${name} — ${findPic(name, rel)?.label ?? rel}${place}`} box={null}
              label={CARD_SHEET_CROP_TITLE} hint={CARD_SHEET_CROP_HINT} saveLabel="OK"
              // (closed after the last picture's OK too: only this step's own Cancel ends it all)
              onSave={takeSheetCrop} onClose={() => setSheeting((now) => (now === sheeting ? null : now))} />
          );
        })()}
        <ConfirmModal open={!!deletingImages} danger confirmLabel="Delete" title="Delete Images"
          message={galleryDeleteConfirmation(deletingImages?.length ?? 0)}
          onCancel={() => setDeletingImages(null)}
          onConfirm={() => { const list = deletingImages; setDeletingImages(null); if (list) void deleteChapterPictures(list); }} />
        <ConfirmModal open={!!deleting} danger confirmLabel="Delete"
          title={deleting?.length === 1 ? (findPic(deleting[0].name, deleting[0].rel)?.drawn === false ? "Delete image" : "Delete sheet") : "Delete pictures"}
          message={deleting ? pictureDeleteConfirmation(deleting.map((d) => [d.name, d.label] as [string, string])) : ""}
          onCancel={() => setDeleting(null)}
          onConfirm={() => {
            const list = deleting ?? [];
            setDeleting(null);
            if (list.length === 1) {
              void edit({ folder: bookRef, action: "delete_picture", name: list[0].name, rel: list[0].rel });
            } else if (list.length > 1) {
              void edit({ folder: bookRef, action: "delete_picture", pictures: list.map(({ name, rel }) => ({ name, rel })) });
            }
          }} />

    </section>
    </div>
    </div>
    {picker}
    </>
  );
}

/** The Interactive Images editors (PySide6 interactive_images_dialogs.py) for the settings sub-section. */
export function InteractiveImagesPanel({ whichCharacters }: { whichCharacters?: WhichCharacters } = {}) {
  const api = useSettings((s) => s.api);
  const { config, setValue } = useSettings();
  const bookRef = useBookRef();
  if (!api) return null;
  return (
    <div data-testid="interactive-images-panel">
      <Section title="Narration" short={SHORT_HINTS.interactive_narration} hint="Reads each finished chapter aloud with the Text-to-Speech settings and adds a player to the chapter (and to the compiled EPUB).">
        <div className="flex items-center justify-between gap-3">
          <span className="text-[12.5px] text-fg">Narrate chapters (TTS)</span>
          <Toggle label="Narrate chapters (TTS)" checked={config.interactive_images_tts === true}
            onChange={(v) => setValue("interactive_images_tts", v)} />
        </div>
      </Section>
      <InteractiveReferencesEditor key={bookRef} api={api} bookRef={bookRef} whichCharacters={whichCharacters} />
      <InteractiveStylesEditor api={api} />
      <InteractivePromptsEditor api={api} />
    </div>
  );
}
