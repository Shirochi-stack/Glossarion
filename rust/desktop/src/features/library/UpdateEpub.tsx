import { useCallback, useRef, useState, type ReactNode } from "react";
import { ConfirmModal } from "../../components/controls";
import { Modal } from "../../components/Modal";
import type { Api, BookCard, SourceUpdatePlan } from "../../lib/api";
import { pickPaths } from "../../lib/platform";
import { useWorkspace } from "../../state/workspace";

/**
 * "🔄 Update EPUB…" (PySide6 / Flet: src/source_update.py): give a book a newer source EPUB with any
 * file name. The engine keeps the old file as `<name>.epub.bak` and copies the new one in under the
 * current name, so the output folder, progress, glossary and history stay with the book.
 */
export const UPDATE_EPUB_TITLE = "Update EPUB";
export const UPDATE_EPUB_LABEL = "Update Existing EPUB";
export const UPDATE_EPUB_TOOLTIP =
  "Replace this book's source EPUB with a newer one (any file name). Translated chapters keep their progress; the old file is kept as .bak.";
export const UPDATE_EPUB_PICK_TITLE = "Pick the new EPUB for this book";

/** The book is an EPUB (the only kind Update EPUB works on). */
export function canUpdateEpub(book: BookCard | undefined | null): book is BookCard {
  if (!book) return false;
  const src = (book.source_path || book.path || "").toLowerCase();
  return book.format === "epub" || src.endsWith(".epub");
}

function parentFolder(path: string): string | undefined {
  const i = Math.max(path.lastIndexOf("/"), path.lastIndexOf("\\"));
  return i > 0 ? path.slice(0, i) : undefined;
}

/** The file picker for the new EPUB (EPUB filter, opening in the source's folder); "" when cancelled. */
export async function pickNewEpub(book: BookCard): Promise<string> {
  const picked = await pickPaths({
    title: UPDATE_EPUB_PICK_TITLE,
    filters: [{ name: "EPUB", extensions: ["epub"] }],
    defaultPath: parentFolder(book.source_path || book.path),
  });
  return picked[0] ?? "";
}

export function errorText(e: unknown): string {
  return e instanceof Error ? e.message : String(e);
}

/**
 * The Update EPUB flow: `start(book)` checks the refusals, opens the file picker, shows the summary
 * with Update / Cancel and applies it; `dialogs` renders its windows. The "+ Update EPUB" tab picks
 * and compares itself, then calls `confirm(book, plan, text)` for the same Update / Cancel window
 * and `warn(text)` for a refusal.
 */
export function useUpdateEpub(
  api: Api | null | undefined,
  onApplied?: (book: BookCard) => void,
): {
  start: (book: BookCard) => void;
  confirm: (book: BookCard, plan: SourceUpdatePlan, text?: string) => void;
  warn: (text: string) => void;
  busy: boolean;
  dialogs: ReactNode;
} {
  const onAppliedRef = useRef(onApplied);
  onAppliedRef.current = onApplied;
  const [notice, setNotice] = useState<{ kind: "warn" | "info"; text: string } | null>(null);
  const [pending, setPending] = useState<{ book: BookCard; plan: SourceUpdatePlan; text?: string } | null>(null);
  const [busy, setBusy] = useState(false);

  const ask = useCallback(
    (book: BookCard, plan: SourceUpdatePlan, text?: string) => setPending({ book, plan, text }),
    [],
  );
  const warn = useCallback((text: string) => setNotice({ kind: "warn", text }), []);

  const start = useCallback(
    (book: BookCard) => {
      if (!api) return;
      void (async () => {
        try {
          await api.planSourceUpdate(book.id);
        } catch (e) {
          setNotice({ kind: "warn", text: errorText(e) });
          return;
        }
        const newPath = await pickNewEpub(book);
        if (!newPath) return;
        try {
          const res = await api.planSourceUpdate(book.id, newPath);
          if (res.plan) setPending({ book, plan: res.plan });
        } catch (e) {
          setNotice({ kind: "warn", text: errorText(e) });
        }
      })();
    },
    [api],
  );

  const cancel = useCallback(() => setPending(null), []);

  const confirm = useCallback(() => {
    const target = pending;
    setPending(null);
    if (!api || !target || busy) return;
    setBusy(true);
    void (async () => {
      try {
        const res = await api.applySourceUpdate(target.book.id, target.plan.new_path);
        useWorkspace.setState((s) => ({ books: res.books, progressVersion: s.progressVersion + 1 }));
        setNotice({ kind: "info", text: res.result.message });
        onAppliedRef.current?.(target.book);
      } catch (e) {
        setNotice({ kind: "warn", text: errorText(e) });
      } finally {
        setBusy(false);
      }
    })();
  }, [api, pending, busy]);

  const dialogs = (
    <>
      <ConfirmModal
        open={!!pending}
        title={UPDATE_EPUB_TITLE}
        message={pending?.text ?? pending?.plan.text ?? ""}
        confirmLabel="Update"
        onCancel={cancel}
        onConfirm={confirm}
      />
      {notice && (
        <Modal
          onClose={() => setNotice(null)}
          label={UPDATE_EPUB_TITLE}
          maxWidth={420}
          scroll
          className="rounded-[12px] border border-[var(--hairline-strong)] bg-popover p-5 shadow-[var(--shadow)]"
        >
          <h3 className={`text-[15px] font-semibold tracking-[-0.015em] ${notice.kind === "warn" ? "text-danger" : "text-fg"}`}>
            {UPDATE_EPUB_TITLE}
          </h3>
          <p className="mt-1.5 whitespace-pre-line break-words text-[13px] leading-relaxed text-muted" data-testid="update-epub-notice">
            {notice.text}
          </p>
          <div className="mt-5 flex justify-end">
            <button
              type="button"
              autoFocus
              onClick={() => setNotice(null)}
              className="rounded-[7px] bg-accent px-3.5 py-1.5 text-[12.5px] font-semibold text-[var(--accent-fg)] hover:opacity-95"
            >
              OK
            </button>
          </div>
        </Modal>
      )}
    </>
  );

  return { start, confirm: ask, warn, busy, dialogs };
}
