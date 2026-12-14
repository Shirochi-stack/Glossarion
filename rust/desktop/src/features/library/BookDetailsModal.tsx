import { useEffect, useState } from "react";
import { Modal } from "../../components/Modal";
import type { BookCard, EpubPreviewData, Api } from "../../lib/api";
import { bookDetailsFiles, hiddenSpecialCount } from "../../lib/bookDetails";

/** Book Details: the book's files with their translation status; special files behind "Show special files". */
export function BookDetailsModal({ api, book, onClose }: { api: Api; book: BookCard; onClose: () => void }) {
  const [data, setData] = useState<EpubPreviewData | null>(null);
  const [error, setError] = useState("");
  const [showSpecial, setShowSpecial] = useState(false);

  useEffect(() => {
    let alive = true;
    api
      .epubPreview(0, book.id)
      .then((d) => {
        if (!alive) return;
        setData(d);
        setShowSpecial(!!d.show_special_files);
      })
      .catch((e) => alive && setError(String(e?.message ?? e)));
    return () => { alive = false; };
  }, [api, book.id]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  const toggleSpecial = (next: boolean) => {
    setShowSpecial(next);
    void api.patch({ epub_details_show_special_files: next }).catch(() => undefined);
  };

  const chapters = data?.chapters ?? [];
  const files = bookDetailsFiles(chapters, showSpecial);
  const hidden = hiddenSpecialCount(chapters, showSpecial);

  return (
    <Modal onClose={onClose} label="Book Details" maxWidth={560} maxHeight={640} fill className="rounded-[12px] border border-[var(--hairline-strong)] bg-popover p-5 shadow-[var(--shadow)]">
      <h3 className="text-[15px] font-semibold tracking-[-0.015em] text-fg">{book.title}</h3>
      <p className="mt-1 text-[12px] text-muted">
        {files.length} file{files.length === 1 ? "" : "s"}
        {hidden > 0 ? ` (${hidden} special file${hidden === 1 ? "" : "s"} hidden)` : ""}
      </p>
      <label className="mt-3 flex items-center gap-2 text-[12.5px] text-fg">
        <input
          type="checkbox"
          aria-label="Show special files"
          checked={showSpecial}
          onChange={(e) => toggleSpecial(e.target.checked)}
        />
        Show special files
      </label>
      <div className="mt-3 min-h-0 flex-1 overflow-y-auto rounded-[8px] border border-hairline">
        {error ? (
          <p className="p-3 text-[12.5px] text-danger">{error}</p>
        ) : !data ? (
          <p className="p-3 text-[12.5px] text-muted">Loading…</p>
        ) : (
          <ul className="divide-y divide-[var(--hairline)] text-[12.5px]">
            {files.map((c) => (
              <li key={c.index} className="flex items-center justify-between gap-3 px-3 py-1.5">
                <span className="min-w-0 truncate text-fg" title={c.name}>{c.title || c.name}</span>
                <span className={`shrink-0 ${c.translated ? "text-accent" : "text-muted"}`}>
                  {c.translated ? "Translated" : c.status || "pending"}
                  {c.special ? " · special" : ""}
                </span>
              </li>
            ))}
          </ul>
        )}
      </div>
      <div className="mt-4 flex justify-end">
        <button
          type="button"
          onClick={onClose}
          className="rounded-[7px] border border-hairline bg-card px-3.5 py-1.5 text-[12.5px] font-medium text-fg hover:bg-card-hover"
        >
          Close
        </button>
      </div>
    </Modal>
  );
}