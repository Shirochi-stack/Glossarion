// "Generate Review" (review_dialog.py): pick the books, the review options and the prompts, run the
// "review" job and save, delete or restore the review file.
import { useCallback, useEffect, useMemo, useState } from "react";
import { ConfirmModal, Toggle } from "../../components/controls";
import { Modal } from "../../components/Modal";
import type { ReviewState } from "../../lib/api";
import { useSettings } from "../../state/settings";
import { useWorkspace } from "../../state/workspace";
import { REVIEW_FONT_DEFAULTS, REVIEW_FONT_KEYS, REVIEW_FONT_RANGES, reviewFont, reviewMarkdownToHtml } from "./reviewMarkdown";
import type { ReviewFont } from "./reviewMarkdown";
import {
  DEFAULT_PROFILE, deleteReviewProfile, loadReviewProfiles, newReviewProfile, resetReviewProfile, reviewProfilesConfig,
  saveReviewProfile, selectReviewProfile, stageReviewTexts,
} from "./reviewProfiles";
import type { ProfileOutcome, ReviewProfilesState } from "./reviewProfiles";
import { applyVolumeOrder, baseName, showReviewAll, startLabel, tokensLabel } from "./reviewSelection";
import { VolumeOrderModal } from "./VolumeOrderModal";

const flag = (v: unknown, fallback: boolean) => (typeof v === "boolean" ? v : fallback);

type Confirm = { title: string; message: string; label: string; run: () => void } | null;

export function ReviewModal({ onClose }: { onClose: () => void }) {
  const api = useWorkspace((s) => s.api);
  const books = useWorkspace((s) => s.books);
  const activeBookPath = useWorkspace((s) => s.activeBookPath);
  const runJob = useWorkspace((s) => s.runJob);
  const currentJob = useWorkspace((s) => s.currentJob);
  const config = useSettings((s) => s.config);
  const setValue = useSettings((s) => s.setValue);

  const [selected, setSelected] = useState<string[]>(() => {
    const active = books.find((b) => b.path === activeBookPath || b.source_path === activeBookPath);
    return active ? [active.id] : books.length ? [books[0].id] : [];
  });
  const [state, setState] = useState<ReviewState | null>(null);
  const [draft, setDraft] = useState("");
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [finalOpen, setFinalOpen] = useState(false);
  const [confirm, setConfirm] = useState<Confirm>(null);
  // File Order…: the applied order (book ids), null = numerical filename order
  const [customOrder, setCustomOrder] = useState<string[] | null>(null);
  const [orderOpen, setOrderOpen] = useState(false);
  const [fontOpen, setFontOpen] = useState(false);
  const [editing, setEditing] = useState(false);
  const [profileError, setProfileError] = useState<{ title: string; text: string } | null>(null);

  const spoiler = flag(config.review_spoiler_mode, false);
  const chunkMode = flag(config.review_chunk_mode, false);
  const wrap = flag(config.review_chunk_wrap, true);
  const volumeMode = flag(config.review_volume_mode, false);

  const ordered = useMemo(
    () => applyVolumeOrder(
      books.filter((b) => selected.includes(b.id)).map((b) => ({ ...b, path: b.source_path || b.path })),
      volumeMode ? customOrder : null,
    ),
    [books, selected, volumeMode, customOrder],
  );
  const inputs = useMemo(() => ordered.map((b) => b.id), [ordered]);
  const inputsKey = inputs.join("\n");
  const running = !!currentJob && ["queued", "running", "waiting", "stopping"].includes(currentJob.state);
  const reviewRunning = running && currentJob?.kind === "review";

  const apply = useCallback((s: ReviewState) => {
    setState((prev) => ({ ...s, tokens: s.tokens ?? prev?.tokens ?? null }));
    setDraft(s.text ?? "");
  }, []);

  const load = useCallback(async () => {
    if (!api || !inputs.length) {
      setState(null);
      setDraft("");
      return;
    }
    setError("");
    try {
      apply(await api.reviewState(inputs, true));
    } catch (e) {
      setError(String((e as Error)?.message ?? e));
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [api, inputsKey, volumeMode, apply]);

  useEffect(() => {
    void load();
  }, [load]);

  // A finished review run shows the new review.
  const jobState = currentJob?.kind === "review" ? currentJob.state : "";
  useEffect(() => {
    if (jobState === "done" || jobState === "stopped" || jobState === "failed") void load();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [jobState]);

  const flash = (text: string) => {
    setNotice(text);
    window.setTimeout(() => setNotice(""), 1500);
  };

  const start = (all: boolean) => {
    const go = () => void runJob("review", inputs, { all });
    if (all && showReviewAll(inputs.length, volumeMode)) {
      setConfirm({
        title: "Generate All Reviews",
        message: `Generate reviews for all ${inputs.length} EPUBs?\n\nThis will process each EPUB and save the review automatically.`,
        label: "Yes",
        run: go,
      });
    } else if (state?.text != null) {
      setConfirm({
        title: "Overwrite Review?",
        message: "A review is already displayed in the output.\nStarting a new review will replace it.\n\nContinue?",
        label: "Yes",
        run: go,
      });
    } else {
      go();
    }
  };

  const save = async () => {
    if (!api) return;
    try {
      apply(await api.reviewSave(inputs, draft));
      flash("✅ Saved!");
    } catch (e) {
      setError(String((e as Error)?.message ?? e));
    }
  };

  const del = async () => {
    if (!api) return;
    if (state?.text == null) {
      flash("📭 No Review");
      return;
    }
    try {
      apply(await api.reviewDelete(inputs));
    } catch (e) {
      setError(String((e as Error)?.message ?? e));
    }
  };

  const restore = () => {
    if (!api || !state?.latest_backup) return;
    const go = async () => {
      try {
        apply(await api.reviewRestore(inputs));
      } catch (e) {
        setError(String((e as Error)?.message ?? e));
      }
    };
    if (state.text != null) {
      setConfirm({
        title: "Restore Backup",
        message: `Your current review will be overwritten.\n\nRestoring will replace it with the previous backup:\n${state.latest_backup}\n\nAre you sure you want to restore?`,
        label: "Restore",
        run: () => void go(),
      });
    } else {
      void go();
    }
  };

  // Review prompt profiles (review_generator.py): the editors show the selected profile's texts.
  const builtins = useMemo(() => state?.builtin_profiles ?? [], [state?.builtin_profiles]);
  const builtinNames = useMemo(() => builtins.map((b) => b.name), [builtins]);
  const profiles = useMemo(() => loadReviewProfiles(config, builtins), [config, builtins]);
  const activeTexts = profiles.profiles[profiles.active] ?? { system: "", final: "" };
  const [nameDraft, setNameDraft] = useState(profiles.active);
  useEffect(() => setNameDraft(profiles.active), [profiles.active]);

  const writeProfiles = (next: ReviewProfilesState) => {
    for (const [key, value] of Object.entries(reviewProfilesConfig(next))) setValue(key, value);
  };
  const settle = (outcome: ProfileOutcome) => {
    if ("error" in outcome) setProfileError(outcome.error);
    else writeProfiles(outcome.state);
  };
  const stage = (texts: { system?: string; final?: string }) =>
    writeProfiles(stageReviewTexts(profiles, { ...activeTexts, ...texts }));
  const isBuiltin = profiles.active === DEFAULT_PROFILE || builtinNames.includes(profiles.active);

  // Font Settings (review_font_*): the review renders with them.
  const font = reviewFont(config);
  const setFont = <K extends keyof ReviewFont>(key: K, value: ReviewFont[K]) => setValue(REVIEW_FONT_KEYS[key], value);
  const resetFont = () => {
    for (const key of Object.keys(REVIEW_FONT_KEYS) as (keyof ReviewFont)[]) setValue(REVIEW_FONT_KEYS[key], REVIEW_FONT_DEFAULTS[key]);
  };
  const reviewHtml = useMemo(() => (draft.trim() ? reviewMarkdownToHtml(draft, font) : ""),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [draft, font.family, font.size, font.lineHeight, font.color, font.headerSpacing, font.spacing, font.listGap]);

  const toggleBook = (id: string) =>
    setSelected((cur) => (cur.includes(id) ? cur.filter((x) => x !== id) : [...cur, id]));

  const title = volumeMode && ordered.length > 1
    ? `Generate Review — Volume Mode (${ordered.length} files)`
    : `Generate Review — ${ordered[0] ? baseName(ordered[0].path) : ""}`;

  const btn = "rounded-[7px] border border-hairline bg-card px-3 py-1.5 text-[12.5px] font-medium text-fg hover:bg-card-hover disabled:opacity-45";

  return (
    <Modal
      label="Generate Review"
      onClose={onClose}
      maxWidth={980}
      maxHeight={860}
      fill
      className="relative flex flex-col gap-3 rounded-[14px] border border-[var(--hairline-strong)] bg-popover p-5 shadow-[var(--shadow)]"
    >
      <div className="flex items-center justify-between gap-3">
        <h2 className="truncate text-[15px] font-semibold text-fg" data-testid="review-title">{title}</h2>
        <button type="button" className={btn} onClick={onClose}>Close</button>
      </div>

      <div className="grid min-h-0 flex-1 grid-cols-[230px_1fr] gap-3">
        <div className="flex min-h-0 flex-col gap-1 overflow-y-auto rounded-[10px] border border-hairline p-2" aria-label="Books">
          {books.map((b) => (
            <label key={b.id} className="flex cursor-pointer items-center gap-2 rounded-[6px] px-1.5 py-1 text-[12.5px] hover:bg-card-hover" title={b.source_path || b.path}>
              <input type="checkbox" checked={selected.includes(b.id)} onChange={() => toggleBook(b.id)} />
              <span className="truncate">{b.title || baseName(b.source_path || b.path)}</span>
            </label>
          ))}
          {volumeMode && ordered.length > 1 && (
            <div className="mt-2 border-t border-hairline pt-2 text-[11.5px] text-muted">
              {ordered.map((b, i) => <div key={b.id} className="truncate">{i + 1}. {baseName(b.path)}</div>)}
            </div>
          )}
        </div>

        <div className="flex min-h-0 flex-col gap-2">
          <div className="flex flex-wrap items-center gap-2 text-[12.5px]" data-testid="review-profile-row">
            <span className="text-muted">Prompt Profile:</span>
            <select
              aria-label="Review prompt profile"
              className="rounded-[6px] border border-hairline bg-card px-2 py-1 text-fg"
              disabled={!builtins.length}
              value={profiles.active}
              onChange={(e) => {
                const next = selectReviewProfile(profiles, e.target.value);
                if (next) writeProfiles(next);
              }}
            >
              {profiles.order.map((name) => <option key={name} value={name}>{name}</option>)}
            </select>
            <input
              aria-label="Profile name"
              className="w-[200px] rounded-[6px] border border-hairline bg-card px-2 py-1 text-fg"
              placeholder="Profile name"
              disabled={!builtins.length}
              value={nameDraft}
              onChange={(e) => setNameDraft(e.target.value)}
              onKeyDown={(e) => {
                if (e.key !== "Enter") return;
                const next = selectReviewProfile(profiles, nameDraft);
                if (next) writeProfiles(next);
              }}
            />
            <button type="button" className={btn} disabled={!builtins.length} onClick={() => writeProfiles(newReviewProfile(profiles))}>+ New</button>
            <button
              type="button"
              className={btn}
              disabled={!builtins.length}
              onClick={() => settle(saveReviewProfile(profiles, nameDraft, activeTexts, builtinNames))}
            >
              💾 Save
            </button>
            {isBuiltin ? (
              <button
                type="button"
                className={btn}
                disabled={!builtins.length}
                title="Reset this built-in profile's review and final prompts to the shipped texts"
                onClick={() => setConfirm({
                  title: "Reset Profile",
                  message: `Reset the built-in '${profiles.active}' review prompt profile to its shipped prompts?`,
                  label: "Reset",
                  run: () => settle(resetReviewProfile(profiles, profiles.active, builtins)),
                })}
              >
                ↺ Reset
              </button>
            ) : (
              <button
                type="button"
                className={btn}
                onClick={() => setConfirm({
                  title: "Delete Profile",
                  message: `Delete the review prompt profile '${profiles.active}'?`,
                  label: "Delete",
                  run: () => settle(deleteReviewProfile(profiles, profiles.active, builtinNames)),
                })}
              >
                🗑️ Delete
              </button>
            )}
          </div>
          <textarea
            aria-label="Review prompt"
            className="h-28 shrink-0 resize-y rounded-[10px] border border-hairline bg-card p-2.5 font-mono text-[12px] text-fg"
            placeholder="Enter the system prompt for the review..."
            readOnly={!builtins.length}
            value={activeTexts.system}
            onChange={(e) => stage({ system: e.target.value })}
          />
          {editing || !reviewHtml ? (
            <textarea
              aria-label="Review output"
              className="min-h-0 flex-1 resize-none rounded-[10px] border border-hairline bg-card p-2.5 text-[13px] text-fg"
              placeholder="Generated review will appear here..."
              value={draft}
              onChange={(e) => setDraft(e.target.value)}
            />
          ) : (
            <div
              aria-label="Review output"
              data-testid="review-rendered"
              className="min-h-0 flex-1 overflow-y-auto rounded-[10px] border border-hairline bg-card p-2.5"
              style={{ fontSize: `${font.size}pt` }}
              dangerouslySetInnerHTML={{ __html: reviewHtml }}
            />
          )}
          <div className="flex items-center gap-2">
            <button type="button" className="text-left text-[12px] text-muted hover:text-fg" onClick={() => setFontOpen((o) => !o)}>
              {fontOpen ? "▼" : "▶"}  Font Settings
            </button>
            <div className="flex-1" />
            {!!draft.trim() && (
              <button type="button" className="text-[12px] text-muted hover:text-fg" onClick={() => setEditing((v) => !v)}>
                {editing ? "Show formatted" : "Edit text"}
              </button>
            )}
          </div>
          {fontOpen && (
            <div className="flex flex-col gap-2 px-2 text-[12px] text-muted" data-testid="review-font-settings">
              <div className="flex flex-wrap items-center gap-1.5">
                Font:
                <input
                  aria-label="Review font"
                  className="w-[200px] rounded-[5px] border border-hairline bg-card px-1.5 py-0.5 text-fg"
                  list="review-font-families"
                  value={font.family}
                  onChange={(e) => setFont("family", e.target.value)}
                />
                <datalist id="review-font-families">
                  {["Segoe UI", "Arial", "Calibri", "Cambria", "Georgia", "Malgun Gothic", "Meiryo", "Microsoft YaHei", "Tahoma", "Times New Roman", "Verdana"].map((f) => <option key={f} value={f} />)}
                </datalist>
                {([["Size:", "size", "pt", 1], ["Line:", "lineHeight", "%", 10]] as const).map(([label, key, suffix, step]) => (
                  <label key={key} className="flex items-center gap-1">
                    {label}
                    <input
                      type="number"
                      aria-label={`Review ${key}`}
                      className="w-[64px] rounded-[5px] border border-hairline bg-card px-1.5 py-0.5 text-fg"
                      min={REVIEW_FONT_RANGES[key][0]}
                      max={REVIEW_FONT_RANGES[key][1]}
                      step={step}
                      value={font[key]}
                      onChange={(e) => {
                        const n = Math.round(Number(e.target.value));
                        const [lo, hi] = REVIEW_FONT_RANGES[key];
                        if (Number.isFinite(n)) setFont(key, Math.min(hi, Math.max(lo, n)));
                      }}
                    />
                    {suffix}
                  </label>
                ))}
                <label className="flex items-center gap-1">
                  Color:
                  <input type="color" aria-label="Review font color" value={/^#[0-9a-fA-F]{6}$/.test(font.color) ? font.color : REVIEW_FONT_DEFAULTS.color} onChange={(e) => setFont("color", e.target.value)} />
                </label>
              </div>
              <div className="flex flex-wrap items-center gap-1.5">
                {([["Header Gap:", "headerSpacing"], ["Paragraph Gap:", "spacing"], ["List Gap:", "listGap"]] as const).map(([label, key]) => (
                  <label key={key} className="flex items-center gap-1">
                    {label}
                    <input
                      type="number"
                      aria-label={`Review ${key}`}
                      className="w-[56px] rounded-[5px] border border-hairline bg-card px-1.5 py-0.5 text-fg"
                      min={REVIEW_FONT_RANGES[key][0]}
                      max={REVIEW_FONT_RANGES[key][1]}
                      value={font[key]}
                      onChange={(e) => {
                        const n = Math.round(Number(e.target.value));
                        const [lo, hi] = REVIEW_FONT_RANGES[key];
                        if (Number.isFinite(n)) setFont(key, Math.min(hi, Math.max(lo, n)));
                      }}
                    />
                    px
                  </label>
                ))}
                <button type="button" className={btn} onClick={resetFont}>↺ Reset</button>
              </div>
            </div>
          )}
        </div>
      </div>

      <div className="flex flex-wrap items-center gap-x-4 gap-y-2 text-[12.5px]">
        <span className="flex items-center gap-2" title={"When enabled, includes both the first and last chapters (50/50 split) for a comprehensive review.\nWhen disabled, only sends chapters from the beginning."}>
          <Toggle label="50/50 Split Mode" checked={spoiler} onChange={(v) => setValue("review_spoiler_mode", v)} />50/50 Split Mode
        </span>
        <span className="flex items-center gap-2" title={"When enabled, splits the book into multiple chunks and reviews each\nseparately, then sends a Final Review prompt to synthesize all chunk\nreviews into one comprehensive review.\n\nThis allows reviewing the ENTIRE book regardless of token limits.\nWorks with Spoiler Mode enabled (spoiler logic applies per-chunk)."}>
          <Toggle label="Full Review Mode" checked={chunkMode} onChange={(v) => setValue("review_chunk_mode", v)} />Full Review Mode
        </span>
        <span className="flex items-center gap-2" title={"Treat all selected files as one continuous book and generate one review.\nFiles start in numerical filename order (for example, Volume 2 before Volume 10).\nThe combined review is saved in every volume under review/combined_review/."}>
          <Toggle label="Volume Mode" checked={volumeMode} onChange={(v) => setValue("review_volume_mode", v)} />Volume Mode
        </span>
        {volumeMode && ordered.length > 1 && (
          <button
            type="button"
            className={btn}
            title="Change Volume Mode file order with drag and drop, Move Up/Down, or numerical sorting"
            onClick={() => setOrderOpen(true)}
          >
            ↕ File Order…
          </button>
        )}
        {chunkMode && (
          <>
            <span className="flex items-center gap-2" title={"When enabled, each chunk review is wrapped with header/footer markers\nindicating the chapter range (e.g. === CHUNK REVIEW: ch1 → ch5 ===).\nDisable to send raw chunk reviews without markers."}>
              <Toggle label="Wrap Chunks" checked={wrap} onChange={(v) => setValue("review_chunk_wrap", v)} />Wrap Chunks
            </span>
            <button type="button" className={btn} title="Edit the Final Review synthesis prompt used in Chunk Mode" onClick={() => setFinalOpen((o) => !o)}>
              📝 Final Prompt
            </button>
          </>
        )}
        <span className="text-muted" data-testid="review-tokens">{inputs.length ? tokensLabel(state?.tokens) : ""}</span>
      </div>

      {chunkMode && finalOpen && (
        <div className="flex flex-col gap-1.5">
          <textarea
            aria-label="Final review prompt"
            className="h-36 resize-y rounded-[10px] border border-hairline bg-card p-2.5 font-mono text-[12px] text-fg"
            placeholder="Enter the final review synthesis prompt..."
            readOnly={!builtins.length}
            value={activeTexts.final}
            onChange={(e) => stage({ final: e.target.value })}
          />
          <div>
            <button
              type="button"
              className={btn}
              disabled={!builtins.length}
              title="Put the shipped final prompt of this profile (the Default one for your own profiles) in the editor"
              onClick={() => stage({ final: (builtins.find((b) => b.name === profiles.active) ?? builtins[0])?.final ?? "" })}
            >
              ↺ Reset to Default
            </button>
          </div>
        </div>
      )}

      {error && <div className="text-[12px] text-danger">{error}</div>}

      <div className="flex flex-wrap items-center gap-2">
        <button
          type="button"
          disabled={!inputs.length || running}
          onClick={() => start(false)}
          className="rounded-[7px] bg-accent px-4 py-1.5 text-[12.5px] font-semibold text-white disabled:opacity-45"
        >
          {startLabel(volumeMode && inputs.length > 1)}
        </button>
        {showReviewAll(inputs.length, volumeMode) && (
          <button
            type="button"
            disabled={running}
            onClick={() => start(true)}
            title="Generate reviews for all selected EPUBs"
            className="rounded-[7px] bg-[#6f42c1] px-4 py-1.5 text-[12.5px] font-semibold text-white disabled:opacity-45"
          >
            📚 Review all Files
          </button>
        )}
        {reviewRunning && <span className="text-[12px] text-muted">{currentJob?.phase}…</span>}
        <div className="flex-1" />
        {notice && <span className="text-[12px] text-muted">{notice}</span>}
        <button type="button" className={btn} disabled={!inputs.length} onClick={() => void save()}>💾 Save</button>
        <button type="button" className={btn} disabled={!inputs.length} onClick={() => void del()}>🗑️ Delete</button>
        {state?.latest_backup && (
          <button type="button" className={btn} onClick={restore}>↩️ Restore</button>
        )}
      </div>

      <ConfirmModal
        open={!!confirm}
        title={confirm?.title ?? ""}
        message={confirm?.message ?? ""}
        confirmLabel={confirm?.label ?? "Yes"}
        onConfirm={() => {
          const c = confirm;
          setConfirm(null);
          c?.run();
        }}
        onCancel={() => setConfirm(null)}
      />
      <ConfirmModal
        open={!!profileError}
        title={profileError?.title ?? ""}
        message={profileError?.text ?? ""}
        confirmLabel="OK"
        onConfirm={() => setProfileError(null)}
        onCancel={() => setProfileError(null)}
      />
      {orderOpen && (
        <VolumeOrderModal
          items={ordered.map((b) => ({ id: b.id, path: b.path, mtime: b.mtime ?? 0 }))}
          onApply={(ids) => setCustomOrder(ids)}
          onClose={() => setOrderOpen(false)}
        />
      )}
    </Modal>
  );
}
