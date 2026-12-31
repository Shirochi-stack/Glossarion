// "Manga Options": the detector / OCR / cleaning choices that decide what the manga pipeline needs, with
// each choice's availability and download size (engine: GET /api/manga/options). Opened from the Manga
// Studio header and from the dependency screen, so a user can pick image-edit cleaning or a cloud OCR
// before downloading anything. Everything else (typesetting, fonts ...) stays in Settings > Manga.
import { useCallback, useEffect, useRef, useState, type ReactNode } from "react";
import { FolderOpen, SlidersHorizontal, X } from "lucide-react";
import type { MangaOptionChoice, MangaOptionsView, SettingMeta } from "../../lib/api";
import { pickPaths } from "../../lib/platform";
import { SelectDropdown, SettingControl, Toggle, useDismiss, type SelectOption } from "../../components/controls";
import { HelpText } from "../../components/HelpTip";
import { SHORT_HINTS, SHORT_MANGA_CHOICES, shortLine } from "../../lib/shortDescriptions";
import { useSettings } from "../../state/settings";
import { useWorkspace } from "../../state/workspace";
import { formatMb } from "./format";

/** PySide6's default image-edit cleaning prompt (shown as the placeholder of the system prompt field). */
export const DEFAULT_IMAGE_EDIT_PROMPT =
  "Remove the written text from this image. Redraw only the areas it covered to match their immediate surroundings. " +
  "Keep speech-bubble outlines, text-box borders, panel frames, other artwork, and image dimensions unchanged. " +
  "Do not add text. Return only the edited image.";

const K = {
  bubbles: "manga_settings.ocr.bubble_detection_enabled",
  detector: "manga_settings.ocr.detector_type",
  rtdetrVariant: "manga_settings.ocr.rtdetr_onnx_variant",
  bubbleModelPath: "manga_settings.ocr.bubble_model_path",
  ocrProvider: "manga_ocr_provider",
  googleCreds: "google_vision_credentials",
  azureKey: "azure_vision_key",
  azureEndpoint: "azure_vision_endpoint",
  azureDocKey: "azure_document_intelligence_key",
  azureDocEndpoint: "azure_document_intelligence_endpoint",
  rapidLang: "rapidocr_language",
  skipInpaint: "manga_skip_inpainting",
  inpaintMethod: "manga_inpaint_method",
  localInpaint: "manga_local_inpaint_model",
  useCustomEdit: "use_custom_image_edit_endpoint",
  customEditEndpoint: "custom_image_edit_endpoint",
  customEditModel: "custom_image_edit_model",
  customEditPrompt: "custom_image_edit_system_prompt",
  replicateKey: "replicate_api_key",
  cloudModel: "manga_settings.cloud_inpaint_model",
  cloudVersion: "manga_settings.cloud_custom_version",
  cloudPrompt: "manga_settings.cloud_inpaint_prompt",
  cloudTimeout: "manga_settings.cloud_timeout",
} as const;

/** Second line of a choice: why it is unavailable, else its download size, else its description. */
function choiceDetail(c: MangaOptionChoice): string | undefined {
  if (!c.available) return c.reason || "Not available on this system";
  if (c.download_bytes > 0) return `${formatMb(c.download_bytes)} download`;
  return shortLine(c.description ?? "", SHORT_MANGA_CHOICES[c.value]) || undefined;
}

const toSelectOptions = (choices: MangaOptionChoice[]): SelectOption[] =>
  choices.map((c) => ({ value: c.value, label: c.label, disabled: !c.available, detail: choiceDetail(c), title: c.available ? c.description : undefined }));

function textMeta(key: string, label: string, opts: { secret?: boolean; type?: string; min?: number; max?: number } = {}): SettingMeta {
  return {
    key, label, tooltip: "", type: opts.type ?? "str", default: "", choices: null,
    min: opts.min ?? null, max: opts.max ?? null, category: "", subtab: "", section: "", group: "",
    hidden: false, readonly: "", secret: !!opts.secret,
  };
}

/** A short choice list as radio rows (label, size or reason, disabled when unavailable). */
function ChoiceList({ label, choices, value, onChange }: {
  label: string; choices: MangaOptionChoice[]; value: string; onChange: (v: string) => void;
}) {
  return (
    <div role="radiogroup" aria-label={label} className="space-y-1">
      {choices.map((c) => {
        const detail = choiceDetail(c);
        return (
          <label
            key={c.value}
            title={!c.available ? detail : c.description}
            className={`flex items-start gap-2 rounded-[7px] border px-2.5 py-1.5 text-[12.5px] ${
              c.value === value ? "border-accent/40 bg-accent-soft" : "border-hairline bg-field"
            } ${c.available ? "cursor-pointer" : "cursor-not-allowed opacity-50"}`}
          >
            <input
              type="radio"
              name={label}
              value={c.value}
              checked={c.value === value}
              disabled={!c.available}
              onChange={() => onChange(c.value)}
              className="mt-0.5 accent-[var(--accent)]"
              aria-label={c.label}
            />
            <span className="min-w-0 flex-1">
              <span className="block text-fg">{c.label}</span>
              {detail && <span className="block text-[11px] text-muted">{detail}</span>}
            </span>
          </label>
        );
      })}
    </div>
  );
}

/** `inline`: a small control (number, dropdown) at the right edge of the label's line when it fits there. */
function Row({ label, hint, short, status, inline = false, children }: {
  label: string; hint?: string; short?: string; status?: string; inline?: boolean; children: ReactNode;
}) {
  return (
    <div className={inline ? "flex flex-wrap items-center gap-x-3 gap-y-1" : "space-y-1"}>
      <div className="min-w-0 grow basis-36">
        <HelpText label={label} full={hint} short={short} line={status} labelClass="text-[12px] font-medium text-fg" />
      </div>
      <div className={inline ? "flex max-w-full" : ""}>{children}</div>
    </div>
  );
}

function ToggleRow({ label, checked, onChange, hint, short }: { label: string; checked: boolean; onChange: (v: boolean) => void; hint?: string; short?: string }) {
  return (
    <Row label={label} hint={hint} short={short} inline>
      <Toggle label={label} checked={checked} onChange={onChange} />
    </Row>
  );
}

function Section({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="space-y-2.5 border-t border-hairline pt-3 first:border-t-0 first:pt-0">
      <h3 className="text-[11px] font-semibold uppercase tracking-wider text-muted">{title}</h3>
      {children}
    </section>
  );
}

/** The options form. `onChanged` runs after each saved change (the caller re-checks the dependencies). */
export function MangaOptionsForm({ onChanged }: { onChanged?: () => void }) {
  const api = useWorkspace((s) => s.api);
  const setWorkspace = useWorkspace((s) => s.setWorkspace);
  const [view, setView] = useState<MangaOptionsView | null>(null);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    if (!api) return;
    try {
      setView(await api.mangaOptions());
      setError(null);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  }, [api]);

  useEffect(() => { void load(); }, [load]);

  const set = async (key: string, value: unknown) => {
    if (!api) return;
    setView((v) => (v ? { ...v, values: { ...v.values, [key]: value } } : v));
    try {
      await api.patch({ [key]: value });
      await load();
      onChanged?.();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  };

  const str = (key: string) => {
    const v = view?.values[key];
    return v == null ? "" : String(v);
  };
  const bool = (key: string) => Boolean(view?.values[key]);
  const text = (key: string, label: string, opts: Parameters<typeof textMeta>[2] & { placeholder?: string } = {}) => (
    <SettingControl
      meta={textMeta(key, label, opts)}
      value={view?.values[key] ?? ""}
      locked={false}
      placeholder={opts.placeholder}
      onChange={(v) => void set(key, v)}
    />
  );
  const browse = async (key: string, name: string, extensions: string[]) => {
    const [picked] = await pickPaths({ filters: [{ name, extensions }] });
    if (picked) void set(key, picked);
  };

  if (!view) {
    return (
      <div className="p-4 text-[12.5px] text-muted">
        {error ? <span className="text-danger">{error}</span> : "Loading manga options…"}
      </div>
    );
  }

  const detector = str(K.detector);
  const provider = str(K.ocrProvider);
  const method = str(K.inpaintMethod);
  const skipInpaint = bool(K.skipInpaint);
  const cloudModel = str(K.cloudModel);

  const replicateFields = (
    <>
      {text(K.replicateKey, "Replicate API key", { secret: true })}
      <Row label="Cloud model" inline>
        <SelectDropdown
          label="Cloud inpainting model"
          options={toSelectOptions(view.cloud_inpaint_models)}
          value={cloudModel}
          onChange={(v) => void set(K.cloudModel, v)}
        />
      </Row>
      {cloudModel === "custom" && <Row label="Custom model version">{text(K.cloudVersion, "Custom model version")}</Row>}
      <Row label="Cloud prompt">{text(K.cloudPrompt, "Cloud inpainting prompt")}</Row>
      <Row label="Timeout (seconds)" inline>{text(K.cloudTimeout, "Cloud timeout", { type: "int", min: 1 })}</Row>
    </>
  );

  return (
    <div className="space-y-3 p-4 [--field-h:28px]">
      {error && <div className="rounded-[7px] bg-danger/10 px-3 py-1.5 text-[12px] text-danger">{error}</div>}

      <Section title="Bubble detection">
        <ToggleRow label="Detect speech bubbles" checked={bool(K.bubbles)} onChange={(v) => void set(K.bubbles, v)} />
        {bool(K.bubbles) && (
          <>
            <Row label="Detector">
              <ChoiceList label="Detector" choices={view.detector_types} value={detector} onChange={(v) => void set(K.detector, v)} />
            </Row>
            {detector === "rtdetr_onnx" && (
              <Row label="RT-DETR ONNX export">
                <ChoiceList
                  label="RT-DETR ONNX export"
                  choices={view.rtdetr_variants}
                  value={str(K.rtdetrVariant)}
                  onChange={(v) => void set(K.rtdetrVariant, v)}
                />
              </Row>
            )}
            {detector === "yolo" && (
              <Row label="YOLOv8 model" hint="TorchScript export of the model, run on the PyTorch download.">
                <ChoiceList
                  label="YOLOv8 model"
                  choices={view.yolo_models}
                  value={view.yolo_model}
                  onChange={(v) => void set(K.bubbleModelPath, v)}
                />
              </Row>
            )}
            {detector === "custom" && (
              <Row label="Custom model path">
                <div className="flex items-center gap-2">
                  {text(K.bubbleModelPath, "Custom bubble model path")}
                  <button
                    type="button"
                    aria-label="Browse for a bubble model"
                    onClick={() => void browse(K.bubbleModelPath, "Detector models", ["onnx", "pt", "pth", "safetensors"])}
                    className="rounded-[7px] border border-hairline bg-card p-2 text-muted hover:bg-card-hover hover:text-fg"
                  >
                    <FolderOpen size={13} />
                  </button>
                </div>
              </Row>
            )}
          </>
        )}
      </Section>

      <Section title="OCR">
        <SelectDropdown
          label="OCR provider"
          options={toSelectOptions(view.ocr_providers)}
          value={provider}
          onChange={(v) => void set(K.ocrProvider, v)}
        />
        {provider === "google" && (
          <Row label="Google Cloud Vision credentials" hint="Path to a service-account JSON file.">
            <div className="flex items-center gap-2">
              {text(K.googleCreds, "Google Cloud Vision credentials")}
              <button
                type="button"
                aria-label="Browse for the credentials file"
                onClick={() => void browse(K.googleCreds, "Service account JSON", ["json"])}
                className="rounded-[7px] border border-hairline bg-card p-2 text-muted hover:bg-card-hover hover:text-fg"
              >
                <FolderOpen size={13} />
              </button>
            </div>
          </Row>
        )}
        {provider === "azure" && (
          <>
            <Row label="Azure Computer Vision key">{text(K.azureKey, "Azure Computer Vision key", { secret: true })}</Row>
            <Row label="Azure Computer Vision endpoint">{text(K.azureEndpoint, "Azure Computer Vision endpoint")}</Row>
          </>
        )}
        {provider === "azure-document-intelligence" && (
          <>
            <Row label="Azure Document Intelligence key">
              {text(K.azureDocKey, "Azure Document Intelligence key", { secret: true })}
            </Row>
            <Row label="Azure Document Intelligence endpoint">
              {text(K.azureDocEndpoint, "Azure Document Intelligence endpoint")}
            </Row>
          </>
        )}
        {provider === "rapidocr" && (
          <Row label="RapidOCR language">
            <ChoiceList
              label="RapidOCR language"
              choices={view.rapidocr_languages}
              value={str(K.rapidLang)}
              onChange={(v) => void set(K.rapidLang, v)}
            />
          </Row>
        )}
      </Section>

      <Section title="Cleaning (text removal)">
        <ToggleRow
          label="Skip inpainting"
          checked={skipInpaint}
          onChange={(v) => void set(K.skipInpaint, v)}
          hint="Keep the original artwork under the text; nothing is redrawn."
        />
        {!skipInpaint && (
          <>
            <Row label="Method">
              <ChoiceList label="Cleaning method" choices={view.inpaint_methods} value={method} onChange={(v) => void set(K.inpaintMethod, v)} />
            </Row>
            {(method === "local" || method === "hybrid") && (
              <Row label="Local inpainting model" inline>
                <SelectDropdown
                  label="Local inpainting model"
                  options={toSelectOptions(view.local_inpaint_models)}
                  value={str(K.localInpaint)}
                  onChange={(v) => void set(K.localInpaint, v)}
                />
              </Row>
            )}
            {(method === "local" || method === "hybrid") && view.local_model_file && (
              <Row
                label="Model file"
                status={str(view.local_model_file.key) ? "Runs as a LaMa-style ONNX inpainter (image 0-1, mask 0/1)." : view.local_model_file.note}
              >
                <div className="flex items-center gap-2">
                  {text(view.local_model_file.key, "Inpainting model file")}
                  <button
                    type="button"
                    aria-label="Browse for an inpainting model"
                    onClick={() => view.local_model_file && void browse(view.local_model_file.key, "ONNX inpainting models", ["onnx"])}
                    className="rounded-[7px] border border-hairline bg-card p-2 text-muted hover:bg-card-hover hover:text-fg"
                  >
                    <FolderOpen size={13} />
                  </button>
                </div>
              </Row>
            )}
            {method === "api" && (
              <>
                <ToggleRow
                  label="Use a custom image edit endpoint"
                  checked={bool(K.useCustomEdit)}
                  onChange={(v) => void set(K.useCustomEdit, v)}
                  short={SHORT_HINTS.manga_custom_edit_endpoint}
                  hint="Off or blank: the Image Gen / Edit key pool is used, or the main model when that pool is off."
                />
                {bool(K.useCustomEdit) && (
                  <>
                    <Row label="Endpoint URL">{text(K.customEditEndpoint, "Image edit endpoint URL")}</Row>
                    <Row label="Model">{text(K.customEditModel, "Image edit model")}</Row>
                  </>
                )}
                <Row label="System prompt">
                  {text(K.customEditPrompt, "Image edit system prompt", { placeholder: DEFAULT_IMAGE_EDIT_PROMPT })}
                </Row>
              </>
            )}
            {(method === "cloud" || method === "hybrid") && replicateFields}
          </>
        )}
      </Section>

      <div className="flex flex-wrap items-center justify-between gap-2 border-t border-hairline pt-3 text-[12px]">
        <span className={view.download_bytes > 0 ? "text-fg" : "text-muted"}>
          {view.download_bytes > 0
            ? `Local downloads needed for these settings: ${formatMb(view.download_bytes)}`
            : "No local downloads needed for these settings."}
        </span>
        <button
          type="button"
          onClick={() => {
            setWorkspace("settings");
            useSettings.getState().setCategory("extraction", "Manga");
          }}
          className="rounded-[7px] border border-hairline bg-card px-2.5 py-1 text-[12px] font-medium text-fg hover:bg-card-hover"
        >
          All manga settings…
        </button>
      </div>
    </div>
  );
}

/** Header button + popover with the options form; closes on an outside click and on Escape. */
export function MangaOptionsButton({ onChanged }: { onChanged?: () => void }) {
  const [open, setOpen] = useState(false);
  const buttonRef = useRef<HTMLButtonElement>(null);
  const popRef = useRef<HTMLDivElement>(null);
  useDismiss(open, () => setOpen(false), [buttonRef, popRef]);

  return (
    <div className="relative">
      <button
        ref={buttonRef}
        type="button"
        aria-expanded={open}
        onClick={() => setOpen((v) => !v)}
        className={`inline-flex items-center gap-1.5 rounded-[7px] border px-2.5 py-1.5 text-[12px] font-medium transition-colors ${
          open ? "border-accent/40 bg-accent-soft text-accent" : "border-hairline bg-card text-fg hover:bg-card-hover"
        }`}
      >
        <SlidersHorizontal size={13} />
        <span>Manga Options</span>
      </button>
      {open && (
        <div
          ref={popRef}
          role="dialog"
          aria-label="Manga Options"
          className="absolute right-0 top-full z-50 mt-2 max-h-[75vh] w-[480px] max-w-[calc(100vw-2rem)] overflow-y-auto rounded-[12px] border border-[var(--hairline-strong)] bg-popover shadow-[var(--shadow)]"
        >
          <div className="flex items-center justify-between border-b border-hairline px-4 py-2.5">
            <span className="text-[13px] font-semibold text-fg">Manga Options</span>
            <button
              type="button"
              aria-label="Close Manga Options"
              onClick={() => setOpen(false)}
              className="rounded p-1 text-muted hover:bg-card-hover hover:text-fg"
            >
              <X size={14} />
            </button>
          </div>
          <MangaOptionsForm onChanged={onChanged} />
        </div>
      )}
    </div>
  );
}
