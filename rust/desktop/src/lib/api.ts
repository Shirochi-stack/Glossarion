import type { Connection } from "./platform";

export interface SettingMeta {
  key: string;
  label: string;
  tooltip: string;
  type: string;
  widget?: string;
  /** The word after a slider's number ("characters"). */
  unit?: string;
  managed_by?: string;
  default: unknown;
  choices: unknown[] | null;
  min: number | null;
  max: number | null;
  category: string;
  subtab: string;
  section: string;
  group: string;
  hidden: boolean;
  readonly: string;
  secret: boolean;
}

export interface SubTab {
  title: string;
  settings: SettingMeta[];
}

/** Settings > Import Config: what to import and which Glossarion key to decrypt `ENC:` keys with. */
export interface ConfigImportRequest {
  /** The parsed file (browser tab), or leave out and give `source_path`. */
  config?: Record<string, unknown>;
  /** The picked config.json; the engine reads it and looks for Glossarion's key file beside it. */
  source_path?: string;
  /** Glossarion's key file (.glossarion_key / glossarion_key.txt) the user chose. */
  key_file?: string;
  /** The key file's text, when only its contents are available (browser tab). */
  fernet_key?: string;
}

/** One editable glossary prompt placeholder (Glossary > Edit placeholder text…). */
export interface PlaceholderEditorItem {
  name: string;
  default: string;
  text: string;
  stored: boolean;
  note: string;
  conditions: string[];
  saved_conditions: string[];
  default_conditions: string[];
  locked: string[];
  options: Array<{ label: string; value: string }>;
  status: Array<{ label: string; active: boolean; unmet: string[] }>;
  refinement_only: boolean;
  /** The {tokens} the text may contain (Interactive Images placeholders). */
  tokens?: string[];
}

export interface ConfigImportResult {
  imported: number;
  backup: string;
  /** `ENC:` places no Glossarion key decrypted; they were left out. */
  skipped_encrypted?: string[];
  /** `ENC:` places decrypted with Glossarion's key. */
  decrypted?: string[];
  key_source?: string | null;
}
export interface Category {
  id: string;
  title: string;
  icon: string;
  subtabs: SubTab[];
}
export interface Taxonomy {
  categories: Category[];
  hidden: SettingMeta[];
  total: number;
}
export interface SettingState {
  locked: string;
  visible: boolean;
}
export type StateMap = Record<string, SettingState>;
export interface ConfigView {
  config: Record<string, unknown>;
  state: StateMap;
  path: string;
}
export interface BackupInfo {
  name: string;
  mtime: number | null;
  size: number | null;
}
export interface PatchResult {
  applied: Record<string, unknown>;
  state: StateMap;
  backup: BackupInfo | null;
}

export interface BookCard {
  id: string;
  name: string;
  title: string;
  author?: string;
  path: string;
  source_path?: string;
  output_folder: string;
  format: string;
  status: "translating" | "completed" | "ready" | "manga";
  is_in_progress: boolean;
  total_chapters: number;
  completed_chapters: number;
  failed_chapters: number;
  pending_chapters: number;
  percent: number;
  size: number;
  mtime: number;
  target_lang: string;
  cover_url: string | null;
  accent: string;
}

/** The "🔄 Update EPUB…" confirmation summary (engine `source_update::UpdatePlan`). */
export interface SourceUpdatePlan {
  source_path: string;
  new_path: string;
  output_dir: string;
  backup_path: string;
  old_chapters: number;
  new_chapters: number;
  kept: number;
  new: number;
  missing: number;
  missing_files: string[];
  old_name: string;
  new_name: string;
  backup_name: string;
  text: string;
}

/** "" (a Current row before a pick), new (green), overwritten (orange), deleted (red), unchanged. */
export type SourceUpdateFileStatus = "" | "new" | "overwritten" | "deleted" | "unchanged";

/** One HTML/XHTML file of a "+ Update EPUB" panel (engine `source_update::FileRow`). */
export interface SourceUpdateFileRow {
  /** The spine href. */
  name: string;
  status: SourceUpdateFileStatus;
  /** The matched file's href on the other side ("" when none). */
  counterpart: string;
  /** The current chapter's status ("" when not started). */
  translation: string;
  /** Spine index. */
  position: number;
}

/** The "+ Update EPUB" tab's two panels (engine `source_update::Comparison`). */
export interface SourceUpdateComparison {
  source_path: string;
  new_path: string;
  output_dir: string;
  current: SourceUpdateFileRow[];
  after: SourceUpdateFileRow[];
  /** The plan Update applies (null before a file is picked). */
  plan: SourceUpdatePlan | null;
  new: number;
  overwritten: number;
  deleted: number;
  unchanged: number;
  overwritten_translated: number;
  /** "N new · N overwritten · N deleted · N unchanged" ("" before a pick). */
  counts_text: string;
  /** The orange warning line ("" when nothing is overwritten). */
  warning_text: string;
  /** The one confirmation before Update. */
  confirm_text: string;
}

export interface SourceUpdateResult {
  plan: SourceUpdatePlan;
  backup_path: string;
  rows: { kept: number; added: number; removed: number; chunks_cleared: number };
  message: string;
}

export interface JobInfo {
  id: string;
  kind: "translate" | "glossary" | "qa" | "compile" | string;
  inputs: string[];
  state: "queued" | "running" | "waiting" | "stopping" | "done" | "failed" | "stopped";
  phase: string;
  error: string | null;
  outputs: string[];
  progress: { total?: number; completed?: number; in_progress?: number; failed?: number; path?: string };
  created: number;
  started: number | null;
  finished: number | null;
  /** What a "waiting" job asks: about its videos (`isVideoQuestion`), or the glossary review (`path`). */
  question: ({ type?: string; path?: string; kind?: string } & Record<string, unknown>) | null;
}

export interface JobsSnapshot {
  current: JobInfo | null;
  queue: JobInfo[];
  history: JobInfo[];
}

export interface ProfileItem {
  name: string;
  content: string;
  /** Can't be deleted: "Delete" resets it to its built-in text. */
  protected: boolean;
  /** One of PySide6's built-in profiles (listed first, in PySide6's order). */
  builtin?: boolean;
  /** A built-in profile whose saved text differs from the built-in text. */
  modified?: boolean;
}

export interface ProfilesView {
  profiles: string[];
  items?: ProfileItem[];
  active: string;
  prompt: string;
}

export interface ModelItem {
  id: string;
  provider: string;
  polled: boolean;
  custom: boolean;
}

export interface ProviderSummary {
  id: string;
  label: string;
  total: number;
  polled: number;
  polled_at?: number | null;
  status: string;
  requires_api_key?: boolean;
}

export interface RouteReadiness {
  provider: string;
  needs_api_key: boolean;
  has_key: boolean;
  needs_google_creds: boolean;
  google_creds_text: string;
  logins: string[];
}

export interface ProviderManifest {
  id: string;
  name: string;
  adapter:
    | "openai_compatible"
    | "anthropic"
    | "gemini"
    | "authcd"
    | "authgem"
    | "authgpt"
    | "authnd"
    | "opera"
    | "google_translate_free"
    | "xai"
    | "azure"
    | "vertex"
    | "cohere"
    | "ai21"
    | "replicate"
    | "alephalpha"
    | "huggingface"
    | "deepl"
    | "google_translate"
    | "ollama_pull"
    | "kobold_pull"
    | "authds"
    | "authchatgpt"
    | "authgrok"
    | "authnan"
    | "authgem_vertex"
    | "antigravity"
    | "authza"
    | "ocagy"
    | "autharena"
    | "search_gemini";
  base_url: string;
  models_endpoint?: string;
  api_key_header?: string;
  api_key_prefix?: string;
  supports_streaming?: boolean;
  supports_reasoning?: boolean;
  default_models: string[];
  aliases?: string[];
  route_prefixes?: string[];
  model_prefix?: string | null;
  poll_models?: boolean;
  requires_api_key?: boolean;
  enabled?: boolean;
  builtin?: boolean;
  /** Always streams the chat, even with streaming off (NanoGPT). */
  force_stream?: boolean;
  /** Set on a numbered sign-in (authgpt2): the provider it was added from. */
  account_of?: string;
  account_number?: number | null;
}

export interface AuthStatus {
  ok: boolean;
  provider?: string;
  kind?: string;
  logged_in?: boolean;
  needs_login?: boolean;
  account?: string | null;
  expires_at?: number | null;
  has_refresh_token?: boolean;
  token_path?: string;
  error?: string;
  /** Google sign-in: another program is using its browser, so ask before a sign-out. */
  logout_warning?: string | null;
  /** Grok device login: a code is waiting for approval. */
  pending?: boolean;
  login_error?: string | null;
  user_code?: string;
  verification_uri?: string;
  auth_url?: string;
  expires_in?: number;
}

export interface AuthStart {
  ok: boolean;
  provider?: string;
  auth_url?: string;
  manual_url?: string | null;
  state?: string;
  redirect_uri?: string;
  user_code?: string;
  verification_uri?: string;
  expires_in?: number;
  pending?: boolean;
  token?: string;
  /** What a browser sign-in (AuthGem Google Login) reports when it ends. */
  message?: string;
  status?: AuthStatus;
  error?: string;
}

export interface ModelsView {
  models: ModelItem[] | string[];
  active: string;
  providers?: ProviderSummary[];
  route?: RouteReadiness;
  removed?: string[];
  polled_total?: number;
  last_poll_ts?: number | null;
  cache_ttl_secs?: number;
  poll_summary?: string;
}

export interface PoolKeyEntry {
  index: number;
  uid?: string;
  name: string;
  provider?: string;
  model: string;
  api_key_masked: string;
  has_key: boolean;
  enabled: boolean;
  custom_endpoint: string;
  use_individual_endpoint: boolean;
  temperature?: number | null;
  reasoning_effort?: string;
  thinking_budget?: number | null;
  max_output_tokens?: number | null;
  cooldown_secs?: number | null;
  api_call_delay_ms?: number | null;
  api_call_delay_max_ms?: number | null;
  disabled_contexts?: string[];
  times_used?: number;
  last_test_ok?: boolean | null;
  last_test_message?: string;
  last_test_at?: number | null;
}

export interface KeyPoolInfo {
  id: string;
  title: string;
  description: string;
  config_key: string;
  toggle_key: string;
  enabled: boolean;
  entries: PoolKeyEntry[];
}

export interface KeyPoolsView {
  main_api_key_masked: string;
  has_main_api_key: boolean;
  force_key_rotation: boolean;
  rotation_frequency: number;
  pools: KeyPoolInfo[];
}

export interface ProgressChapter {
  key: string;
  title: string;
  subtitle?: string;
  status: string;
  qa_failed: boolean;
  qa_issues: string[];
  /** "Ignore QA failure": status stays qa_failed (issues kept); treated as completed. */
  qa_ignored?: boolean;
  model: string;
  chunks: number;
  output_file: string;
  refinement_status?: string;
  refinement_model?: string;
  refined_at?: number | null;
  refinement_error?: string;
  unrefined_backup_file?: string;
  glossary_extracted?: boolean;
  glossary_terms?: number;
  glossary_model?: string;
  /** RPG Maker game files sent in several requests: the rows below the file. */
  chunk_rows?: ProgressChunkRow[];
}

/** One request of a game file; `key` selects it for Retranslate Selected. */
export interface ProgressChunkRow {
  key: string;
  number: number;
  total: number;
  status: string;
  model: string;
}

export interface LogEntry {
  id?: number;
  seq: number;
  job_id?: string | null;
  book_id?: string | null;
  stage?: string;
  level?: string;
  category?: string;
  text: string;
  detail?: unknown;
  ts: number;
}

export interface LogsResponse {
  logs: LogEntry[];
  total: number;
  has_more: boolean;
  boot_id: string;
  latest_seq?: number;
}

export interface SdlxliffSegment {
  id: string;
  source: string;
  target: string;
}

export interface SdlxliffPieceSummary {
  index: number;
  label: string;
  header: string;
  output_name: string;
  progress_key: string;
  status_color: "green" | "yellow" | "purple" | "red" | "pink";
  red_count: number;
  yellow_count: number;
  purple_count: number;
  source_count: number;
  target_count: number;
  /** PySide6's chapter list entry, `[NNN] Ch.N | S -> T` (source units -> output units). */
  sidebar_label?: string;
  completed: boolean;
}

export interface SdlxliffRowIssue {
  id: string;
  category: string;
  label: string;
  token: string;
  expected: string;
}

export interface SdlxliffReviewRow {
  row_index: number;
  tag_label: string;
  /** PySide6's per-entry HTML counter of each side (`p`, `p(2)`, `h2(2)`; `text(N)` for untagged text; empty when that side is missing). */
  source_tag_label?: string;
  target_tag_label?: string;
  /** The translation is text outside any paragraph/heading tag (often leaked model reasoning). */
  untagged?: boolean;
  source: string;
  target: string;
  target_original: string;
  status: "green" | "yellow" | "purple" | "red" | string;
  reason: string;
  issues?: SdlxliffRowIssue[];
  mt_preview: string;
  mt_error: string;
}

export interface SdlxliffPieceDetail extends SdlxliffPieceSummary {
  output_path: string;
  notepad_html: string;
  notepad_text: string;
  rows: SdlxliffReviewRow[];
}

/** What every row action of the SDLXLIFF review answers: the status line text, the chapter's sidebar row and the reloaded chapter. */
export interface SdlxliffPieceResponse {
  status: string;
  message?: string;
  summary: SdlxliffPieceSummary;
  piece: SdlxliffPieceDetail;
  result?: { translated: number; error: string; message: string };
}

/** A name of the tracker; `id` is its tracker key. */
export interface RelationsName {
  id: string;
  raw_name: string;
  label: string;
  /** False: not (or no longer) in the glossary. */
  listed?: boolean;
}

export interface RelationsNode extends RelationsName {
  gender: string;
  degree: number;
  listed: boolean;
  gender_only: boolean;
  /** The description written at the shown chapter. */
  description?: string | null;
}

export interface RelationsEdge {
  a: string;
  b: string;
  /** The label as drawn, and who is what to whom. */
  text: string;
  lines: string[];
  changed: boolean;
  /** One of the two is another name of the other (`main`). */
  same_character?: boolean;
  main: string | null;
}

/** Where the names stand and where along its line each label has room, in the order asked. */
export interface RelationsArrangement {
  positions: [number, number][];
  spots: (number | null)[];
  /** Too many lines to make room for every label: only those of the Focus character have a spot. */
  capped: boolean;
}

/** The Relations & Gender Tracker window at a chapter (`/api/relations/graph`). */
export interface RelationsGraph {
  found: boolean;
  message: string;
  nodes: RelationsNode[];
  edges: RelationsEdge[];
  /** Every chapter's names and relations: what the picture is laid out by. */
  arrange: { nodes: { id: string; label: string }[]; edges: { a: string; b: string; text: string }[] };
  chapters: [number, number] | null;
  view: { hidden: string[]; show_relations: boolean; show_gender: boolean };
  /** Every name drawn at some chapter, and every name a relation can be given to. */
  names: RelationsName[];
  known_names: RelationsName[];
  /** Changes when a tracker or the glossary does. */
  stamp: string;
  /** The window's last edit, which Undo takes back. */
  undo: string | null;
}

export interface TrackedDescription {
  chapter_num: number | null;
  chapter_file?: string;
  text: string;
}

export interface TrackedRelation {
  target_key: string;
  target_raw: string;
  target_translated: string;
  current: string;
  timeline: { label: string; from_chapter: number | null; to_chapter: number | null }[];
  /** Labels seen once that the tracker ignores. */
  blips: { label: string; chapter_num: number | null; chapter_file?: string; flip?: boolean }[];
}

/** One character up to a chapter (`/api/relations/history`). */
export interface RelationsHistory {
  gender_text: string;
  gender: { current?: string; source?: string };
  written: TrackedDescription | null;
  earlier: TrackedDescription[];
  /** "chapter": the description is recorded per chapter; else it is the glossary's. */
  source: string;
  descriptions: TrackedDescription[];
  same_character: { is_main: boolean; others: string[] } | null;
  relations: TrackedRelation[];
}

/** One edit of the trackers: `what` names it for Undo. */
export interface RelationsEdit {
  op: string;
  what: string;
  raw_name?: string;
  translated?: string;
  other?: string;
  other_translated?: string;
  chapter?: number | null;
  chapter_file?: string;
  [field: string]: unknown;
}

/** The glossary prompts that lack `{relations_instruction}`: the warning, the line to add, the question. */
export interface RelationsPromptCheck {
  warning: string;
  line: string;
  question: string;
}
/** The "Resolve Tracked Gender" dialog's content (`/api/relations/gender`). */
export interface GenderResolution {
  found: boolean;
  message?: string;
  raw_name?: string;
  translated_name?: string;
  current_decision?: string;
  can_resolve?: boolean;
  calculated_auto_gender?: string;
  calculated_auto_label?: string;
  editor_label?: string;
  threshold_percent?: string;
  bias_label?: string;
  total?: number;
  history_lines?: string[];
  flip_count?: number;
  flip_lines?: string[];
  note?: string;
  decisions?: Array<{ value: string; label: string }>;
}

export interface GenderStatus {
  label: string;
  decision: string;
  conflict: boolean;
  can_resolve: boolean;
}

export interface InteractiveCharacter {
  name: string;
  profile: string;
  profile_source: string;
  profile_updated: string;
  user_images: string[];
  drawn_images: string[];
  /** The book's narrator (the "I" of a first-person story; one per book). */
  narrator?: boolean;
  /** The JSON profile gives no appearance (every detail but the age is "unspecified"). */
  appearance_unspecified?: boolean;
  /** The profile's type: "Character", "Object" or "Other" ('' = an object entry not asked yet). The card shows
   * Character and Object; Other is the "Not a visible thing" mark. */
  profile_type?: string;
  /** An object entry whose profile reply said it cannot be drawn (type Other): "Not a visible thing", no sheet until Ask again. */
  not_visible?: boolean;
  /** The profile reply's "comment" of a "Not a visible thing" entry ('' when none). */
  not_visible_comment?: string;
  /** The glossary text the requests get: the character's line plus one per same-character linked name. */
  entry?: string;
  /** The glossary gender ("Female", "Male"…), '' when none is given or the entries disagree. */
  gender?: string;
  /** The glossary's original name ('' when none): the character search finds it too. */
  raw_name?: string;
  /** The folded card's picture: the first of the user's own, else the first drawn one. */
  thumb?: string | null;
  /** `<size>-<change time>` of that picture ('' when it cannot be read), for the picture URL's cache. */
  thumb_version?: string | null;
  /** The card's Priority slider (this book): 0 = none, 5 = most important. */
  priority?: number;
  /** The reference sheet each of `drawn_images` is ("school uniform + red headband"; '' = not a sheet). */
  drawn_sheets?: string[];
  /** It has a drawn picture or a created reference sheet: the card's button is Regenerate art, which replaces them. */
  has_drawn_art?: boolean;
  /** The planned sheets not drawn yet for each Reference sheets per character value (index 0 = 1 sheet; 0 = Add additional art draws one more). */
  additional_sheets?: number[];
  /** Every picture in the card's order (the order you set), with what its menu and the viewer offer. */
  pictures?: InteractivePicture[];
  /** ↶ Undo art / ↷ Redo art: possible, and their tooltips ("Undo Regenerate art: restore the 4 sheets from 21:15"). */
  can_undo?: boolean;
  can_redo?: boolean;
  undo_tip?: string;
  redo_tip?: string;
  /** The card's art versions: "v2 / 5" ('' with no art), where it is, and ◀ Previous / Next ▶ tooltips. */
  version_text?: string;
  version_index?: number;
  version_count?: number;
  previous_version_tip?: string;
  next_version_tip?: string;
}

/** One picture of a card (PySide6 core character_pictures and the picture menu). */
export interface InteractivePicture {
  rel: string;
  /** This state of the file (its size and change time), for its URL. */
  stamp?: string;
  /** Glossarion drew it (a reference sheet); false = your own image. */
  drawn: boolean;
  /** The name you gave it, else its sheet's label; "reference sheet" / "your image" without one. */
  label: string;
  /** The name you gave it ('' = none). */
  name: string;
  /** The viewer's title: "<character> — <label> (n / m)". */
  title: string;
  /** The sheet drawn from the art style (no Regenerate sheet from…). */
  first_sheet: boolean;
  /** The drawn sheet it is drawn from, or null. */
  parent: string | null;
  /** Regenerate sheet from…'s choices (the character's other drawn sheets that make no cycle). */
  parent_choices: Array<{ rel: string; label: string }>;
  can_left: boolean;
  can_right: boolean;
}

/** One gallery tile: a chapter picture ("image") or a character's picture ("sheet"). */
export interface InteractiveGalleryItem {
  id: string;
  /** The chapter key, or the gallery's sheets key. */
  key: string;
  chapter: number;
  index: number;
  /** Inside Interactive_Images/: a chapter picture's file name, a sheet's relative path. */
  file: string;
  characters: string[];
  /** "Ch. 12 · A, B", or "<character> (<sheet label>)". */
  caption: string;
  kind: "image" | "sheet" | "version";
  label: string;
  prompt: string;
  /** "version" (View versions): the version's index, whether it is the current one, the change that made it. */
  version?: number | null;
  current?: boolean;
  made?: string;
  /** A chapter picture's versions (🔄 Regenerate image): the current one's index and how many (1 = only the picture). */
  picture_version?: number;
  picture_versions?: number;
  /** A chapter picture's chapter file (📄 Go to chapter opens it). */
  chapter_path?: string;
  /** This state of the file (its size and change time): a picture drawn again has another one. */
  stamp?: string;
  /** The picture's size (0 = unknown): the tile takes its shape before it loads. */
  width?: number;
  height?: number;
}

/** One preset of the Fix this image window: the built-ins first (read-only), then your own. */
export interface InteractiveFixPreset {
  name: string;
  /** Its text now (a built-in you edited: your text). */
  text: string;
  builtin: boolean;
  /** A built-in's own text (Reset to default puts it back); null for one of yours. */
  default?: string | null;
  /** A built-in whose text is yours. */
  edited?: boolean;
}

export interface InteractiveFixPresets {
  presets: InteractiveFixPreset[];
  /** The preset the window opens with (the last one used, else the first built-in). */
  last: string;
  /** "Reset to default" and its tooltip (PySide6's). */
  reset_label?: string;
  reset_tip?: string;
  /** Save as preset: the name it was saved under. */
  saved?: string;
}

/** The gallery's 🗑 Delete of chapter pictures: how many went, from how many chapters, and the ones kept with why. */
export interface InteractiveDeleteImagesResult {
  deleted: number;
  chapters: number;
  skipped: Array<{ file: string; reason: string }>;
}

/** The viewer's 🔄 Regenerate image of a chapter picture: its label, tooltip and why a GIF cannot be. */
export interface InteractiveRegenerateImage {
  label: string;
  tip: string;
  gif: string;
}

export interface InteractiveGallery {
  items: InteractiveGalleryItem[];
  chapters: Array<{ key: string; label: string }>;
  characters: string[];
  sheets_key: string;
  sheets_label: string;
  /** View versions: the character, its Chapter filter key, where its current version is and how many there are. */
  versions_of?: string;
  versions_key?: string;
  version_index?: number;
  version_count?: number;
  use_version_label?: string;
  regenerate_image?: InteractiveRegenerateImage;
  /** 🗑 Delete's question for one chapter picture. */
  delete_question?: string;
}

/** Replace art ▾'s choices (own / book / generated), which have pictures, and the note on those that have none. */
export interface InteractiveReplaceArt {
  choices: Array<{ value: "own" | "book" | "generated"; label: string; tip: string }>;
  has_book: boolean;
  has_generated: boolean;
  note: string;
  /** From generated images…'s picker: each picture (inside Interactive_Images/) and its caption. */
  generated?: Array<{ rel: string; caption: string; stamp?: string }>;
  /** The picker's titles (`{name}`: the character). */
  picker_titles?: { book: string; generated: string };
}

/** Pick characters: every glossary entry of any type, ticked when it gets a profile and art now. */
export interface InteractivePick {
  /**
   * `gender`: the glossary gender ("Female"…), '' = unknown. `main`: this is another name of that entry (linked as the
   * same character): listed under it, ticked with it, never saved itself.
   */
  pool: Array<{ name: string; kind: string; ticked: boolean; gender?: string; main?: string }>;
  /** The book has a pick (Max characters is not used). */
  picked: boolean;
  /** The line beside the button ("Picked by you: 2 of 30 glossary entries …"). */
  state: string;
}

const pictureUrlTail = (version: string, thumb: number) =>
  `${version ? `&v=${encodeURIComponent(version)}` : ""}${thumb ? `&thumb=${thumb}` : ""}`;

/** Pick characters' mention counts (PySide6 `pick_frequencies`). */
export interface InteractivePickFrequency {
  /** `{name: mentions}` of every entry of the list. */
  counts: Record<string, number>;
  /** The list's names, the most mentioned first (ties in glossary order). */
  order: string[];
  /** What was counted: "source" (the book's source text), "translated", or "" (no text). */
  kind: string;
}

/** A crop: left, top, right, bottom as fractions (0..1) of the upright picture. */
export type CropBox = [number, number, number, number];

/** The Art style reference picture of one choice, and its crop (null = the whole picture). */
export interface InteractiveStylePicture {
  /** False: there is no picture (None, or a missing file). */
  available: boolean;
  name?: string;
  key?: string;
  box?: CropBox | null;
  stamp?: string;
  width?: number;
  height?: number;
}

/** One picture of the Expanded references gallery (`available` false: its file is missing). */
export interface InteractiveExpandedReference extends InteractiveStylePicture {
  path: string;
  /** Use in rotation. */
  on: boolean;
  kind: "expanded" | "sheet" | "own";
  /** The kind's words on the tile. */
  label: string;
}

export interface InteractiveExpandedReferences {
  /** The newest last. */
  items: InteractiveExpandedReference[];
  /** The settings that store the gallery (already saved by the engine). */
  settings: Record<string, unknown>;
  /** Files of an `add` that are no PNG, JPEG or WebP picture. */
  refused?: string[];
}

export interface InteractiveReferences {
  /** After replace_art: the pictures it put on the card. */
  added?: string[];
  /** After add_character: the card of the typed name (the original name or an alias finds its character). */
  character?: string;
  /** The glossary the characters come from (also when Glossary Mode keeps it out of translation). */
  glossary_note?: string;
  pick: InteractivePick;
  characters: InteractiveCharacter[];
  /** The book's narrator ("I"), or null. */
  narrator?: string | null;
  /** The words of the "Not a visible thing" mark, its button and its tooltip (the engine's, the same in every GUI). */
  not_visible_label?: string;
  not_visible_clear_label?: string;
  not_visible_tooltip?: string;
  style: string[];
  book_images: string[];
  style_book: string | null;
  /** Art style reference › Generated image: the picture it uses (inside Interactive_Images/), null when the book has none. */
  style_generated?: string | null;
  /** The Generated image text when the book has no generated pictures. */
  style_generated_none?: string;
  style_reference: string;
  style_reference_label: string;
  style_reference_options: Array<{ value: string; label: string }>;
  style_reference_hint: string;
  replace_art?: InteractiveReplaceArt;
}

export interface InteractivePrompt {
  key: string;
  label: string;
  default: string;
  value: string;
  placeholders: string[];
}

export interface InteractiveStyles {
  enabled: boolean;
  active: string;
  default: string;
  class_vocabulary: string[];
  presets: Array<{ name: string; builtin: boolean; css: string; classes: string[] }>;
  warnings?: string[];
}

/** The Review panel's view of the selection's review files (/api/review/*). */
export interface ReviewState {
  paths: string[];
  text: string | null;
  latest_backup: string | null;
  volume_mode: boolean;
  tokens: number | null;
  default_system_prompt: string;
  default_final_prompt: string;
  /** The built-in review prompt profiles (Default, On-device) with their shipped texts. */
  builtin_profiles?: { name: string; system: string; final: string }[];
  backup?: string | null;
}

export interface SdlxliffMtSettings {
  provider: string;
  providers: Array<{ id: string; label: string }>;
  threshold: number;
  default_threshold: number;
  has_deepl_key: boolean;
  has_bing_key: boolean;
  bing_region: string;
  has_yandex_key: boolean;
  yandex_folder_id: string;
}

export interface SdlxliffMtSettingsPatch {
  provider?: string;
  threshold?: number;
  deepl_api_key?: string;
  bing_api_key?: string;
  bing_region?: string;
  yandex_api_key?: string;
  yandex_folder_id?: string;
}

export interface SdlxliffOpenResponse {
  folder: string;
  status: string;
  provider: string;
  inaccuracy_threshold: number;
  pieces: SdlxliffPieceSummary[];
  active_index: number;
  piece: SdlxliffPieceDetail | null;
}

export interface ProgressFileData {
  folder: string;
  key: string;
  path: string;
  name: string;
  content: string;
  notepad_text?: string;
  sdlxliff_path?: string;
  has_sdlxliff?: boolean;
  segments?: SdlxliffSegment[];
}

export interface ProgressView {
  folder: string;
  /** An RPG Maker game: the rows are its data files. */
  game?: boolean;
  summary: {
    total: number;
    completed: number;
    failed: number;
    in_progress: number;
    pending: number;
    qa_failed: number;
    /** Ignored QA failures (also counted in completed). */
    qa_ignored?: number;
    refined?: number;
    glossary_extracted?: number;
  };
  chapters: ProgressChapter[];
  reset?: number;
  deleted_files?: number;
}

export interface GlossaryHistoryVersion {
  id: string;
  time: number;
  operation: string;
  /** The list title: the kind tag once, then source + phase ("Dedup · Extraction batch 1/3 (...)"). */
  label: string;
  /** The full description: the operation and the whole context (diff header). */
  full_label?: string;
  /** The operation's name ("Dedup: Extraction"). */
  operation_label?: string;
  /** The full description plus a pass's chunk and entry counts (the row's tooltip). */
  tooltip?: string;
  /** "dedup" (a deduplication pass) / "stop" (a stop version); absent for a file version. */
  kind?: string;
  /** Which run, batch, chunk or phase. */
  context?: string;
  sha?: string;
  size?: number;
  entries: number;
  /** A pass's entry count before it. */
  entries_before?: number;
  added: number;
  removed: number;
  modified: number;
  note?: string;
  /** One chunk's pass of a run: "2/3", numbered by its request. */
  chunk?: string;
}

export interface GlossaryHistoryView {
  book_id: string;
  name: string;
  glossary_path: string;
  history_dir: string;
  enabled: boolean;
  max_versions: number;
  text_wrap: boolean;
  versions: GlossaryHistoryVersion[];
}

export interface GlossaryFieldDiff {
  field: string;
  old: string;
  new: string;
}

export interface GlossaryEntryChange {
  kind: "added" | "removed" | "modified";
  key: string;
  raw: string;
  type: string;
  translated: string;
  old_translated: string;
  fields: GlossaryFieldDiff[];
}

export interface GlossaryLineDiffRow {
  kind: "hunk" | "context" | "added" | "removed";
  old: number | null;
  new: number | null;
  text: string;
}

export interface GlossaryCompareResult {
  changes: GlossaryEntryChange[];
  lines: GlossaryLineDiffRow[];
  newer: string;
  older: string | null;
  counts: { added: number; removed: number; modified: number; [k: string]: number };
  entry_types: string[];
  changed_fields: string[];
  /** The newer side is a pass compared with its own entries before it. */
  dedup_before?: boolean;
  /** That pass's kind ("dedup" / "stop"). */
  pass_kind?: string | null;
}

export interface GlossaryProfilesResponse {
  active_bucket: "balanced_full" | "minimal";
  active: string;
  profiles: string[];
  items?: ProfileItem[];
  prompt?: string;
  buckets: Record<string, { active: string; profiles: string[]; items?: ProfileItem[] }>;
}

export interface GlossarySummary {
  path: string;
  name: string;
  terms: number;
  mode: string;
}

export interface GlossaryRow {
  ref: number | string;
  source: string;
  translation: string;
  category: string;
  gender: string;
  count: number;
  aliases: string[];
  note: string;
  auto_inject: boolean;
  /** The custom column values (Custom Glossary Fields other than description), by column. */
  extra?: Record<string, string>;
}

export interface GlossaryRefinementProgress {
  type_key: string;
  entry_type: string;
  status: string;
  model_name: string;
  entry_count_before: number;
  entry_count_after: number;
  completed_chunks: number;
  total_chunks: number;
  error: string;
  updated_at: number;
}

export interface GlossaryData {
  path: string;
  name?: string;
  format: string;
  rows: GlossaryRow[];
  duplicates: number;
  extracted_chapters?: number;
  categories: string[];
  refinement_progress?: GlossaryRefinementProgress[];
  /** Custom Glossary Fields kept in the glossary (description is `note`). */
  custom_fields?: string[];
}

export interface QaChapter {
  id: string;
  title: string;
  status: string;
  qa_failed: boolean;
  issue_count: number;
  issues: string[];
  issue_classes?: string[];
  issue_previews?: string[];
  output_file: string;
}

export interface QaChaptersResponse {
  folder: string;
  latest_report?: string;
  flagged_count?: number;
  issue_counts?: Record<string, number>;
  chapters: QaChapter[];
}

export interface QaIssue {
  id: string;
  paragraph: number;
  category: string;
  label: string;
  token: string;
  expected: string;
  severity?: "high" | "advisory" | string;
  reason?: string;
}

export interface QaParagraph {
  index: number;
  source_label?: string;
  tr_index?: number;
  tr_end?: number;
  source: string;
  translation: string;
  issues: QaIssue[];
  source_tag_label?: string;
  target_tag_label?: string;
  untagged?: boolean;
}

export interface QaDiffData {
  chapter_id: string;
  trans_path?: string;
  paragraphs: QaParagraph[];
  issues: QaIssue[];
}

export interface EpubPreviewData {
  folder: string;
  title: string;
  chapters: Array<{ index: number; key?: string; spine_index?: number; name: string; title: string; translated?: boolean; status?: string; special?: boolean }>;
  /** Book Details shows special files ("Show special files" or "Translate Special Files"). */
  show_special_files?: boolean;
  illustrations: string[];
  html: string;
  source_mode?: "translated" | "original";
  has_translation?: boolean;
  /** The reader settings the engine read (epub_reader_*). */
  reader?: import("../features/epub-studio/readerPrefs").EngineReaderPrefs;
  valid: boolean;
}

export interface MangaBubble {
  box?: [number, number, number, number];
  speaker?: string;
  source?: string;
  translation: string;
}

export interface MangaPageItem {
  name: string;
  path: string;
  translation?: string;
  bubbles?: MangaBubble[];
  translated?: boolean;
  /** Path of the typeset page image written by the pipeline, when there is one. */
  translated_image?: string;
}

export interface MangaPagesData {
  folder: string;
  pages: MangaPageItem[];
}

export interface MangaModelInfo {
  id: string;
  name: string;
  role: string;
  description: string;
  filename: string;
  approx_mb: number;
  url: string;
  installed: boolean;
  size_bytes: number;
  path: string;
  /** The PySide6 setting value this model is selected by (e.g. "detector_int8.onnx", "aot_onnx", "hayai-ocr"). */
  variant: string;
}

/** One choice of a manga option (detector, OCR provider, inpainter ...), from GET /api/manga/options. */
export interface MangaOptionChoice {
  value: string;
  label: string;
  available: boolean;
  /** Why the choice cannot be used here (shown when available is false). */
  reason?: string;
  /** Model ids this choice needs. */
  models: string[];
  /** Bytes still to download for those models (0 = installed or nothing local). */
  download_bytes: number;
  description?: string;
}

export interface MangaOptionsView {
  /** manga_settings.ocr.detector_type */
  detector_types: MangaOptionChoice[];
  /** manga_settings.ocr.rtdetr_onnx_variant */
  rtdetr_variants: MangaOptionChoice[];
  /** PySide6's YOLOv8 models (values: the manga_settings.ocr.bubble_model_path repo ids). */
  yolo_models: MangaOptionChoice[];
  /** The yolo_models value bubble_model_path selects. */
  yolo_model: string;
  /** manga_ocr_provider */
  ocr_providers: MangaOptionChoice[];
  /** rapidocr_language */
  rapidocr_languages: MangaOptionChoice[];
  /** manga_inpaint_method */
  inpaint_methods: MangaOptionChoice[];
  /** manga_local_inpaint_model */
  local_inpaint_models: MangaOptionChoice[];
  /** manga_settings.cloud_inpaint_model */
  cloud_inpaint_models: MangaOptionChoice[];
  /** mat / ollama / sd_local: the config key of their model file (`manga_{method}_model_path`) and
   *  why nothing runs without one. Absent for the other local models. */
  local_model_file?: { key: string; note: string } | null;
  /** Current value of every option key, keyed by the dotted config key. */
  values: Record<string, unknown>;
  /** Model ids the current settings need. */
  required_models: string[];
  /** Bytes still to download for the current settings (0 = nothing to download). */
  download_bytes: number;
}

export interface MangaModelsView {
  models_dir: string;
  installed_mb: number;
  models: MangaModelInfo[];
}

/** One runtime dependency of the manga pipeline (ONNX Runtime or a default model). */
export interface MangaDepItem {
  id: string;
  name: string;
  description: string;
  installed: boolean;
  /** Bytes still to download (0 when installed). */
  download_bytes: number;
}

export interface MangaDepsProgress {
  running: boolean;
  item: string;
  phase: string;
  done_bytes: number;
  total_bytes: number;
  error: string | null;
  cancelled: boolean;
}

export type PackageState = "built_in" | "installed" | "missing" | "unavailable";

/** One row of Settings > About & Updates > Packages (engine: packages.rs; same ids and words as runtime_packages.py). */
export interface PackageStatus {
  id: string;
  title: string;
  purpose: string;
  group: string;
  state: PackageState;
  label: string;
  size: number;
  size_text: string;
  items: Array<{ name: string; installed: boolean; size: number }>;
  installable: boolean;
  removable: boolean;
  locked: boolean;
  included_in: string | null;
  restart_required: boolean;
  reason: string | null;
  progress: MangaDepsProgress;
  /** Another build of that package (`gpu` of `pytorch`): one "PyTorch" entry with a CPU / GPU choice. */
  variant_of?: string | null;
}

export interface PackagesStatus {
  packages: PackageStatus[];
  /** [id, title] in display order. */
  groups: Array<[string, string]>;
  nvidia_gpu: boolean;
  /** The NVIDIA card's name ("NVIDIA GeForce RTX 4090"), shown beside the GPU choice. */
  gpu_name?: string | null;
  busy: string | null;
  folder: string;
  restart_note: string;
  /** After a removal. */
  removed?: { removed: string; restart_required: boolean };
}

/** ONNX Runtime + the default manga models, downloaded at runtime (engine: manga_deps.rs). */
export interface MangaDepsStatus {
  installed: boolean;
  supported: boolean;
  platform: string;
  ort_version: string;
  deps_dir: string;
  models_dir: string;
  items: MangaDepItem[];
  download_bytes: number;
  progress: MangaDepsProgress;
  /** The CPU / GPU choice in effect (engine compute.rs). */
  device?: ComputeDevice;
  /** The ONNX Runtime build for each choice (CPU first), with its size. */
  ort_variants?: OrtVariant[];
  /** The runtime loaded in this process and what the GPU provider did. */
  loaded?: string | null;
}

/** What the Glossary Name Check's NER needs here (engine name_check.rs): ONNX Runtime + the model, never PyTorch. */
export type NerState = "ready" | "no_model" | "no_runtime" | "unsupported";

export interface NerStatus {
  state: NerState;
  /** "NER installed", "NER model not installed", "NER not installed: ONNX Runtime missing", "NER not available in this build". */
  text: string;
  items: MangaDepItem[];
  download_bytes: number;
  progress: MangaDepsProgress;
}

/** One name of a "Check glossary names in existing output…" review (engine glossary_name_check.rs finding_json). */
export interface GlossaryNameFinding {
  raw: string;
  expected: string;
  variants: string[];
  occurrences: number;
  entry_type: string;
  origin: string;
  kind: string;
  fixable: boolean;
  /** "to review", "fixed" or "fixed (reviewed)". */
  status: string;
  /** [before, found, after] as translated. */
  snippets: [string, string, string][];
}

/** A finding's Preview (PySide6 / Flet finding_snippets + source_snippets); `source` is null for a title file. */
export interface GlossaryNamePreview {
  file: string;
  translation: [string, string, string][];
  source: [string, string, string][] | null;
}

export interface GlossaryNameReview {
  book_id?: string;
  folder: string;
  mode: "auto" | "review";
  /** Why nothing was checked (no glossary, no entries in scope, no NER); empty when checked. */
  problem: string;
  files: Array<{ file: string; findings: GlossaryNameFinding[] }>;
  report: string;
  stopped: boolean;
}

/** CPU, or GPU: CUDA on Windows / Linux x64 (PyTorch + ONNX Runtime), CoreML on macOS (ONNX Runtime). */
export type ComputeDevice = "cpu" | "gpu";

export interface OrtVariant {
  device: ComputeDevice;
  archive: string;
  size: number;
  installed: boolean;
  provider: string | null;
}

/** One libtorch build (engine torch_deps.rs). */
export interface TorchVariant {
  device: ComputeDevice;
  label: string;
  archive: string;
  url: string;
  size: number;
  unpacked_bytes: number;
  installed: boolean;
}

/** PyTorch (libtorch), an optional runtime download loaded at runtime (engine torch_deps.rs). */
export interface TorchStatus {
  version: string;
  supported: boolean;
  platform: string;
  gpu_kind: string | null;
  variants: TorchVariant[];
  device: ComputeDevice;
  installed: ComputeDevice | null;
  nvidia_gpus: number | null;
  check: { ok: boolean; build: string; cuda_loaded: boolean; error: string | null } | null;
  note: string;
  progress: MangaDepsProgress;
}

/** ffmpeg and ffprobe, an optional runtime download (engine ffmpeg_deps.rs): pinned static builds, never bundled. */
export interface FfmpegStatus {
  version: string;
  supported: boolean;
  platform: string;
  installed: boolean;
  path: string | null;
  archive: string;
  url: string;
  size: number;
  unpacked_bytes: number;
  note: string;
  progress: MangaDepsProgress;
}

/** The PDF page renderer (PDFium), an optional runtime download (engine pdfium_deps.rs). */
export interface PdfiumStatus {
  build: string;
  supported: boolean;
  platform: string;
  archive: string;
  url: string;
  size: number;
  installed: boolean;
  note: string;
  progress: MangaDepsProgress;
}

export interface GlossaryBackupRow {
  path: string;
  name: string;
  kind: "manual" | "auto" | "other" | string;
  operation: string;
  label: string;
  time: number;
  size: number;
}

export interface GlossaryBackupsView {
  book_id: string;
  glossary_path: string;
  backup_dir: string;
  rows: GlossaryBackupRow[];
  manual: number;
  auto: number;
  max_backups: number;
  max_manual_backups: number;
  created?: string;
  restored?: number;
  glossary?: GlossaryData;
}

export interface GlossaryMappingPreview {
  mode: string;
  auto_load: boolean;
  fuzzy: boolean;
  search_dirs: string[];
  source: string;
  glossary: string | null;
  origin: "manual" | "auto-mapped" | null;
  fuzzy_pct: number | null;
}

export interface UnifiedGlossaryStatus {
  enabled: boolean;
  shared_dir: string | null;
  location: string;
  folder_key: string;
  books: number;
  folders: Array<{ key: string; path: string; entries: number }>;
  log?: string[];
}

export interface ParallelEpubSettings {
  profiles: Record<string, string>;
  active_profile: string;
  default_profile: string;
  default_system_prompt: string;
  wrapper_prompt: string;
  default_wrapper_prompt: string;
  last_raw_epub: string;
  last_translated_epub: string;
  selection: unknown;
}

export interface ParallelEpubDoc {
  filename: string;
  chars: number;
  preview: string;
  special: boolean;
}

export interface ParallelEpubLoad {
  raw_path: string;
  translated_path: string;
  raw: ParallelEpubDoc[];
  translated: ParallelEpubDoc[];
  raw_error: string;
  translated_error: string;
  auto_mapping: Array<{ raw_index: number; translated_index: number | null; strategy: string; auto_offset: number }>;
  saved: null | {
    pairs: Array<[number, number]>;
    skipped: number;
    wrapper_prompt: string;
    system_prompt: string;
    profile_name: string;
  };
}

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

export class Api {
  constructor(public readonly conn: Connection) {}

  assetUrl = (path: string | null): string | null => {
    if (!path) return null;
    if (path.startsWith("http")) return path;
    const sep = path.includes("?") ? "&" : "?";
    return `${this.conn.baseUrl}${path}${sep}token=${encodeURIComponent(this.conn.token)}`;
  };

  private async request<T>(path: string, init: RequestInit = {}): Promise<T> {
    const res = await fetch(this.conn.baseUrl + path, {
      ...init,
      headers: {
        Authorization: `Bearer ${this.conn.token}`,
        ...(init.body ? { "Content-Type": "application/json" } : {}),
        ...init.headers,
      },
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new ApiError(res.status, (data as { error?: string }).error ?? res.statusText);
    return data as T;
  }

  taxonomy = () => this.request<Taxonomy>("/api/taxonomy");
  config = () => this.request<ConfigView>("/api/config");
  patch = (values: Record<string, unknown>) =>
    this.request<PatchResult>("/api/config", { method: "PATCH", body: JSON.stringify({ values }) });
  resetCategory = (category: string) =>
    this.request<{ reset: number; state: StateMap }>("/api/config/reset-category", {
      method: "POST",
      body: JSON.stringify({ category }),
    });
  backups = () => this.request<{ backups: BackupInfo[] }>("/api/config/backups");
  restore = (name?: string) =>
    this.request<{ restored: string }>("/api/config/backups/restore", {
      method: "POST",
      body: JSON.stringify({ name }),
    });
  exportConfig = (redact = false) =>
    this.request<{
      schema_version: number;
      app: string;
      exported_at: string;
      redacted: boolean;
      count: number;
      settings: Record<string, unknown>;
    }>(`/api/config/export${redact ? "?redact=1" : ""}`);
  /**
   * Import a config bundle or Glossarion config.json. `bundle` may also be an
   * `{ import_request: ConfigImportRequest }` wrapper, which names the picked file so the
   * engine finds Glossarion's encryption key next to it, or passes the key file the user chose.
   */
  importConfig = (bundle: Record<string, unknown> | { import_request: ConfigImportRequest }) =>
    this.request<ConfigImportResult>("/api/config/import", {
      method: "POST",
      body: JSON.stringify(bundle),
    });
  /** The Placeholder Text editor's data; `conditions` are the dialog's unsaved conditions ({name: [...]}). */
  glossaryPlaceholders = (conditions: Record<string, string[]> = {}) =>
    this.request<{ items: PlaceholderEditorItem[] }>("/api/glossary/placeholders", {
      method: "POST",
      body: JSON.stringify({ conditions }),
    });
  health = () => this.request<{ ok: boolean; version: string; engine?: string }>("/api/health");

  providers = () => this.request<{ providers: ProviderManifest[] }>("/api/providers");
  saveProvider = (manifest: ProviderManifest) =>
    this.request<{ providers: ProviderManifest[] }>("/api/providers", {
      method: "POST",
      body: JSON.stringify(manifest),
    });
  deleteProvider = (id: string) =>
    this.request<{ providers: ProviderManifest[] }>(`/api/providers/${encodeURIComponent(id)}`, {
      method: "DELETE",
    });
  /** Add another sign-in of authgpt / authcd / authnd (authgpt2, authgpt3 ...). */
  addProviderAccount = (id: string, number?: number) =>
    this.request<{ ok: boolean; account: ProviderManifest; providers: ProviderManifest[] }>(
      `/api/providers/${encodeURIComponent(id)}/accounts`,
      { method: "POST", body: JSON.stringify(number ? { number } : {}) },
    );
  authStatus = (id: string) =>
    this.request<AuthStatus>(`/api/auth/${encodeURIComponent(id)}`);
  /** Aborting `signal` closes a sign-in window that is still open. */
  authLogin = (id: string, openBrowser = false, signal?: AbortSignal) =>
    this.request<AuthStart>(`/api/auth/${encodeURIComponent(id)}/login`, {
      method: "POST",
      body: JSON.stringify({ open_browser: openBrowser }),
      signal,
    });
  authComplete = (id: string, code: string) =>
    this.request<AuthStart>(`/api/auth/${encodeURIComponent(id)}/complete`, {
      method: "POST",
      body: JSON.stringify({ code }),
    });
  authRefresh = (id: string) =>
    this.request<AuthStart>(`/api/auth/${encodeURIComponent(id)}/refresh`, {
      method: "POST",
      body: JSON.stringify({}),
    });
  authLogout = (id: string) =>
    this.request<AuthStart>(`/api/auth/${encodeURIComponent(id)}/logout`, {
      method: "POST",
      body: JSON.stringify({}),
    });

  profiles = () => this.request<ProfilesView>("/api/profiles");
  saveProfile = (name: string, content: string, source_name?: string) =>
    this.request<ProfilesView>("/api/profiles", { method: "POST", body: JSON.stringify({ name, content, source_name }) });
  deleteProfile = (name: string) =>
    this.request<ProfilesView>(`/api/profiles/${encodeURIComponent(name)}`, { method: "DELETE" });
  switchProfile = (name: string) =>
    this.request<{ active: string; prompt: string }>("/api/profiles/switch", {
      method: "POST",
      body: JSON.stringify({ name }),
    });
  models = () => this.request<ModelsView>("/api/models");
  pollModels = (provider?: string, apiKey?: string) =>
    this.request<ModelsView>("/api/models/poll", {
      method: "POST",
      body: JSON.stringify({ provider, ...(apiKey ? { api_key: apiKey } : {}) }),
    });
  addCustomModel = (model: string, select = true) =>
    this.request<ModelsView>("/api/models/custom", { method: "POST", body: JSON.stringify({ model, select }) });
  removeModel = (model: string) =>
    this.request<ModelsView>("/api/models/remove", { method: "POST", body: JSON.stringify({ model }) });
  restoreModels = () =>
    this.request<ModelsView>("/api/models/restore", { method: "POST", body: JSON.stringify({}) });

  keyPools = () => this.request<KeyPoolsView>("/api/keys/pools");
  /** Opening the Transcription pool: adds the free local Whisper entry when it has none. */
  ensureLocalTranscription = () =>
    this.request<KeyPoolsView>("/api/keys/pools/transcription/local-entry", { method: "POST", body: JSON.stringify({}) });
  toggleKeyPool = (poolId: string, enabled: boolean) =>
    this.request<KeyPoolsView>(`/api/keys/pools/${encodeURIComponent(poolId)}/toggle`, { method: "PATCH", body: JSON.stringify({ enabled }) });
  addPoolKey = (poolId: string, payload: Record<string, unknown>) =>
    this.request<KeyPoolsView>(`/api/keys/pools/${encodeURIComponent(poolId)}/entry`, { method: "POST", body: JSON.stringify(payload) });
  updatePoolKey = (poolId: string, index: number, payload: Record<string, unknown>) =>
    this.request<KeyPoolsView>(`/api/keys/pools/${encodeURIComponent(poolId)}/entry/${index}`, { method: "PATCH", body: JSON.stringify(payload) });
  deletePoolKey = (poolId: string, index: number) =>
    this.request<KeyPoolsView>(`/api/keys/pools/${encodeURIComponent(poolId)}/entry/${index}`, { method: "DELETE" });
  reorderPoolKey = (poolId: string, from: number, to: number) =>
    this.request<KeyPoolsView>(`/api/keys/pools/${encodeURIComponent(poolId)}/reorder`, {
      method: "POST",
      body: JSON.stringify({ from, to }),
    });
  exportKeyPools = (redact = true) =>
    this.request<Record<string, unknown>>(`/api/keys/pools/export${redact ? "?redact=1" : ""}`);
  importKeyPools = (payload: Record<string, unknown>) =>
    this.request<KeyPoolsView>("/api/keys/pools/import", {
      method: "POST",
      body: JSON.stringify(payload),
    });
  testApiKey = (poolId = "main", index?: number) =>
    this.request<{ ok: boolean; message: string; latency_ms: number }>("/api/keys/test", {
      method: "POST",
      body: JSON.stringify({ pool_id: poolId, index }),
    });

  progress = (folder?: string) =>
    this.request<ProgressView>(`/api/progress${folder ? `?folder=${encodeURIComponent(folder)}` : ""}`);
  resetProgress = (folder: string, keys: string[], deleteFiles = true) =>
    this.request<ProgressView>("/api/progress/reset", {
      method: "POST",
      body: JSON.stringify({ folder, keys, delete_files: deleteFiles }),
    });
  /** "Ignore QA failure" (ignored = true) / "Unignore" (false); only QA-failed chapters change. */
  setProgressQaIgnored = (folder: string, keys: string[], ignored: boolean) =>
    this.request<{ folder: string; ignored: boolean; changed: number }>("/api/progress/qa-ignore", {
      method: "POST",
      body: JSON.stringify({ folder, keys, ignored }),
    });
  replaceProgressChapters = (payload: {
    folder: string;
    keys?: string[];
    find: string;
    replace: string;
    is_regex?: boolean;
    case_sensitive?: boolean;
    dry_run?: boolean;
  }) =>
    this.request<{ ok: boolean; dry_run: boolean; chapters_matched: number; total_replacements: number }>(
      "/api/progress/replace",
      { method: "POST", body: JSON.stringify(payload) },
    );
  getProgressFile = (folder: string, key: string) =>
    this.request<ProgressFileData>(
      `/api/progress/file?folder=${encodeURIComponent(folder)}&key=${encodeURIComponent(key)}`,
    );
  saveProgressFile = (
    folder: string,
    key: string,
    content: string,
    opts?: { mode?: "raw" | "notepad" | "bilingual"; notepad_text?: string; segments?: SdlxliffSegment[] },
  ) =>
    this.request<{ ok: boolean; path: string; bytes: number; content?: string }>("/api/progress/file", {
      method: "PUT",
      body: JSON.stringify({ folder, key, content, ...(opts ?? {}) }),
    });
  payloadsInfo = () =>
    this.request<{ payloads_dir: string; summary_path: string; summary_exists: boolean; file_count: number; total_mb: number }>(
      "/api/tools/payloads/info",
    );
  buildPayloadSummary = () =>
    this.request<{ ok: boolean; index_path: string; payloads_dir: string }>("/api/tools/payloads/summary", {
      method: "POST",
    });

  sdlxliffOpen = (folder: string, chapter_key?: string, force_refresh = false) =>
    this.request<SdlxliffOpenResponse>("/api/sdlxliff/open", {
      method: "POST",
      body: JSON.stringify({ folder, chapter_key, force_refresh }),
    });
  sdlxliffPiece = (folder: string, index: number) =>
    this.request<{ status: string; piece: SdlxliffPieceDetail }>(
      `/api/sdlxliff/piece?folder=${encodeURIComponent(folder)}&index=${index}`,
    );
  sdlxliffSaveRow = (folder: string, piece_index: number, row_index: number, text: string) =>
    this.request<SdlxliffPieceResponse>("/api/sdlxliff/save-row", {
      method: "POST",
      body: JSON.stringify({ folder, piece_index, row_index, text }),
    });
  sdlxliffUndoRow = (folder: string, piece_index: number, row_index: number) =>
    this.request<SdlxliffPieceResponse>("/api/sdlxliff/undo-row", {
      method: "POST",
      body: JSON.stringify({ folder, piece_index, row_index }),
    });
  sdlxliffSaveNotepad = (folder: string, piece_index: number, notepad_text: string) =>
    this.request<SdlxliffPieceResponse>("/api/sdlxliff/save-notepad", {
      method: "POST",
      body: JSON.stringify({ folder, piece_index, notepad_text }),
    });
  sdlxliffMtPreview = (folder: string, piece_index: number, row_index?: number) =>
    this.request<SdlxliffPieceResponse>("/api/sdlxliff/mt-preview", {
      method: "POST",
      body: JSON.stringify({ folder, piece_index, row_index }),
    });
  sdlxliffMtInject = (folder: string, piece_index: number, row_index: number) =>
    this.request<SdlxliffPieceResponse>("/api/sdlxliff/mt-inject", {
      method: "POST",
      body: JSON.stringify({ folder, piece_index, row_index }),
    });
  sdlxliffFlagInaccurate = (folder: string, piece_index: number) =>
    this.request<SdlxliffPieceResponse>("/api/sdlxliff/flag-inaccurate", {
      method: "POST",
      body: JSON.stringify({ folder, piece_index }),
    });
  reviewState = (inputs: string[], tokens = false) =>
    this.request<ReviewState>("/api/review/state", { method: "POST", body: JSON.stringify({ inputs, tokens }) });
  reviewSave = (inputs: string[], text: string) =>
    this.request<ReviewState>("/api/review/save", { method: "POST", body: JSON.stringify({ inputs, text }) });
  reviewDelete = (inputs: string[]) =>
    this.request<ReviewState>("/api/review/delete", { method: "POST", body: JSON.stringify({ inputs }) });
  reviewRestore = (inputs: string[]) =>
    this.request<ReviewState>("/api/review/restore", { method: "POST", body: JSON.stringify({ inputs }) });
  sdlxliffMtSettings = () => this.request<SdlxliffMtSettings>("/api/sdlxliff/mt-settings");
  sdlxliffSetMtSettings = (patch: SdlxliffMtSettingsPatch) =>
    this.request<SdlxliffMtSettings>("/api/sdlxliff/mt-settings", {
      method: "POST",
      body: JSON.stringify(patch),
    });
  private relations = <T>(what: string, body: object) =>
    this.request<T>(`/api/relations/${what}`, { method: "POST", body: JSON.stringify(body) });
  /** `window` names the open window: its Undo list is its own. */
  relationsGraph = (body: { folder: string; window: string; chapter: number | null; show_unlisted: boolean; show_former: boolean }) =>
    this.relations<RelationsGraph>("graph", body);
  /** Every name's box, and every line's two names (their places in `names`) and label. */
  relationsLayout = (body: {
    names: [string, [number, number]][];
    lines: [number, number, [number, number] | null][];
    focus: number | null;
  }) => this.relations<RelationsArrangement>("layout", body);
  relationsHistory = (body: { folder: string; raw_name: string; chapter: number | null }) =>
    this.relations<RelationsHistory>("history", body);
  /** What b is to a, and what a is to b. */
  relationsLabels = (body: { folder: string; a: string; b: string; chapter: number | null }) =>
    this.relations<{ ab: string; ba: string }>("labels", body);
  relationsStamp = (folder: string) => this.relations<{ stamp: string }>("stamp", { folder });
  relationsEdit = (body: RelationsEdit & { folder: string; window: string }) =>
    this.relations<{ changed: boolean }>("edit", body);
  relationsUndo = (folder: string, window: string) =>
    this.relations<{ undone: boolean; message: string }>("undo", { folder, window });
  relationsPrompts = (reset = false) => this.relations<RelationsPromptCheck>("prompts", { reset });
  /** The rows of tracked names, by row id. */  genderStatuses = (folder: string) =>
    this.request<{ found: boolean; statuses: Record<string, GenderStatus> }>("/api/relations/gender/statuses", {
      method: "POST",
      body: JSON.stringify({ folder }),
    });
  genderResolution = (folder: string, raw_name: string) =>
    this.request<GenderResolution>("/api/relations/gender", {
      method: "POST",
      body: JSON.stringify({ folder, raw_name }),
    });
  setGenderDecision = (folder: string, raw_name: string, decision: string) =>
    this.request<{ ok: boolean; decision: string; updated_rows: number }>("/api/relations/gender/decision", {
      method: "POST",
      body: JSON.stringify({ folder, raw_name, decision }),
    });
  interactiveReferences = (folder: string) =>
    this.request<InteractiveReferences>("/api/interactive-images/references", {
      method: "POST",
      body: JSON.stringify({ folder }),
    });
  /** Pick characters' Most frequent order: how often the book mentions each entry (counted once, cached). */
  interactivePickFrequency = (folder: string) =>
    this.request<InteractivePickFrequency>("/api/interactive-images/pick-frequency", {
      method: "POST",
      body: JSON.stringify({ folder }),
    });
  editInteractiveReferences = (body: {
    folder: string;
    action:
      | "set_profile" | "add_image" | "remove_image" | "add_character" | "remove_character" | "set_style_book" | "set_style_generated"
      | "set_pick" | "clear_pick" | "set_narrator" | "set_priority" | "clear_not_visible"
      // the art edits (each one ↶ Undo art step)
      | "delete_picture" | "rename_picture" | "move_picture" | "set_picture_order" | "undo_art" | "redo_art"
      // the art versions, and Replace art (a new version)
      | "previous_version" | "next_version" | "use_version" | "replace_art";
    /** use_version: the version's index (from the versions gallery). */
    index?: number;
    /** replace_art: where the pictures come from; `paths` (own) or `rels` (book: relative to the output folder;
     * generated: inside Interactive_Images/). */
    source?: "own" | "book" | "generated";
    paths?: string[];
    /** set_pick: the ticked names. */
    names?: string[];
    /** set_priority: 0-5 (0 removes it). */
    value?: number;
    name?: string;
    text?: string;
    path?: string;
    rel?: string;
    /** move_picture: -1 (Move left) or +1 (Move right). */
    delta?: number;
    /** set_picture_order: the card's pictures in the dragged order. */
    rels?: string[];
    /** delete_picture from the gallery: several pictures at once. */
    pictures?: Array<{ name: string; rel: string }>;
  }) =>
    this.request<InteractiveReferences>("/api/interactive-images/references/edit", {
      method: "POST",
      body: JSON.stringify(body),
    });
  /** A card's Add additional art: starts the job (Stop it with stopJob, follow it with jobs). */
  interactiveAdditionalArt = (folder: string, name: string) =>
    this.request<JobInfo>("/api/interactive-images/additional-art", {
      method: "POST",
      body: JSON.stringify({ folder, name }),
    });
  /**
   * Generate profile / Generate art / Add additional art of one card or all the selected cards at once (one job, one
   * request per entry, in parallel with batch mode, each result saved as it arrives).
   */
  interactiveGenerate = (folder: string, names: string[], step: "profile" | "art" | "both" | "additional", versions = 1) =>
    this.request<JobInfo>("/api/interactive-images/generate", {
      method: "POST",
      // Regenerate art ▾: `versions` above 1 draws that many new versions, each kept as its own version
      body: JSON.stringify(versions > 1 ? { folder, names, step, versions } : { folder, names, step }),
    });
  /** Generate references: what the characters the settings select still lack, as one job. */
  interactiveGenerateMissing = (folder: string, step: "profile" | "art" | "both") =>
    this.request<JobInfo>("/api/interactive-images/generate", {
      method: "POST",
      body: JSON.stringify({ folder, step, missing: true }),
    });
  /** ✨ Expand Art style reference: starts the job; its outputs are the `count` new pictures, already stored as the art style. */
  interactiveExpandStyle = (folder: string, count: number) =>
    this.request<JobInfo>("/api/interactive-images/expand-style", { method: "POST", body: JSON.stringify({ folder, count }) });
  /** 📋 Create Reference sheet: a job that draws a sheet of the character in your picture at `path`. */
  interactiveCreateSheet = (folder: string, path: string) =>
    this.request<JobInfo>("/api/interactive-images/create-sheet", { method: "POST", body: JSON.stringify({ folder, path }) });
  /** 📋 Create reference sheet… of `name`'s own pictures: `box` is the part to send (null = all of it), for this request only. */
  interactiveCardSheet = (folder: string, name: string, pictures: Array<{ rel: string; box: CropBox | null }>) =>
    this.request<JobInfo>("/api/interactive-images/card-sheet", { method: "POST", body: JSON.stringify({ folder, name, pictures }) });
  /** The Expanded references gallery, read or (with `change`) changed; every change is saved at once. */
  interactiveExpandedReferences = (change: { action?: "add" | "set_on" | "remove"; paths?: string[]; on?: boolean } = {}) =>
    this.request<InteractiveExpandedReferences>("/api/interactive-images/expanded-references", {
      method: "POST",
      body: JSON.stringify(change),
    });
  /** 💾 Save image…: the whole file behind the picture URL `src`, copied as it is to `target`. */
  interactiveSavePicture = (src: string, target: string) =>
    this.request<{ path: string }>("/api/interactive-images/save-picture", {
      method: "POST",
      body: JSON.stringify({ picture: Object.fromEntries(new URL(src).searchParams), target }),
    });
  /** How many chapters an Interactive Images run of the book would make pictures for, and how many characters it makes first. */
  interactivePending = (folder: string) =>
    this.request<{ chapters: number; characters: number }>("/api/interactive-images/pending", { method: "POST", body: JSON.stringify({ folder }) });
  /** A card picture's Regenerate sheet (from… `parent`, stored as its parent): starts the card's job. */
  interactiveRegenerateSheet = (folder: string, name: string, rel: string, parent?: string) =>
    this.request<JobInfo>("/api/interactive-images/regenerate-sheet", {
      method: "POST",
      body: JSON.stringify({ folder, name, rel, parent: parent ?? "" }),
    });
  /** 🔄 Regenerate image: a chapter picture (`file` in Interactive_Images/) drawn again from its own record, as a job. */
  interactiveRegenerateImage = (folder: string, file: string) =>
    this.request<JobInfo>("/api/interactive-images/regenerate-image", {
      method: "POST",
      body: JSON.stringify({ folder, file }),
    });
  /** 🛠 Fix this image…: the chapter picture `file` sent back to the image model with `prompt` (the window's text as
   *  it is), as a job; `preset` is remembered as the last one used. */
  interactiveFixImage = (folder: string, file: string, prompt: string, preset: string) =>
    this.request<JobInfo>("/api/interactive-images/fix-image", {
      method: "POST",
      body: JSON.stringify({ folder, file, prompt, preset }),
    });
  /** 🛠 Fix selected (with `prompt`) / 🔄 Regenerate selected of several chapter pictures: one job, in parallel. */
  interactiveRedrawImages = (folder: string, files: string[], fix?: { prompt: string; preset: string }) =>
    this.request<JobInfo>("/api/interactive-images/redraw-images", {
      method: "POST",
      body: JSON.stringify({ folder, files, ...fix }),
    });
  /** The Art style reference picture of `choice` and its crop. */
  // (`choice` "expanded:<path>": that picture of the Expanded references)
  interactiveStylePicture = (folder: string, choice: string) =>
    this.request<InteractiveStylePicture>("/api/interactive-images/style-picture", {
      method: "POST",
      body: JSON.stringify({ folder, choice }),
    });
  /** ✂ Crop… saved: `box` null = the whole picture. The picture file is not changed. */
  interactiveStyleCrop = (folder: string, choice: string, box: CropBox | null) =>
    this.request<InteractiveStylePicture>("/api/interactive-images/style-crop", {
      method: "POST",
      body: JSON.stringify({ folder, choice, box }),
    });
  /** The Art style reference picture's URL (`crop`: its cropped part); `version` changes with the file and the crop. */
  interactiveStylePictureUrl = (folder: string, choice: string, crop: boolean, version = "", thumb = 0): string =>
    this.assetUrl(
      `/api/interactive-images/picture?folder=${encodeURIComponent(folder)}&style=${encodeURIComponent(choice)}${crop ? "&crop=1" : ""}${pictureUrlTail(version, thumb)}`,
    ) ?? "";
  /** The Fix this image window's presets. */
  interactiveFixPresets = () => this.request<InteractiveFixPresets>("/api/interactive-images/fix-presets");
  /** 💾 Save as preset… of the Fix window (a built-in name is refused). */
  interactiveSaveFixPreset = (name: string, text: string) =>
    this.request<InteractiveFixPresets>("/api/interactive-images/fix-presets/save", {
      method: "POST",
      body: JSON.stringify({ name, text }),
    });
  /** The Fix window's 💾 Save: `text` becomes preset `name`'s text (a built-in keeps it until Reset to default). */
  interactiveSetFixPresetText = (name: string, text: string) =>
    this.request<InteractiveFixPresets>("/api/interactive-images/fix-presets/text", {
      method: "POST",
      body: JSON.stringify({ name, text }),
    });
  /** The Fix window's Reset to default: a built-in preset's own text back. */
  interactiveResetFixPreset = (name: string) =>
    this.request<InteractiveFixPresets>("/api/interactive-images/fix-presets/reset", {
      method: "POST",
      body: JSON.stringify({ name }),
    });
  /** The Fix window's 🗑: one of your presets deleted. */
  interactiveDeleteFixPreset = (name: string) =>
    this.request<InteractiveFixPresets>("/api/interactive-images/fix-presets/delete", {
      method: "POST",
      body: JSON.stringify({ name }),
    });
  /** 🗑 Delete of chapter pictures: their figures, files, records and versions. */
  interactiveDeleteImages = (folder: string, items: Array<{ key: string; file: string }>) =>
    this.request<InteractiveDeleteImagesResult>("/api/interactive-images/delete-images", {
      method: "POST",
      body: JSON.stringify({ folder, items }),
    });
  /** ◀ Previous / Next ▶ of a chapter picture: version `index` becomes the chapter's picture. */
  interactivePictureVersion = (folder: string, file: string, index: number) =>
    this.request<{ version: number; versions: number }>("/api/interactive-images/picture-version", {
      method: "POST",
      body: JSON.stringify({ folder, file, index }),
    });
  /** The gallery: the chapter pictures and the characters' pictures ("Reference sheets"). */
  interactiveGallery = (folder: string, versionsOf = "") =>
    this.request<InteractiveGallery>("/api/interactive-images/gallery", {
      method: "POST",
      // View versions: one character's art versions only
      body: JSON.stringify(versionsOf ? { folder, versions_of: versionsOf } : { folder }),
    });
  /** A picture of one of `name`'s art versions (the card's file, or kept in the art history folder). */
  interactiveVersionPictureUrl = (folder: string, name: string, rel: string, version = "", thumb = 0): string =>
    this.assetUrl(
      `/api/interactive-images/picture?folder=${encodeURIComponent(folder)}&rel=${encodeURIComponent(rel)}&version_of=${encodeURIComponent(name)}${pictureUrlTail(version, thumb)}`,
    ) ?? "";
  /**
   * A thumbnail URL: `rel` inside Interactive_Images/, or (`book`) relative to the output folder. `version`
   * (the file's size and change time) lets the webview keep the picture until the file changes. `thumb`: a
   * reduced copy at most that many pixels on its long side.
   */
  interactivePictureUrl = (folder: string, rel: string, book = false, version = "", thumb = 0): string =>
    this.assetUrl(
      `/api/interactive-images/picture?folder=${encodeURIComponent(folder)}&rel=${encodeURIComponent(rel)}${book ? "&book=1" : ""}${pictureUrlTail(version, thumb)}`,
    ) ?? "";
  builtinStylePictureUrl = (value: string): string =>
    this.assetUrl(`/api/interactive-images/picture?builtin=${encodeURIComponent(value)}`) ?? "";
  interactivePrompts = () => this.request<{ prompts: InteractivePrompt[] }>("/api/interactive-images/prompts");
  /** The Interactive Images placeholder texts (Edit placeholder text…; no conditions). */
  interactivePlaceholders = () =>
    this.request<{ items: PlaceholderEditorItem[] }>("/api/interactive-images/placeholders");
  interactiveStyles = () => this.request<InteractiveStyles>("/api/interactive-images/styles");
  saveInteractiveStyle = (name: string, css: string) =>
    this.request<InteractiveStyles>("/api/interactive-images/styles/save", {
      method: "POST",
      body: JSON.stringify({ name, css }),
    });
  /** "New from prompt": the text model writes a stylesheet for `request`; nothing is stored (save it with saveInteractiveStyle). */
  generateInteractiveStyle = (request: string) =>
    this.request<{ name: string; css: string; warnings: string[] }>("/api/interactive-images/styles/generate", {
      method: "POST",
      body: JSON.stringify({ request }),
    });
  /** The styles editor's preview: a page of the sample chapter under `css` (no scripts). */
  interactiveStylePreview = (css: string) =>
    this.request<{ html: string }>("/api/interactive-images/styles/preview", {
      method: "POST",
      body: JSON.stringify({ css }),
    });
  deleteInteractiveStyle = (name: string) =>
    this.request<InteractiveStyles>("/api/interactive-images/styles/delete", {
      method: "POST",
      body: JSON.stringify({ name }),
    });
  glossarySummary = (book?: string) =>
    this.request<GlossarySummary>(`/api/glossary/summary${book ? `?book=${encodeURIComponent(book)}` : ""}`);
  glossaryProfiles = () => this.request<GlossaryProfilesResponse>("/api/glossary/profiles");
  saveGlossaryProfile = (name: string, content: string, bucket?: string, source_name?: string) =>
    this.request<GlossaryProfilesResponse>("/api/glossary/profiles", {
      method: "POST",
      body: JSON.stringify({ name, content, bucket, source_name }),
    });
  deleteGlossaryProfile = (name: string, bucket?: string) =>
    this.request<GlossaryProfilesResponse>(
      `/api/glossary/profiles/${encodeURIComponent(name)}${bucket ? `?bucket=${encodeURIComponent(bucket)}` : ""}`,
      { method: "DELETE" },
    );
  switchGlossaryProfile = (name: string, bucket?: string) =>
    this.request<GlossaryProfilesResponse>("/api/glossary/profiles/switch", {
      method: "POST",
      body: JSON.stringify({ name, bucket }),
    });
  syncBookGlossary = (book: string) =>
    this.request<GlossarySummary>("/api/glossary/sync-book", { method: "POST", body: JSON.stringify({ book }) });
  attachBookGlossary = (book: string, path: string) =>
    this.request<GlossarySummary>("/api/glossary/attach", { method: "POST", body: JSON.stringify({ book, path }) });

  glossaryHistory = (book?: string, catchUp = true) =>
    this.request<GlossaryHistoryView>(
      `/api/glossary/history?${new URLSearchParams({
        ...(book ? { book } : {}),
        catch_up: catchUp ? "1" : "0",
      }).toString()}`,
    );
  toggleGlossaryHistory = (enabled: boolean, book?: string) =>
    this.request<GlossaryHistoryView>("/api/glossary/history/toggle", {
      method: "POST",
      body: JSON.stringify({ enabled, ...(book ? { book } : {}) }),
    });
  saveGlossaryHistorySettings = (opts: { max_versions?: number; text_wrap?: boolean; book?: string }) =>
    this.request<GlossaryHistoryView>("/api/glossary/history/settings", {
      method: "POST",
      body: JSON.stringify(opts),
    });
  compareGlossaryHistory = (payload: { book?: string; newer_id: string; older_id?: string | null; context?: number }) =>
    this.request<GlossaryCompareResult>("/api/glossary/history/compare", {
      method: "POST",
      body: JSON.stringify(payload),
    });
  restoreGlossaryHistory = (version_id: string, book?: string) =>
    this.request<{ ok: boolean; restored_version: string; history: GlossaryHistoryView; glossary: GlossaryData }>(
      "/api/glossary/history/restore",
      { method: "POST", body: JSON.stringify({ version_id, ...(book ? { book } : {}) }) },
    );
  clearGlossaryHistory = (book?: string) =>
    this.request<GlossaryHistoryView>("/api/glossary/history/clear", {
      method: "POST",
      body: JSON.stringify({ ...(book ? { book } : {}) }),
    });

  glossaryBackups = (book?: string) =>
    this.request<GlossaryBackupsView>(`/api/glossary/backups?${new URLSearchParams(book ? { book } : {}).toString()}`);
  createGlossaryBackup = (book?: string) =>
    this.request<GlossaryBackupsView>("/api/glossary/backups/create", {
      method: "POST",
      body: JSON.stringify({ book: book ?? "" }),
    });
  restoreGlossaryBackup = (path: string, book?: string) =>
    this.request<GlossaryBackupsView>("/api/glossary/backups/restore", {
      method: "POST",
      body: JSON.stringify({ book: book ?? "", path }),
    });
  glossaryMapping = (book?: string) =>
    this.request<GlossaryMappingPreview>(`/api/glossary/mapping?${new URLSearchParams(book ? { book } : {}).toString()}`);
  unifiedGlossary = () => this.request<UnifiedGlossaryStatus>("/api/glossary/unified");
  rebuildUnifiedGlossary = () =>
    this.request<UnifiedGlossaryStatus>("/api/glossary/unified/rebuild", { method: "POST", body: "{}" });
  parallelEpubSettings = () => this.request<ParallelEpubSettings>("/api/glossary/parallel-epub");
  loadParallelEpub = (raw_path: string, translated_path: string) =>
    this.request<ParallelEpubLoad>("/api/glossary/parallel-epub/load", {
      method: "POST",
      body: JSON.stringify({ raw_path, translated_path }),
    });
  runParallelEpub = (payload: {
    raw_path: string;
    translated_path: string;
    mapping: Array<[number, number]>;
    wrapper_prompt: string;
    system_prompt: string;
    profile_name: string;
    profiles?: Record<string, string>;
  }) =>
    this.request<{ job: JobInfo; book_id: string; pairs: number }>("/api/glossary/parallel-epub/run", {
      method: "POST",
      body: JSON.stringify(payload),
    });
  clearParallelEpub = () =>
    this.request<ParallelEpubSettings>("/api/glossary/parallel-epub/clear", { method: "POST", body: "{}" });

  library = () => this.request<{ books: BookCard[]; library_dir: string }>("/api/library");
  deleteBook = (bookId: string) =>
    this.request<{ deleted: string; removed: string[]; books: BookCard[]; library_dir: string }>(
      `/api/library/book/${encodeURIComponent(bookId)}`,
      { method: "DELETE" },
    );
  /**
   * "🔄 Update EPUB…": with no `newPath` only the book-side refusals are checked (before the file
   * picker); with one, the confirmation summary. Nothing changes. A refusal throws an ApiError
   * (409) whose message is the text to show.
   */
  planSourceUpdate = (book: string, newPath?: string) =>
    this.request<{ ok: boolean; source_path?: string; plan?: SourceUpdatePlan }>("/api/library/update-source/plan", {
      method: "POST",
      body: JSON.stringify({ book, ...(newPath ? { new_path: newPath } : {}) }),
    });
  /** "🔄 Update EPUB…" after Update: the old source kept as .bak, the new file copied in under its name. */
  applySourceUpdate = (book: string, newPath: string) =>
    this.request<{ ok: boolean; result: SourceUpdateResult; books: BookCard[]; library_dir: string }>(
      "/api/library/update-source/apply",
      { method: "POST", body: JSON.stringify({ book, new_path: newPath }) },
    );
  /**
   * The Progress Manager's "+ Update EPUB" tab: with no `newPath` the Current panel alone; with one,
   * both panels, their counts and the plan Update applies. Nothing changes. A refusal throws an
   * ApiError (409) whose message is the text to show.
   */
  compareSourceUpdate = (book: string, newPath?: string) =>
    this.request<{ ok: boolean; comparison: SourceUpdateComparison }>("/api/library/update-source/compare", {
      method: "POST",
      body: JSON.stringify({ book, ...(newPath ? { new_path: newPath } : {}) }),
    });
  importPaths = (paths: string[], bookId?: string) =>
    this.request<{ imported: string[]; skipped: string[]; errors: string[]; selected_path?: string }>("/api/library/import", {
      method: "POST",
      body: JSON.stringify({ paths, ...(bookId ? { book_id: bookId } : {}) }),
    });
  importFiles = (files: Array<{ name: string; data_base64: string }>, bookId?: string) =>
    this.request<{ imported: string[]; skipped: string[]; errors: string[]; selected_path?: string }>("/api/library/import", {
      method: "POST",
      body: JSON.stringify({ files, ...(bookId ? { book_id: bookId } : {}) }),
    });

  jobs = () => this.request<JobsSnapshot>("/api/jobs");
  submitJob = (kind: string, inputs: string[], params: Record<string, unknown> = {}) =>
    this.request<JobInfo>("/api/jobs", { method: "POST", body: JSON.stringify({ kind, inputs, params }) });
  stopJob = (jobId?: string, force = false) =>
    this.request<JobInfo>("/api/jobs/stop", { method: "POST", body: JSON.stringify({ job_id: jobId, force }) });
  answerJob = (jobId: string, answer: unknown) =>
    this.request<{ ok: boolean }>(`/api/jobs/${jobId}/answer`, { method: "POST", body: JSON.stringify({ answer }) });

  /** A video's page of the Progress manager (engine video_routes.rs). */
  videoProgress = (book: string) => this.request<VideoProgress>(`/api/video/progress?book=${encodeURIComponent(book)}`);
  videoBackends = () => this.request<{ backends: Array<[string, string]>; api_entry: string }>("/api/video/backends");
  retranslateVideo = (book: string, tag: string) =>
    this.request<{ ok: boolean }>("/api/video/retranslate", { method: "POST", body: JSON.stringify({ book, tag }) });
  retranscribeVideo = (book: string, parts: number[]) =>
    this.request<{ ok: boolean }>("/api/video/retranscribe", { method: "POST", body: JSON.stringify({ book, parts }) });
  rereadVideo = (book: string) => this.request<{ ok: boolean }>("/api/video/reread", { method: "POST", body: JSON.stringify({ book }) });
  /** What can read picture subtitles, `[video_ocr_model, label]`. */
  videoOcrModels = () => this.request<{ models: Array<[string, string]> }>("/api/video/ocr/models");
  /** The `video_ocr_model` of a Hugging Face model the user typed. */
  videoOcrCustom = (id: string) => this.request<{ model: string }>("/api/video/ocr/custom", { method: "POST", body: JSON.stringify({ id }) });
  /** The styles of an .ass or .ssa file as `[name, style line]`. */
  subtitleStyles = (path: string) =>
    this.request<{ styles: Array<[string, string]> }>("/api/video/style/load", { method: "POST", body: JSON.stringify({ path }) });
  /** The name a font file has in a style, and the file (base64) for the preview. */
  subtitleFont = (path: string) =>
    this.request<{ font: string; data: string }>("/api/video/style/font", { method: "POST", body: JSON.stringify({ path }) });
  videoOutput = (book: string) => this.request<JobInfo>("/api/video/output", { method: "POST", body: JSON.stringify({ book }) });

  logs = (params?: {
    job_id?: string;
    book?: string;
    stage?: string;
    level?: string;
    search?: string;
    before_id?: number;
    after_id?: number;
    limit?: number;
  }) => {
    const qs = new URLSearchParams();
    if (params?.job_id) qs.set("job_id", params.job_id);
    if (params?.book) qs.set("book", params.book);
    if (params?.stage) qs.set("stage", params.stage);
    if (params?.level) qs.set("level", params.level);
    if (params?.search) qs.set("search", params.search);
    if (params?.before_id != null) qs.set("before_id", String(params.before_id));
    if (params?.after_id != null) qs.set("after_id", String(params.after_id));
    if (params?.limit != null) qs.set("limit", String(params.limit));
    const q = qs.toString();
    return this.request<LogsResponse>(`/api/logs${q ? `?${q}` : ""}`);
  };
  exportLogsUrl = (params?: { job_id?: string; stage?: string; level?: string; search?: string }) => {
    const qs = new URLSearchParams({ token: this.conn.token });
    if (params?.job_id) qs.set("job_id", params.job_id);
    if (params?.stage) qs.set("stage", params.stage);
    if (params?.level) qs.set("level", params.level);
    if (params?.search) qs.set("search", params.search);
    return `${this.conn.baseUrl}/api/logs/export?${qs.toString()}`;
  };
  clearLogs = (jobId?: string) =>
    this.request<{ ok: boolean; deleted: number }>("/api/logs/clear", {
      method: "POST",
      body: JSON.stringify(jobId ? { job_id: jobId } : {}),
    });

  glossary = (path?: string, book?: string) => {
    const qs = new URLSearchParams();
    if (path) qs.set("path", path);
    if (book) qs.set("book", book);
    const q = qs.toString();
    return this.request<GlossaryData>(`/api/glossary${q ? `?${q}` : ""}`);
  };
  patchGlossaryEntry = (ref: number | string, fields: Record<string, unknown>, path?: string) =>
    this.request<GlossaryData>("/api/glossary/entry", { method: "PATCH", body: JSON.stringify({ ref, fields, path }) });
  addGlossaryEntry = (entry: Record<string, unknown>, path?: string) =>
    this.request<GlossaryData>("/api/glossary/entry", { method: "POST", body: JSON.stringify({ entry, path }) });
  deleteGlossaryEntries = (refs: Array<number | string>, path?: string) =>
    this.request<GlossaryData>("/api/glossary/delete", { method: "POST", body: JSON.stringify({ refs, path }) });
  deduplicateGlossary = (path?: string) =>
    this.request<GlossaryData>("/api/glossary/deduplicate", { method: "POST", body: JSON.stringify({ path }) });
  replaceGlossary = (payload: {
    path?: string;
    find: string;
    replace: string;
    field?: "translation" | "source" | "category" | "note" | "all";
    is_regex?: boolean;
    case_sensitive?: boolean;
  }) =>
    this.request<GlossaryData & { replaced?: number }>("/api/glossary/replace", {
      method: "POST",
      body: JSON.stringify(payload),
    });
  resetGlossary = (path?: string, progressOnly = false) =>
    this.request<GlossaryData>("/api/glossary/reset", {
      method: "POST",
      body: JSON.stringify({ path, progress_only: progressOnly }),
    });

  qaChapters = (folder?: string) =>
    this.request<QaChaptersResponse>(`/api/qa/chapters${folder ? `?folder=${encodeURIComponent(folder)}` : ""}`);
  qaDiff = (chapter: string, folder?: string, strictTerms = false) => {
    const qs = new URLSearchParams({ chapter });
    if (folder) qs.set("folder", folder);
    if (strictTerms) qs.set("strict_terms", "1");
    return this.request<QaDiffData>(`/api/qa/diff?${qs.toString()}`);
  };
  qaFix = (
    chapter: string,
    paragraph: number,
    newText: string,
    folder?: string,
    trEnd?: number,
    strictTerms = false,
  ) =>
    this.request<QaDiffData>("/api/qa/fix", {
      method: "POST",
      body: JSON.stringify({
        chapter,
        paragraph,
        tr_end: trEnd ?? paragraph,
        new_text: newText,
        folder,
        strict_terms: strictTerms,
      }),
    });
  qaAllowAlias = (
    chapter: string,
    source: string,
    alias: string,
    folder?: string,
    strictTerms = false,
  ) =>
    this.request<QaDiffData>("/api/qa/allow_alias", {
      method: "POST",
      body: JSON.stringify({ chapter, source, alias, folder, strict_terms: strictTerms }),
    });

  epubPreview = (chapter = 0, folder?: string, source?: "translated" | "original") => {
    const qs = new URLSearchParams({ chapter: String(chapter) });
    if (folder) qs.set("folder", folder);
    if (source) qs.set("source", source);
    return this.request<EpubPreviewData>(`/api/epub/preview?${qs.toString()}`);
  };
  epubValidate = (folder?: string) =>
    this.request<{ valid: boolean; results: string[] }>("/api/epub/validate", { method: "POST", body: JSON.stringify({ folder }) });

  mangaPages = (folder?: string) =>
    this.request<MangaPagesData>(`/api/manga/pages${folder ? `?folder=${encodeURIComponent(folder)}` : ""}`);
  /** Pages for an explicit image list (the Manga Studio image panel), in the given order; folder is "". */
  mangaPagesForFiles = (files: string[]) =>
    this.request<MangaPagesData>("/api/manga/pages", { method: "POST", body: JSON.stringify({ files }) });
  /** Detector / OCR / cleaning choices with availability and download sizes, plus the current values. */
  mangaOptions = () => this.request<MangaOptionsView>("/api/manga/options");
  saveMangaTranslation = (pagePath: string, translation: string) =>
    this.request<{ ok: boolean; translation: string }>("/api/manga/save_translation", {
      method: "POST",
      body: JSON.stringify({ path: pagePath, translation }),
    });
  translateMangaPage = (pagePath: string, folder?: string) =>
    this.request<{ ok: boolean; translation: string; bubbles?: MangaBubble[] }>("/api/manga/translate_page", {
      method: "POST",
      body: JSON.stringify({ path: pagePath, folder }),
    });
  mangaModels = () => this.request<MangaModelsView>("/api/manga/models");
  mangaDeps = () => this.request<MangaDepsStatus>("/api/manga/deps");
  downloadMangaDeps = () => this.request<MangaDepsStatus>("/api/manga/deps/download", { method: "POST", body: "{}" });
  cancelMangaDeps = () => this.request<MangaDepsStatus>("/api/manga/deps/cancel", { method: "POST", body: "{}" });
  nerStatus = () => this.request<NerStatus>("/api/glossary-names/ner");
  installNer = () => this.request<NerStatus>("/api/glossary-names/ner/install", { method: "POST", body: "{}" });
  cancelNer = () => this.request<NerStatus>("/api/glossary-names/ner/cancel", { method: "POST", body: "{}" });
  glossaryNameReview = (bookId: string) =>
    this.request<{ review: GlossaryNameReview | null }>(`/api/glossary-names/review?book_id=${encodeURIComponent(bookId)}`);
  applyGlossaryNames = (bookId: string, items: Array<GlossaryNameFinding & { file: string }>) =>
    this.request<{ changed: Array<{ file: string; replaced: number }>; report: string }>("/api/glossary-names/apply", {
      method: "POST",
      body: JSON.stringify({ book_id: bookId, items }),
    });
  glossaryNamePreview = (bookId: string, item: GlossaryNameFinding & { file: string }) =>
    this.request<GlossaryNamePreview>("/api/glossary-names/preview", {
      method: "POST",
      body: JSON.stringify({ book_id: bookId, item }),
    });
  glossaryNameReport = (bookId: string) =>
    this.request<{ html: string }>(`/api/glossary-names/report?book_id=${encodeURIComponent(bookId)}`);
  packages = () => this.request<PackagesStatus>("/api/packages");
  installPackage = (id: string) =>
    this.request<PackagesStatus>("/api/packages/install", { method: "POST", body: JSON.stringify({ id }) });
  cancelPackage = (id: string) =>
    this.request<PackagesStatus>("/api/packages/cancel", { method: "POST", body: JSON.stringify({ id }) });
  removePackage = (id: string) =>
    this.request<PackagesStatus>("/api/packages/remove", { method: "POST", body: JSON.stringify({ id }) });
  downloadMangaModel = (id: string) =>
    this.request<MangaModelsView>("/api/manga/models/download", {
      method: "POST",
      body: JSON.stringify({ id }),
    });
  deleteMangaModel = (id: string) =>
    this.request<MangaModelsView>(`/api/manga/models/${encodeURIComponent(id)}`, {
      method: "DELETE",
    });

  // Share hosting, Google Drive sync and read-aloud (engine/crates/glossarion-server/src/extras.rs)
  /** Open a sharing-service link in the browser (the engine only accepts https links on those hosts). */
  openLink = (url: string) =>
    this.request<{ ok: boolean }>("/api/extras/open", { method: "POST", body: JSON.stringify({ url }) });
  shareState = () => this.request<ShareState>("/api/extras/share");
  shareSettings = (body: ShareSettingsBody) =>
    this.request<ShareState>("/api/extras/share/settings", { method: "POST", body: JSON.stringify(body) });
  shareConsent = (provider: string, file = "", size?: number) => {
    const qs = new URLSearchParams({ provider, file });
    if (size !== undefined) qs.set("size", String(size));
    return this.request<ShareConsent>(`/api/extras/share/consent?${qs.toString()}`);
  };
  shareUpload = (provider: string, path: string, book = "") =>
    this.request<ShareUploadResult>("/api/extras/share/upload", {
      method: "POST",
      body: JSON.stringify({ provider, path, book }),
    });
  shareDelete = (id: string, forget = false) =>
    this.request<ShareState>("/api/extras/share/delete", { method: "POST", body: JSON.stringify({ id, forget }) });
  shareTransferIt = (path: string, text: string, book = "") =>
    this.request<ShareUploadResult>("/api/extras/share/transferit", {
      method: "POST",
      body: JSON.stringify({ path, text, book }),
    });
  sharePixeldrainCheck = () =>
    this.request<{ valid: boolean }>("/api/extras/share/pixeldrain-check", { method: "POST", body: "{}" });

  driveState = () => this.request<DriveState>("/api/extras/drive");
  driveSettings = (body: Partial<{
    enabled: boolean; mode: string; folder: string; one_zip: boolean; use_own_client: boolean;
    own_client_id: string; own_client_secret: string;
  }>) => this.request<DriveState>("/api/extras/drive/settings", { method: "POST", body: JSON.stringify(body) });
  driveSignIn = () => this.request<DriveState>("/api/extras/drive/signin", { method: "POST", body: "{}" });
  driveSignOut = () => this.request<DriveState>("/api/extras/drive/signout", { method: "POST", body: "{}" });
  driveSync = (book: string, mode?: string) =>
    this.request<{ summary: string; state: DriveState }>("/api/extras/drive/sync", {
      method: "POST",
      body: JSON.stringify({ book, mode }),
    });

  ttsState = () => this.request<TtsState>("/api/extras/tts");
  /** One clip of read-aloud audio (an object-URL-ready Blob). */
  ttsSynthesize = async (text: string, voice?: string, instructions?: string): Promise<Blob> => {
    const res = await fetch(`${this.conn.baseUrl}/api/extras/tts/synthesize`, {
      method: "POST",
      headers: { Authorization: `Bearer ${this.conn.token}`, "Content-Type": "application/json" },
      body: JSON.stringify({ text, voice, instructions }),
    });
    if (!res.ok) {
      const data = await res.json().catch(() => ({}));
      throw new ApiError(res.status, (data as { error?: string }).error ?? res.statusText);
    }
    return res.blob();
  };

  // Dependency welcome screen: runtime data files (engine runtime_data.rs / runtime_deps.rs)
  runtimeDeps = () => this.request<RuntimeDepsStatus>("/api/runtime-deps");
  downloadRuntimeDeps = (ids: string[]) =>
    this.request<RuntimeDepsStatus>("/api/runtime-deps/download", { method: "POST", body: JSON.stringify({ ids }) });
  cancelRuntimeDeps = () => this.request<RuntimeDepsStatus>("/api/runtime-deps/cancel", { method: "POST", body: "{}" });
  saveDepsWelcome = (choice: Record<string, boolean | string>) =>
    this.request<RuntimeDepsStatus>("/api/runtime-deps/welcome", { method: "POST", body: JSON.stringify({ choice }) });
  /** The CPU / GPU choice: picks the PyTorch build and the ONNX Runtime build the Manga downloads use. */
  setComputeDevice = (device: ComputeDevice) =>
    this.request<RuntimeDepsStatus>("/api/runtime-deps/compute", { method: "POST", body: JSON.stringify({ device }) });
  downloadTorch = (device: ComputeDevice) =>
    this.request<RuntimeDepsStatus>("/api/runtime-deps/torch/download", { method: "POST", body: JSON.stringify({ device }) });
  cancelTorch = () => this.request<RuntimeDepsStatus>("/api/runtime-deps/torch/cancel", { method: "POST", body: "{}" });
  checkTorch = () => this.request<RuntimeDepsStatus>("/api/runtime-deps/torch/check", { method: "POST", body: "{}" });
  downloadFfmpeg = () => this.request<RuntimeDepsStatus>("/api/runtime-deps/ffmpeg/download", { method: "POST", body: "{}" });
  cancelFfmpeg = () => this.request<RuntimeDepsStatus>("/api/runtime-deps/ffmpeg/cancel", { method: "POST", body: "{}" });
  /** The PDF page renderer (PDFium): scanned PDFs and the "Page Images" PDF render mode. */
  downloadPdfium = () => this.request<RuntimeDepsStatus>("/api/runtime-deps/pdfium/download", { method: "POST", body: "{}" });
  cancelPdfium = () => this.request<RuntimeDepsStatus>("/api/runtime-deps/pdfium/cancel", { method: "POST", body: "{}" });
  /** The one-time download questions waiting for an answer (KoboldCpp, the local voice, Ollama). */
  downloadQuestions = () => this.request<{ questions: DownloadQuestion[] }>("/api/download-confirm");
  answerDownload = (id: number, accept: boolean) =>
    this.request<{ ok: boolean }>("/api/download-confirm/answer", { method: "POST", body: JSON.stringify({ id, accept }) });
  /** One of a question's own buttons ("" = closed); `saved`: the setting "Don't ask again" kept. */
  answerQuestion = (id: number, choice: string, remember: boolean) =>
    this.request<{ ok: boolean; saved: Record<string, unknown> }>("/api/download-confirm/answer", {
      method: "POST",
      body: JSON.stringify({ id, choice, remember }),
    });
  /** Put the local Halgakos voice first in the Audio / TTS pool (its model downloads when it first speaks). */
  setupLocalVoice = (model = "") =>
    this.request<TtsState>("/api/extras/tts/local-voice", { method: "POST", body: JSON.stringify({ model }) });
}

/** One step of a video (engine `video_job::stage_rows`). */
export interface VideoStage {
  kind: "source" | "pictures" | "part" | "language" | "output";
  key: string | number;
  label: string;
  status: string;
  text: string;
  detail: string;
  /** The file of the step, when it is there. */
  path?: string;
  /** A language's own book: its batches. */
  book_id?: string;
}

export interface VideoProgress {
  book_id: string;
  title: string;
  folder: string;
  stages: VideoStage[];
}

/** "Subtitles found" (engine `video_job::source_question`). */
export interface VideoSourceQuestion {
  kind: "video_source";
  title: string;
  text: string;
  /** `choice` null: picture subtitles nothing here can read. */
  rows: Array<{ label: string; choice: { kind: string; index: number; path: string } | null }>;
  transcribe: string;
  selected: { kind: string; index: number; path: string };
  others: boolean;
  others_before: string;
  others_after: string;
  other_languages: Array<[string, string]>;
  other_language: string;
  dont_ask: string;
}

/** "Video translation" (engine `video_job::options_question`). */
export interface VideoOptionsQuestion {
  kind: "video_options";
  title: string;
  /** Show the transcription part. */
  transcribe: boolean;
  backend_text: string;
  backends: Array<[string, string]>;
  backend: string;
  /** The API entry a transcription uses, "" for none; `no_api_entry`: what to say then. */
  api_entry: string;
  no_api_entry: string;
  keys: string;
  audio_language_text: string;
  audio_languages: Array<[string, string]>;
  audio_language: string;
  output_text: string;
  output_modes: Array<[string, string]>;
  output_mode: string;
  languages_text: string;
  languages_tip: string;
  no_language: string;
  languages: Array<[string, boolean]>;
  /** The config keys of the style editor, and the format the style is for. */
  style: Record<string, unknown>;
  output_format: string;
  dont_ask: string;
}

/** A waiting job's question that VideoQuestions shows; any other one is the glossary review (kind "glossary_review"). */
export function isVideoQuestion(question: { kind?: unknown } | null | undefined): boolean {
  return question?.kind === "video_source" || question?.kind === "video_options";
}

/** A one-time download the engine asks about before it starts (engine download_confirm.rs). */
export interface DownloadQuestion {
  id: number;
  title: string;
  text: string;
  items: Array<{ label: string; size: number; source: string }>;
  total: number;
  folder: string;
  /** The question's own buttons, instead of Download / Cancel. */
  choices?: Array<{ id: string; label: string }>;
  /** The text of its "Don't ask again" checkbox. */
  remember?: string;
}

/** One data file the engine downloads when first needed (tokenizer tables). */
export interface RuntimeDataItem {
  id: string;
  group: string;
  name: string;
  description: string;
  fallback: string;
  version: string;
  file: string;
  url: string;
  size: number;
  sha256: string;
  installed: boolean;
  path: string;
  progress: { running: boolean; done_bytes: number; error: string | null };
}

export interface RuntimeDepsStatus {
  items: RuntimeDataItem[];
  welcome: { done: boolean; choice: Record<string, boolean | string> | null };
  deps_dir: string;
  /** The CPU / GPU choice (engine compute.rs). */
  compute?: { device: ComputeDevice; gpu_kind: string | null };
  torch?: TorchStatus;
  ffmpeg?: FfmpegStatus;
  pdfium?: PdfiumStatus;
}

export interface ShareProvider {
  id: string;
  label: string;
  operator: string;
  country: string;
  site: string;
  e2ee: boolean;
  direct: boolean;
  needs_api_key: boolean;
  can_delete: boolean;
  max_bytes: number | null;
  retention: string;
  enabled: boolean;
  consented: boolean;
  configured: boolean;
  ready: boolean;
}
export interface ShareLink {
  id: string;
  book: string;
  file_name: string;
  provider: string;
  url: string;
  can_delete: boolean;
  expires: number | null;
  downloads_limit: number | null;
  created: number;
}
export interface ShareState {
  providers: ShareProvider[];
  links: ShareLink[];
  settings: { litterbox_time: string; send_expire: number; send_downloads: number; pixeldrain_key_set: boolean };
  litterbox_times: Array<[string, string]>;
  send_expiry_choices: number[];
  send_download_choices: number[];
  transferit_start_url: string;
}
export interface ShareSettingsBody {
  provider?: string;
  enabled?: boolean;
  consent?: boolean;
  pixeldrain_api_key?: string;
  litterbox_time?: string;
  send_expire?: number;
  send_downloads?: number;
}
export interface ShareConsent {
  provider: string;
  version: number;
  title: string;
  lines: string[];
  checkbox: string;
  confirm: string;
  terms_url: string;
}
export interface ShareUploadResult {
  link?: ShareLink;
  handoff?: boolean;
  url?: string;
  hint?: string;
  file_name?: string;
  state?: ShareState;
}
export interface DriveState {
  signed_in: boolean;
  enabled: boolean;
  mode: string;
  modes: Array<[string, string]>;
  folder: { value: string; default: string; note: string };
  one_zip: boolean;
  use_own_client: boolean;
  own_client_id: string;
  own_client_secret_set: boolean;
  last_sync: { time: number; ok: boolean; summary: string; label: string } | null;
  signin: { phase: "idle" | "waiting" | "done" | "error"; message: string; auth_url: string };
}
export interface TtsState {
  ok: boolean;
  error: string;
  setup: { source: string; provider: string; model: string; voice: string; extension: string } | null;
  speeds: number[];
  provider_choices: string[];
  pool_enabled: boolean;
  /** The models of the local Halgakos voice (downloaded the first time it speaks). */
  local_voice_models?: Array<{ id: string; label: string; size: number }>;
}
