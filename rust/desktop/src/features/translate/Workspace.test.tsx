import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { AppShell } from "../../components/AppShell";
import type { Api, BookCard } from "../../lib/api";
import { useSettings } from "../../state/settings";
import { useWorkspace } from "../../state/workspace";
import tokensCss from "../../styles/tokens.css?raw";

const BOOKS: BookCard[] = [
  {
    id: "b1",
    name: "novel_cn.epub",
    title: "Chronicles of the Mist",
    path: "/books/novel_cn.epub",
    output_folder: "/out/novel_cn",
    format: "epub",
    status: "translating",
    is_in_progress: true,
    total_chapters: 835,
    completed_chapters: 66,
    failed_chapters: 0,
    pending_chapters: 769,
    percent: 7.9,
    size: 1024,
    mtime: 1000,
    target_lang: "EN",
    cover_url: null,
    accent: "#5B6AF0",
  },
  {
    id: "b2",
    name: "moonlit.epub",
    title: "Moonlit Apothecary",
    path: "/books/moonlit.epub",
    output_folder: "/out/moonlit",
    format: "epub",
    status: "completed",
    is_in_progress: false,
    total_chapters: 200,
    completed_chapters: 200,
    failed_chapters: 0,
    pending_chapters: 0,
    percent: 100,
    size: 2048,
    mtime: 900,
    target_lang: "EN",
    cover_url: null,
    accent: "#10B981",
  },
];

function makeFakeApi() {
  const submitJob = vi.fn(async (kind: string, inputs: string[]) => ({
    id: "j1",
    kind,
    inputs,
    state: "running" as const,
    phase: "Translating",
    error: null,
    outputs: [],
    progress: { total: 835, completed: 66 },
    created: 1,
    started: 1,
    finished: null,
    question: null,
  }));
  const switchProfile = vi.fn(async (name: string) => ({ active: name, prompt: `Prompt for ${name}` }));
  const api = {
    conn: { baseUrl: "http://127.0.0.1:8765", token: "dev" },
    assetUrl: () => null,
    taxonomy: async () => ({ total: 0, hidden: [], categories: [{ id: "general", title: "General", icon: "settings", subtabs: [] }] }),
    config: async () => ({
      config: {
        model: "gemini-2.5-pro",
        use_rolling_summary: true,
        auto_glossary_mode: "balanced",
        translation_temperature: 0.7,
        multipass_mode: false,
        multipass_refinement_mode: "partial",
      },
      state: {},
      path: "config.json",
    }),
    backups: async () => ({ backups: [] }),
    patch: vi.fn(async (values: Record<string, unknown>) => ({ applied: values, state: {}, backup: null })),
    library: async () => ({ books: BOOKS, library_dir: "/lib" }),
    models: async () => ({ models: ["gemini-2.5-pro", "gpt-4o", "claude-sonnet-4-5"], active: "gemini-2.5-pro" }),
    profiles: async () => ({ profiles: ["Universal", "PrimeCN"], active: "Universal", prompt: "Translate carefully." }),
    glossarySummary: async () => ({ path: "/g.csv", name: "glossary.csv", terms: 1420, mode: "balanced" }),
    jobs: async () => ({ current: null, queue: [], history: [] }),
    submitJob,
    switchProfile,
  } as unknown as Api;
  return { api, submitJob, switchProfile };
}

describe("Phase 3 Workspaces (Translate, Library, Command Palette)", () => {
  beforeEach(() => {
    useSettings.setState({ loading: false, error: null, taxonomy: null, config: {}, state: {} });
    useWorkspace.setState({
      workspace: "translate",
      lastWorkspace: "translate",
      books: [],
      activeBookPath: "",
      currentJob: null,
      logs: [],
      paletteOpen: false,
      pillVisible: false,
    });
  });

  it("renders Translate workspace with 5-pill strip and submits translation job", async () => {
    const { api, submitJob } = makeFakeApi();
    await useSettings.getState().init(api);
    await useWorkspace.getState().initWorkspace(api);

    render(<AppShell />);
    expect(screen.getByText("Chronicles of the Mist")).toBeTruthy();
    expect(screen.getByText("gemini-2.5-pro")).toBeTruthy();
    expect(screen.getByText("glossary.csv · 1420")).toBeTruthy();
    expect(screen.getByText("0.7")).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: /Run Translation/ }));
    await waitFor(() => expect(submitJob).toHaveBeenCalledWith("translate", ["/books/novel_cn.epub"], {}));
  });

  it("navigates to Library, filters books, and selects a book back into Translate", async () => {
    const { api } = makeFakeApi();
    await useSettings.getState().init(api);
    await useWorkspace.getState().initWorkspace(api);

    render(<AppShell />);
    fireEvent.click(screen.getByRole("button", { name: "Library" }));
    expect(screen.getByRole("heading", { name: "Library" })).toBeTruthy();
    expect(screen.getAllByText("Moonlit Apothecary").length).toBeGreaterThan(0);

    fireEvent.click(screen.getByRole("tab", { name: /Completed/ }));
    expect(screen.getByText("Moonlit Apothecary")).toBeTruthy();

    fireEvent.click(screen.getByText("Moonlit Apothecary"));
    expect(useWorkspace.getState().workspace).toBe("translate");
    expect(useWorkspace.getState().activeBookPath).toBe("/books/moonlit.epub");
  });

  it("opens Cmd+K Command Palette and switches profiles", async () => {
    const { api, switchProfile } = makeFakeApi();
    await useSettings.getState().init(api);
    await useWorkspace.getState().initWorkspace(api);

    render(<AppShell />);
    fireEvent.keyDown(window, { key: "k", metaKey: true });
    expect(screen.getByPlaceholderText(/Search commands/)).toBeTruthy();

    fireEvent.click(screen.getByRole("option", { name: /Switch Profile.*PrimeCN/i }));
    await waitFor(() => expect(switchProfile).toHaveBeenCalledWith("PrimeCN"));
  });

  it("autofills existing profile names in the new profile field unless profile_name_autofill is off", async () => {
    const { api } = makeFakeApi();
    await useSettings.getState().init(api);
    await useWorkspace.getState().initWorkspace(api);

    const view = render(<AppShell />);
    fireEvent.click(screen.getByRole("button", { name: /New Profile/ }));
    const input = screen.getByPlaceholderText(/New profile name/);
    expect(input.getAttribute("list")).toBe("profile-name-autofill");
    const names = Array.from(screen.getByTestId("profile-name-autofill").querySelectorAll("option")).map((o) => o.value);
    expect(names).toEqual(["Universal", "PrimeCN"]);
    view.unmount();

    useSettings.setState((s) => ({ config: { ...s.config, profile_name_autofill: false } }));
    render(<AppShell />);
    fireEvent.click(screen.getByRole("button", { name: /New Profile/ }));
    expect(screen.getByPlaceholderText(/New profile name/).getAttribute("list")).toBeNull();
    expect(screen.queryByTestId("profile-name-autofill")).toBeNull();
  });

  it("lists the built-in prompt profiles first and resets a built-in instead of deleting it", async () => {
    const { api } = makeFakeApi();
    const items = [
      { name: "Universal", content: "Edited universal", protected: true, builtin: true, modified: true },
      { name: "Refinement", content: "Refine", protected: true, builtin: true, modified: false },
      { name: "PrimeCN", content: "Mine", protected: false, builtin: false, modified: false },
    ];
    const view = { profiles: items.map((i) => i.name), items, active: "Universal", prompt: "Edited universal" };
    const deleteProfile = vi.fn(async () => ({
      ...view,
      items: [{ ...items[0], content: "Built-in universal", modified: false }, items[1], items[2]],
      prompt: "Built-in universal",
    }));
    Object.assign(api as unknown as Record<string, unknown>, { profiles: async () => view, deleteProfile });
    await useSettings.getState().init(api);
    await useWorkspace.getState().initWorkspace(api);

    render(<AppShell />);
    fireEvent.click(screen.getByRole("button", { name: "Prompt Profile" }));
    const options = screen.getAllByRole("option").map((o) => o.textContent?.trim());
    expect(options.slice(0, 3)).toEqual(["Universal", "Refinement", "PrimeCN"]);
    fireEvent.keyDown(document, { key: "Escape" });

    expect(screen.queryByRole("button", { name: "Delete profile" })).toBeNull();
    const reset = screen.getByRole("button", { name: "Reset profile to built-in text" });
    fireEvent.click(reset);
    await waitFor(() => expect(deleteProfile).toHaveBeenCalledWith("Universal"));
    await waitFor(() => expect(useWorkspace.getState().promptText).toBe("Built-in universal"));
  });

  it("navigates to Glossary, QA Scan, EPUB Studio, and Manga workspaces", async () => {
    const { api } = makeFakeApi();
    (api as unknown as Record<string, unknown>).glossary = async () => ({
      path: "/g.json",
      name: "glossary.json",
      format: "list",
      rows: [
        { ref: 0, source: "林风", translation: "Lin Feng", category: "Character", gender: "", count: 412, aliases: [], note: "Main character", auto_inject: true },
      ],
      duplicates: 0,
      categories: ["Character"],
    });
    (api as unknown as Record<string, unknown>).qaChapters = async () => ({
      folder: "/out/novel_cn",
      chapters: [{ id: "ch1.html", title: "Chapter 1", status: "completed", qa_failed: true, issue_count: 1, issues: ["Glossary mismatch"], output_file: "response_ch1.html" }],
    });
    (api as unknown as Record<string, unknown>).qaDiff = async () => ({
      chapter_id: "ch1.html",
      paragraphs: [{ index: 1, source: "林风站立。", translation: "Someone stood.", issues: [{ id: "i1", paragraph: 1, category: "Glossary", label: "Glossary mismatch · ¶1", token: "林风", expected: "Lin Feng" }] }],
      issues: [{ id: "i1", paragraph: 1, category: "Glossary", label: "Glossary mismatch · ¶1", token: "林风", expected: "Lin Feng" }],
    });
    (api as unknown as Record<string, unknown>).epubPreview = async () => ({
      folder: "/out/novel_cn",
      title: "Chronicles of the Mist",
      chapters: [{ index: 0, name: "ch1.html", title: "Chapter 1" }],
      illustrations: [],
      html: "<h2>Chapter 1</h2><p>Lin Feng stood before the mountain gate.</p>",
      valid: true,
    });
    (api as unknown as Record<string, unknown>).mangaPages = async () => ({ folder: "/out/novel_cn", pages: [] });

    await useSettings.getState().init(api);
    await useWorkspace.getState().initWorkspace(api);
    render(<AppShell />);

    fireEvent.click(screen.getByRole("button", { name: "Glossary" }));
    await waitFor(() => expect(screen.getByText("glossary.json · 1 terms · 0 duplicates")).toBeTruthy());

    fireEvent.click(screen.getByRole("button", { name: "QA Scan" }));
    await waitFor(() => expect(screen.getByText("Glossary Suggestion")).toBeTruthy());

    // Verify one-click Partial B & Partial B2 QA resolution buttons dispatch targeted refine jobs
    const submitJobSpy = vi.fn(async () => ({
      id: "j-qa-fix",
      kind: "refine",
      state: "done",
      inputs: ["/out/novel_cn"],
      outputs: [],
      progress: { total: 1, completed: 1 },
    }));
    (api as unknown as Record<string, unknown>).submitJob = submitJobSpy;
    fireEvent.click(screen.getByRole("button", { name: /Fix Chapter \(Partial B\)/i }));
    await waitFor(() =>
      expect(submitJobSpy).toHaveBeenCalledWith(
        "refine",
        ["/out/novel_cn"],
        expect.objectContaining({ mode: "partial.b", chapter_keys: ["ch1.html"], force: true }),
      ),
    );
    // runJob switches to Translate to show live logs; return to QA Scan to verify Partial B2 trigger
    fireEvent.click(screen.getByRole("button", { name: "QA Scan" }));
    await waitFor(() => expect(screen.getByRole("button", { name: /Fix All QA \(1\) · Partial B2/i })).toBeTruthy());
    fireEvent.click(screen.getByRole("button", { name: /Fix All QA \(1\) · Partial B2/i }));
    await waitFor(() =>
      expect(submitJobSpy).toHaveBeenCalledWith(
        "refine",
        ["/out/novel_cn"],
        expect.objectContaining({ mode: "partial.b2", chapter_keys: ["ch1.html"], force: true }),
      ),
    );

    fireEvent.click(screen.getByRole("button", { name: "EPUB Studio" }));
    await waitFor(() => expect(screen.getByText("Lin Feng stood before the mountain gate.")).toBeTruthy());

    fireEvent.click(screen.getByRole("button", { name: "Manga" }));
    await waitFor(() => expect(screen.getByText("Manga Studio")).toBeTruthy());

    (api as unknown as Record<string, unknown>).progress = async () => ({
      folder: "/out/novel_cn",
      summary: { total: 2, completed: 1, failed: 1, in_progress: 0, pending: 0, qa_failed: 0 },
      chapters: [
        { key: "ch1.html", title: "Chapter 1", status: "completed", qa_failed: false, qa_issues: [], model: "gemini-2.5-pro", chunks: 1, output_file: "response_ch1.html" },
        { key: "ch2.html", title: "Chapter 2", status: "failed", qa_failed: false, qa_issues: [], model: "gemini-2.5-pro", chunks: 1, output_file: "response_ch2.html" },
      ],
    });
    fireEvent.click(screen.getByRole("button", { name: "Progress" }));
    await waitFor(() => expect(screen.getByText("Progress Manager")).toBeTruthy());
  });

  it("opens real Model Picker modal and triggers provider polling", async () => {
    const { api } = makeFakeApi();
    const pollModels = vi.fn(async () => ({
      active: "gemini-2.5-pro",
      models: [{ id: "gemini-2.5-pro", provider: "gemini", polled: true, custom: false }],
      providers: [{ id: "gemini", label: "Gemini", total: 1, polled: 1, status: "ok" }],
      polled_total: 1,
      poll_summary: "Refreshed 1 provider(s)",
    }));
    (api as unknown as Record<string, unknown>).pollModels = pollModels;
    await useSettings.getState().init(api);
    await useWorkspace.getState().initWorkspace(api);

    render(<AppShell />);
    fireEvent.click(screen.getByText("gemini-2.5-pro"));
    expect(screen.getByText("Provider, API Key & Model Setup")).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: "Poll All Configured" }));
    await waitFor(() => expect(pollModels).toHaveBeenCalled());
  });

  it("sizes the Model Picker modal to the window, with its own scrolling parts", async () => {
    const { api } = makeFakeApi();
    await useSettings.getState().init(api);
    await useWorkspace.getState().initWorkspace(api);

    render(<AppShell />);
    fireEvent.click(screen.getByText("gemini-2.5-pro"));
    const panel = screen.getByRole("dialog", { name: "Provider, API Key & Model Setup" });
    // The panel follows the window (tokens.css), not fixed pixels: a capped width and height, flex column.
    expect(panel.className).toContain("modal-panel");
    expect(panel.className).toContain("modal-fill");
    expect(panel.style.getPropertyValue("--modal-max-w")).toBe("740px");
    expect(tokensCss).toMatch(/\.modal-panel \{[^}]*max-height: calc\(100vh - 2 \* var\(--modal-margin\)\)/);
    expect(tokensCss).toMatch(/\.modal-panel \{[^}]*max-width: min\(var\(--modal-max-w, 640px\), calc\(100vw - 2 \* var\(--modal-margin\)\)\)/);
    expect(tokensCss).toMatch(/\.modal-panel\.modal-fill \{[^}]*height: min\(var\(--modal-max-h, 760px\), calc\(100vh - 2 \* var\(--modal-margin\)\)\)/);

    // The provider chips and the model list scroll on their own; no fixed pixel height on the list.
    const list = screen.getByTestId("model-list");
    expect(list.className).toContain("overflow-y-auto");
    expect(list.className).toContain("flex-1");
    expect(list.className).toContain("min-h-[160px]");
    expect(list.className).not.toContain("h-[240px]");
    expect(screen.getByTestId("provider-chips").className).toContain("overflow-y-auto");

    // The manual model ID row sits outside the scrolling body, so it always stays visible.
    const body = screen.getByTestId("model-picker-body");
    const manual = screen.getByTestId("manual-model-row");
    expect(body.contains(manual)).toBe(false);
    expect(panel.contains(manual)).toBe(true);
    expect(manual.className).toContain("shrink-0");
  });

  it("switches auto_glossary_mode to Minimal via portaled SelectDropdown inside Glossary popover", async () => {
    const { api } = makeFakeApi();
    await useSettings.getState().init(api);
    await useWorkspace.getState().initWorkspace(api);
    useSettings.setState((s) => ({ config: { ...s.config, auto_glossary_mode: "off" } }));
    useWorkspace.setState({ glossary: { path: "", name: "", terms: 0, mode: "off" } });

    render(<AppShell />);
    fireEvent.click(screen.getByText("Auto: Off"));
    fireEvent.click(screen.getByRole("button", { name: "Auto-Glossary Mode" }));
    const minimalOpt = screen.getByRole("option", { name: "Minimal" });
    fireEvent.mouseDown(minimalOpt);
    fireEvent.click(minimalOpt);

    expect(useSettings.getState().config.auto_glossary_mode).toBe("minimal");
    expect(screen.getByText("Auto: Minimal")).toBeTruthy();
  });

  it("toggles multipass_mode boolean and sets multipass_refinement_mode cleanly", async () => {
    const { api } = makeFakeApi();
    await useSettings.getState().init(api);
    await useWorkspace.getState().initWorkspace(api);

    render(<AppShell />);
    fireEvent.click(screen.getByText("Off"));
    fireEvent.click(screen.getByRole("button", { name: "Full + Raw" }));

    expect(useSettings.getState().config.multipass_mode).toBe(true);
    expect(useSettings.getState().config.multipass_refinement_mode).toBe("full_with_raw");
    expect(screen.getAllByText("Full + Raw").length).toBeGreaterThan(0);

    fireEvent.click(screen.getByRole("switch", { name: "Enable Multipass Refinement" }));
    expect(useSettings.getState().config.multipass_mode).toBe(false);
    expect(screen.getByText("Off")).toBeTruthy();
  });

  it("edits batch_size and toggles batch_translation from the inline Batch pill", async () => {
    const { api } = makeFakeApi();
    await useSettings.getState().init(api);
    await useWorkspace.getState().initWorkspace(api);

    render(<AppShell />);
    fireEvent.click(screen.getByText("Batch: 5"));
    fireEvent.click(screen.getByRole("button", { name: "10" }));
    expect(useSettings.getState().config.batch_size).toBe(10);
    expect(screen.getByText("Batch: 10")).toBeTruthy();

    fireEvent.click(screen.getByRole("switch", { name: "Enable Batch Translation" }));
    expect(useSettings.getState().config.batch_translation).toBe(false);
    expect(screen.getByText("Batch: Off")).toBeTruthy();
  });

  it("Run > Interactive Images asks with the number of pending chapters and missing characters, and not when there is none", async () => {
    const { api, submitJob } = makeFakeApi();
    const pending = vi.fn(async () => ({ chapters: 0, characters: 0 }));
    Object.assign(api, { interactivePending: pending });
    await useSettings.getState().init(api);
    await useWorkspace.getState().initWorkspace(api);
    useWorkspace.setState({ workspace: "translate", currentJob: null });
    render(<AppShell />);
    const start = async () => {
      fireEvent.click(await screen.findByRole("button", { name: "More run options" }));
      fireEvent.click(screen.getByRole("button", { name: /^Interactive Images/ }));
    };
    await start();
    await waitFor(() => expect(submitJob).toHaveBeenCalledTimes(1));
    act(() => useWorkspace.setState({ currentJob: null }));
    pending.mockResolvedValue({ chapters: 0, characters: 86 });
    await start();
    const missing = await screen.findByRole("dialog", { name: "Build pending" });
    expect(missing.textContent).toContain("No chapter is pending. Make the missing profiles and reference pictures of 86 characters?");
    fireEvent.click(within(missing).getByRole("button", { name: "No" }));
    pending.mockResolvedValue({ chapters: 12, characters: 1 });
    await start();
    const dialog = await screen.findByRole("dialog", { name: "Build pending" });
    expect(dialog.textContent).toContain("Make the pictures of 12 pending chapters?");
    expect(dialog.textContent).toContain("The missing profiles and reference pictures of 1 character are made first.");
    fireEvent.click(within(dialog).getByRole("button", { name: "No" }));
    expect(submitJob).toHaveBeenCalledTimes(1);
    await start();
    fireEvent.click(within(await screen.findByRole("dialog", { name: "Build pending" })).getByRole("button", { name: "Yes" }));
    await waitFor(() => expect(submitJob).toHaveBeenCalledTimes(2));
    expect(submitJob).toHaveBeenLastCalledWith("interactive_images", expect.anything(), expect.anything());
  });

  it("hydrates unbounded persisted logs, loads earlier pages, and never wipes logs on runJob or selectBook", async () => {
    const { api } = makeFakeApi();
    const initialLogs = Array.from({ length: 2500 }, (_, i) => ({
      id: i + 101,
      seq: i + 101,
      ts: 1700000000 + i,
      stage: i % 2 === 0 ? "translate" : "glossary",
      level: "info",
      text: `Persisted log line #${i + 101}`,
    }));
    const earlierLogs = [
      { id: 1, seq: 1, ts: 1699999000, stage: "pipeline", level: "info", text: "Very first log line #1" },
    ];
    const logsMock = vi.fn(async (params?: { before_id?: number }) =>
      params?.before_id
        ? { logs: earlierLogs, total: 2501, has_more: false, boot_id: "boot-1" }
        : { logs: initialLogs, total: 2501, has_more: true, boot_id: "boot-1" },
    );
    (api as unknown as Record<string, unknown>).logs = logsMock;
    (api as unknown as Record<string, unknown>).clearLogs = vi.fn(async () => ({ ok: true, deleted: 2501 }));

    await useSettings.getState().init(api);
    await useWorkspace.getState().initWorkspace(api);

    // All 2500 logs retained without 2000-line truncation!
    expect(useWorkspace.getState().logs).toHaveLength(2500);
    expect(useWorkspace.getState().logsHasMore).toBe(true);

    // Load earlier page prepends older history
    await useWorkspace.getState().loadEarlierLogs();
    expect(useWorkspace.getState().logs).toHaveLength(2501);
    expect(useWorkspace.getState().logs[0].text).toBe("Very first log line #1");
    expect(useWorkspace.getState().logsHasMore).toBe(false);

    // Selecting another book or running a new job must NOT wipe persisted logs
    useWorkspace.getState().selectBook(BOOKS[1]);
    expect(useWorkspace.getState().logs).toHaveLength(2501);
    await useWorkspace.getState().runJob("translate");
    expect(useWorkspace.getState().logs).toHaveLength(2501);
  });

  it("exposes standalone pipeline modes in the Run split-button menu", async () => {
    const { api, submitJob } = makeFakeApi();
    await useSettings.getState().init(api);
    await useWorkspace.getState().initWorkspace(api);

    render(<AppShell />);
    fireEvent.click(screen.getByRole("button", { name: "More run options" }));
    expect(screen.getByText("Translate Only")).toBeTruthy();
    expect(screen.getByText("Extract Glossary Only")).toBeTruthy();
    expect(screen.getByText("Refine Glossary (LLM)")).toBeTruthy();
    expect(screen.getByText("Multipass Refinement Only")).toBeTruthy();
    expect(screen.getByText("Retranslate Failed / QA")).toBeTruthy();

    fireEvent.click(screen.getByText("Multipass Refinement Only"));
    await waitFor(() =>
      expect(submitJob).toHaveBeenCalledWith("refine", ["/books/novel_cn.epub"], { mode: "partial" }),
    );
  });

  it("supports aligned QA rows, Strict Terms toggle, inline Edit, and Allow Alias", async () => {
    const { api } = makeFakeApi();
    const qaDiffSpy = vi.fn(async (_ch: string, _folder?: string, strictTerms = false) => ({
      chapter_id: "ch6.html",
      paragraphs: [
        {
          index: 1,
          source_label: "2–3",
          tr_index: 2,
          tr_end: 2,
          source: "年近\n二十，却一无所得。",
          translation: "Approaching twenty with nothing to show for it.",
          issues: [],
        },
        {
          index: 2,
          source_label: "4",
          tr_index: 3,
          tr_end: 3,
          source: "众人前往九莲宗。",
          translation: "Everyone headed to the Nine-Petal Order.",
          issues: [
            {
              id: "gloss-1",
              paragraph: 2,
              category: "glossary",
              label: "Glossary mismatch",
              token: "九莲宗",
              expected: "Nine Lotus Sect",
              severity: strictTerms ? "advisory" : "high",
              reason: "Glossary name never appears anywhere in this chapter",
            },
          ],
        },
      ],
      issues: [
        {
          id: "gloss-1",
          paragraph: 2,
          category: "glossary",
          label: "Glossary mismatch",
          token: "九莲宗",
          expected: "Nine Lotus Sect",
          severity: strictTerms ? "advisory" : "high",
          reason: "Glossary name never appears anywhere in this chapter",
        },
      ],
    }));
    const qaFixSpy = vi.fn(async () => ({
      chapter_id: "ch6.html",
      paragraphs: [
        {
          index: 1,
          source_label: "2–3",
          tr_index: 2,
          tr_end: 2,
          source: "年近\n二十，却一无所得。",
          translation: "Approaching twenty with nothing to show for it.",
          issues: [],
        },
        {
          index: 2,
          source_label: "4",
          tr_index: 3,
          tr_end: 3,
          source: "众人前往九莲宗。",
          translation: "Everyone headed to the Nine Lotus Sect.",
          issues: [],
        },
      ],
      issues: [],
    }));
    const qaAllowAliasSpy = vi.fn(async () => ({
      chapter_id: "ch6.html",
      paragraphs: [
        {
          index: 1,
          source_label: "2–3",
          tr_index: 2,
          tr_end: 2,
          source: "年近\n二十，却一无所得。",
          translation: "Approaching twenty with nothing to show for it.",
          issues: [],
        },
        {
          index: 2,
          source_label: "4",
          tr_index: 3,
          tr_end: 3,
          source: "众人前往九莲宗。",
          translation: "Everyone headed to the Nine-Petal Order.",
          issues: [],
        },
      ],
      issues: [],
    }));
    (api as unknown as Record<string, unknown>).qaChapters = async () => ({
      folder: "/out/novel_cn",
      chapters: [
        {
          id: "ch6.html",
          title: "Chapter 6",
          status: "completed",
          qa_failed: true,
          issue_count: 1,
          issues: ["¶2: Glossary mismatch (九莲宗 → Nine Lotus Sect)"],
          output_file: "response_ch6.html",
        },
      ],
    });
    (api as unknown as Record<string, unknown>).qaDiff = qaDiffSpy;
    (api as unknown as Record<string, unknown>).qaFix = qaFixSpy;
    (api as unknown as Record<string, unknown>).qaAllowAlias = qaAllowAliasSpy;

    await useSettings.getState().init(api);
    await useWorkspace.getState().initWorkspace(api);
    render(<AppShell />);

    fireEvent.click(screen.getByRole("button", { name: "QA Scan" }));
    await waitFor(() => expect(screen.getByText("¶2–3")).toBeTruthy());
    expect(screen.getByText("aligned")).toBeTruthy();

    // Toggle Strict Terms switch and verify qaDiff is re-queried with strictTerms=true
    fireEvent.click(screen.getByRole("switch", { name: /Strict Terms/i }));
    await waitFor(() => expect(qaDiffSpy).toHaveBeenCalledWith("ch6.html", "/out/novel_cn", true));

    // Allow Alias flow
    fireEvent.click(screen.getByRole("button", { name: /Allow Alias/i }));
    const aliasInput = screen.getByPlaceholderText(/Accepted variant/i);
    fireEvent.change(aliasInput, { target: { value: "Nine-Petal Order" } });
    fireEvent.click(screen.getByRole("button", { name: "Save Alias" }));
    await waitFor(() =>
      expect(qaAllowAliasSpy).toHaveBeenCalledWith("ch6.html", "九莲宗", "Nine-Petal Order", "/out/novel_cn", true),
    );

    // Re-open diff with issue and verify inline Edit saves to tr_index=3, tr_end=3
    fireEvent.click(screen.getByRole("switch", { name: /Strict Terms/i }));
    await waitFor(() => expect(screen.getByRole("button", { name: "Edit" })).toBeTruthy());
    fireEvent.click(screen.getByRole("button", { name: "Edit" }));
    const textarea = screen.getByDisplayValue("Everyone headed to the Nine-Petal Order.");
    fireEvent.change(textarea, { target: { value: "Everyone headed to the Nine Lotus Sect." } });
    fireEvent.click(screen.getByRole("button", { name: "Save" }));
    await waitFor(() =>
      expect(qaFixSpy).toHaveBeenCalledWith(
        "ch6.html",
        3,
        "Everyone headed to the Nine Lotus Sect.",
        "/out/novel_cn",
        3,
        false,
      ),
    );
  });

  it("renders Manga Studio side-by-side editor, saves edits, and translates a single page", async () => {
    const { api, submitJob } = makeFakeApi();
    const saveMangaSpy = vi.fn(async (_p: string, t: string) => ({ ok: true, translation: t }));
    const translatePageSpy = vi.fn(async () => ({
      ok: true,
      translation: "1. [Hero] Let's go!",
      bubbles: [{ speaker: "Hero", source: "行くぞ！", translation: "Let's go!" }],
    }));
    (api as unknown as Record<string, unknown>).mangaPages = async () => ({
      folder: "/books/vol01.cbz",
      pages: [
        { name: "page_1.png", path: "/books/vol01_pages/page_1.png", translation: "1. Existing line", translated: true, bubbles: [] },
        { name: "page_2.png", path: "/books/vol01_pages/page_2.png", translation: "", translated: false, bubbles: [] },
      ],
    });
    (api as unknown as Record<string, unknown>).saveMangaTranslation = saveMangaSpy;
    (api as unknown as Record<string, unknown>).translateMangaPage = translatePageSpy;
    (api as unknown as Record<string, unknown>).assetUrl = (p: string) => `http://localhost${p}`;
    (api as unknown as Record<string, unknown>).mangaDeps = async () => depsStatus(true);

    await useSettings.getState().init(api);
    await useWorkspace.getState().initWorkspace(api);
    render(<AppShell />);

    fireEvent.click(screen.getByRole("button", { name: "Manga" }));
    await waitFor(() => expect(screen.getByText("2 pages · 1 translated")).toBeTruthy());

    // Edit page 1 translation and save
    const editor = await screen.findByDisplayValue("1. Existing line");
    fireEvent.change(editor, { target: { value: "1. Edited line" } });
    fireEvent.click(screen.getByRole("button", { name: "Save" }));
    await waitFor(() => expect(saveMangaSpy).toHaveBeenCalledWith("/books/vol01_pages/page_1.png", "1. Edited line"));

    // Navigate to page 2 and translate single page
    fireEvent.click(screen.getByRole("button", { name: "Next page" }));
    await waitFor(() => expect(screen.getByText("2 / 2")).toBeTruthy());
    fireEvent.click(screen.getByRole("button", { name: "Translate Page" }));
    await waitFor(() => expect(translatePageSpy).toHaveBeenCalledWith("/books/vol01_pages/page_2.png", "/books/novel_cn.epub"));
    await waitFor(() => expect(screen.getByText("Detected Bubbles (1)")).toBeTruthy());

    // Batch translate all pages dispatches manga job
    fireEvent.click(screen.getByRole("button", { name: /Translate All Pages/i }));
    await waitFor(() => expect(submitJob).toHaveBeenCalledWith("manga", ["/books/novel_cn.epub"], {}));
  });

  it("replaces the Manga tab with the dependency download until ONNX Runtime and the models are installed", async () => {
    const { api } = makeFakeApi();
    let status = depsStatus(false);
    const download = vi.fn(async () => {
      status = { ...status, progress: { ...status.progress, running: true, item: "ONNX Runtime 1.22.0", phase: "downloading", total_bytes: status.download_bytes } };
      return status;
    });
    const cancel = vi.fn(async () => {
      status = { ...status, progress: { ...status.progress, running: false, cancelled: true } };
      return status;
    });
    const pages = vi.fn(async () => ({ folder: "/out/novel_cn", pages: [] }));
    (api as unknown as Record<string, unknown>).mangaDeps = async () => status;
    (api as unknown as Record<string, unknown>).downloadMangaDeps = download;
    (api as unknown as Record<string, unknown>).cancelMangaDeps = cancel;
    (api as unknown as Record<string, unknown>).mangaPages = pages;

    await useSettings.getState().init(api);
    await useWorkspace.getState().initWorkspace(api);
    render(<AppShell />);

    fireEvent.click(screen.getByRole("button", { name: "Manga" }));
    await waitFor(() => expect(screen.getByText("Manga needs a few downloads first")).toBeTruthy());
    expect(screen.getByText("~161 MB")).toBeTruthy();
    expect(screen.getByText("430 MB")).toBeTruthy();
    // The studio (and its page list) is not shown, and nothing downloads before the click.
    expect(screen.queryByText("Translate All Pages")).toBeNull();
    expect(download).not.toHaveBeenCalled();
    expect(pages).not.toHaveBeenCalled();

    fireEvent.click(screen.getByRole("button", { name: /Download dependencies/i }));
    await waitFor(() => expect(download).toHaveBeenCalled());
    await waitFor(() => expect(screen.getByRole("progressbar")).toBeTruthy());

    fireEvent.click(screen.getByRole("button", { name: /Cancel/i }));
    await waitFor(() => expect(cancel).toHaveBeenCalled());
    await waitFor(() => expect(screen.getByText(/Download cancelled/)).toBeTruthy());

    // Retry resumes; once the engine reports everything installed the normal workspace appears.
    fireEvent.click(screen.getByRole("button", { name: /Download dependencies/i }));
    await waitFor(() => expect(download).toHaveBeenCalledTimes(2));
    status = depsStatus(true);
    await waitFor(() => expect(screen.getByText(/Translate All Pages/)).toBeTruthy(), { timeout: 3000 });
    expect(pages).toHaveBeenCalled();
  });
});

function depsStatus(installed: boolean) {
  const mb = 1024 * 1024;
  const item = (id: string, name: string, bytes: number) => ({ id, name, description: "", installed, download_bytes: installed ? 0 : bytes });
  const items = [item("onnxruntime", "ONNX Runtime 1.22.0", 72 * mb), item("rtdetr_bubble_v1", "Detector", 161 * mb), item("lama_manga_onnx", "LaMa", 197 * mb)];
  return {
    installed,
    supported: true,
    platform: "windows x86_64",
    ort_version: "1.22.0",
    deps_dir: "/data/deps",
    models_dir: "/data/models/manga",
    items,
    download_bytes: items.reduce((n, i) => n + i.download_bytes, 0),
    progress: { running: false, item: "", phase: "", done_bytes: 0, total_bytes: 0, error: null, cancelled: false },
  };
}
