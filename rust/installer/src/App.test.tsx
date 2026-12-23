import { describe, expect, it, vi } from "vitest";
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { App } from "./App";
import type { Api, Finished, Progress, SetupInfo } from "./api";
import { sampleApi } from "./sampleApi";
import { packagesLaterNote } from "./state";

const info = (over: Partial<SetupInfo> = {}): SetupInfo => ({
  version: "9.15.35", base: "C:\\Glossarion", gpu_name: "NVIDIA GeForce RTX 4070", existing: [], uninstall_folder: null, test_source: false, windows: true, os: "windows", ...over,
});

function fakeApi(over: Partial<Api> = {}) {
  let progress: ((p: Progress) => void) | null = null;
  let finished: ((f: Finished) => void) | null = null;
  const api: Api = {
    ...sampleApi,
    setupInfo: async () => info(),
    startInstall: vi.fn(async () => {}),
    cancelInstall: vi.fn(async () => {}),
    launchApp: vi.fn(async () => {}),
    exitApp: vi.fn(async () => {}),
    openFolder: vi.fn(async () => {}),
    onProgress: async (h) => {
      progress = h;
      return () => {};
    },
    onFinished: async (h) => {
      finished = h;
      return () => {};
    },
    ...over,
  };
  return { api, emit: (p: Progress) => act(() => progress?.(p)), finish: (f: Finished) => act(() => finished?.(f)) };
}

const click = (name: string | RegExp) => fireEvent.click(screen.getByRole("button", { name }));

describe("Glossarion Setup screens", () => {
  it("walks welcome, app, packages, folder, progress and done", async () => {
    const { api, emit, finish } = fakeApi();
    render(<App api={api} />);
    expect(await screen.findByText("Welcome to Glossarion")).toBeTruthy();
    click("Get started");

    // Pick your app: three cards, PySide6 recommended and chosen, each with its size
    const group = await screen.findByRole("radiogroup", { name: "App" });
    const cards = within(group).getAllByRole("radio");
    expect(cards.map((c) => c.getAttribute("aria-label"))).toEqual(["PySide6", "Flet", "Rust"]);
    expect(within(group).getByText("Recommended")).toBeTruthy();
    expect(cards[0].getAttribute("aria-checked")).toBe("true");
    expect(within(cards[0]).getByText("366 MB")).toBeTruthy();
    click("Next");

    // Packages: mandatory locked, recommended ticked (manga + PyTorch on CPU; the card is named by GPU), optional not
    await screen.findByText("Choose what to add");
    await screen.findByText("Manga translation");
    const sw = (name: string) => screen.getByRole("switch", { name }) as HTMLButtonElement;
    const radio = (name: string) => screen.getByRole("radio", { name }) as HTMLInputElement;
    expect(sw("Glossarion").disabled).toBe(true);
    expect(sw("Glossarion").getAttribute("aria-checked")).toBe("true");
    expect(sw("Manga translation").getAttribute("aria-checked")).toBe("true");
    // one PyTorch entry with the choice None / CPU / GPU, CPU chosen; no switch, no separate GPU row
    expect(screen.queryByRole("switch", { name: "PyTorch" })).toBeNull();
    expect(screen.queryByRole("switch", { name: "PyTorch (GPU)" })).toBeNull();
    expect(radio("None").checked).toBe(false);
    expect(radio("PyTorch (CPU)").checked).toBe(true);
    expect(radio("PyTorch (GPU)").checked).toBe(false);
    expect(within(screen.getByRole("region", { name: "Recommended" })).getByText("NVIDIA GeForce RTX 4070 found")).toBeTruthy();
    expect(sw("Offline translator").getAttribute("aria-checked")).toBe("false");
    expect(screen.getByText(/OCR, bubble detection and cleaning/)).toBeTruthy();
    await waitFor(() => expect(screen.getByText(/Total download/).textContent).toContain("619 MB"));

    // GPU replaces CPU in the same entry
    fireEvent.click(radio("PyTorch (GPU)"));
    await waitFor(() => expect(screen.getByText(/Total download/).textContent).toContain("2.4 GB"));
    expect(radio("PyTorch (GPU)").checked).toBe(true);
    expect(screen.getByText(/CUDA PyTorch and onnxruntime-gpu/)).toBeTruthy();
    fireEvent.click(radio("PyTorch (CPU)"));
    await waitFor(() => expect(screen.getByText(/Total download/).textContent).toContain("619 MB"));

    // None: no PyTorch; a package that needs PyTorch brings it back on CPU and the total says so
    fireEvent.click(radio("None"));
    await waitFor(() => expect(screen.getByText(/Total download/).textContent).toContain("444 MB"));
    expect(radio("None").checked).toBe(true);
    fireEvent.click(sw("QA truncation check"));
    await waitFor(() => expect(screen.getByText(/Total download/).textContent).toContain("654 MB"));
    expect(screen.getByText("QA truncation check needs PyTorch (CPU), which is added.")).toBeTruthy();
    expect(screen.getByText("added, it is needed")).toBeTruthy();
    expect(radio("PyTorch (CPU)").checked).toBe(true);
    expect(radio("None").disabled).toBe(true);
    click("Next");

    // Folder: the default, shortcuts on
    const input = (await screen.findByLabelText("Install folder")) as HTMLInputElement;
    await waitFor(() => expect(input.value).toContain("Glossarion"));
    fireEvent.change(input, { target: { value: "relative" } });
    await waitFor(() => expect(screen.getByRole("alert").textContent).toContain("full path"));
    // no Install button: Next starts the install
    expect(screen.queryByRole("button", { name: "Install" })).toBeNull();
    expect((screen.getByRole("button", { name: "Next" }) as HTMLButtonElement).disabled).toBe(true);
    fireEvent.change(input, { target: { value: "C:\\Apps\\Glossarion" } });
    await waitFor(() => expect((screen.getByRole("button", { name: "Next" }) as HTMLButtonElement).disabled).toBe(false));
    click("Next");

    // Progress: the install starts with the ticks, events move the bar
    await screen.findByText("Installing Glossarion");
    await waitFor(() => expect(api.startInstall).toHaveBeenCalledTimes(1));
    expect(api.startInstall).toHaveBeenCalledWith({
      app: "pyside6", folder: "C:\\Apps\\Glossarion", packages: ["manga", "qa_truncation"],
      desktop_shortcut: true, start_menu_shortcut: true, packages_only: false,
    });
    emit({ stage: "download", step: 2, steps: 5, title: "Downloading Glossarion (PySide6)", file: "Glossarion_v9.15.35.zip", done: 50 * 1024 * 1024, total: 134 * 1024 * 1024, speed: 11.4 * 1024 * 1024, note: "", retrying: false });
    expect(await screen.findByText("Downloading Glossarion (PySide6)")).toBeTruthy();
    expect(screen.getByText("11 MB/s")).toBeTruthy();
    expect(screen.getByText("50 MB of 134 MB")).toBeTruthy();
    expect(screen.getByText("37%")).toBeTruthy();
    expect(screen.getByText("Step 2 of 5")).toBeTruthy();
    emit({ stage: "download", step: 2, steps: 5, title: "Downloading Glossarion (PySide6)", file: "x.zip", done: 1, total: 2, speed: 0, note: "", retrying: true });
    expect(await screen.findByText(/connection dropped/)).toBeTruthy();

    // Done
    finish({ ok: true, cancelled: false, error: null, done: { app: "pyside6", folder: "C:\\Apps\\Glossarion", exe: "C:\\Apps\\Glossarion\\Glossarion.exe", version: "9.15.35", tag: "v9.15.35", packages: ["manga"], shortcuts: [], warnings: ["Note one"], restart_note: "" } });
    await screen.findByText("Glossarion is installed");
    expect(screen.getByText("You can change packages later in Settings > Update Manager > Packages.")).toBeTruthy();
    expect(screen.getByText("Note one")).toBeTruthy();
    click("Open folder");
    expect(api.openFolder).toHaveBeenCalledWith("C:\\Apps\\Glossarion");
    click("Launch Glossarion");
    await waitFor(() => expect(api.exitApp).toHaveBeenCalled());
    expect(api.launchApp).toHaveBeenCalledWith("C:\\Apps\\Glossarion");
  });

  it("Flet has nothing to add here and says where its packages are", async () => {
    const { api } = fakeApi();
    render(<App api={api} />);
    await screen.findByText("Welcome to Glossarion");
    click("Get started");
    const group = await screen.findByRole("radiogroup", { name: "App" });
    fireEvent.click(within(group).getByRole("radio", { name: "Flet" }));
    click("Next");
    expect(await screen.findByText(/nothing to add here.*Video subtitles \(ffmpeg\).*Settings > App updates > Packages/)).toBeTruthy();
    expect(screen.queryByText("Manga translation")).toBeNull();
    expect(packagesLaterNote("flet")).toContain("Settings > App updates > Packages");
  });

  it("a failed or cancelled install says so and Try again goes back to the progress screen", async () => {
    const { api, finish } = fakeApi();
    render(<App api={api} />);
    await screen.findByText("Welcome to Glossarion");
    click("Get started");
    await screen.findByRole("radiogroup", { name: "App" });
    click("Next");
    await screen.findByText("Choose what to add");
    await screen.findByText("Manga translation");
    click("Next");
    const input = (await screen.findByLabelText("Install folder")) as HTMLInputElement;
    await waitFor(() => expect((screen.getByRole("button", { name: "Next" }) as HTMLButtonElement).disabled).toBe(false));
    expect(input.value).not.toBe("");
    click("Next");
    await screen.findByText("Installing Glossarion");
    click("Cancel");
    expect(api.cancelInstall).toHaveBeenCalled();
    finish({ ok: false, cancelled: true, error: "Cancelled", done: null });
    expect(await screen.findByText("Install cancelled")).toBeTruthy();
    click("Try again");
    await screen.findByText("Installing Glossarion");
    finish({ ok: false, cancelled: false, error: "Manga translation could not be installed.", done: null });
    expect(await screen.findByText("Manga translation could not be installed.")).toBeTruthy();
    expect(screen.getByText("The install stopped")).toBeTruthy();
  });

  it("a second run offers Repair, Change packages and Uninstall", async () => {
    const existing = { app: "pyside6" as const, folder: "C:\\Glossarion\\PySide6", version: "9.15.35", packages: ["manga"], exe_exists: true };
    const { api } = fakeApi({ setupInfo: async () => info({ existing: [existing] }) });
    render(<App api={api} />);
    expect(await screen.findByText("Glossarion is already installed")).toBeTruthy();
    expect(screen.getByRole("button", { name: "Repair" })).toBeTruthy();
    expect(screen.getByRole("button", { name: "Change packages" })).toBeTruthy();
    expect(screen.getByRole("button", { name: "Uninstall" })).toBeTruthy();

    // Change packages: the installed ones are ticked, no folder screen, no app download
    click("Change packages");
    await screen.findByRole("heading", { name: "Change packages" });
    await screen.findByText("Manga translation");
    const sw = (name: string) => screen.getByRole("switch", { name }) as HTMLButtonElement;
    expect(sw("Manga translation").getAttribute("aria-checked")).toBe("true");
    // PyTorch is not installed there: the entry is on None
    expect((screen.getByRole("radio", { name: "None" }) as HTMLInputElement).checked).toBe(true);
    expect(screen.getAllByText("Installed").length).toBe(1);
    // installed: no size beside it
    expect(within(screen.getByRole("listitem", { name: "Manga translation" })).queryByText("78 MB")).toBeNull();
    fireEvent.click(sw("Offline translator"));
    // the last screen of Change packages: Next starts the change
    expect(screen.queryByRole("button", { name: "Install" })).toBeNull();
    click("Next");
    await waitFor(() => expect(api.startInstall).toHaveBeenCalled());
    expect(api.startInstall).toHaveBeenCalledWith(expect.objectContaining({ folder: existing.folder, packages_only: true, packages: ["manga", "argos"] }));
  });

  it("Repair reinstalls the same app and packages into its folder", async () => {
    const existing = { app: "rust" as const, folder: "C:\\Glossarion\\Rust", version: "9.15.34", packages: ["manga"], exe_exists: false };
    const { api } = fakeApi({ setupInfo: async () => info({ existing: [existing] }) });
    render(<App api={api} />);
    expect(await screen.findByText(/program file is missing/)).toBeTruthy();
    click("Repair");
    await waitFor(() => expect(api.startInstall).toHaveBeenCalled());
    expect(api.startInstall).toHaveBeenCalledWith(expect.objectContaining({ app: "rust", folder: existing.folder, packages: ["manga"], packages_only: false }));
  });

  it("Uninstall asks first and shows what goes", async () => {
    const existing = { app: "pyside6" as const, folder: "C:\\Glossarion\\PySide6", version: "9.15.35", packages: [], exe_exists: true };
    const runUninstall = vi.fn(async () => ({ removed_folder: true, self_exe_left: null, warnings: [] }));
    const { api } = fakeApi({ setupInfo: async () => info({ existing: [existing], uninstall_folder: existing.folder }), runUninstall });
    render(<App api={api} />);
    expect(await screen.findByText("Uninstall Glossarion")).toBeTruthy();
    expect(await screen.findByText(/4210 files, 612 MB/)).toBeTruthy();
    click("Uninstall");
    expect(runUninstall).not.toHaveBeenCalled();
    expect(await screen.findByText("Remove Glossarion?")).toBeTruthy();
    const dialog = screen.getByRole("dialog");
    fireEvent.click(within(dialog).getByRole("button", { name: "Uninstall" }));
    await screen.findByText("Glossarion was removed");
    expect(runUninstall).toHaveBeenCalledWith(existing.folder);
  });

  it("a release lookup that fails says why and can be retried", async () => {
    let calls = 0;
    const { api } = fakeApi({
      listApps: async () => {
        calls += 1;
        if (calls === 1) throw "Could not reach the release server: offline";
        return sampleApi.listApps();
      },
    });
    render(<App api={api} />);
    await screen.findByText("Welcome to Glossarion");
    click("Get started");
    expect((await screen.findByRole("alert")).textContent).toContain("offline");
    click("Try again");
    await screen.findByRole("radiogroup", { name: "App" });
  });

  it("the app cards show a screenshot each and move with the arrow keys", async () => {
    const { api } = fakeApi();
    render(<App api={api} />);
    await screen.findByText("Welcome to Glossarion");
    expect(screen.getByRole("img", { name: "Halgakos waving hello" })).toBeTruthy();
    click("Get started");
    const group = await screen.findByRole("radiogroup", { name: "App" });
    const cards = within(group).getAllByRole("radio");
    for (const c of cards) expect(within(c).getByRole("img").getAttribute("src")).toBeTruthy();
    expect(cards.map((c) => c.getAttribute("tabindex"))).toEqual(["0", "-1", "-1"]);
    fireEvent.keyDown(cards[0], { key: "ArrowRight" });
    expect(cards[1].getAttribute("aria-checked")).toBe("true");
    fireEvent.keyDown(cards[1], { key: "ArrowRight" });
    fireEvent.keyDown(cards[2], { key: "ArrowRight" });
    expect(cards[0].getAttribute("aria-checked")).toBe("true");
  });

  it("packages show the three groups, the lock, the sizes and a total that follows the ticks", async () => {
    const { api } = fakeApi();
    render(<App api={api} />);
    await screen.findByText("Welcome to Glossarion");
    click("Get started");
    await screen.findByRole("radiogroup", { name: "App" });
    click("Next");
    await screen.findByText("Manga translation");
    for (const g of ["Mandatory", "Recommended", "Optional"]) expect(screen.getByRole("region", { name: g })).toBeTruthy();
    expect(screen.getByLabelText("Always installed")).toBeTruthy();
    await screen.findByText(/Total download/);
    const footer = () => screen.getByText(/Total download/).textContent;
    const before = footer();
    // clicking the row (not only the switch) ticks an optional package
    fireEvent.click(screen.getByRole("listitem", { name: "Offline translator" }));
    expect(screen.getByRole("switch", { name: "Offline translator" }).getAttribute("aria-checked")).toBe("true");
    await waitFor(() => expect(footer()).not.toBe(before));
  });

  it("the main button has the focus on each screen, so Enter goes on", async () => {
    const { api } = fakeApi();
    render(<App api={api} />);
    await screen.findByText("Welcome to Glossarion");
    expect(document.activeElement?.textContent).toBe("Get started");
    click("Get started");
    await screen.findByRole("radiogroup", { name: "App" });
    // the focus moves in an effect after the screen renders (a slow CI runner can check before it)
    await waitFor(() => expect(document.activeElement?.textContent).toBe("Next"));
  });

  it("the folder screen sums up what will be installed and its download", async () => {
    const { api } = fakeApi();
    render(<App api={api} />);
    await screen.findByText("Welcome to Glossarion");
    click("Get started");
    await screen.findByRole("radiogroup", { name: "App" });
    click("Next");
    await screen.findByText("Manga translation");
    click("Next");
    const summary = await screen.findByRole("region", { name: "Summary" });
    await waitFor(() => expect(within(summary).getByText(/Manga translation, PyTorch \(CPU\)/)).toBeTruthy());
    expect(within(summary).getByText("PySide6")).toBeTruthy();
    expect(within(summary).getByText(/GB|MB/)).toBeTruthy();
  });

  it("the progress screen does not put the focus on Cancel, and the last screen shows Halgakos cheering", async () => {
    const { api, finish } = fakeApi();
    render(<App api={api} />);
    await screen.findByText("Welcome to Glossarion");
    click("Get started");
    await screen.findByRole("radiogroup", { name: "App" });
    click("Next");
    await screen.findByText("Manga translation");
    click("Next");
    await screen.findByRole("region", { name: "Summary" });
    await waitFor(() => expect((screen.getByRole("button", { name: "Next" }) as HTMLButtonElement).disabled).toBe(false));
    click("Next");
    await screen.findByText("Installing Glossarion");
    expect(document.activeElement?.textContent).not.toBe("Cancel");
    finish({ ok: true, cancelled: false, error: null, done: { app: "pyside6", folder: "C:\\G", exe: "C:\\G\\g.exe", version: "9.15.35", tag: "v9.15.35", packages: [], shortcuts: [], warnings: [], restart_note: "" } });
    await screen.findByText("Glossarion is installed");
    expect(screen.getByRole("img", { name: "Halgakos cheering" })).toBeTruthy();
    expect(document.activeElement?.textContent).toBe("Launch Glossarion");
  });

  /** The app list Setup gets on macOS / Linux: PySide6 greyed with the engine's reason. */
  const notOnThisSystem = (os: "macOS" | "Linux") => async () =>
    (await sampleApi.listApps()).map((a) =>
      a.id === "pyside6" ? { ...a, available: false, reason: `Not available on ${os} yet. The PySide6 app is built for Windows only.`, file: "", size: 0, size_text: "" } : a,
    );

  it("on macOS PySide6 is greyed with its reason, Flet is chosen and no shortcuts are offered", async () => {
    const { api } = fakeApi({ setupInfo: async () => info({ os: "macos", windows: false, base: "/Users/ann/Applications/Glossarion" }), listApps: notOnThisSystem("macOS") });
    render(<App api={api} />);
    expect(await screen.findByText(/Setup installs the Flet and Rust apps/)).toBeTruthy();
    click("Get started");
    const group = await screen.findByRole("radiogroup", { name: "App" });
    const pyside = within(group).getByRole("radio", { name: "PySide6" }) as HTMLButtonElement;
    expect(pyside.disabled).toBe(true);
    expect(within(pyside).getByText("Not available on macOS yet. The PySide6 app is built for Windows only.")).toBeTruthy();
    expect(within(group).queryByText("Recommended")).toBeNull();
    await waitFor(() => expect(within(group).getByRole("radio", { name: "Flet" }).getAttribute("aria-checked")).toBe("true"));
    expect((screen.getByRole("button", { name: "Next" }) as HTMLButtonElement).disabled).toBe(false);
    click("Next");
    await screen.findByText(/nothing to add here/);
    click("Next");
    await screen.findByLabelText("Install folder");
    expect(screen.getByText(/your own Applications folder/)).toBeTruthy();
    expect(screen.queryByRole("switch", { name: "Desktop shortcut" })).toBeNull();
  });

  it("on Linux the menu entry replaces the Start menu shortcut", async () => {
    const { api } = fakeApi({ setupInfo: async () => info({ os: "linux", windows: false }), listApps: notOnThisSystem("Linux") });
    render(<App api={api} />);
    await screen.findByText("Welcome to Glossarion");
    click("Get started");
    const group = await screen.findByRole("radiogroup", { name: "App" });
    expect(within(group).getByText("Not available on Linux yet. The PySide6 app is built for Windows only.")).toBeTruthy();
    fireEvent.click(within(group).getByRole("radio", { name: "Rust" }));
    click("Next");
    await screen.findByText("Choose what to add");
    click("Next");
    await screen.findByLabelText("Install folder");
    expect(screen.getByRole("switch", { name: "Desktop shortcut" })).toBeTruthy();
    expect(screen.getByRole("switch", { name: "Applications menu entry" })).toBeTruthy();
    expect(screen.queryByRole("switch", { name: "Start menu shortcut" })).toBeNull();
  });
});
