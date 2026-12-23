import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import type { Api, KeyPoolsView } from "../../lib/api";
import { useSettings } from "../../state/settings";
import { useWorkspace } from "../../state/workspace";
import { KeyPoolsPanel, isKeylessProviderId } from "./KeyPoolsPanel";

function makePoolsView(): KeyPoolsView {
  return {
    main_api_key_masked: "••••1234",
    has_main_api_key: true,
    force_key_rotation: false,
    rotation_frequency: 1,
    pools: [
      {
        id: "multi",
        title: "Multi-API Keys",
        description: "Primary rotation pool",
        config_key: "multi_api_keys",
        toggle_key: "use_multi_api_keys",
        enabled: true,
        entries: [
          {
            index: 0,
            name: "Primary Key",
            provider: "openai",
            model: "gpt-4o",
            api_key_masked: "••••abcd",
            has_key: true,
            enabled: true,
            custom_endpoint: "",
            use_individual_endpoint: false,
            last_test_ok: true,
            last_test_message: "Verified",
          },
          {
            index: 1,
            name: "Secondary Key",
            provider: "anthropic",
            model: "claude-sonnet-4-5",
            api_key_masked: "••••efgh",
            has_key: true,
            enabled: true,
            custom_endpoint: "",
            use_individual_endpoint: false,
          },
        ],
      },
      {
        id: "fallback",
        title: "Fallback Keys",
        description: "Escalation pool",
        config_key: "fallback_keys",
        toggle_key: "use_fallback_keys",
        enabled: true,
        entries: [],
      },
    ],
  };
}

describe("KeyPoolsPanel", () => {
  beforeEach(() => {
    useSettings.setState({ config: { force_key_rotation: false, rotation_frequency: 1 }, state: {} });
  });

  it("supports inline edit, priority reorder, keyless provider add, and rotation toggle", async () => {
    const view = makePoolsView();
    const reorderPoolKey = vi.fn(async () => view);
    const updatePoolKey = vi.fn(async () => view);
    const addPoolKey = vi.fn(async () => view);
    const api = {
      keyPools: vi.fn(async () => view),
      providers: vi.fn(async () => ({
        providers: [
          { id: "openai", name: "OpenAI", adapter: "openai_compatible", base_url: "https://api.openai.com/v1", default_models: ["gpt-4o"], requires_api_key: true },
          { id: "ollama", name: "Ollama Local", adapter: "openai_compatible", base_url: "http://127.0.0.1:11434/v1", default_models: ["qwen2.5"], requires_api_key: false },
        ],
      })),
      toggleKeyPool: vi.fn(async () => view),
      addPoolKey,
      updatePoolKey,
      deletePoolKey: vi.fn(async () => view),
      reorderPoolKey,
      testApiKey: vi.fn(async () => ({ ok: true, message: "Verified OpenAI / gpt-4o", latency_ms: 42 })),
      exportKeyPools: vi.fn(async () => ({ pools: {} })),
      importKeyPools: vi.fn(async () => view),
      patch: vi.fn(async (values: Record<string, unknown>) => ({ applied: values, state: {}, backup: null })),
    } as unknown as Api;
    useWorkspace.setState({ api, modelItems: [] });
    useSettings.setState({ api });

    render(<KeyPoolsPanel />);
    await waitFor(() => expect(screen.getByText("Primary Key")).toBeTruthy());
    expect(screen.getByText("Verified")).toBeTruthy();

    // Priority reorder
    fireEvent.click(screen.getByRole("button", { name: "Move Secondary Key up" }));
    await waitFor(() => expect(reorderPoolKey).toHaveBeenCalledWith("multi", 1, 0));

    // Inline edit preserves existing key when API key field left blank
    fireEvent.click(screen.getByRole("button", { name: "Edit Primary Key" }));
    expect(screen.getByText("Edit Key #1")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Update Key" }));
    await waitFor(() => expect(updatePoolKey).toHaveBeenCalled());

    // Keyless Ollama provider allows saving without typing an API key
    fireEvent.click(screen.getByRole("button", { name: /Add Key/ }));
    fireEvent.click(screen.getByLabelText("Provider"));
    fireEvent.click(screen.getByText(/Ollama Local/));
    fireEvent.change(screen.getByLabelText("Model"), { target: { value: "qwen2.5" } });
    fireEvent.click(screen.getByRole("button", { name: "Save Key" }));
    await waitFor(() =>
      expect(addPoolKey).toHaveBeenCalledWith(
        "multi",
        expect.objectContaining({ provider: "ollama", api_key: "" }),
      ),
    );

    // Rotation toggle updates setting
    fireEvent.click(screen.getByRole("switch", { name: "Force Key Rotation" }));
    expect(useSettings.getState().config.force_key_rotation).toBe(true);
  });

  it("opening the Transcription pool adds the local entry and shows what it runs on", async () => {
    const pool = {
      id: "transcription",
      title: "Transcription Pool",
      description: "",
      config_key: "transcription_keys",
      toggle_key: "use_transcription_keys",
      enabled: false,
      entries: [] as KeyPoolsView["pools"][number]["entries"],
    };
    const view = makePoolsView();
    view.pools.push(pool);
    const added: KeyPoolsView = {
      ...view,
      pools: [
        ...view.pools.slice(0, -1),
        {
          ...pool,
          enabled: true,
          entries: [
            {
              index: 0,
              name: "Whisper on this computer",
              provider: "koboldpull",
              model: "koboldpull/whisper-large-v3-turbo",
              api_key_masked: "",
              has_key: false,
              enabled: true,
              custom_endpoint: "",
              use_individual_endpoint: false,
            },
          ],
        },
      ],
    };
    const ensureLocalTranscription = vi.fn(async () => added);
    const api = {
      keyPools: vi.fn(async () => view),
      providers: vi.fn(async () => ({ providers: [] })),
      ensureLocalTranscription,
      patch: vi.fn(async (values: Record<string, unknown>) => ({ applied: values, state: {}, backup: null })),
    } as unknown as Api;
    useWorkspace.setState({ api, modelItems: [] });
    useSettings.setState({ api });

    render(<KeyPoolsPanel />);
    fireEvent.click(await screen.findByRole("button", { name: /Transcription Pool/ }));
    expect(await screen.findByText("Whisper on this computer")).toBeTruthy();
    expect(ensureLocalTranscription).toHaveBeenCalledTimes(1);
    expect(screen.queryByRole("button", { name: "Test" })).toBeNull(); // a chat test cannot check these keys
    const device = screen.getByLabelText("koboldpull/ transcribes on");
    expect(device.textContent).toContain("Ask me");
    fireEvent.click(device);
    fireEvent.click(screen.getByText("CPU"));
    expect(useSettings.getState().config.transcription_local_device).toBe("cpu");
    // where "Don't ask again" on "Use an API key instead" is undone
    const backend = screen.getByLabelText("Transcribe with");
    expect(backend.textContent).toContain("Ask me");
    fireEvent.click(backend);
    fireEvent.click(screen.getByText("API keys"));
    expect(useSettings.getState().config.video_transcribe_backend).toBe("api");
  });

  it("allows moving a disabled key down cleanly without race glitches", async () => {
    const initial = makePoolsView();
    initial.pools[0].entries[0].enabled = false;
    initial.pools[0].entries[0].uid = "uid-disabled-0";
    initial.pools[0].entries[1].uid = "uid-enabled-1";

    const swapped: KeyPoolsView = {
      ...initial,
      pools: [
        {
          ...initial.pools[0],
          entries: [
            { ...initial.pools[0].entries[1], index: 0 },
            { ...initial.pools[0].entries[0], index: 1 },
          ],
        },
        ...initial.pools.slice(1),
      ],
    };

    const reorderPoolKey = vi.fn(async () => swapped);
    const api = {
      keyPools: vi.fn(async () => initial),
      providers: vi.fn(async () => ({
        providers: [
          { id: "openai", name: "OpenAI", adapter: "openai_compatible", base_url: "https://api.openai.com/v1", default_models: ["gpt-4o"], requires_api_key: true },
        ],
      })),
      toggleKeyPool: vi.fn(async () => initial),
      addPoolKey: vi.fn(async () => initial),
      updatePoolKey: vi.fn(async () => initial),
      deletePoolKey: vi.fn(async () => initial),
      reorderPoolKey,
      testApiKey: vi.fn(async () => ({ ok: true, message: "OK", latency_ms: 10 })),
      exportKeyPools: vi.fn(async () => ({ pools: {} })),
      importKeyPools: vi.fn(async () => initial),
      patch: vi.fn(async (values: Record<string, unknown>) => ({ applied: values, state: {}, backup: null })),
    } as unknown as Api;
    useWorkspace.setState({ api, modelItems: [] });
    useSettings.setState({ api });

    render(<KeyPoolsPanel />);
    await waitFor(() => expect(screen.getByText("Disabled")).toBeTruthy());

    const moveDownBtn = screen.getByRole("button", { name: "Move Primary Key down" });
    expect((moveDownBtn as HTMLButtonElement).disabled).toBe(false);
    fireEvent.click(moveDownBtn);
    await waitFor(() => expect(reorderPoolKey).toHaveBeenCalledWith("multi", 0, 1));
  });

  it("lists the API providers and requires a key for Mistral but not for numbered sign-ins", async () => {
    const view = makePoolsView();
    const addPoolKey = vi.fn(async () => view);
    const api = {
      keyPools: vi.fn(async () => view),
      providers: vi.fn(async () => ({
        providers: [
          { id: "mistral", name: "Mistral", adapter: "openai_compatible", base_url: "https://api.mistral.ai/v1", default_models: ["mistral-large-2512"], requires_api_key: true },
          { id: "groq", name: "Groq", adapter: "openai_compatible", base_url: "https://api.groq.com/openai/v1", default_models: [], requires_api_key: true },
          { id: "authgpt2", name: "ChatGPT #2", adapter: "authgpt", base_url: "", default_models: [], requires_api_key: false, account_of: "authgpt", account_number: 2 },
        ],
      })),
      toggleKeyPool: vi.fn(async () => view),
      addPoolKey,
      updatePoolKey: vi.fn(async () => view),
      deletePoolKey: vi.fn(async () => view),
      reorderPoolKey: vi.fn(async () => view),
      testApiKey: vi.fn(async () => ({ ok: true, message: "OK", latency_ms: 10 })),
      exportKeyPools: vi.fn(async () => ({ pools: {} })),
      importKeyPools: vi.fn(async () => view),
      patch: vi.fn(async (values: Record<string, unknown>) => ({ applied: values, state: {}, backup: null })),
    } as unknown as Api;
    useWorkspace.setState({ api, modelItems: [] });
    useSettings.setState({ api });

    render(<KeyPoolsPanel />);
    await waitFor(() => expect(screen.getByText("Primary Key")).toBeTruthy());
    fireEvent.click(screen.getByRole("button", { name: /Add Key/ }));
    fireEvent.click(screen.getByLabelText("Provider"));
    expect(screen.getByText(/Mistral/)).toBeTruthy();
    expect(screen.getByText(/Groq/)).toBeTruthy();

    // A keyed provider cannot be saved without a key.
    fireEvent.click(screen.getByText(/Mistral/));
    fireEvent.click(screen.getByRole("button", { name: "Save Key" }));
    expect(addPoolKey).not.toHaveBeenCalled();

    // A numbered ChatGPT sign-in is keyless.
    fireEvent.click(screen.getByLabelText("Provider"));
    fireEvent.click(screen.getByText(/ChatGPT #2/));
    fireEvent.change(screen.getByLabelText("Model"), { target: { value: "gpt-5" } });
    fireEvent.click(screen.getByRole("button", { name: "Save Key" }));
    await waitFor(() =>
      expect(addPoolKey).toHaveBeenCalledWith(
        "multi",
        expect.objectContaining({ provider: "authgpt2", api_key: "" }),
      ),
    );
  });

  it("starts on Auto (from model), needs a model, and keeps a key with no provider on Auto", async () => {
    const view = makePoolsView();
    // a key made in PySide6 / Flet: no provider, the model says which one
    view.pools[0].entries[0].provider = "";
    view.pools[0].entries[0].model = "deepseek-chat";
    const addPoolKey = vi.fn(async () => view);
    const updatePoolKey = vi.fn(async () => view);
    const api = {
      keyPools: vi.fn(async () => view),
      providers: vi.fn(async () => ({
        providers: [
          { id: "literouter", name: "LiteRouter", adapter: "openai_compatible", base_url: "https://api.literouter.com/v1", default_models: [], requires_api_key: true },
          { id: "openai", name: "OpenAI", adapter: "openai_compatible", base_url: "https://api.openai.com/v1", default_models: ["gpt-4o"], requires_api_key: true },
        ],
      })),
      toggleKeyPool: vi.fn(async () => view),
      addPoolKey,
      updatePoolKey,
      deletePoolKey: vi.fn(async () => view),
      reorderPoolKey: vi.fn(async () => view),
      testApiKey: vi.fn(async () => ({ ok: true, message: "OK", latency_ms: 10 })),
      exportKeyPools: vi.fn(async () => ({ pools: {} })),
      importKeyPools: vi.fn(async () => view),
      patch: vi.fn(async (values: Record<string, unknown>) => ({ applied: values, state: {}, backup: null })),
    } as unknown as Api;
    useWorkspace.setState({ api, modelItems: [] });
    useSettings.setState({ api });

    render(<KeyPoolsPanel />);
    await waitFor(() => expect(screen.getByText("Primary Key")).toBeTruthy());

    // Editing the provider-less key shows Auto and saves it without a provider (never LiteRouter)
    fireEvent.click(screen.getByRole("button", { name: "Edit Primary Key" }));
    expect(screen.getByLabelText("Provider").textContent).toContain("Auto (from model)");
    fireEvent.click(screen.getByRole("button", { name: "Update Key" }));
    await waitFor(() =>
      expect(updatePoolKey).toHaveBeenCalledWith("multi", 0, expect.objectContaining({ provider: "", model: "deepseek-chat" })),
    );

    // A new key starts on Auto too, and is not saved without a model
    fireEvent.click(screen.getByRole("button", { name: /Add Key/ }));
    expect(screen.getByLabelText("Provider").textContent).toContain("Auto (from model)");
    fireEvent.change(screen.getByPlaceholderText("Paste API key…"), { target: { value: "sk-test" } });
    fireEvent.click(screen.getByRole("button", { name: "Save Key" }));
    await waitFor(() => expect(screen.getByText("Please enter a model name")).toBeTruthy());
    expect(addPoolKey).not.toHaveBeenCalled();
    fireEvent.change(screen.getByLabelText("Model"), { target: { value: "gemini-2.5-flash" } });
    fireEvent.click(screen.getByRole("button", { name: "Save Key" }));
    await waitFor(() =>
      expect(addPoolKey).toHaveBeenCalledWith(
        "multi",
        expect.objectContaining({ provider: "", model: "gemini-2.5-flash", api_key: "sk-test" }),
      ),
    );
  });

  it("knows which provider ids need no key", () => {
    for (const id of ["ollama", "lmstudio", "local", "ollamapull", "koboldpull", "ocz", "vertex", "authgpt2", "AuthCd3"]) {
      expect(isKeylessProviderId(id), id).toBe(true);
    }
    for (const id of ["mistral", "groq", "deepl", "authgpt0", "authgpt2x", "authgem2"]) {
      expect(isKeylessProviderId(id), id).toBe(false);
    }
  });
});
