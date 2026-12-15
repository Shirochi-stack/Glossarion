import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import type { Api, TtsState } from "../../lib/api";
import { ReadAloudBar } from "./ReadAloudBar";

const models = [
  { id: "Qwen/Qwen3-TTS-12Hz-1.7B-Base", label: "Qwen3-TTS 1.7B (best quality)", size: 2_458_856_928 },
  { id: "Qwen/Qwen3-TTS-12Hz-0.6B-Base", label: "Qwen3-TTS 0.6B (lighter, faster on a CPU)", size: 1_342_925_920 },
];

function state(ok: boolean): TtsState {
  return {
    ok,
    error: ok ? "" : "No text-to-speech provider is set.",
    setup: ok ? { source: "pool", provider: "halgakos_local", model: models[1].id, voice: "halgakos", extension: "wav" } : null,
    speeds: [1],
    provider_choices: ["", "halgakos_local"],
    pool_enabled: ok,
    local_voice_models: models,
  };
}

describe("ReadAloudBar local voice setup", () => {
  it("offers the local Halgakos voice when no voice is set and installs the chosen model", async () => {
    const api = {
      ttsState: vi.fn(async () => state(false)),
      setupLocalVoice: vi.fn(async () => state(true)),
    };
    render(<ReadAloudBar api={api as unknown as Api} blocks={[]} chapterKey="c1" onReading={() => undefined} />);
    const install = await screen.findByRole("button", { name: "Install the local Halgakos voice" });
    fireEvent.change(screen.getByLabelText("Local voice model"), { target: { value: models[1].id } });
    fireEvent.click(install);
    await waitFor(() => expect(api.setupLocalVoice).toHaveBeenCalledWith(models[1].id));
    await waitFor(() => expect(screen.queryByRole("button", { name: "Install the local Halgakos voice" })).toBeNull());
  });

  it("hides the offer once a voice is set", async () => {
    const api = { ttsState: vi.fn(async () => state(true)), setupLocalVoice: vi.fn() };
    render(<ReadAloudBar api={api as unknown as Api} blocks={[]} chapterKey="c1" onReading={() => undefined} />);
    await screen.findByTestId("read-aloud");
    expect(screen.queryByRole("button", { name: "Install the local Halgakos voice" })).toBeNull();
  });
});
