import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import type { Api, ProviderManifest } from "../../lib/api";
import { useWorkspace } from "../../state/workspace";
import { ProvidersRemotePanel } from "./ProvidersRemotePanel";

const authgpt: ProviderManifest = {
  id: "authgpt",
  name: "ChatGPT (sign-in)",
  adapter: "authgpt",
  base_url: "https://chatgpt.com/backend-api",
  default_models: [],
  requires_api_key: false,
  builtin: true,
};

describe("ProvidersRemotePanel numbered accounts", () => {
  it("adds a second sign-in and shows it as its own account", async () => {
    const second: ProviderManifest = {
      ...authgpt,
      id: "authgpt2",
      name: "ChatGPT (sign-in) #2",
      builtin: false,
      account_of: "authgpt",
      account_number: 2,
    };
    const addProviderAccount = vi.fn(async () => ({
      ok: true,
      account: second,
      providers: [authgpt, second],
    }));
    const api = {
      providers: vi.fn(async () => ({ providers: [authgpt] })),
      authStatus: vi.fn(async (id: string) => ({ ok: true, provider: id, logged_in: false, needs_login: true })),
      addProviderAccount,
    } as unknown as Api;
    useWorkspace.setState({ api });

    render(<ProvidersRemotePanel />);
    await waitFor(() => expect(screen.getByText("ChatGPT (sign-in)")).toBeTruthy());

    fireEvent.click(screen.getByRole("button", { name: /Add account/ }));
    await waitFor(() => expect(addProviderAccount).toHaveBeenCalledWith("authgpt"));
    await waitFor(() => expect(screen.getByText("ChatGPT (sign-in) #2")).toBeTruthy());
    expect(screen.getByText("authgpt2")).toBeTruthy();
    // Only the first account offers "Add account"; the new one is deletable instead.
    expect(screen.getAllByRole("button", { name: /Add account/ })).toHaveLength(1);
    expect(screen.getByTitle("Delete custom provider")).toBeTruthy();
  });
});
