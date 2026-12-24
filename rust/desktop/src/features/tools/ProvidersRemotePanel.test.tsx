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

describe("ProvidersRemotePanel Google sign-in", () => {
  const google: ProviderManifest = { ...authgpt, id: "authgem", name: "Gemini Web", adapter: "authgem" };

  it("warns before a sign-out while another program uses the browser", async () => {
    const logout_warning = "python.exe (draw.py) is using Glossarion's Google sign-in browser right now.";
    const status = { ok: true, provider: "authgem", logged_in: true, needs_login: false };
    const authLogout = vi.fn(async () => ({ ok: true, status: { ...status, logged_in: false } }));
    const api = {
      providers: vi.fn(async () => ({ providers: [google] })),
      authStatus: vi.fn(async () => ({ ...status, logout_warning })),
      authLogout,
    } as unknown as Api;
    useWorkspace.setState({ api, refreshModels: vi.fn(async () => {}) });
    render(<ProvidersRemotePanel />);
    fireEvent.click(await screen.findByRole("button", { name: "Sign out" }));
    await screen.findByText(/draw\.py/);
    fireEvent.click(screen.getByRole("button", { name: "Cancel" }));
    expect(authLogout).not.toHaveBeenCalled();
    fireEvent.click(await screen.findByRole("button", { name: "Sign out" }));
    fireEvent.click(await screen.findByRole("button", { name: "Log out" }));
    await waitFor(() => expect(authLogout).toHaveBeenCalledTimes(1));
  });

  it("cancels an open sign-in with the same button", async () => {
    let signal: AbortSignal | undefined;
    const api = {
      providers: vi.fn(async () => ({ providers: [google] })),
      authStatus: vi.fn(async () => ({ ok: true, provider: "authgem", logged_in: false, needs_login: true })),
      authLogin: vi.fn((_id: string, _open: boolean, s: AbortSignal) => {
        signal = s;
        return new Promise((_ok, fail) => s.addEventListener("abort", () => fail(new Error("aborted"))));
      }),
    } as unknown as Api;
    useWorkspace.setState({ api });
    render(<ProvidersRemotePanel />);
    fireEvent.click(await screen.findByRole("button", { name: "Google Login" }));
    fireEvent.click(await screen.findByRole("button", { name: "Cancel sign-in" }));
    expect(signal?.aborted).toBe(true);
    await screen.findByText("Google sign-in cancelled.");
    await screen.findByRole("button", { name: "Google Login" });
  });
});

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
