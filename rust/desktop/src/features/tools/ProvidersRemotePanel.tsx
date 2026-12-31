import { useEffect, useState } from "react";
import { ChevronDown, ChevronRight, Globe, LogIn, Plus, RefreshCw, Server, Trash2 } from "lucide-react";
import { ConfirmModal, SelectDropdown } from "../../components/controls";
import { HelpText } from "../../components/HelpTip";
import type { AuthStart, AuthStatus, ProviderManifest } from "../../lib/api";
import { getRemoteConfig, remoteModeAvailable, setRemoteConfig } from "../../lib/platform";
import { SHORT_HINTS } from "../../lib/shortDescriptions";
import { useWorkspace } from "../../state/workspace";
import { authUnavailableReason } from "./authUnavailable";

/** Providers that take several sign-ins (route `authgpt2/`, token file `authgpt_tokens_2.json`). */
const NUMBERED_ACCOUNT_BASES = ["authgpt", "authcd", "authnd"];

export function ProvidersRemotePanel() {
  const api = useWorkspace((s) => s.api);
  const refreshModels = useWorkspace((s) => s.refreshModels);
  const pollModels = useWorkspace((s) => s.pollModels);
  const [providers, setProviders] = useState<ProviderManifest[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [showAdd, setShowAdd] = useState(false);
  const [providersOpen, setProvidersOpen] = useState<boolean>(() => {
    try {
      const saved = localStorage.getItem("gl-providers-section-open");
      return saved === null ? true : saved === "1";
    } catch {
      return true;
    }
  });
  const toggleProvidersOpen = () => {
    setProvidersOpen((prev) => {
      const next = !prev;
      try { localStorage.setItem("gl-providers-section-open", next ? "1" : "0"); } catch { /* ignore */ }
      return next;
    });
  };
  const [authStatuses, setAuthStatuses] = useState<Record<string, AuthStatus>>({});
  const [authBusy, setAuthBusy] = useState<string | null>(null);
  // a Google sign-out while another program uses the sign-in browser: ask first
  const [busyLogout, setBusyLogout] = useState<{ provider: ProviderManifest; warning: string } | null>(null);
  // the Google sign-in that is open: its button cancels it
  const [googleLogin, setGoogleLogin] = useState<{ id: string; abort: AbortController } | null>(null);
  const [authStart, setAuthStart] = useState<AuthStart | null>(null);
  const [authCode, setAuthCode] = useState("");

  // Add custom provider form
  const [pid, setPid] = useState("");
  const [pname, setPname] = useState("");
  const [adapter, setAdapter] = useState<"openai_compatible" | "anthropic" | "gemini">("openai_compatible");
  const [baseUrl, setBaseUrl] = useState("");
  const [alias, setAlias] = useState("");
  const [defaultModels, setDefaultModels] = useState("");

  // Remote server connection config
  const [remote, setRemote] = useState(() => getRemoteConfig());
  const [testMsg, setTestMsg] = useState<string | null>(null);
  const [testing, setTesting] = useState(false);

  const isAuthProvider = (p: ProviderManifest) =>
    p.adapter === "authcd" ||
    p.adapter === "authgem" ||
    p.adapter === "authgpt" ||
    p.adapter === "authnd" ||
    p.adapter === "opera" ||
    p.adapter === "authds" ||
    p.adapter === "authchatgpt" ||
    p.adapter === "authgrok" ||
    p.adapter === "authnan" ||
    p.adapter === "authgem_vertex" ||
    p.adapter === "antigravity" ||
    p.adapter === "authza" ||
    p.adapter === "ocagy" ||
    p.adapter === "autharena" ||
    p.adapter === "search_gemini";

  // Local proxy / CLI providers keep their own sign-in; Refresh re-reads it.
  const isManagedProvider = (p: ProviderManifest) =>
    p.adapter === "antigravity" ||
    p.adapter === "authza" ||
    p.adapter === "ocagy" ||
    p.adapter === "autharena";

  const loginLabel = (p: ProviderManifest) => {
    if (p.adapter === "opera") return "Mint";
    if (p.adapter === "authgem" || p.adapter === "search_gemini") {
      return googleLogin?.id === p.id ? "Cancel sign-in" : "Google Login";
    }
    if (p.adapter === "authds") return authBusy === p.id ? "Waiting for sign-in…" : "DeepSeek Login";
    if (p.adapter === "authgrok") return "Grok Login";
    if (p.adapter === "authnan") return "NanoGPT Login";
    if (p.adapter === "authchatgpt") return "ChatGPT Login";
    if (p.adapter === "authza") return authBusy === p.id ? "Signing in…" : "Z.AI Login";
    if (p.adapter === "ocagy") return "OCAGY Login";
    if (p.adapter === "antigravity") return authBusy === p.id ? "Starting…" : "Antigravity Login";
    return "Login";
  };

  const refreshAuthStatus = async (id: string) => {
    if (!api) return;
    try {
      const status = await api.authStatus(id);
      setAuthStatuses((prev) => ({ ...prev, [id]: status }));
    } catch {
      // Non-fatal: the provider card simply keeps its previous status.
    }
  };

  const loadProviders = async () => {
    if (!api) return;
    setLoading(true);
    setError(null);
    try {
      const res = await api.providers();
      const list = res.providers ?? [];
      setProviders(list);
      const entries = await Promise.all(
        list
          .filter(isAuthProvider)
          .map(async (p) => [p.id, await api.authStatus(p.id).catch(() => null)] as const),
      );
      setAuthStatuses(
        Object.fromEntries(entries.filter((entry): entry is readonly [string, AuthStatus] => entry[1] !== null)),
      );
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setLoading(false);
    }
  };

  const handleAuthLogin = async (p: ProviderManifest) => {
    if (!api) return;
    if (googleLogin?.id === p.id) return googleLogin.abort.abort();
    const abort = new AbortController();
    setAuthBusy(p.id);
    setError(null);
    setNotice(null);
    if (p.adapter === "authgem" || p.adapter === "search_gemini") {
      setGoogleLogin({ id: p.id, abort });
      setNotice(
        "Sign in on the Google window. If another program is using Glossarion's Google sign-in browser, the window opens when it has finished.",
      );
    }
    try {
      const res = await api.authLogin(p.id, false, abort.signal);
      setNotice(null);
      if (res.status) {
        setAuthStatuses((prev) => ({ ...prev, [p.id]: res.status! }));
      }
      if (res.auth_url) {
        setAuthStart(res);
        setAuthCode("");
      } else {
        setAuthStart(null);
        await refreshAuthStatus(p.id);
        if (p.adapter === "authgem") {
          // The account decides which Gemini app models there are: read its model picker again.
          if (res.message) setNotice(res.message);
          void pollModels(p.id);
        } else {
          void refreshModels();
        }
      }
    } catch (e) {
      setNotice(abort.signal.aborted ? "Google sign-in cancelled." : null);
      if (!abort.signal.aborted) setError(e instanceof Error ? e.message : String(e));
    } finally {
      setAuthBusy(null);
      setGoogleLogin(null);
    }
  };

  const handleAuthComplete = async () => {
    if (!api || !authStart?.provider || !authCode.trim()) return;
    const providerId = authStart.provider;
    setAuthBusy(providerId);
    setError(null);
    try {
      const res = await api.authComplete(providerId, authCode.trim());
      if (res.status) {
        setAuthStatuses((prev) => ({ ...prev, [providerId]: res.status! }));
      } else {
        await refreshAuthStatus(providerId);
      }
      setAuthStart(null);
      setAuthCode("");
      void refreshModels();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setAuthBusy(null);
    }
  };

  const handleAuthRefresh = async (p: ProviderManifest) => {
    if (!api) return;
    setAuthBusy(p.id);
    setError(null);
    try {
      const res = await api.authRefresh(p.id);
      if (res.status) {
        setAuthStatuses((prev) => ({ ...prev, [p.id]: res.status! }));
      } else {
        await refreshAuthStatus(p.id);
      }
      void refreshModels();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setAuthBusy(null);
    }
  };

  const handleAuthLogout = async (p: ProviderManifest, confirmed = false) => {
    if (!api) return;
    setAuthBusy(p.id);
    setError(null);
    try {
      setNotice(null);
      if (!confirmed && (p.adapter === "authgem" || p.adapter === "search_gemini")) {
        const warning = (await api.authStatus(p.id)).logout_warning;
        if (warning) return setBusyLogout({ provider: p, warning });
      }
      const res = await api.authLogout(p.id);
      if (res.status) {
        setAuthStatuses((prev) => ({ ...prev, [p.id]: res.status! }));
      } else {
        await refreshAuthStatus(p.id);
      }
      void refreshModels();
      setAuthStart(null);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setAuthBusy(null);
    }
  };

  // authgpt / authcd / authnd accept more sign-ins: authgpt2, authgpt3 ... (Glossarion's authgptN/ routes).
  const canAddAccount = (p: ProviderManifest) => NUMBERED_ACCOUNT_BASES.includes(p.id);

  // Routes the Rust app cannot sign in to: their buttons stay disabled with the reason.
  const unavailableReason = (p: ProviderManifest) => authUnavailableReason(p.adapter);

  const handleAddAccount = async (p: ProviderManifest) => {
    if (!api) return;
    setAuthBusy(p.id);
    setError(null);
    try {
      const res = await api.addProviderAccount(p.id);
      setProviders(res.providers ?? []);
      await refreshAuthStatus(res.account.id);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setAuthBusy(null);
    }
  };

  const authStatusText = (p: ProviderManifest) => {
    const status = authStatuses[p.id];
    if (unavailableReason(p)) return "Not available in the Rust app";
    if (!status) return "Checking…";
    if (status.error) return status.error;
    if (p.adapter === "authnd") return "Browser CAPTCHA";
    if (p.adapter === "authgrok" && status.pending && !status.logged_in) {
      return "Waiting for approval…";
    }
    if (status.logged_in) {
      return status.account ? `Signed in as ${status.account}` : "Signed in";
    }
    // Logged-out chatgpt.com still answers as a guest.
    if (p.adapter === "authchatgpt") return "Guest (logged out)";
    return "Sign in required";
  };

  useEffect(() => {
    void loadProviders();
  }, [api]);

  // Grok's device login finishes in the background once the code is approved: poll its status.
  const grokPending = authStatuses["authgrok"]?.pending === true || authStart?.pending === true;
  useEffect(() => {
    if (!api || !grokPending) return;
    let stopped = false;
    const started = Date.now();
    const timer = setInterval(async () => {
      if (stopped) return;
      if (Date.now() - started > 5 * 60 * 1000) {
        clearInterval(timer);
        setAuthStart((cur) => (cur?.provider === "authgrok" ? null : cur));
        return;
      }
      try {
        const status = await api.authStatus("authgrok");
        if (stopped) return;
        setAuthStatuses((prev) => ({ ...prev, authgrok: status }));
        if (!status.pending) {
          clearInterval(timer);
          setAuthStart((cur) => (cur?.provider === "authgrok" ? null : cur));
          if (status.logged_in) void refreshModels();
          else if (status.login_error) setError(status.login_error);
        }
      } catch {
        // Keep polling; a dropped request is not a failed login.
      }
    }, 3000);
    return () => {
      stopped = true;
      clearInterval(timer);
    };
  }, [api, grokPending]);

  const handleSaveProvider = async () => {
    if (!api || !pid.trim() || !baseUrl.trim()) return;
    setError(null);
    try {
      const manifest: ProviderManifest = {
        id: pid.trim().toLowerCase().replace(/[^a-z0-9_-]/g, "_"),
        name: pname.trim() || pid.trim(),
        adapter,
        base_url: baseUrl.trim().replace(/\/$/, ""),
        default_models: defaultModels
          .split(",")
          .map((s) => s.trim())
          .filter(Boolean),
        aliases: alias
          .split(",")
          .map((s) => s.trim())
          .filter(Boolean),
      };
      const res = await api.saveProvider(manifest);
      setProviders(res.providers ?? []);
      setShowAdd(false);
      setPid("");
      setPname("");
      setBaseUrl("");
      setAlias("");
      setDefaultModels("");
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  };

  const handleDeleteProvider = async (id: string) => {
    if (!api) return;
    try {
      const res = await api.deleteProvider(id);
      setProviders(res.providers ?? []);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  };

  const handleTestRemote = async () => {
    const url = remote.url.trim().replace(/\/$/, "");
    if (!url) {
      setTestMsg("Enter a server URL first (e.g. http://192.168.1.50:8765)");
      return;
    }
    setTesting(true);
    setTestMsg(null);
    try {
      const res = await fetch(`${url}/api/health`, {
        headers: remote.token ? { Authorization: `Bearer ${remote.token.trim()}` } : {},
      });
      const data = (await res.json().catch(() => ({}))) as { ok?: boolean; engine?: string; version?: string };
      if (res.ok && data.ok) {
        setTestMsg(`Connected to ${data.engine ?? "glossarion-server"} v${data.version ?? ""}`);
      } else {
        setTestMsg(`Server responded with HTTP ${res.status}`);
      }
    } catch (e) {
      setTestMsg(`Connection failed: ${e instanceof Error ? e.message : String(e)}`);
    } finally {
      setTesting(false);
    }
  };

  const handleApplyRemote = () => {
    setRemoteConfig(remote);
    window.location.reload();
  };

  const inputCls =
    "h-8.5 w-full rounded-[7px] border border-hairline bg-field px-2.5 text-[12.5px] text-fg outline-none focus:border-accent";
  const btnCls =
    "inline-flex items-center gap-1.5 rounded-[7px] border border-hairline bg-card px-2.5 py-1.5 text-[12px] font-medium text-fg transition-colors hover:bg-card-hover disabled:opacity-40";

  return (
    <div className="space-y-5">
      {/* Modular Providers (TOML) */}
      <section className="surface-card rounded-[12px] p-5">
        <div className={`flex flex-wrap items-center justify-between gap-2 ${providersOpen ? "mb-3" : ""}`}>
          <div>
            <HelpText name="Modular Providers" short={SHORT_HINTS.providers} lineClass="pl-[23px]"
              label={(
                <button type="button" onClick={toggleProvidersOpen} aria-expanded={providersOpen} className="group flex items-start gap-2 text-left">
                  <span className="mt-0.5 text-muted group-hover:text-fg">
                    {providersOpen ? <ChevronDown size={15} /> : <ChevronRight size={15} />}
                  </span>
                  <h3 className="flex items-center gap-2 text-[14px] font-semibold tracking-[-0.01em] text-fg">
                    <Server size={15} className="text-accent" />
                    Modular Providers (User-Swappable TOML)
                    <span className="rounded-full bg-[var(--hairline)] px-2 py-0.5 text-[11px] font-medium text-muted tabular-nums">
                      {providers.length}
                    </span>
                  </h3>
                </button>
              )}
              full="Add any OpenAI-compatible proxy, LiteRouter, vLLM, or custom endpoint without rebuilding." />
          </div>
          {providersOpen && (
            <div className="flex items-center gap-2">
              <button className={btnCls} onClick={() => void loadProviders()} disabled={loading}>
                <RefreshCw size={13} className={loading ? "animate-spin" : ""} />
                Refresh
              </button>
              <button
                className="inline-flex items-center gap-1.5 rounded-[7px] bg-accent px-3 py-1.5 text-[12px] font-medium text-white transition-opacity hover:opacity-90"
                onClick={() => setShowAdd((v) => !v)}
              >
                <Plus size={13} />
                Add Provider
              </button>
            </div>
          )}
        </div>

        {providersOpen && error && <div className="mb-3 rounded-[7px] bg-danger/10 px-3 py-2 text-[12px] text-danger">{error}</div>}
        {providersOpen && notice && <div className="mb-3 rounded-[7px] bg-accent-soft px-3 py-2 text-[12px] text-fg">{notice}</div>}

        {providersOpen && showAdd && (
          <div className="mb-4 grid grid-cols-1 gap-2.5 rounded-[9px] border border-hairline bg-canvas p-3.5 sm:grid-cols-2">
            <input className={inputCls} placeholder="Provider ID (e.g. my_vllm)" value={pid} onChange={(e) => setPid(e.target.value)} />
            <input className={inputCls} placeholder="Display Name (e.g. Local vLLM)" value={pname} onChange={(e) => setPname(e.target.value)} />
            <SelectDropdown
              label="Provider adapter"
              value={adapter}
              onChange={(value) => setAdapter(value as "openai_compatible" | "anthropic" | "gemini")}
              className="w-full"
              options={[
                { value: "openai_compatible", label: "OpenAI-Compatible" },
                { value: "anthropic", label: "Anthropic Native" },
                { value: "gemini", label: "Google Gemini Native" },
              ]}
            />
            <input className={inputCls} placeholder="Base URL (e.g. http://127.0.0.1:8000/v1)" value={baseUrl} onChange={(e) => setBaseUrl(e.target.value)} />
            <input className={inputCls} placeholder="Prefix Aliases (comma-sep, e.g. vllm, local)" value={alias} onChange={(e) => setAlias(e.target.value)} />
            <input className={inputCls} placeholder="Default Models (comma-sep)" value={defaultModels} onChange={(e) => setDefaultModels(e.target.value)} />
            <div className="flex justify-end gap-2 sm:col-span-2">
              <button className={btnCls} onClick={() => setShowAdd(false)}>Cancel</button>
              <button
                className="rounded-[7px] bg-accent px-3 py-1.5 text-[12px] font-medium text-white disabled:opacity-40"
                disabled={!pid.trim() || !baseUrl.trim()}
                onClick={() => void handleSaveProvider()}
              >
                Save Provider TOML
              </button>
            </div>
          </div>
        )}

        {providersOpen && <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
          {providers.map((p) => (
            <div
              key={p.id}
              className="flex items-start justify-between gap-2 rounded-[9px] border border-hairline bg-canvas px-3.5 py-2.5"
            >
              <div className="min-w-0 flex-1">
                <div className="flex items-center gap-2">
                  <span className="text-[13px] font-semibold text-fg">{p.name}</span>
                  <span className="rounded bg-accent-soft px-1.5 py-0.5 font-mono text-[10.5px] text-accent">
                    {p.id}
                  </span>
                  {p.aliases && p.aliases.length > 0 && (
                    <span className="font-mono text-[10.5px] text-muted">({p.aliases.map((a) => `${a}/`).join(", ")})</span>
                  )}
                </div>
                <div className="mt-0.5 truncate font-mono text-[11px] text-muted" title={p.base_url}>
                  {p.base_url}
                </div>
                {isAuthProvider(p) && (
                  <div className="mt-2 space-y-1.5 rounded-[6px] border border-hairline bg-field/60 px-2 py-1.5">
                    {unavailableReason(p) && <p className="text-[10.5px] text-muted">{unavailableReason(p)}</p>}
                    <div className="flex items-center justify-between gap-2">
                      <span
                        className={`truncate text-[11px] ${
                          authStatuses[p.id]?.logged_in || p.adapter === "authnd" ? "text-fg" : "text-muted"
                        }`}
                        title={authStatuses[p.id]?.token_path}
                      >
                        {authStatusText(p)}
                      </span>
                      <div className="flex shrink-0 items-center gap-1">
                        {canAddAccount(p) && (
                          <button
                            className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[10.5px] font-medium text-muted hover:bg-card-hover hover:text-fg disabled:opacity-40"
                            title={`Add another sign-in (${p.id}2/, ${p.id}3/ ...)`}
                            disabled={authBusy === p.id || !!unavailableReason(p)}
                            onClick={() => void handleAddAccount(p)}
                          >
                            <Plus size={11} />
                            Add account
                          </button>
                        )}
                        {p.adapter !== "authnd" && (
                          <button
                            className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[10.5px] font-medium text-accent hover:bg-accent-soft disabled:opacity-40"
                            title={unavailableReason(p)}
                            disabled={(authBusy === p.id && googleLogin?.id !== p.id) || !!unavailableReason(p)}
                            onClick={() => void handleAuthLogin(p)}
                          >
                            <LogIn size={11} />
                            {loginLabel(p)}
                          </button>
                        )}
                        {(p.adapter === "authcd" ||
                          p.adapter === "authgpt" ||
                          p.adapter === "authchatgpt" ||
                          p.adapter === "authgrok" ||
                          p.adapter === "authgem_vertex" ||
                          isManagedProvider(p)) && (
                          <button
                            className="rounded px-1.5 py-0.5 text-[10.5px] font-medium text-muted hover:bg-card-hover hover:text-fg disabled:opacity-40"
                            disabled={authBusy === p.id || !!unavailableReason(p)}
                            onClick={() => void handleAuthRefresh(p)}
                          >
                            Refresh
                          </button>
                        )}
                        {p.adapter !== "authnd" && (
                          <button
                            className="rounded px-1.5 py-0.5 text-[10.5px] font-medium text-muted hover:bg-danger/10 hover:text-danger disabled:opacity-40"
                            disabled={authBusy === p.id || !!unavailableReason(p)}
                            onClick={() => void handleAuthLogout(p)}
                          >
                            Sign out
                          </button>
                        )}
                      </div>
                    </div>
                    {authStart?.provider === p.id && authStart.auth_url && (
                      <div className="space-y-1.5 border-t border-hairline pt-1.5">
                        <div className="flex flex-wrap items-center gap-2 text-[10.5px]">
                          <a
                            className="font-medium text-accent hover:underline"
                            href={authStart.auth_url}
                            target="_blank"
                            rel="noreferrer"
                          >
                            Open login page
                          </a>
                          {authStart.manual_url && (
                            <a
                              className="font-medium text-accent hover:underline"
                              href={authStart.manual_url}
                              target="_blank"
                              rel="noreferrer"
                            >
                              Manual URL
                            </a>
                          )}
                        </div>
                        {p.adapter === "authgrok" ? (
                          <div className="text-[11px] text-muted">
                            Enter code{" "}
                            <span className="font-mono font-semibold text-fg">{authStart.user_code}</span>{" "}
                            on the page; this finishes by itself once approved.
                          </div>
                        ) : (
                          <div className="flex items-center gap-1.5">
                            <input
                              className="h-7 min-w-0 flex-1 rounded-[5px] border border-hairline bg-canvas px-2 font-mono text-[11px] text-fg outline-none focus:border-accent"
                              placeholder="Paste redirect URL or authorization code"
                              value={authCode}
                              onChange={(e) => setAuthCode(e.target.value)}
                              onKeyDown={(e) => {
                                if (e.key === "Enter") void handleAuthComplete();
                              }}
                            />
                            <button
                              className="rounded bg-accent px-2 py-1 text-[10.5px] font-medium text-white disabled:opacity-40"
                              disabled={!authCode.trim() || authBusy === p.id}
                              onClick={() => void handleAuthComplete()}
                            >
                              Complete
                            </button>
                          </div>
                        )}
                      </div>
                    )}
                  </div>
                )}
              </div>
              {!p.builtin && (
                <button
                  className="rounded p-1 text-muted transition-colors hover:bg-danger/10 hover:text-danger"
                  title="Delete custom provider"
                  onClick={() => void handleDeleteProvider(p.id)}
                >
                  <Trash2 size={13} />
                </button>
              )}
            </div>
          ))}
        </div>}
      </section>

      {/* Remote Mode Switcher (browser-tab development only; the desktop app always uses its built-in engine) */}
      {remoteModeAvailable() && <section className="surface-card rounded-[12px] p-5">
        <div className="mb-3 flex items-center justify-between gap-2">
          <div>
            <h3 className="flex items-center gap-2 text-[14px] font-semibold tracking-[-0.01em] text-fg">
              <Globe size={15} className="text-accent" />
              Engine Connection (Local Embedded vs Remote Server)
            </h3>
            <p className="mt-0.5 text-[12px] text-muted">
              Run locally in-process by default, or connect to a remote headless <code className="font-mono">glossarion-server</code>.
            </p>
          </div>
          <label className="flex cursor-pointer items-center gap-2 text-[12.5px] font-medium text-fg">
            <input
              type="checkbox"
              checked={remote.enabled}
              onChange={(e) => setRemote((r) => ({ ...r, enabled: e.target.checked }))}
            />
            Remote Mode
          </label>
        </div>

        {remote.enabled && (
          <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2">
            <input
              className={inputCls}
              placeholder="Remote URL (e.g. http://192.168.1.50:8765)"
              value={remote.url}
              onMouseDown={(e) => e.stopPropagation()}
              onChange={(e) => setRemote((r) => ({ ...r, url: e.target.value }))}
            />
            <input
              className={inputCls}
              type="password"
              placeholder="Bearer Token"
              value={remote.token}
              onMouseDown={(e) => e.stopPropagation()}
              onChange={(e) => setRemote((r) => ({ ...r, token: e.target.value }))}
            />
          </div>
        )}
        <div className="mt-3 flex flex-wrap items-center justify-between gap-2">
          <span className="text-[12px] text-muted">{testMsg ?? (remote.enabled ? "Click Apply & Reconnect to switch." : "Using local embedded Rust engine.")}</span>
          <div className="flex items-center gap-2">
            {remote.enabled && (
              <button className={btnCls} disabled={testing} onClick={() => void handleTestRemote()}>
                {testing ? "Testing…" : "Test Connection"}
              </button>
            )}
            <button
              className="rounded-[7px] bg-accent px-3 py-1.5 text-[12px] font-medium text-white"
              onClick={handleApplyRemote}
            >
              Apply & Reconnect
            </button>
          </div>
        </div>
      </section>}
      <ConfirmModal
        open={busyLogout !== null}
        centered
        title="Google Account"
        message={`⚠️ ${busyLogout?.warning ?? ""}\n\nDo you want to log out?`}
        confirmLabel="Log out"
        onConfirm={() => {
          setBusyLogout(null);
          if (busyLogout) void handleAuthLogout(busyLogout.provider, true);
        }}
        onCancel={() => setBusyLogout(null)}
      />
    </div>
  );
}
