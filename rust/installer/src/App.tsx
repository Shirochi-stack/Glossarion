import { useCallback, useEffect, useState } from "react";
import { getApi, type Api, type AppChoice, type ExistingInstall, type SetupInfo } from "./api";
import { initialWizard, type Screen, type Wizard } from "./state";
import { WelcomeScreen } from "./screens/Welcome";
import { ManageScreen } from "./screens/Manage";
import { AppsScreen } from "./screens/Apps";
import { PackagesScreen } from "./screens/Packages";
import { FolderScreen } from "./screens/Folder";
import { ProgressScreen } from "./screens/Progress";
import { DoneScreen, FailedScreen } from "./screens/Done";
import { UninstallScreen } from "./screens/Uninstall";

/** The six screens of the install, in order (Welcome, Pick your app, Packages, Folder, Progress, Done). */
export const STEPS: { screen: Screen; label: string }[] = [
  { screen: "welcome", label: "Welcome" },
  { screen: "apps", label: "App" },
  { screen: "packages", label: "Packages" },
  { screen: "folder", label: "Folder" },
  { screen: "progress", label: "Install" },
  { screen: "done", label: "Done" },
];

export function App({ api: injected }: { api?: Api }) {
  const [api, setApi] = useState<Api | null>(injected ?? null);
  const [info, setInfo] = useState<SetupInfo | null>(null);
  const [screen, setScreen] = useState<Screen>("welcome");
  const [wiz, setWiz] = useState<Wizard>(initialWizard);
  const [apps, setApps] = useState<AppChoice[] | null>(null);
  const [appsError, setAppsError] = useState("");
  const [fatal, setFatal] = useState("");

  useEffect(() => {
    let alive = true;
    void (async () => {
      try {
        const a = injected ?? (await getApi());
        const i = await a.setupInfo();
        if (!alive) return;
        setApi(a);
        setInfo(i);
        if (i.uninstall_folder) {
          setWiz((w) => ({ ...w, folder: i.uninstall_folder ?? "" }));
          setScreen("uninstall");
        } else if (i.existing.length > 0) {
          setScreen("manage");
        }
      } catch (e) {
        if (alive) setFatal(String(e));
      }
    })();
    return () => {
      alive = false;
    };
  }, [injected]);

  const loadApps = useCallback(async () => {
    if (!api) return;
    setAppsError("");
    setApps(null);
    try {
      const list = await api.listApps();
      setApps(list);
      // a new install starts on an app this system can take (PySide6 is Windows only)
      setWiz((w) => {
        if (w.existing || list.find((a) => a.id === w.app)?.available) return w;
        const first = list.find((a) => a.available);
        return first ? { ...w, app: first.id, packages: [], folder: "" } : w;
      });
    } catch (e) {
      setAppsError(String(e));
    }
  }, [api]);

  const patch = useCallback((p: Partial<Wizard>) => setWiz((w) => ({ ...w, ...p })), []);

  if (fatal) return <Shell><p className="text-danger">{fatal}</p></Shell>;
  if (!api || !info) return <Shell><p className="text-muted">Starting...</p></Shell>;

  const go = (s: Screen) => setScreen(s);
  const startNew = () => {
    patch({ packagesOnly: false, existing: null, installed: [], done: null, error: "", cancelled: false });
    void loadApps();
    go("apps");
  };
  const manage = (existing: ExistingInstall, mode: "repair" | "change" | "uninstall") => {
    if (mode === "uninstall") {
      patch({ folder: existing.folder, existing });
      go("uninstall");
      return;
    }
    patch({
      app: existing.app,
      folder: existing.folder,
      existing,
      packagesOnly: mode === "change",
      installed: existing.packages,
      packages: existing.packages,
      done: null,
      error: "",
      cancelled: false,
    });
    void loadApps();
    go(mode === "change" ? "packages" : "progress");
  };

  return (
    <Shell step={screen}>
      {screen === "welcome" && <WelcomeScreen info={info} onNext={startNew} />}
      {screen === "manage" && <ManageScreen info={info} onChoose={manage} onNew={startNew} />}
      {screen === "apps" && (
        <AppsScreen
          apps={apps}
          error={appsError}
          selected={wiz.app}
          testSource={info.test_source}
          onRetry={() => void loadApps()}
          onSelect={(app) => patch({ app, packages: [], folder: "" })}
          onBack={() => go(info.existing.length > 0 ? "manage" : "welcome")}
          onNext={() => go("packages")}
        />
      )}
      {screen === "packages" && (
        <PackagesScreen
          api={api}
          wiz={wiz}
          onChange={(packages) => patch({ packages })}
          onBack={() => go(wiz.packagesOnly ? "manage" : "apps")}
          // Change packages has no Folder screen: its Next starts the change at once
          onNext={() => (wiz.packagesOnly ? go("progress") : go("folder"))}
          nextLabel="Next"
        />
      )}
      {screen === "folder" && (
        <FolderScreen
          api={api}
          os={info.os}
          wiz={wiz}
          onChange={patch}
          onBack={() => go("packages")}
          onNext={() => go("progress")}
        />
      )}
      {screen === "progress" && (
        <ProgressScreen
          api={api}
          wiz={wiz}
          onFinished={(f) => {
            patch({ done: f.done, error: f.error ?? "", cancelled: f.cancelled });
            go(f.ok ? "done" : "failed");
          }}
        />
      )}
      {screen === "done" && wiz.done && <DoneScreen api={api} wiz={wiz} done={wiz.done} />}
      {screen === "failed" && (
        <FailedScreen
          wiz={wiz}
          onRetry={() => go("progress")}
          onBack={() => go(wiz.packagesOnly ? "packages" : "folder")}
          onClose={() => void api.exitApp()}
        />
      )}
      {screen === "uninstall" && <UninstallScreen api={api} folder={wiz.folder} onBack={() => go(info.existing.length > 0 ? "manage" : "welcome")} />}
    </Shell>
  );
}

function Shell({ children, step }: { children: React.ReactNode; step?: Screen }) {
  const index = STEPS.findIndex((s) => s.screen === step);
  return (
    <div className="flex h-full flex-col bg-canvas text-fg">
      <header className="flex items-center justify-between border-b border-hairline px-6 py-3">
        <div className="flex items-center gap-2.5">
          <img src="/halgakos.png" alt="" className="h-7 w-7 rounded-full object-cover" />
          <span className="text-[14px] font-semibold">Glossarion Setup</span>
        </div>
        {index >= 0 && (
          <ol className="flex items-center gap-1.5 text-[11.5px]" aria-label="Steps">
            {STEPS.map((s, i) => (
              <li
                key={s.screen}
                aria-current={i === index ? "step" : undefined}
                className={`rounded-full px-2.5 py-0.5 ${i === index ? "bg-accent text-[var(--accent-fg)]" : i < index ? "text-fg/80" : "text-muted"}`}
              >
                {s.label}
              </li>
            ))}
          </ol>
        )}
      </header>
      <main className="min-h-0 flex-1 overflow-y-auto">{children}</main>
    </div>
  );
}
