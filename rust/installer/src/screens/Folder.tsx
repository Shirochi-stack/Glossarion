import { useEffect, useState } from "react";
import { Toggle } from "@desktop/components/controls";
import { FileDown, Package } from "lucide-react";
import type { Api, FolderCheck, Os, PackageList, Resolution } from "../api";
import { HALGAKOS } from "../art";
import type { Wizard } from "../state";
import { Page, BUTTON, PRIMARY_BUTTON } from "../ui";

const TITLES = { pyside6: "PySide6", flet: "Flet", rust: "Rust" } as const;
const MENU_LABEL: Record<Os, string> = { windows: "Start menu shortcut", linux: "Applications menu entry", macos: "" };

/** Screen 4: the install folder and the shortcuts (Windows: Desktop and Start menu; Linux: Desktop and the
 * applications menu; macOS: none, the app sits in the user's Applications folder). */
export function FolderScreen({
  api,
  os = "windows",
  wiz,
  onChange,
  onBack,
  onNext,
}: {
  api: Api;
  os?: Os;
  wiz: Wizard;
  onChange: (p: Partial<Wizard>) => void;
  onBack: () => void;
  onNext: () => void;
}) {
  const [check, setCheck] = useState<FolderCheck | null>(null);
  const [list, setList] = useState<PackageList | null>(null);
  const [resolution, setResolution] = useState<Resolution | null>(null);
  const chosenKey = wiz.packages.join(",");
  useEffect(() => {
    let alive = true;
    api.listPackages(wiz.app).then((l) => alive && setList(l)).catch(() => {});
    api.resolveSelection(wiz.app, wiz.packages).then((r) => alive && setResolution(r)).catch(() => {});
    return () => {
      alive = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [api, wiz.app, chosenKey]);
  const titles = (resolution?.ids ?? wiz.packages).map((id) => list?.packages.find((p) => p.id === id)?.title ?? id);

  useEffect(() => {
    if (wiz.folder) return;
    let alive = true;
    api.defaultFolder(wiz.app).then((f) => alive && onChange({ folder: f }));
    return () => {
      alive = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [api, wiz.app, wiz.folder]);

  useEffect(() => {
    if (!wiz.folder) return;
    let alive = true;
    const t = setTimeout(() => api.checkFolder(wiz.app, wiz.folder).then((c) => alive && setCheck(c)), 200);
    return () => {
      alive = false;
      clearTimeout(t);
    };
  }, [api, wiz.app, wiz.folder]);

  const browse = async () => {
    const picked = await api.pickFolder(wiz.folder);
    if (picked) onChange({ folder: picked });
  };

  return (
    <Page
      title="Where to install"
      lead="Setup puts Glossarion in your own folder, so no admin rights are needed."
      art={HALGAKOS.picking}
      footer={
        <>
          <button className={BUTTON} onClick={onBack}>Back</button>
          {/* Next starts the install: the Install screen shows its progress */}
          <button className={PRIMARY_BUTTON} onClick={onNext} disabled={!check?.ok}>Next</button>
        </>
      }
    >
      <label className="block text-[12px] font-medium text-muted" htmlFor="install-folder">Install folder</label>
      <div className="mt-1 flex gap-2">
        <input
          id="install-folder"
          value={wiz.folder}
          onChange={(e) => onChange({ folder: e.target.value })}
          spellCheck={false}
          className="min-w-0 flex-1 rounded-[8px] border border-hairline bg-field px-3 py-2 font-mono text-[12.5px] text-fg outline-none focus:border-accent"
        />
        <button className={BUTTON} onClick={() => void browse()}>Browse...</button>
      </div>
      <p className={`mt-1.5 min-h-[18px] text-[12px] ${check && !check.ok ? "text-danger" : "text-muted"}`} role={check && !check.ok ? "alert" : undefined}>
        {check?.message}
      </p>
      {os === "macos" ? (
        <p className="mt-5 rounded-[12px] border border-hairline bg-card p-4 text-[13px] text-muted">
          The app goes into your own Applications folder, where Launchpad and Spotlight find it. To repair or remove it later, open Setup again.
        </p>
      ) : (
        <div className="mt-5 space-y-3.5 rounded-[12px] border border-hairline bg-card p-4">
          <div className="flex items-center gap-3">
            <Toggle label="Desktop shortcut" checked={wiz.desktopShortcut} onChange={(v) => onChange({ desktopShortcut: v })} />
            <span className="text-[13px]">Desktop shortcut</span>
          </div>
          <div className="flex items-center gap-3">
            <Toggle label={MENU_LABEL[os]} checked={wiz.startMenuShortcut} onChange={(v) => onChange({ startMenuShortcut: v })} />
            <span className="text-[13px]">{MENU_LABEL[os]} (with an Uninstall entry)</span>
          </div>
        </div>
      )}
      {!wiz.packagesOnly && (
        <section aria-label="Summary" className="mt-5 rounded-[12px] border border-hairline bg-card p-4">
          <h2 className="mb-2.5 text-[12px] font-semibold uppercase tracking-wide text-muted">Ready to install</h2>
          <ul className="space-y-2 text-[13.5px]">
            <li className="flex items-start gap-2.5">
              <Package size={15} className="mt-0.5 shrink-0 text-muted" aria-hidden />
              <span>
                Glossarion <span className="font-medium">{TITLES[wiz.app]}</span>
                {titles.length > 0 && <span className="text-muted"> with {titles.join(", ")}</span>}
              </span>
            </li>
            <li className="flex items-start gap-2.5">
              <FileDown size={15} className="mt-0.5 shrink-0 text-muted" aria-hidden />
              <span>
                Download: <span className="font-medium tabular-nums">{resolution?.total_text ?? "..."}</span>
              </span>
            </li>
          </ul>
        </section>
      )}
    </Page>
  );
}
