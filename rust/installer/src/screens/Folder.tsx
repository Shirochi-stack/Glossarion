import { useEffect, useState } from "react";
import { Toggle } from "@desktop/components/controls";
import type { Api, FolderCheck } from "../api";
import type { Wizard } from "../state";
import { Page, BUTTON, PRIMARY_BUTTON } from "../ui";

/** Screen 4: the install folder and the shortcuts. */
export function FolderScreen({
  api,
  wiz,
  onChange,
  onBack,
  onNext,
}: {
  api: Api;
  wiz: Wizard;
  onChange: (p: Partial<Wizard>) => void;
  onBack: () => void;
  onNext: () => void;
}) {
  const [check, setCheck] = useState<FolderCheck | null>(null);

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
      footer={
        <>
          <button className={BUTTON} onClick={onBack}>Back</button>
          <button className={PRIMARY_BUTTON} onClick={onNext} disabled={!check?.ok}>Install</button>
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
      <div className="mt-5 space-y-3 rounded-[11px] border border-hairline bg-card p-4">
        <div className="flex items-center gap-3">
          <Toggle label="Desktop shortcut" checked={wiz.desktopShortcut} onChange={(v) => onChange({ desktopShortcut: v })} />
          <span className="text-[13px]">Desktop shortcut</span>
        </div>
        <div className="flex items-center gap-3">
          <Toggle label="Start menu shortcut" checked={wiz.startMenuShortcut} onChange={(v) => onChange({ startMenuShortcut: v })} />
          <span className="text-[13px]">Start menu shortcut (with an Uninstall entry)</span>
        </div>
      </div>
    </Page>
  );
}
