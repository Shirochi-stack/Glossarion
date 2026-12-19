import { useEffect, useState } from "react";
import { ConfirmModal } from "@desktop/components/controls";
import { formatSize, type Api, type UninstallOutcome, type UninstallPreview } from "../api";
import { Page, BUTTON, DANGER_BUTTON } from "../ui";

/** Uninstall: ask first, show what goes, then remove the folder and the shortcuts. */
export function UninstallScreen({ api, folder, onBack }: { api: Api; folder: string; onBack: () => void }) {
  const [preview, setPreview] = useState<UninstallPreview | null>(null);
  const [asking, setAsking] = useState(false);
  const [busy, setBusy] = useState(false);
  const [outcome, setOutcome] = useState<UninstallOutcome | null>(null);
  const [error, setError] = useState("");

  useEffect(() => {
    let alive = true;
    api.uninstallPreview(folder).then((p) => alive && setPreview(p));
    return () => {
      alive = false;
    };
  }, [api, folder]);

  const run = async () => {
    setAsking(false);
    setBusy(true);
    try {
      setOutcome(await api.runUninstall(folder));
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(false);
    }
  };

  if (outcome) {
    return (
      <Page title="Glossarion was removed" lead="Its folder and shortcuts are gone." footer={<button className={BUTTON} onClick={() => void api.exitApp()}>Close</button>}>
        {outcome.warnings.map((w) => <p key={w} className="text-[12px] text-warn">{w}</p>)}
      </Page>
    );
  }
  return (
    <Page
      title="Uninstall Glossarion"
      lead={preview?.app ? preview.app === "rust" ? "This removes the app and its shortcuts." : "This removes the app, its packages and its shortcuts." : undefined}
      footer={
        <>
          <button className={BUTTON} onClick={onBack} disabled={busy}>Back</button>
          <button className={DANGER_BUTTON} onClick={() => setAsking(true)} disabled={busy || !preview}>Uninstall</button>
        </>
      }
    >
      <div className="rounded-[11px] border border-hairline bg-card p-4 text-[13px]">
        <p className="truncate font-mono text-[12px]">{folder}</p>
        {preview && <p className="mt-2 text-muted">{preview.files} files, {formatSize(preview.bytes)}</p>}
        <p className="mt-2 text-muted">Settings and logs kept in that folder are removed with it. Your translated books and output folders elsewhere stay.</p>
        {preview?.app === "rust" && <p className="mt-2 text-muted">The libraries and models the Rust app downloaded are kept in its own data folder, so a later install can use them.</p>}
      </div>
      {error && <p role="alert" className="mt-3 text-[13px] text-danger">{error}</p>}
      <ConfirmModal
        open={asking}
        title="Remove Glossarion?"
        message={`This deletes ${folder} and the shortcuts. It cannot be undone.`}
        confirmLabel="Uninstall"
        danger
        onConfirm={() => void run()}
        onCancel={() => setAsking(false)}
      />
    </Page>
  );
}
