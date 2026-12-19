import { useEffect, useState } from "react";
import type { Api, InstallDone } from "../api";
import { HALGAKOS } from "../art";
import { packagesLaterNote, type Wizard } from "../state";
import { Page, BUTTON, PRIMARY_BUTTON } from "../ui";

/** Screen 6: Launch, Open folder, where to change packages later. */
export function DoneScreen({ api, wiz, done }: { api: Api; wiz: Wizard; done: InstallDone }) {
  // the packages by their names (the ids are for the engine); the ids show until the names arrive
  const [titles, setTitles] = useState<Record<string, string>>({});
  useEffect(() => {
    let alive = true;
    if (done.packages.length > 0) {
      api
        .listPackages(done.app)
        .then((l) => alive && setTitles(Object.fromEntries(l.packages.map((p) => [p.id, p.title]))))
        .catch(() => {});
    }
    return () => {
      alive = false;
    };
  }, [api, done]);
  return (
    <Page
      title={wiz.packagesOnly ? "Packages changed" : "Glossarion is installed"}
      lead={`Version ${done.version}`}
      hero={HALGAKOS.done}
      footer={
        <>
          <button className={BUTTON} onClick={() => void api.openFolder(done.folder)}>Open folder</button>
          <button className={BUTTON} onClick={() => void api.exitApp()}>Close</button>
          <button
            className={PRIMARY_BUTTON}
            onClick={() => {
              void api.launchApp(done.folder).then(() => api.exitApp());
            }}
          >
            Launch Glossarion
          </button>
        </>
      }
    >
      <div>
        <div className="min-w-0 space-y-3 text-[14px]">
          <p className="truncate rounded-[9px] border border-hairline bg-card px-3 py-2 font-mono text-[12.5px] text-muted" title={done.folder}>{done.folder}</p>
          {done.packages.length > 0 && <p>Packages: {done.packages.map((id) => titles[id] ?? id).join(", ")}</p>}
          {done.restart_note && <p className="text-warn">{done.restart_note}</p>}
          <p className="text-muted">{packagesLaterNote(done.app)}</p>
        </div>
      </div>
      {done.warnings.length > 0 && (
        <ul className="mt-5 space-y-1 text-[12px] text-warn" aria-label="Notes">
          {done.warnings.map((w) => <li key={w}>{w}</li>)}
        </ul>
      )}
    </Page>
  );
}

/** The install stopped: the error, and Try again (a dropped download resumes). */
export function FailedScreen({
  wiz,
  onRetry,
  onBack,
  onClose,
}: {
  wiz: Wizard;
  onRetry: () => void;
  onBack: () => void;
  onClose: () => void;
}) {
  return (
    <Page
      title={wiz.cancelled ? "Install cancelled" : "The install stopped"}
      lead={wiz.cancelled ? "Nothing was installed. Starting again resumes the download where it stopped." : undefined}
      footer={
        <>
          <button className={BUTTON} onClick={onClose}>Close</button>
          <button className={BUTTON} onClick={onBack}>Back</button>
          <button className={PRIMARY_BUTTON} onClick={onRetry}>Try again</button>
        </>
      }
    >
      {!wiz.cancelled && <p role="alert" className="rounded-[11px] border border-hairline bg-card p-4 text-[13px] text-danger">{wiz.error}</p>}
      {!wiz.cancelled && <p className="mt-3 text-[12px] text-muted">Files that were already downloaded are kept, so Try again resumes.</p>}
    </Page>
  );
}
