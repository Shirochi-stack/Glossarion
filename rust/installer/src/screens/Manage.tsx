import type { ExistingInstall, SetupInfo } from "../api";
import { Page, BUTTON, PRIMARY_BUTTON } from "../ui";

const TITLES = { pyside6: "PySide6", flet: "Flet", rust: "Rust" } as const;

/** A second run: Glossarion is already installed here. */
export function ManageScreen({
  info,
  onChoose,
  onNew,
}: {
  info: SetupInfo;
  onChoose: (install: ExistingInstall, mode: "repair" | "change" | "uninstall") => void;
  onNew: () => void;
}) {
  return (
    <Page
      title="Glossarion is already installed"
      lead="Repair it, change its packages, or remove it."
      footer={<button className={BUTTON} onClick={onNew}>Install another app</button>}
    >
      <ul className="space-y-3">
        {info.existing.map((e) => (
          <li key={e.folder} className="rounded-[11px] border border-hairline bg-card p-4" aria-label={`Glossarion ${TITLES[e.app]}`}>
            <div className="flex flex-wrap items-baseline justify-between gap-2">
              <div>
                <span className="text-[15px] font-semibold">Glossarion {TITLES[e.app]}</span>
                <span className="ml-2 text-[12px] text-muted">{e.version}</span>
              </div>
              <span className="truncate text-[11.5px] text-muted">{e.folder}</span>
            </div>
            {!e.exe_exists && <p className="mt-1 text-[12px] text-warn">The program file is missing. Repair puts it back.</p>}
            <div className="mt-3 flex flex-wrap gap-2">
              <button className={PRIMARY_BUTTON} onClick={() => onChoose(e, "repair")}>Repair</button>
              {e.app !== "flet" && <button className={BUTTON} onClick={() => onChoose(e, "change")}>Change packages</button>}
              <button className={`${BUTTON} text-danger`} onClick={() => onChoose(e, "uninstall")}>Uninstall</button>
            </div>
          </li>
        ))}
      </ul>
    </Page>
  );
}
