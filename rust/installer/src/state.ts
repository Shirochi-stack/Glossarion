import type { AppId, ExistingInstall, InstallDone } from "./api";

export type Screen = "welcome" | "manage" | "apps" | "packages" | "folder" | "progress" | "done" | "failed" | "uninstall";

/** What the person chose so far, across the screens. */
export interface Wizard {
  app: AppId;
  /** ticked package ids (the app is not in it) */
  packages: string[];
  folder: string;
  desktopShortcut: boolean;
  startMenuShortcut: boolean;
  /** Change packages: no app download, the folder is the installed one */
  packagesOnly: boolean;
  /** packages already installed (Change packages) */
  installed: string[];
  done: InstallDone | null;
  error: string;
  cancelled: boolean;
  existing: ExistingInstall | null;
}

export const initialWizard: Wizard = {
  app: "pyside6",
  packages: [],
  folder: "",
  desktopShortcut: true,
  startMenuShortcut: true,
  packagesOnly: false,
  installed: [],
  done: null,
  error: "",
  cancelled: false,
  existing: null,
};

/** Where the packages can be changed later, per app (the same tabs the apps have). */
export function packagesLaterNote(app: AppId): string {
  if (app === "pyside6") return "You can change packages later in Settings > Update Manager > Packages.";
  if (app === "rust") return "You can change packages later in Settings > About & Updates > Packages.";
  return "You can add packages such as Video subtitles (ffmpeg) later in Settings > App updates > Packages.";
}
