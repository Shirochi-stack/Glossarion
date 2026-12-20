import { Download, FolderOpen, ShieldCheck } from "lucide-react";
import type { SetupInfo } from "../api";
import { HALGAKOS } from "../art";
import { PRIMARY_BUTTON } from "../ui";

const POINTS = [
  { icon: Download, title: "Pick your app", text: "Choose the one you like. Setup downloads it for you." },
  { icon: ShieldCheck, title: "Safe downloads", text: "Every file is checked before it is used. A dropped connection resumes." },
  { icon: FolderOpen, title: "Your own folder", text: "No admin rights needed. Setup adds only its own folder and your shortcuts." },
];

/** Screen 1: Halgakos, one line on what Setup does, one big button. */
export function WelcomeScreen({ info, onNext }: { info: SetupInfo; onNext: () => void }) {
  return (
    <div className="mx-auto flex min-h-full w-full max-w-[900px] items-center gap-10 px-8 py-4">
      <img src={HALGAKOS.welcome} alt="Halgakos waving hello" className="h-[400px] w-auto shrink-0 select-none object-contain" draggable={false} />
      <div className="min-w-0 flex-1">
        <h1 className="text-[32px] font-semibold leading-tight tracking-tight">Welcome to Glossarion</h1>
        <p className="mt-2 text-[15px] leading-relaxed text-muted">Setup puts Glossarion on your computer in a few steps.</p>
        <ul className="mt-6 space-y-4">
          {POINTS.map(({ icon: Icon, title, text }) => (
            <li key={title} className="flex items-start gap-3">
              <span className="mt-0.5 flex h-8 w-8 shrink-0 items-center justify-center rounded-[9px] bg-accent-soft text-accent">
                <Icon size={16} />
              </span>
              <div>
                <p className="text-[14px] font-medium">{title}</p>
                <p className="text-[13px] leading-snug text-muted">{text}</p>
              </div>
            </li>
          ))}
        </ul>
        {info.os !== "windows" && <p className="mt-4 text-[13px] text-muted">On {info.os === "macos" ? "macOS" : "Linux"}, Setup installs the Flet and Rust apps. PySide6 is for Windows only for now.</p>}
        {info.test_source && <p className="mt-4 text-[12px] text-warn">Test source in use: files come from a local test feed.</p>}
        <button className={`${PRIMARY_BUTTON} mt-7 px-8 py-3 text-[15px]`} onClick={onNext} autoFocus>
          Get started
        </button>
      </div>
    </div>
  );
}
