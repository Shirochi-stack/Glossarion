import type { SetupInfo } from "../api";
import { Page, PRIMARY_BUTTON } from "../ui";

export function WelcomeScreen({ info, onNext }: { info: SetupInfo; onNext: () => void }) {
  return (
    <Page
      title="Welcome to Glossarion"
      lead="Pick your app and what to add. Setup downloads it, checks it and installs it for you."
      footer={<button className={PRIMARY_BUTTON} onClick={onNext}>Next</button>}
    >
      <div className="flex items-center gap-6">
        <img src="/halgakos.png" alt="Halgakos" className="h-40 w-40 shrink-0 rounded-2xl object-cover" />
        <ul className="space-y-2 text-[13.5px] text-muted">
          <li>No admin rights needed. Everything goes in your own folder.</li>
          <li>Every download is checked before it is used.</li>
          <li>A dropped connection resumes where it stopped.</li>
          {!info.windows && <li className="text-warn">Setup installs for Windows only for now.</li>}
          {info.test_source && <li className="text-warn">Test source in use: files come from a local test feed.</li>}
        </ul>
      </div>
    </Page>
  );
}
