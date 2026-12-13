import { useEffect, useMemo } from "react";
import { Command } from "cmdk";
import {
  ArrowRight,
  BookOpen,
  ChevronRight,
  FileCheck2,
  Gamepad2,
  Languages,
  Library,
  Play,
  ScanSearch,
  Search,
  Settings,
  Sparkles,
  UserCheck,
} from "lucide-react";
import { useShallow } from "zustand/react/shallow";
import { ActionHint, IconChip, Kbd, KeyCombo } from "../../components/Kbd";
import { useSettings } from "../../state/settings";
import { useWorkspace } from "../../state/workspace";

function GroupHeading({ title, count }: { title: string; count: number }) {
  return (
    <span className="flex items-center gap-2">
      <span>{title}</span>
      <span className="font-mono text-[10.5px] font-normal text-muted/70 tabular-nums">{count}</span>
    </span>
  );
}

export function CommandPalette() {
  const { flat, goTo } = useSettings();
  const {
    paletteOpen, setPaletteOpen, setWorkspace, activeBookPath,
    profiles, activeProfile, switchProfile,
    glossaryProfiles, activeGlossaryProfile, switchGlossaryProfile,
    runJob,
  } = useWorkspace(
    useShallow((s) => ({
      paletteOpen: s.paletteOpen,
      setPaletteOpen: s.setPaletteOpen,
      setWorkspace: s.setWorkspace,
      activeBookPath: s.activeBookPath,
      profiles: s.profiles,
      activeProfile: s.activeProfile,
      switchProfile: s.switchProfile,
      glossaryProfiles: s.glossaryProfiles,
      activeGlossaryProfile: s.activeGlossaryProfile,
      switchGlossaryProfile: s.switchGlossaryProfile,
      runJob: s.runJob,
    })),
  );

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setPaletteOpen(!paletteOpen);
      } else if (e.key === "Escape" && paletteOpen) {
        setPaletteOpen(false);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [paletteOpen, setPaletteOpen]);

  const topSettings = useMemo(() => flat.slice(0, 120), [flat]);

  if (!paletteOpen) return null;

  const runAction = (fn: () => void) => {
    setPaletteOpen(false);
    fn();
  };

  const itemCls =
    "group flex items-center justify-between gap-3 rounded-[8px] px-2.5 py-2 text-[13px] text-fg/90 transition-colors aria-selected:bg-accent-soft aria-selected:text-fg data-[disabled=true]:opacity-40";
  const groupCls =
    "pt-1.5 pb-1 [&:not(:first-child)]:mt-1 [&:not(:first-child)]:border-t [&:not(:first-child)]:border-hairline [&_[cmdk-group-heading]]:px-2.5 [&_[cmdk-group-heading]]:py-1.5 [&_[cmdk-group-heading]]:text-[11.5px] [&_[cmdk-group-heading]]:font-semibold [&_[cmdk-group-heading]]:tracking-[-0.005em] [&_[cmdk-group-heading]]:text-muted";

  return (
    <div
      className="fixed inset-0 z-50 flex items-start justify-center bg-black/50 pt-[13vh] backdrop-blur-sm"
      onMouseDown={(e) => {
        if (e.target === e.currentTarget) setPaletteOpen(false);
      }}
    >
      <Command
        label="Command Palette"
        className="w-full max-w-[620px] overflow-hidden rounded-[14px] border border-hairline-strong bg-card shadow-[var(--shadow)]"
      >
        <div className="flex items-center gap-3 border-b border-hairline px-4 py-3.5">
          <Search size={16} strokeWidth={1.9} className="shrink-0 text-muted" />
          <Command.Input
            autoFocus
            placeholder="Search commands, profiles, or settings…"
            className="w-full bg-transparent text-[14.5px] text-fg outline-none placeholder:text-muted/80"
          />
          <KeyCombo keys={["mod", "K"]} size="sm" />
        </div>

        <Command.List className="max-h-[390px] overflow-y-auto px-2 py-1.5">
          <Command.Empty className="py-10 text-center text-[13px] text-muted">
            No matching commands or settings.
          </Command.Empty>

          <Command.Group heading={<GroupHeading title="Commands" count={6} />} className={groupCls}>
            <Command.Item
              className={itemCls}
              disabled={!activeBookPath}
              onSelect={() => runAction(() => void runJob("translate"))}
            >
              <span className="flex min-w-0 items-center gap-2.5">
                <IconChip className="text-ok group-aria-selected:border-accent/25">
                  <Play size={12.5} strokeWidth={2} />
                </IconChip>
                <span className="truncate">Run Translation</span>
              </span>
              <KeyCombo keys={["mod", "enter"]} />
            </Command.Item>
            <Command.Item
              className={itemCls}
              disabled={!activeBookPath}
              onSelect={() => runAction(() => void runJob("qa"))}
            >
              <span className="flex min-w-0 items-center gap-2.5">
                <IconChip className="text-warn group-aria-selected:border-accent/25">
                  <ScanSearch size={13} strokeWidth={1.9} />
                </IconChip>
                <span className="truncate">Run Post-QA Scan on Active Book</span>
              </span>
              <KeyCombo keys={["shift", "mod", "Q"]} />
            </Command.Item>
            <Command.Item
              className={itemCls}
              disabled={!activeBookPath}
              onSelect={() => runAction(() => void runJob("glossary"))}
            >
              <span className="flex min-w-0 items-center gap-2.5">
                <IconChip className="text-accent group-aria-selected:border-accent/25">
                  <Sparkles size={13} strokeWidth={1.9} />
                </IconChip>
                <span className="truncate">Extract Glossary from EPUB</span>
              </span>
              <KeyCombo keys={["mod", "G"]} />
            </Command.Item>
            <Command.Item
              className={itemCls}
              disabled={!activeBookPath}
              onSelect={() => runAction(() => void runJob("translate_headers"))}
            >
              <span className="flex min-w-0 items-center gap-2.5">
                <IconChip className="text-accent group-aria-selected:border-accent/25">
                  <BookOpen size={13} strokeWidth={1.9} />
                </IconChip>
                <span className="truncate">Translate Chapter Headers (Batch)</span>
              </span>
            </Command.Item>
            <Command.Item
              className={itemCls}
              disabled={!activeBookPath}
              onSelect={() => runAction(() => void runJob("compile"))}
            >
              <span className="flex min-w-0 items-center gap-2.5">
                <IconChip className="text-ok group-aria-selected:border-accent/25">
                  <FileCheck2 size={13} strokeWidth={1.9} />
                </IconChip>
                <span className="truncate">Validate &amp; Compile EPUB</span>
              </span>
              <KeyCombo keys={["mod", "B"]} />
            </Command.Item>
            <Command.Item
              className={itemCls}
              disabled={!activeBookPath}
              onSelect={() => runAction(() => void runJob("rpgmaker"))}
            >
              <span className="flex min-w-0 items-center gap-2.5">
                <IconChip className="text-accent group-aria-selected:border-accent/25">
                  <Gamepad2 size={13} strokeWidth={1.9} />
                </IconChip>
                <span className="truncate">Translate RPG Maker Project (MV/MZ)</span>
              </span>
            </Command.Item>
          </Command.Group>

          <Command.Group heading={<GroupHeading title="Workspaces" count={3} />} className={groupCls}>
            <Command.Item className={itemCls} onSelect={() => runAction(() => setWorkspace("translate"))}>
              <span className="flex min-w-0 items-center gap-2.5">
                <IconChip className="text-muted group-aria-selected:text-fg">
                  <Languages size={13} strokeWidth={1.9} />
                </IconChip>
                <span className="truncate">Open Translate Workspace</span>
              </span>
            </Command.Item>
            <Command.Item className={itemCls} onSelect={() => runAction(() => setWorkspace("library"))}>
              <span className="flex min-w-0 items-center gap-2.5">
                <IconChip className="text-muted group-aria-selected:text-fg">
                  <Library size={13} strokeWidth={1.9} />
                </IconChip>
                <span className="truncate">Open Library</span>
              </span>
            </Command.Item>
            <Command.Item className={itemCls} onSelect={() => runAction(() => setWorkspace("settings"))}>
              <span className="flex min-w-0 items-center gap-2.5">
                <IconChip className="text-muted group-aria-selected:text-fg">
                  <Settings size={13} strokeWidth={1.9} />
                </IconChip>
                <span className="truncate">Open Settings</span>
              </span>
              <KeyCombo keys={["mod", ","]} />
            </Command.Item>
          </Command.Group>

          {profiles.length > 0 && (
            <Command.Group heading={<GroupHeading title="Profiles" count={profiles.length} />} className={groupCls}>
              {profiles.map((p) => (
                <Command.Item
                  key={p}
                  value={`Switch Profile ${p}`}
                  className={itemCls}
                  onSelect={() => runAction(() => void switchProfile(p))}
                >
                  <span className="flex min-w-0 items-center gap-2.5">
                    <IconChip className="text-muted group-aria-selected:text-fg">
                      <UserCheck size={13} strokeWidth={1.9} />
                    </IconChip>
                    <span className="flex min-w-0 items-center gap-1.5 truncate">
                      <span className="text-muted">Switch Profile</span>
                      <ArrowRight size={11.5} className="shrink-0 text-muted/60" />
                      <span className="truncate font-medium text-fg">{p}</span>
                    </span>
                  </span>
                  {p === activeProfile && (
                    <span className="inline-flex shrink-0 items-center gap-1.5 rounded-full bg-ok/12 px-2 py-0.5 text-[10.5px] font-medium text-ok">
                      <span className="h-1.5 w-1.5 rounded-full bg-ok" />
                      Active
                    </span>
                  )}
                </Command.Item>
              ))}
            </Command.Group>
          )}

          {glossaryProfiles.length > 0 && (
            <Command.Group
              heading={<GroupHeading title="Glossary Profiles" count={glossaryProfiles.length} />}
              className={groupCls}
            >
              {glossaryProfiles.map((gp) => (
                <Command.Item
                  key={`gl-${gp}`}
                  value={`Switch Glossary Profile ${gp}`}
                  className={itemCls}
                  onSelect={() => runAction(() => void switchGlossaryProfile(gp))}
                >
                  <span className="flex min-w-0 items-center gap-2.5">
                    <IconChip className="text-accent group-aria-selected:border-accent/25">
                      <Sparkles size={13} strokeWidth={1.9} />
                    </IconChip>
                    <span className="flex min-w-0 items-center gap-1.5 truncate">
                      <span className="text-muted">Switch Glossary Profile</span>
                      <ArrowRight size={11.5} className="shrink-0 text-muted/60" />
                      <span className="truncate font-medium text-fg">{gp}</span>
                    </span>
                  </span>
                  {gp === activeGlossaryProfile && (
                    <span className="inline-flex shrink-0 items-center gap-1.5 rounded-full bg-ok/12 px-2 py-0.5 text-[10.5px] font-medium text-ok">
                      <span className="h-1.5 w-1.5 rounded-full bg-ok" />
                      Active
                    </span>
                  )}
                </Command.Item>
              ))}
            </Command.Group>
          )}

          <Command.Group heading={<GroupHeading title="Settings" count={topSettings.length} />} className={groupCls}>
            {topSettings.map((s) => (
              <Command.Item
                key={s.key}
                value={`${s.label} ${s.categoryTitle} ${s.subtab} ${s.key}`}
                className={itemCls}
                onSelect={() =>
                  runAction(() => {
                    setWorkspace("settings");
                    goTo(s.key);
                  })
                }
              >
                <span className="flex min-w-0 items-center gap-2.5 truncate">
                  <IconChip className="text-muted group-aria-selected:text-fg">
                    <BookOpen size={12.5} strokeWidth={1.9} />
                  </IconChip>
                  <span className="flex min-w-0 items-center gap-1 truncate">
                    <span className="shrink-0 text-muted">{s.categoryTitle}</span>
                    <ChevronRight size={11} className="shrink-0 text-muted/55" />
                    <span className="shrink-0 text-muted">{s.subtab}</span>
                    <ChevronRight size={11} className="shrink-0 text-muted/55" />
                    <span className="truncate font-medium text-fg">{s.label}</span>
                  </span>
                </span>
              </Command.Item>
            ))}
          </Command.Group>
        </Command.List>

        <div className="flex items-center justify-between gap-3 border-t border-hairline bg-field/85 px-4 py-2.5 text-[11.5px] text-muted">
          <div className="flex items-center gap-1.5">
            <span className="font-medium text-fg/80">Tip:</span>
            <span>Navigate with</span>
            <KeyCombo keys={["up", "down"]} size="xs" />
            <span className="hidden sm:inline">or press</span>
            <Kbd size="xs" className="hidden sm:inline-flex">/</Kbd>
            <span className="hidden sm:inline">to filter</span>
          </div>
          <div className="flex items-center gap-2">
            <ActionHint label="Trigger" keys={["enter"]} />
            <ActionHint label="Close" keys={["esc"]} onClick={() => setPaletteOpen(false)} />
          </div>
        </div>
      </Command>
    </div>
  );
}
