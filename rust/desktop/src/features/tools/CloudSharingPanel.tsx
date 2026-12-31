// Google Drive sync and "Share file via link" hosting (Settings > General > Library & Tools).
// The engine side lives in engine/crates/glossarion-extras and glossarion-server/src/extras.rs.
import { useCallback, useEffect, useState } from "react";
import { Cloud, ExternalLink, Link2, Trash2 } from "lucide-react";
import { ConfirmModal, SelectDropdown, Toggle } from "../../components/controls";
import { HelpText } from "../../components/HelpTip";
import type { DriveState, ShareConsent, ShareState } from "../../lib/api";
import { SHORT_HINTS, SHORT_SHARE } from "../../lib/shortDescriptions";
import { useWorkspace } from "../../state/workspace";

const inputCls =
  "h-8.5 w-full rounded-[7px] border border-hairline bg-field px-2.5 text-[12.5px] text-fg outline-none focus:border-accent";
const btnCls =
  "inline-flex items-center gap-1.5 rounded-[7px] border border-hairline bg-card px-2.5 py-1.5 text-[12px] font-medium text-fg transition-colors hover:bg-card-hover disabled:opacity-40";

export function formatExpiry(seconds: number): string {
  if (seconds >= 86400) return `${Math.round(seconds / 86400)} day${seconds >= 172800 ? "s" : ""}`;
  if (seconds >= 3600) return `${Math.round(seconds / 3600)} hour${seconds >= 7200 ? "s" : ""}`;
  return `${Math.round(seconds / 60)} min`;
}

/** `hint`: the description (`short`: its short version when it is long); `status`: the state now, always shown. */
function Row({ label, hint, short, status, children }: { label: string; hint?: string; short?: string; status?: string; children: React.ReactNode }) {
  return (
    <div className="flex flex-wrap items-center justify-between gap-x-3 gap-y-1 py-1">
      <div className="min-w-[180px] flex-1">
        <HelpText label={label} full={hint} short={short} line={status} labelClass="text-[13px] font-medium text-fg" />
      </div>
      <div className="flex items-center gap-2">{children}</div>
    </div>
  );
}

export function CloudSharingPanel() {
  const api = useWorkspace((s) => s.api);
  const books = useWorkspace((s) => s.books);
  const [drive, setDrive] = useState<DriveState | null>(null);
  const [share, setShare] = useState<ShareState | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [note, setNote] = useState<string | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [bookId, setBookId] = useState("");
  const [sharePath, setSharePath] = useState("");
  const [shareProvider, setShareProvider] = useState("litterbox");
  const [consent, setConsent] = useState<ShareConsent | null>(null);
  const [pasteLink, setPasteLink] = useState("");
  const [pixelKey, setPixelKey] = useState("");
  const [ownSecret, setOwnSecret] = useState("");

  const fail = (e: unknown) => setError(e instanceof Error ? e.message : String(e));

  const load = useCallback(async () => {
    if (!api) return;
    try {
      const [d, s] = await Promise.all([api.driveState(), api.shareState()]);
      setDrive(d);
      setShare(s);
    } catch (e) {
      fail(e);
    }
  }, [api]);

  useEffect(() => { void load(); }, [load]);

  // While a browser sign-in is open, watch for it to finish.
  useEffect(() => {
    if (!api || drive?.signin.phase !== "waiting") return;
    const t = setInterval(() => { void api.driveState().then(setDrive).catch(() => undefined); }, 1500);
    return () => clearInterval(t);
  }, [api, drive?.signin.phase]);

  const run = async (name: string, fn: () => Promise<void>) => {
    setBusy(name);
    setError(null);
    setNote(null);
    try { await fn(); } catch (e) { fail(e); } finally { setBusy(null); }
  };

  const book = books.find((b) => b.id === bookId) ?? books[0];
  const pickBook = (id: string) => {
    setBookId(id);
    const b = books.find((x) => x.id === id);
    if (b) setSharePath(b.source_path || b.path);
  };
  const effectivePath = sharePath || book?.source_path || book?.path || "";

  const startShare = async () => {
    if (!api || !share) return;
    const prov = share.providers.find((p) => p.id === shareProvider);
    if (!prov) return;
    if (!prov.enabled || !prov.consented) {
      setConsent(await api.shareConsent(prov.id, effectivePath.split(/[\\/]/).pop() ?? ""));
      return;
    }
    const res = await api.shareUpload(prov.id, effectivePath, book?.id ?? "");
    if (res.handoff && res.url) {
      setNote(res.hint ?? "Finish the upload on transfer.it, then paste the link below.");
      await api.openLink(res.url);
      return;
    }
    if (res.state) setShare(res.state);
    setNote(res.link ? `Uploaded: ${res.link.url}` : "Uploaded.");
  };

  const confirmConsent = async () => {
    if (!api || !consent) return;
    const id = consent.provider;
    setConsent(null);
    await run("consent", async () => {
      setShare(await api.shareSettings({ provider: id, consent: true, enabled: true }));
      setNote("Turned on. Choose Share again to upload.");
    });
  };

  const inputBlock = "mt-3 border-t border-hairline pt-3";

  return (
    <div className="space-y-5" data-testid="cloud-sharing-panel">
      {error && <div className="rounded-[8px] border border-danger/40 bg-danger/10 px-3 py-2 text-[12.5px] text-danger">{error}</div>}
      {note && <div className="rounded-[8px] border border-hairline bg-field px-3 py-2 text-[12.5px] text-fg">{note}</div>}

      <section className="surface-card rounded-[12px] px-5 py-3.5">
        <HelpText name="Google Drive sync" short={SHORT_HINTS.drive_sync}
          label={<h3 className="flex items-center gap-2 text-[14px] font-semibold text-fg"><Cloud size={15} className="text-accent" />Google Drive sync</h3>}
          full="Uploads a book’s compiled EPUB or output folder to your own Drive. Only files this app creates are visible to it." />
        {drive && (
          <div className="mt-2">
            <Row label="Account" status={drive.signin.phase === "waiting" ? "Finish signing in in your browser..." : drive.signin.message || undefined}>
              {drive.signed_in ? (
                <button className={btnCls} disabled={!!busy} onClick={() => void run("signout", async () => setDrive(await api!.driveSignOut()))}>Sign out</button>
              ) : (
                <button className={btnCls} disabled={!!busy || drive.signin.phase === "waiting"} onClick={() => void run("signin", async () => setDrive(await api!.driveSignIn()))}>Connect Google Drive</button>
              )}
            </Row>
            <Row label="Sync after each finished job" hint="Uploads the book that just finished.">
              <Toggle label="Sync after each finished job" checked={drive.enabled} onChange={(v) => void run("drive-en", async () => setDrive(await api!.driveSettings({ enabled: v })))} />
            </Row>
            <Row label="What to upload">
              <SelectDropdown label="Sync mode" className="w-[240px]" value={drive.mode}
                options={drive.modes.map(([value, label]) => ({ value, label }))}
                onChange={(v) => void run("drive-mode", async () => setDrive(await api!.driveSettings({ mode: v })))} />
            </Row>
            <Row label="Upload as one .zip file" short="One zip instead of many small files."
              hint="Packs the full output folder into one .zip with the same folders inside, and replaces that zip each time. Much faster than sending every small file on its own.">
              <Toggle label="Upload as one .zip file" checked={drive.one_zip} disabled={drive.mode === "compiled"}
                onChange={(v) => void run("drive-zip", async () => setDrive(await api!.driveSettings({ one_zip: v })))} />
            </Row>
            <Row label="Drive folder" short={SHORT_HINTS.drive_folder} hint={drive.folder.note}>
              <input className={`${inputCls} w-[240px]`} defaultValue={drive.folder.value} placeholder={drive.folder.default} aria-label="Drive folder"
                onBlur={(e) => void run("drive-folder", async () => setDrive(await api!.driveSettings({ folder: e.target.value })))} />
            </Row>
            <Row label="Use my own Google OAuth client" hint="Optional. Needed only if the built-in client is blocked for you.">
              <Toggle label="Use my own Google OAuth client" checked={drive.use_own_client} onChange={(v) => void run("drive-own", async () => setDrive(await api!.driveSettings({ use_own_client: v })))} />
            </Row>
            {drive.use_own_client && (
              <div className="space-y-2 pb-1">
                <input className={inputCls} defaultValue={drive.own_client_id} placeholder="Client ID" aria-label="OAuth client ID"
                  onBlur={(e) => void run("drive-id", async () => setDrive(await api!.driveSettings({ own_client_id: e.target.value })))} />
                <input className={inputCls} type="password" value={ownSecret} placeholder={drive.own_client_secret_set ? "Client secret saved" : "Client secret"} aria-label="OAuth client secret"
                  onChange={(e) => setOwnSecret(e.target.value)}
                  onBlur={() => { if (ownSecret) void run("drive-secret", async () => { setDrive(await api!.driveSettings({ own_client_secret: ownSecret })); setOwnSecret(""); }); }} />
              </div>
            )}
            <div className={inputBlock}>
              <Row label="Sync a book now" status={drive.last_sync ? `Last: ${drive.last_sync.summary}` : "Nothing synced yet."}>
                <SelectDropdown label="Book to sync" className="w-[240px]" value={book?.id ?? ""}
                  options={books.map((b) => ({ value: b.id, label: b.title }))} onChange={pickBook} />
                <button className={btnCls} disabled={!!busy || !drive.signed_in || !book}
                  onClick={() => void run("sync", async () => { const r = await api!.driveSync(book!.id); setDrive(r.state); setNote(`Drive sync: ${r.summary}`); })}>
                  Sync
                </button>
              </Row>
            </div>
          </div>
        )}
      </section>

      <section className="surface-card rounded-[12px] px-5 py-3.5">
        <HelpText name="Share file via link" short={SHORT_HINTS.share_link}
          label={<h3 className="flex items-center gap-2 text-[14px] font-semibold text-fg"><Link2 size={15} className="text-accent" />Share file via link</h3>}
          full="Upload a book file to a hosting service and get a link. Each service must be turned on once after reading its notice." />
        {share && (
          <div className="mt-2">
            <div className="grid">
              {share.providers.map((p) => (
                <Row key={p.id} label={p.label} short={SHORT_SHARE[p.id]} hint={`${p.operator} (${p.country})${p.e2ee ? ", end-to-end encrypted" : ""}. ${p.retention}`}>
                  <Toggle label={`Use ${p.label}`} checked={p.enabled && p.consented}
                    onChange={(v) => {
                      if (v && !p.consented) { void run("consent-load", async () => setConsent(await api!.shareConsent(p.id))); return; }
                      void run("share-en", async () => setShare(await api!.shareSettings({ provider: p.id, enabled: v })));
                    }} />
                </Row>
              ))}
            </div>
            <div className={inputBlock}>
              <Row label="Litterbox keeps files for">
                <SelectDropdown label="Litterbox time" className="w-[180px]" value={share.settings.litterbox_time}
                  options={share.litterbox_times.map(([value, label]) => ({ value, label }))}
                  onChange={(v) => void run("lb", async () => setShare(await api!.shareSettings({ litterbox_time: v })))} />
              </Row>
              <Row label="Send link expires after">
                <SelectDropdown label="Send expiry" className="w-[180px]" value={String(share.settings.send_expire)}
                  options={share.send_expiry_choices.map((s) => ({ value: String(s), label: formatExpiry(s) }))}
                  onChange={(v) => void run("send-e", async () => setShare(await api!.shareSettings({ send_expire: Number(v) })))} />
              </Row>
              <Row label="Send link downloads">
                <SelectDropdown label="Send downloads" className="w-[180px]" value={String(share.settings.send_downloads)}
                  options={share.send_download_choices.map((n) => ({ value: String(n), label: String(n) }))}
                  onChange={(v) => void run("send-d", async () => setShare(await api!.shareSettings({ send_downloads: Number(v) })))} />
              </Row>
              <Row label="pixeldrain API key" status={share.settings.pixeldrain_key_set ? "A key is saved." : "Required for pixeldrain uploads."}>
                <input className={`${inputCls} w-[220px]`} type="password" value={pixelKey} aria-label="pixeldrain API key" placeholder="API key"
                  onChange={(e) => setPixelKey(e.target.value)} />
                <button className={btnCls} disabled={!!busy || !pixelKey}
                  onClick={() => void run("px", async () => { setShare(await api!.shareSettings({ pixeldrain_api_key: pixelKey })); setPixelKey(""); })}>Save</button>
              </Row>
            </div>
            <div className={inputBlock}>
              <Row label="File to share" hint="A book's source file or a file in its output folder.">
                <SelectDropdown label="Book" className="w-[240px]" value={book?.id ?? ""}
                  options={books.map((b) => ({ value: b.id, label: b.title }))} onChange={pickBook} />
              </Row>
              <input className={inputCls} value={effectivePath} onChange={(e) => setSharePath(e.target.value)} aria-label="File path" />
              <div className="mt-2 flex flex-wrap items-center gap-2">
                <SelectDropdown label="Service" className="w-[200px]" value={shareProvider}
                  options={share.providers.map((p) => ({ value: p.id, label: p.label }))} onChange={setShareProvider} />
                <button className={btnCls} disabled={!!busy || !effectivePath} onClick={() => void run("share", startShare)}>Share</button>
              </div>
              {shareProvider === "transferit" && (
                <div className="mt-2 flex gap-2">
                  <input className={inputCls} value={pasteLink} onChange={(e) => setPasteLink(e.target.value)} placeholder="Paste the transfer.it link" aria-label="transfer.it link" />
                  <button className={btnCls} disabled={!!busy || !pasteLink}
                    onClick={() => void run("paste", async () => { const r = await api!.shareTransferIt(effectivePath, pasteLink, book?.id ?? ""); if (r.state) setShare(r.state); setPasteLink(""); })}>Add</button>
                </div>
              )}
            </div>
            {share.links.length > 0 && (
              <ul className={`${inputBlock} space-y-1.5`} aria-label="Shared links">
                {share.links.map((l) => (
                  <li key={l.id} className="flex items-center justify-between gap-2 text-[12.5px]">
                    <span className="min-w-0 truncate"><span className="font-medium text-fg">{l.file_name}</span> <span className="text-muted">{l.provider}</span></span>
                    <span className="flex shrink-0 items-center gap-1.5">
                      <button className={btnCls} onClick={() => void api?.openLink(l.url).catch(fail)}><ExternalLink size={12} />Open</button>
                      <button className={btnCls} onClick={() => void navigator.clipboard?.writeText(l.url)}>Copy</button>
                      <button className={btnCls} aria-label="Remove link" onClick={() => void run("del", async () => setShare(await api!.shareDelete(l.id, !l.can_delete)))}><Trash2 size={12} /></button>
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </div>
        )}
      </section>

      <ConfirmModal
        open={!!consent}
        title={consent?.title ?? ""}
        message={consent ? `${consent.lines.join("\n\n")}\n\n${consent.checkbox}` : ""}
        confirmLabel={consent?.confirm ?? "Agree"}
        onCancel={() => setConsent(null)}
        onConfirm={() => void confirmConsent()}
      />
    </div>
  );
}
