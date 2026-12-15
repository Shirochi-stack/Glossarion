// Read-aloud for the EPUB reader. Audio comes from the engine's /api/extras/tts/synthesize route, which
// uses the Audio / TTS key pool (or the TTS endpoint override). One clip is fetched ahead of the one playing.
import { useCallback, useEffect, useRef, useState } from "react";
import { Pause, Play, Square, Volume2 } from "lucide-react";
import type { Api, TtsState } from "../../lib/api";
import { buildQueue, READ_SPEEDS, type ReadBlock, type ReadItem } from "../../lib/readAloud";
import { formatSize } from "../deps/DependencyWelcome";

const SPEED_KEY = "gl-read-aloud-speed";

function loadSpeed(): number {
  try {
    const v = Number(localStorage.getItem(SPEED_KEY));
    return READ_SPEEDS.includes(v) ? v : 1;
  } catch {
    return 1;
  }
}

export function ReadAloudBar({ api, blocks, chapterKey, onReading }: {
  api: Api | null;
  blocks: ReadBlock[];
  /** Changes when another chapter opens: playback stops. */
  chapterKey: string;
  onReading: (block: number | null) => void;
}) {
  const [setup, setSetup] = useState<TtsState | null>(null);
  const [playing, setPlaying] = useState(false);
  const [paused, setPaused] = useState(false);
  const [speed, setSpeed] = useState<number>(loadSpeed);
  const [error, setError] = useState<string | null>(null);
  const [voiceModel, setVoiceModel] = useState("");
  const [installing, setInstalling] = useState(false);
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const queueRef = useRef<ReadItem[]>([]);
  const posRef = useRef(0);
  const runRef = useRef(0);
  const cacheRef = useRef<Map<number, Promise<string>>>(new Map());
  const speedRef = useRef(speed);
  speedRef.current = speed;

  useEffect(() => {
    if (!api) return;
    void Promise.resolve()
      .then(() => api.ttsState())
      .then(setSetup)
      .catch(() => setSetup(null));
  }, [api]);

  const clearCache = () => {
    for (const p of cacheRef.current.values()) void p.then((u) => URL.revokeObjectURL(u)).catch(() => undefined);
    cacheRef.current.clear();
  };

  const stop = useCallback(() => {
    runRef.current += 1;
    audioRef.current?.pause();
    audioRef.current = null;
    clearCache();
    queueRef.current = [];
    setPlaying(false);
    setPaused(false);
    onReading(null);
  }, [onReading]);

  useEffect(() => { stop(); }, [chapterKey, stop]);
  useEffect(() => stop, [stop]);

  const clip = (i: number): Promise<string> | null => {
    const item = queueRef.current[i];
    if (!item || !api) return null;
    let p = cacheRef.current.get(i);
    if (!p) {
      p = api.ttsSynthesize(item.text).then((b) => URL.createObjectURL(b));
      cacheRef.current.set(i, p);
    }
    return p;
  };

  const playAt = useCallback(async (run: number) => {
    const i = posRef.current;
    const item = queueRef.current[i];
    if (!item) { stop(); return; }
    try {
      const url = await clip(i)!;
      if (run !== runRef.current) return;
      void clip(i + 1)?.catch(() => undefined); // prefetch the next clip
      onReading(item.block);
      const audio = new Audio(url);
      audio.playbackRate = speedRef.current;
      audioRef.current = audio;
      audio.onended = () => {
        if (run !== runRef.current) return;
        const done = cacheRef.current.get(i);
        cacheRef.current.delete(i);
        void done?.then((u) => URL.revokeObjectURL(u)).catch(() => undefined);
        posRef.current = i + 1;
        void playAt(run);
      };
      audio.onerror = () => { if (run === runRef.current) { setError("The audio could not be played."); stop(); } };
      await audio.play();
    } catch (e) {
      if (run !== runRef.current) return;
      setError(e instanceof Error ? e.message : String(e));
      stop();
    }
  }, [api, onReading, stop]);

  const start = () => {
    setError(null);
    queueRef.current = buildQueue(blocks);
    posRef.current = 0;
    if (!queueRef.current.length) return;
    runRef.current += 1;
    setPlaying(true);
    setPaused(false);
    void playAt(runRef.current);
  };

  const togglePause = () => {
    const a = audioRef.current;
    if (!a) return;
    if (a.paused) { void a.play(); setPaused(false); } else { a.pause(); setPaused(true); }
  };

  const changeSpeed = (s: number) => {
    setSpeed(s);
    try { localStorage.setItem(SPEED_KEY, String(s)); } catch { /* private mode */ }
    if (audioRef.current) audioRef.current.playbackRate = s;
  };

  if (!setup) return null;
  const btn = "inline-flex items-center gap-1 rounded-[6px] border border-hairline bg-field px-2.5 py-1 text-[12px] font-medium text-fg hover:bg-card-hover disabled:opacity-40";

  return (
    <div className="flex flex-wrap items-center gap-2 border-b border-hairline bg-card/40 px-6 py-1.5" data-testid="read-aloud">
      <Volume2 size={14} className="text-muted" />
      {!playing ? (
        <button type="button" className={btn} disabled={!setup.ok || blocks.length === 0} onClick={start}
          title={setup.ok ? "Read this chapter aloud" : setup.error}>
          <Play size={12} /> Read aloud
        </button>
      ) : (
        <>
          <button type="button" className={btn} onClick={togglePause}>{paused ? <Play size={12} /> : <Pause size={12} />}{paused ? "Resume" : "Pause"}</button>
          <button type="button" className={btn} onClick={stop}><Square size={12} /> Stop</button>
        </>
      )}
      <label className="flex items-center gap-1.5 text-[12px] text-muted">
        Speed
        <select aria-label="Read-aloud speed" value={speed} onChange={(e) => changeSpeed(Number(e.target.value))}
          className="rounded-[6px] border border-hairline bg-field px-1.5 py-0.5 text-[12px] text-fg">
          {READ_SPEEDS.map((s) => <option key={s} value={s}>{s}x</option>)}
        </select>
      </label>
      {!setup.ok && <span className="text-[11.5px] text-muted">{setup.error}</span>}
      {!setup.ok && api && (setup.local_voice_models?.length ?? 0) > 0 && (
        <>
          <select aria-label="Local voice model" value={voiceModel} onChange={(e) => setVoiceModel(e.target.value)}
            className="rounded-[6px] border border-hairline bg-field px-1.5 py-0.5 text-[12px] text-fg">
            {setup.local_voice_models!.map((m) => (
              <option key={m.id} value={m.id}>{m.label} ({formatSize(m.size)})</option>
            ))}
          </select>
          <button type="button" className={btn} disabled={installing}
            title="Runs on this computer with KoboldCpp; the model downloads (after a question) the first time it reads"
            onClick={() => {
              setInstalling(true);
              setError(null);
              api.setupLocalVoice(voiceModel || setup.local_voice_models![0].id)
                .then(setSetup)
                .catch((e) => setError(e instanceof Error ? e.message : String(e)))
                .finally(() => setInstalling(false));
            }}>
            Install the local Halgakos voice
          </button>
        </>
      )}
      {error && <span className="text-[11.5px] text-danger">{error}</span>}
    </div>
  );
}
