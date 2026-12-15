// The question before a one-time download the engine is about to start (engine download_confirm.rs):
// a KoboldCpp voice or image model, the local Halgakos voice, the Ollama install. Glossarion asks the
// same with a Yes / No box listing every file, its size and where it comes from. The desktop app's
// engine always asks and waits for this box, even while the window is hidden in the tray; only a
// headless server no window ever polled downloads without asking. A "No" is remembered by the
// engine for this run.
import { useCallback, useEffect, useRef, useState } from "react";
import { ConfirmModal } from "../../components/controls";
import type { DownloadQuestion } from "../../lib/api";
import { useWorkspace } from "../../state/workspace";

export const POLL_MS = 3000;

export function DownloadConfirm() {
  const api = useWorkspace((s) => s.api);
  const [question, setQuestion] = useState<DownloadQuestion | null>(null);
  const answering = useRef(false);

  const poll = useCallback(async () => {
    if (!api || answering.current) return;
    try {
      const { questions } = await api.downloadQuestions();
      setQuestion((cur) => (cur && questions.some((q) => q.id === cur.id) ? cur : questions[0] ?? null));
    } catch {
      // an engine without the route, or a moment offline: ask again on the next poll
    }
  }, [api]);

  useEffect(() => {
    if (!api) return;
    void poll();
    const timer = window.setInterval(() => void poll(), POLL_MS);
    return () => window.clearInterval(timer);
  }, [api, poll]);

  const answer = useCallback(
    async (accept: boolean) => {
      if (!api || !question) return;
      answering.current = true;
      try {
        await api.answerDownload(question.id, accept);
      } catch {
        // already answered (another window): the next poll shows what is left
      } finally {
        answering.current = false;
        setQuestion(null);
        void poll();
      }
    },
    [api, question, poll],
  );

  return (
    <ConfirmModal
      open={question !== null}
      title={question?.title ?? ""}
      message={question?.text ?? ""}
      confirmLabel="Download"
      onConfirm={() => void answer(true)}
      onCancel={() => void answer(false)}
    />
  );
}
