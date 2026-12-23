//! The question before a one-time download (Glossarion's `koboldpull.set_confirm` / `_ask`): every
//! file, its size and where it comes from, asked once for everything one model needs. A "No" is
//! remembered for this run.
//!
//! The desktop app asks: it polls `GET /api/download-confirm` (glossarion-server) and answers with
//! `POST /api/download-confirm/answer`. The question is decided by mode, not by how recently a window
//! polled: the engine inside the desktop app (`expect_client`) and any server a window has polled
//! once always ask and wait for the answer, even while the window is hidden or minimised to the
//! tray. Only a headless server no window ever polled (the command line) goes ahead, after the job's
//! log shows the sizes, as Glossarion does without a registered dialog.
//!
//! A question can also have buttons of its own ([`ask_choice`]: the GPU build of KoboldCpp for
//! transcription, the CPU, or an API key).

use serde::Serialize;
use std::collections::HashSet;
use std::path::Path;
use std::sync::{Mutex, OnceLock};
use tokio::sync::oneshot;

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct Item {
    pub label: String,
    pub size: u64,
    pub source: String,
}

/// One button of a question that is more than Download / Cancel.
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct Choice {
    pub id: String,
    pub label: String,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct Question {
    pub id: u64,
    pub title: String,
    pub text: String,
    pub items: Vec<Item>,
    pub total: u64,
    pub folder: String,
    /// its own buttons, instead of Download / Cancel
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub choices: Vec<Choice>,
    /// the text of its "Don't ask again" checkbox
    #[serde(skip_serializing_if = "String::is_empty")]
    pub remember: String,
}

/// The `choice` a Download button sends.
const DOWNLOAD: &str = "download";

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Decision {
    /// download
    Go,
    /// download without asking: no window can ask (a headless server); the text is for the job's log
    GoUnasked(String),
    /// the user said No now
    Declined,
    /// the user said No to the same files earlier in this run
    DeclinedEarlier,
}

struct State {
    next: u64,
    /// the answer is the choice's id, "" for Cancel
    pending: Vec<(Question, oneshot::Sender<String>)>,
    declined: HashSet<String>,
    /// a window is there to ask: the desktop app's engine, or a window polled once
    client: bool,
}

fn state() -> &'static Mutex<State> {
    static S: OnceLock<Mutex<State>> = OnceLock::new();
    S.get_or_init(|| {
        Mutex::new(State { next: 1, pending: Vec::new(), declined: HashSet::new(), client: false })
    })
}

fn lock() -> std::sync::MutexGuard<'static, State> {
    state().lock().unwrap_or_else(|p| p.into_inner())
}

/// `n` bytes the way the question shows them (`_size`): GB with one decimal, else whole MB.
pub fn size_text(n: u64) -> String {
    if n >= 1_000_000_000 {
        format!("{:.1} GB", n as f64 / 1e9)
    } else {
        format!("{:.0} MB", n as f64 / 1e6)
    }
}

/// The question's text, worded as Glossarion's `_ask`.
pub fn question_text(what: &str, items: &[Item], folder: &Path) -> String {
    let total: u64 = items.iter().map(|i| i.size).sum();
    let lines: Vec<String> = items
        .iter()
        .map(|i| format!("  • {}: {} ({})", i.label, size_text(i.size), i.source))
        .collect();
    format!(
        "{what} needs a one-time download of {}:\n\n{}\n\nInto: {}\n\nDownload now?",
        size_text(total),
        lines.join("\n"),
        folder.display()
    )
}

/// A window polled for questions (the desktop app does every few seconds): from now on every
/// download is asked first, however long the window then stays hidden.
pub fn mark_watched() {
    lock().client = true;
}

/// The engine runs inside the desktop app, whose window asks: ask from the first request on.
pub fn expect_client() {
    lock().client = true;
}

fn watched() -> bool {
    lock().client
}

/// Whether a window is there to ask (else [`ask`] goes ahead and [`ask_choice`] must not be called).
pub fn can_ask() -> bool {
    watched()
}

/// The questions waiting for an answer.
pub fn pending() -> Vec<Question> {
    lock().pending.iter().map(|(q, _)| q.clone()).collect()
}

/// Answer question `id`; false when there is no such question.
pub fn answer(id: u64, yes: bool) -> bool {
    answer_choice(id, if yes { DOWNLOAD } else { "" })
}

/// Answer question `id` with one of its choices ("" when it was closed); false when there is no such
/// question.
pub fn answer_choice(id: u64, choice: &str) -> bool {
    let mut st = lock();
    let Some(pos) = st.pending.iter().position(|(q, _)| q.id == id) else {
        return false;
    };
    let (_, tx) = st.pending.remove(pos);
    let _ = tx.send(choice.to_string());
    true
}

/// Takes the question away again when the run that asked it stopped.
struct Waiting(u64);

impl Drop for Waiting {
    fn drop(&mut self) {
        lock().pending.retain(|(q, _)| q.id != self.0);
    }
}

/// Put `question` up and wait for its answer: the choice's id, "" when it was closed.
async fn wait_for(mut question: Question) -> String {
    let (tx, rx) = oneshot::channel();
    let waiting = {
        let mut st = lock();
        question.id = st.next;
        st.next += 1;
        let waiting = Waiting(question.id);
        st.pending.push((question, tx));
        waiting
    };
    let answer = rx.await.unwrap_or_default();
    drop(waiting);
    answer
}

/// Ask a question with buttons of its own and return the id of the one pressed, "" when it was closed.
pub async fn ask_choice(title: &str, text: &str, choices: Vec<Choice>, remember: &str) -> String {
    let known: Vec<String> = choices.iter().map(|c| c.id.clone()).collect();
    let answer = wait_for(Question {
        title: title.into(),
        text: text.into(),
        choices,
        remember: remember.into(),
        ..Default::default()
    })
    .await;
    if known.contains(&answer) { answer } else { String::new() }
}

fn key_of(targets: &[String]) -> String {
    let mut sorted = targets.to_vec();
    sorted.sort();
    sorted.join("\n")
}

/// Ask once for everything `what` needs (`targets`: where each file goes, the key a "No" is kept
/// under). With no window to ask (a headless server), the download goes ahead and the returned
/// `GoUnasked` text says so for the job's log.
pub async fn ask(title: &str, what: &str, items: &[Item], targets: &[String], folder: &Path) -> Decision {
    let key = key_of(targets);
    if lock().declined.contains(&key) {
        return Decision::DeclinedEarlier;
    }
    let text = question_text(what, items, folder);
    if !watched() {
        let body = text.trim_end_matches("Download now?").trim_end().replace("\n\n", "\n");
        let line = format!("⬇️ {title} (no window to ask, downloading): {body}");
        tracing::info!("{line}");
        return Decision::GoUnasked(line);
    }
    let answer = wait_for(Question {
        title: title.to_string(),
        text,
        items: items.to_vec(),
        total: items.iter().map(|i| i.size).sum(),
        folder: folder.display().to_string(),
        ..Default::default()
    })
    .await;
    if answer != DOWNLOAD {
        lock().declined.insert(key);
        return Decision::Declined;
    }
    Decision::Go
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn items() -> Vec<Item> {
        vec![
            Item { label: "KoboldCpp v1 (koboldcpp.exe)".into(), size: 600_000_000, source: "GitHub, LostRuins/koboldcpp".into() },
            Item { label: "u/r/m.gguf".into(), size: 2_458_856_928, source: "Hugging Face".into() },
        ]
    }

    #[test]
    fn the_text_lists_every_file_and_the_total() {
        let t = question_text("Voice model u/r/m.gguf", &items(), Path::new("/data/koboldcpp"));
        assert!(t.starts_with("Voice model u/r/m.gguf needs a one-time download of 3.1 GB:\n\n"));
        assert!(t.contains("  • KoboldCpp v1 (koboldcpp.exe): 600 MB (GitHub, LostRuins/koboldcpp)"));
        assert!(t.contains("  • u/r/m.gguf: 2.5 GB (Hugging Face)"));
        assert!(t.ends_with("Download now?"));
    }

    #[tokio::test]
    async fn a_watched_question_waits_for_its_answer_and_a_no_is_remembered() {
        // with no window ever (a headless server) the download goes ahead, with a line for the log
        let targets = vec!["/x/a".to_string()];
        lock().client = false;
        match ask("T", "W", &items(), &targets, Path::new("/x")).await {
            Decision::GoUnasked(line) => {
                assert!(line.starts_with("⬇️ T (no window to ask, downloading): W needs a one-time download of 3.1 GB:"));
                assert!(!line.contains("Download now?"));
            }
            other => panic!("expected GoUnasked, got {other:?}"),
        }

        // once a window polled, the question waits for it however long it stays hidden
        mark_watched();
        let waiter = tokio::spawn({
            let targets = targets.clone();
            async move { ask("T", "W", &items(), &targets, Path::new("/x")).await }
        });
        let mut id = None;
        for _ in 0..200 {
            if let Some(q) = pending().into_iter().find(|q| q.title == "T") {
                id = Some(q.id);
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        let id = id.expect("the question is pending");
        assert!(answer(id, false));
        assert!(!answer(id, false), "answered once");
        assert_eq!(waiter.await.unwrap(), Decision::Declined);
        assert_eq!(ask("T", "W", &items(), &targets, Path::new("/x")).await, Decision::DeclinedEarlier);
    }

    async fn question(title: &str) -> Question {
        for _ in 0..200 {
            if let Some(q) = pending().into_iter().find(|q| q.title == title) {
                return q;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        panic!("no question {title}");
    }

    #[tokio::test]
    async fn a_question_with_choices_returns_the_one_pressed_and_goes_away_when_its_run_stops() {
        let choices = || vec![Choice { id: "gpu".into(), label: "Use GPU".into() }, Choice { id: "cpu".into(), label: "CPU".into() }];
        for (pressed, expected) in [("cpu", "cpu"), ("", ""), ("download", "")] {
            let waiter = tokio::spawn(async move { ask_choice("Choices", "Which?", choices(), "Don't ask again").await });
            let q = question("Choices").await;
            assert_eq!((q.choices.len(), q.remember.as_str()), (2, "Don't ask again"));
            assert!(answer_choice(q.id, pressed));
            assert_eq!(waiter.await.unwrap(), expected);
        }
        let waiter = tokio::spawn(async move { ask_choice("Stopped", "Which?", choices(), "").await });
        let q = question("Stopped").await;
        waiter.abort();
        let _ = waiter.await;
        assert!(!answer_choice(q.id, "gpu"));
    }
}
