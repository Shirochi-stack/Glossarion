//! The question before a one-time download (Glossarion's `koboldpull.set_confirm` / `_ask`): every
//! file, its size and where it comes from, asked once for everything one model needs. A "No" is
//! remembered for this run.
//!
//! The desktop app asks: it polls `GET /api/download-confirm` (glossarion-server) and answers with
//! `POST /api/download-confirm/answer`. While no window has polled in the last 30 seconds (a server
//! with no window, the command line), downloads go ahead after their sizes are logged, as Glossarion
//! does without a registered dialog.

use serde::Serialize;
use std::collections::HashSet;
use std::path::Path;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};
use tokio::sync::oneshot;

/// How long after its last poll a window still counts as there to ask.
const WATCH_WINDOW: Duration = Duration::from_secs(30);

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct Item {
    pub label: String,
    pub size: u64,
    pub source: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct Question {
    pub id: u64,
    pub title: String,
    pub text: String,
    pub items: Vec<Item>,
    pub total: u64,
    pub folder: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Decision {
    /// download
    Go,
    /// the user said No now
    Declined,
    /// the user said No to the same files earlier in this run
    DeclinedEarlier,
}

struct State {
    next: u64,
    pending: Vec<(Question, oneshot::Sender<bool>)>,
    declined: HashSet<String>,
    watched: Option<Instant>,
}

fn state() -> &'static Mutex<State> {
    static S: OnceLock<Mutex<State>> = OnceLock::new();
    S.get_or_init(|| {
        Mutex::new(State { next: 1, pending: Vec::new(), declined: HashSet::new(), watched: None })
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

/// A window polled for questions (the desktop app does every few seconds).
pub fn mark_watched() {
    lock().watched = Some(Instant::now());
}

fn watched() -> bool {
    lock().watched.map(|t| t.elapsed() < WATCH_WINDOW).unwrap_or(false)
}

/// The questions waiting for an answer.
pub fn pending() -> Vec<Question> {
    lock().pending.iter().map(|(q, _)| q.clone()).collect()
}

/// Answer question `id`; false when there is no such question.
pub fn answer(id: u64, yes: bool) -> bool {
    let mut st = lock();
    let Some(pos) = st.pending.iter().position(|(q, _)| q.id == id) else {
        return false;
    };
    let (_, tx) = st.pending.remove(pos);
    let _ = tx.send(yes);
    true
}

fn key_of(targets: &[String]) -> String {
    let mut sorted = targets.to_vec();
    sorted.sort();
    sorted.join("\n")
}

/// Ask once for everything `what` needs (`targets`: where each file goes, the key a "No" is kept
/// under). With no window to ask, the sizes go to the log and the download goes ahead.
pub async fn ask(title: &str, what: &str, items: &[Item], targets: &[String], folder: &Path) -> Decision {
    let key = key_of(targets);
    if lock().declined.contains(&key) {
        return Decision::DeclinedEarlier;
    }
    let text = question_text(what, items, folder);
    if !watched() {
        tracing::info!("⬇️ {title}: {}", text.replace("\n\n", "\n"));
        return Decision::Go;
    }
    let (tx, rx) = oneshot::channel();
    {
        let mut st = lock();
        let id = st.next;
        st.next += 1;
        st.pending.push((
            Question {
                id,
                title: title.to_string(),
                text,
                items: items.to_vec(),
                total: items.iter().map(|i| i.size).sum(),
                folder: folder.display().to_string(),
            },
            tx,
        ));
    }
    let yes = rx.await.unwrap_or(false);
    if !yes {
        lock().declined.insert(key);
        return Decision::Declined;
    }
    Decision::Go
}

#[cfg(test)]
mod tests {
    use super::*;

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
        // with no window the download goes ahead
        let targets = vec!["/x/a".to_string()];
        lock().watched = None;
        assert_eq!(ask("T", "W", &items(), &targets, Path::new("/x")).await, Decision::Go);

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
}
