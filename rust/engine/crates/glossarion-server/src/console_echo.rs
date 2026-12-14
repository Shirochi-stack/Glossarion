//! "Show CMD" (`show_cmd`): Glossarion prints every log line to its console as well. The desktop app
//! opens (or hides) its console window and switches this echo on (or off) with the setting, so the
//! console shows the run log the way Glossarion's does.

use glossarion_translator::EventBus;
use std::io::Write;
use std::sync::atomic::{AtomicBool, Ordering};

static ECHO: AtomicBool = AtomicBool::new(false);

/// Echo log lines to standard output (on while the console window is shown).
pub fn set_console_echo(on: bool) {
    ECHO.store(on, Ordering::SeqCst);
}

pub fn console_echo() -> bool {
    ECHO.load(Ordering::SeqCst)
}

/// The text a log frame prints, `None` for every other frame.
pub(crate) fn echo_line(kind: &str, data: &serde_json::Value) -> Option<String> {
    if kind != "log" {
        return None;
    }
    data.get("text").and_then(|v| v.as_str()).map(str::to_string)
}

pub(crate) fn start(bus: EventBus) {
    tokio::spawn(async move {
        let mut rx = bus.subscribe();
        loop {
            match rx.recv().await {
                Ok(frame) => {
                    if !console_echo() {
                        continue;
                    }
                    if let Some(line) = echo_line(&frame.kind, &frame.data) {
                        let mut out = std::io::stdout().lock();
                        let _ = writeln!(out, "{line}");
                        let _ = out.flush();
                    }
                }
                Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => continue,
                Err(_) => break,
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn only_log_frames_are_echoed() {
        assert_eq!(echo_line("log", &json!({ "text": "📤 API call" })).as_deref(), Some("📤 API call"));
        assert_eq!(echo_line("stream", &json!({ "text": "x" })), None);
        assert_eq!(echo_line("log", &json!({})), None);
        set_console_echo(true);
        assert!(console_echo());
        set_console_echo(false);
        assert!(!console_echo());
    }
}
