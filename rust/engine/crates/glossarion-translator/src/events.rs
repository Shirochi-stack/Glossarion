use chrono::Utc;
use glossarion_core::db::{Db, LogQuery};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use tokio::sync::broadcast;
use uuid::Uuid;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EventFrame {
    pub seq: u64,
    pub kind: String,
    pub job_id: String,
    pub ts: f64,
    pub data: Value,
}

#[derive(Clone)]
pub struct EventBus {
    boot_id: Arc<String>,
    seq: Arc<AtomicU64>,
    tx: broadcast::Sender<EventFrame>,
    history: Arc<Mutex<VecDeque<EventFrame>>>,
    max_history: usize,
    db: Option<Db>,
    log_file: Option<Arc<Mutex<PathBuf>>>,
    payloads_dir: Option<PathBuf>,
}

impl EventBus {
    pub fn new(capacity: usize) -> Self {
        let (tx, _) = broadcast::channel(capacity.max(8192));
        Self {
            boot_id: Arc::new(Uuid::new_v4().to_string()),
            seq: Arc::new(AtomicU64::new(0)),
            tx,
            history: Arc::new(Mutex::new(VecDeque::with_capacity(2048))),
            max_history: 20_000,
            db: None,
            log_file: None,
            payloads_dir: None,
        }
    }

    pub fn with_persistence(
        capacity: usize,
        db: Db,
        logs_dir: PathBuf,
        payloads_dir: PathBuf,
    ) -> Self {
        let _ = std::fs::create_dir_all(&logs_dir);
        let _ = std::fs::create_dir_all(&payloads_dir);
        let run_log = logs_dir.join("run.log");
        let initial_seq = db.max_log_seq().unwrap_or(0);
        let (tx, _) = broadcast::channel(capacity.max(8192));
        Self {
            boot_id: Arc::new(Uuid::new_v4().to_string()),
            seq: Arc::new(AtomicU64::new(initial_seq)),
            tx,
            history: Arc::new(Mutex::new(VecDeque::with_capacity(2048))),
            max_history: 20_000,
            db: Some(db),
            log_file: Some(Arc::new(Mutex::new(run_log))),
            payloads_dir: Some(payloads_dir),
        }
    }

    pub fn boot_id(&self) -> &str {
        &self.boot_id
    }

    pub fn latest_seq(&self) -> u64 {
        self.seq.load(Ordering::Relaxed)
    }

    pub fn payloads_dir(&self) -> Option<&Path> {
        self.payloads_dir.as_deref()
    }

    fn persist_log_line(
        &self,
        seq: u64,
        job_id: &str,
        book_id: &str,
        stage: &str,
        level: &str,
        category: &str,
        text: &str,
        detail_json: &str,
        ts: f64,
    ) {
        if let Some(ref db) = self.db {
            let _ = db.insert_log(
                seq,
                job_id,
                book_id,
                stage,
                level,
                category,
                text,
                detail_json,
                ts,
            );
        }
        if let Some(ref lf) = self.log_file {
            if let Ok(path) = lf.lock() {
                if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(&*path) {
                    let stamp = Utc::now().format("%Y-%m-%d %H:%M:%S%.3f");
                    let _ = writeln!(f, "[{stamp}] [{level}] [{stage}] [job:{job_id}] {text}");
                    if !detail_json.is_empty() {
                        let _ = writeln!(f, "    DETAIL: {detail_json}");
                    }
                }
            }
        }
    }

    pub fn publish(&self, kind: &str, job_id: &str, data: Value) -> EventFrame {
        let seq = self.seq.fetch_add(1, Ordering::Relaxed) + 1;
        let ts = Utc::now().timestamp_millis() as f64 / 1000.0;

        // Auto-persist every `log` event to SQLite + run.log so nothing is ever truncated
        if kind == "log" {
            let text = data.get("text").and_then(|v| v.as_str()).unwrap_or("");
            let stage = data
                .get("stage")
                .and_then(|v| v.as_str())
                .unwrap_or_else(|| infer_stage_from_text(text));
            let level = data
                .get("level")
                .and_then(|v| v.as_str())
                .unwrap_or_else(|| infer_level_from_text(text));
            let category = data.get("category").and_then(|v| v.as_str()).unwrap_or("");
            let book_id = data.get("book_id").and_then(|v| v.as_str()).unwrap_or("");
            let detail_json = data
                .get("detail")
                .map(|v| {
                    if let Some(s) = v.as_str() {
                        s.to_string()
                    } else {
                        serde_json::to_string(v).unwrap_or_default()
                    }
                })
                .unwrap_or_default();
            self.persist_log_line(
                seq,
                job_id,
                book_id,
                stage,
                level,
                category,
                text,
                &detail_json,
                ts,
            );
        }

        let frame = EventFrame {
            seq,
            kind: kind.to_string(),
            job_id: job_id.to_string(),
            ts,
            data,
        };
        if let Ok(mut hist) = self.history.lock() {
            if hist.len() >= self.max_history {
                hist.pop_front();
            }
            hist.push_back(frame.clone());
        }
        let _ = self.tx.send(frame.clone());
        frame
    }

    /// Structured verbose logger that tags every entry with stage, level, category, book_id,
    /// and optional expandable JSON detail (payloads, parsed responses, glossary diffs, etc.).
    #[allow(clippy::too_many_arguments)]
    pub fn log_stage(
        &self,
        job_id: &str,
        book_id: &str,
        stage: &str,
        level: &str,
        category: &str,
        text: impl Into<String>,
        detail: Option<Value>,
    ) -> EventFrame {
        let text_str = text.into();
        let mut obj = serde_json::Map::new();
        obj.insert("text".into(), Value::String(text_str));
        obj.insert("stage".into(), Value::String(stage.to_string()));
        obj.insert("level".into(), Value::String(level.to_string()));
        if !category.is_empty() {
            obj.insert("category".into(), Value::String(category.to_string()));
        }
        if !book_id.is_empty() {
            obj.insert("book_id".into(), Value::String(book_id.to_string()));
        }
        if let Some(d) = detail {
            obj.insert("detail".into(), d);
        }
        self.publish("log", job_id, Value::Object(obj))
    }

    /// Ephemeral live streaming delta (thinking / content token chunks).
    /// Broadcast directly to WS listeners without polluting `history` or `job_logs`.
    pub fn emit_stream_delta(
        &self,
        job_id: &str,
        chapter_key: &str,
        channel: &str,
        delta: &str,
        reset: bool,
    ) {
        let frame = EventFrame {
            seq: 0,
            kind: "stream_delta".into(),
            job_id: job_id.to_string(),
            ts: Utc::now().timestamp_millis() as f64 / 1000.0,
            data: json!({
                "chapter_key": chapter_key,
                "channel": channel,
                "delta_type": channel,
                "delta": delta,
                "text": delta,
                "reset": reset,
            }),
        };
        let _ = self.tx.send(frame);
    }

    /// Real-time glossary update notification pushed to UI immediately upon extraction/merge/refinement/edit.
    pub fn emit_glossary_updated(
        &self,
        job_id: &str,
        book_id: &str,
        added: usize,
        merged: usize,
        total: usize,
        preview: Vec<String>,
    ) {
        self.publish(
            "glossary_updated",
            job_id,
            json!({
                "book_id": book_id,
                "added": added,
                "merged": merged,
                "total": total,
                "preview": preview,
            }),
        );
    }

    /// Real-time chapter status update pushed to ProgressWorkspace.
    #[allow(clippy::too_many_arguments)]
    pub fn emit_chapter_updated(
        &self,
        job_id: &str,
        book_id: &str,
        chapter_key: &str,
        status: &str,
        refinement_status: &str,
        qa_failed: bool,
        model: &str,
        chunks: usize,
    ) {
        self.publish(
            "chapter_updated",
            job_id,
            json!({
                "book_id": book_id,
                "chapter_key": chapter_key,
                "status": status,
                "refinement_status": refinement_status,
                "qa_failed": qa_failed,
                "model": model,
                "chunks": chunks,
            }),
        );
    }

    /// Write a full request/response debug payload snapshot into `<data_dir>/payloads/`; the file
    /// written, if any.
    pub fn record_payload(&self, stage: &str, tag: &str, payload: &Value) -> Option<PathBuf> {
        let Some(ref dir) = self.payloads_dir else {
            return None;
        };
        let _ = std::fs::create_dir_all(dir);
        let safe_tag: String = tag
            .chars()
            .map(|c| {
                if c.is_alphanumeric() || c == '-' || c == '_' {
                    c
                } else {
                    '_'
                }
            })
            .take(48)
            .collect();
        let name = format!(
            "{}_{}_{}.json",
            Utc::now().format("%Y%m%d_%H%M%S_%3f"),
            stage,
            safe_tag
        );
        let path = dir.join(name);
        let pretty = serde_json::to_string_pretty(payload).ok()?;
        std::fs::write(&path, pretty).ok()?;
        Some(path)
    }

    pub fn subscribe(&self) -> broadcast::Receiver<EventFrame> {
        self.tx.subscribe()
    }

    /// Replay frames with `seq > after_seq`. If `after_seq` falls behind the hot RAM ring buffer,
    /// seamlessly backfills missed log frames from SQLite `job_logs` so nothing is ever lost.
    pub fn replay_since(&self, after_seq: u64) -> Vec<EventFrame> {
        let ram_frames: Vec<EventFrame> = if let Ok(hist) = self.history.lock() {
            hist.iter().filter(|f| f.seq > after_seq).cloned().collect()
        } else {
            Vec::new()
        };

        let oldest_ram_seq = self
            .history
            .lock()
            .ok()
            .and_then(|h| h.front().map(|f| f.seq))
            .unwrap_or(u64::MAX);

        if after_seq > 0 && after_seq + 1 < oldest_ram_seq {
            if let Some(ref db) = self.db {
                if let Ok((rows, _)) = db.query_logs(&LogQuery::default()) {
                    let mut out: Vec<EventFrame> = rows
                        .into_iter()
                        .filter(|r| r.seq > after_seq && r.seq < oldest_ram_seq)
                        .map(|r| {
                            let mut data = json!({
                                "text": r.text,
                                "stage": r.stage,
                                "level": r.level,
                                "category": r.category,
                                "book_id": r.book_id,
                                "log_id": r.id,
                            });
                            if !r.detail_json.is_empty() {
                                if let Ok(v) = serde_json::from_str::<Value>(&r.detail_json) {
                                    data["detail"] = v;
                                } else {
                                    data["detail"] = Value::String(r.detail_json);
                                }
                            }
                            EventFrame {
                                seq: r.seq,
                                kind: "log".into(),
                                job_id: r.job_id,
                                ts: r.ts,
                                data,
                            }
                        })
                        .collect();
                    out.extend(ram_frames);
                    return out;
                }
            }
        }
        ram_frames
    }
}

fn infer_stage_from_text(text: &str) -> &'static str {
    let lc = text.to_ascii_lowercase();
    if lc.contains("glossary") || lc.contains("📚") {
        "glossary"
    } else if lc.contains("refine") || lc.contains("multipass") || lc.contains("✨") {
        "refine"
    } else if lc.contains("qa") || lc.contains("flagged") {
        "qa"
    } else if lc.contains("compil") || lc.contains("epub") || lc.contains("📦") {
        "compile"
    } else if lc.contains("metadata") {
        "metadata"
    } else if lc.contains("dispatch")
        || lc.contains("key=")
        || lc.contains("fallback")
        || lc.contains("retry")
    {
        "api"
    } else {
        "translate"
    }
}

fn infer_level_from_text(text: &str) -> &'static str {
    if text.contains('❌') || text.contains('🛑') {
        "error"
    } else if text.contains('⚠') {
        "warn"
    } else {
        "info"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn event_bus_seq_is_monotonic_across_restarts() {
        let tmp = tempfile::tempdir().unwrap();
        let db = Db::open(&tmp.path().join("test.db")).unwrap();
        let logs_dir = tmp.path().join("logs");
        let payloads_dir = tmp.path().join("payloads");

        // Boot 1: publish 3 log lines -> seq 1, 2, 3 persisted to SQLite
        let bus1 = EventBus::with_persistence(64, db.clone(), logs_dir.clone(), payloads_dir.clone());
        let f1 = bus1.log_stage("job-1", "book-1", "translate", "info", "test", "msg 1", None);
        let f2 = bus1.log_stage("job-1", "book-1", "translate", "info", "test", "msg 2", None);
        let f3 = bus1.log_stage("job-1", "book-1", "translate", "info", "test", "msg 3", None);
        assert_eq!((f1.seq, f2.seq, f3.seq), (1, 2, 3));

        // Boot 2: new EventBus against the same DB MUST resume strictly above 3
        let bus2 = EventBus::with_persistence(64, db, logs_dir, payloads_dir);
        assert_eq!(bus2.latest_seq(), 3);
        let f4 = bus2.log_stage("job-2", "book-1", "translate", "info", "test", "msg 4", None);
        assert_eq!(f4.seq, 4);
    }

    #[test]
    fn stream_delta_is_ephemeral_and_includes_channel_and_delta_type() {
        let bus = EventBus::new(64);
        let mut rx = bus.subscribe();
        bus.emit_stream_delta("job-1", "ch_01", "thinking", "reasoning...", false);
        let frame = rx.try_recv().unwrap();
        assert_eq!(frame.seq, 0);
        assert_eq!(frame.kind, "stream_delta");
        assert_eq!(frame.data["channel"], "thinking");
        assert_eq!(frame.data["delta_type"], "thinking");
        assert_eq!(frame.data["delta"], "reasoning...");
        assert_eq!(frame.data["text"], "reasoning...");
        assert_eq!(bus.latest_seq(), 0);
    }
}
