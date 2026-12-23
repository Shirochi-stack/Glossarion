use crate::db::Db;
use anyhow::Result;
use chrono::Utc;
use rusqlite::params;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChapterProgress {
    pub book_id: String,
    pub key: String,
    pub spine_index: i64,
    pub title: String,
    pub subtitle: String,
    pub source_href: String,
    pub output_file: String,
    pub status: String,
    #[serde(default)]
    pub previous_status: String,
    pub model: String,
    #[serde(default)]
    pub key_identifier: String,
    pub chunks: i64,
    pub qa_failed: bool,
    pub qa_issues: Vec<String>,
    #[serde(default)]
    pub qa_issue_previews: Vec<String>,
    #[serde(default)]
    pub content_hash: String,
    #[serde(default)]
    pub refinement_status: String,
    #[serde(default)]
    pub refinement_model: String,
    #[serde(default)]
    pub refined_at: Option<i64>,
    #[serde(default)]
    pub refinement_error: String,
    #[serde(default)]
    pub unrefined_backup_file: String,
    /// "Ignore QA failure": the chapter keeps `status = 'qa_failed'`, its QA flag, issues and
    /// previews, and is treated as completed while this is set (see [`ChapterProgress::is_qa_ignored`]).
    /// Unignoring clears only this flag, so the exact QA-failed state comes back.
    #[serde(default)]
    pub qa_ignored: bool,
}

/// What a copied chapter shows in the model column (PySide6 `model_name="COPIED"`).
pub const COPIED_MODEL: &str = "COPIED";

/// What a newly planned chunk has from the requests of an earlier plan.
#[derive(Debug, Clone, Default)]
pub struct CarriedChunk {
    /// Nothing is missing.
    pub complete: bool,
    pub result: String,
    pub model: String,
}

/// PySide6's completed statuses: `completed`, and the copies it records without a request —
/// `completed_empty` (an empty page) and the older `completed_image_only`. All three count as
/// completed, show as Completed and are skipped on resume (`check_chapter_status`).
pub fn is_completed_status(status: &str) -> bool {
    matches!(status, "completed" | "completed_empty" | "completed_image_only")
}

impl ChapterProgress {
    /// Completed, including the copied variants (see [`is_completed_status`]).
    pub fn is_completed(&self) -> bool {
        is_completed_status(&self.status)
    }

    /// The row's current result is a copy made without a request: an image-only / cover page
    /// (`model = COPIED`, or the older `completed_image_only`) or an empty page (`completed_empty`).
    pub fn is_copied(&self) -> bool {
        matches!(self.status.as_str(), "completed_empty" | "completed_image_only")
            || (self.status == "completed" && self.model.eq_ignore_ascii_case(COPIED_MODEL))
    }

    /// The status the progress view shows (PySide6 `_progress_display_status`): the copied variants
    /// are Completed.
    pub fn display_status(&self) -> &str {
        if self.is_completed() {
            "completed"
        } else {
            &self.status
        }
    }

    /// The model the progress view shows (PySide6 `_progress_entry_model_for_display`): `COPIED` for
    /// an image-only copy, nothing for a chapter that has not started.
    pub fn display_model(&self) -> &str {
        if self.status == "completed_image_only" {
            return COPIED_MODEL;
        }
        if matches!(self.status.trim().to_ascii_lowercase().as_str(), "pending" | "queued" | "not_started" | "not_translated") {
            return "";
        }
        &self.model
    }

    /// An ignored QA failure: still `qa_failed`, but the user chose to accept it. Only honoured while
    /// the status is `qa_failed`; any new translation result or a QA scan that passes clears the flag.
    pub fn is_qa_ignored(&self) -> bool {
        self.qa_ignored && self.status == "qa_failed"
    }

    /// Done for every "skip completed" decision: completed, or a QA failure the user ignored.
    pub fn is_done(&self) -> bool {
        self.is_completed() || self.is_qa_ignored()
    }

    /// Flagged by QA and not ignored: what retry passes, "failed" refinement and Fix QA pick up.
    pub fn needs_qa_retry(&self) -> bool {
        (self.qa_failed || self.status == "qa_failed") && !self.is_qa_ignored()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChunkRecord {
    pub chunk_index: usize,
    pub total_chunks: usize,
    pub result_html: String,
    pub status: String,
    pub budget_fingerprint: String,
    pub model_name: String,
    pub key_identifier: String,
    pub qa_failed: bool,
    pub qa_issues: Vec<String>,
    pub refinement_status: String,
    /// The source the chunk was translated from ('' for chunks saved before it was stored).
    #[serde(default)]
    pub source_html: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProgressSummary {
    pub total: usize,
    pub completed: usize,
    pub failed: usize,
    pub in_progress: usize,
    pub pending: usize,
    pub qa_failed: usize,
    #[serde(default)]
    pub refined: usize,
    /// Ignored QA failures (also counted in `completed`, not in `qa_failed`).
    #[serde(default)]
    pub qa_ignored: usize,
}

/// Compute a short SHA-256 fingerprint for a chunking budget so changing chunk sizes
/// invalidates stale incomplete chunk plans cleanly.
pub fn compute_budget_fingerprint(chunk_budget: usize, max_output_tokens: Option<u32>) -> String {
    let mut hasher = Sha256::new();
    hasher.update(format!("budget={chunk_budget};max_out={:?}", max_output_tokens).as_bytes());
    let hex = format!("{:x}", hasher.finalize());
    hex[..16].to_string()
}

/// Wrap a single chunk's HTML with Legacy-compatible `GLOSSARION_CHUNK_START/END` markers.
pub fn wrap_chunk_html(chapter_hash: &str, idx: usize, total: usize, html: &str) -> String {
    let key = if chapter_hash.is_empty() {
        "ch"
    } else if chapter_hash.len() > 16 {
        &chapter_hash[..16]
    } else {
        chapter_hash
    };
    format!(
        "<!-- GLOSSARION_CHUNK_START key={key} idx={idx} total={total} -->\n{}\n<!-- GLOSSARION_CHUNK_END key={key} idx={idx} total={total} -->",
        html.trim()
    )
}

/// Extract marked chunk blocks `(idx, total, inner_html)` from a multi-chunk translated HTML file.
pub fn extract_marked_chunks(html: &str) -> Vec<(usize, usize, String)> {
    static RE: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
    let re = RE.get_or_init(|| {
        regex::Regex::new(
            r"(?s)<!--\s*GLOSSARION_CHUNK_START\s+key=[^\s]+\s+idx=(\d+)\s+total=(\d+)\s*-->\s*(.*?)\s*<!--\s*GLOSSARION_CHUNK_END\s+key=[^\s]+\s+idx=\d+\s+total=\d+\s*-->",
        )
        .unwrap()
    });
    let mut out = Vec::new();
    for cap in re.captures_iter(html) {
        let idx = cap[1].parse::<usize>().unwrap_or(0);
        let total = cap[2].parse::<usize>().unwrap_or(1);
        out.push((idx, total, cap[3].to_string()));
    }
    out
}

/// Replace a specific marked chunk `target_idx` in place while preserving all sibling chunks.
pub fn replace_marked_chunk(
    html: &str,
    chapter_hash: &str,
    target_idx: usize,
    new_body: &str,
) -> Option<String> {
    let chunks = extract_marked_chunks(html);
    if chunks.is_empty() {
        return None;
    }
    let total = chunks.first().map(|c| c.1).unwrap_or(chunks.len());
    let mut replaced = false;
    let mut rebuilt = Vec::with_capacity(chunks.len());
    for (idx, tot, body) in chunks {
        if idx == target_idx {
            rebuilt.push(wrap_chunk_html(chapter_hash, idx, tot.max(total), new_body));
            replaced = true;
        } else {
            rebuilt.push(wrap_chunk_html(chapter_hash, idx, tot.max(total), &body));
        }
    }
    if replaced {
        Some(rebuilt.join("\n"))
    } else {
        None
    }
}

#[derive(Clone)]
pub struct ProgressStore {
    db: Db,
}

impl ProgressStore {
    pub fn new(db: Db) -> Self {
        Self { db }
    }

    pub fn upsert_chapter(&self, ch: &ChapterProgress) -> Result<()> {
        let now = Utc::now().timestamp();
        let issues_json = serde_json::to_string(&ch.qa_issues)?;
        let previews_json = serde_json::to_string(&ch.qa_issue_previews)?;
        self.db.with_conn(|c| {
            c.execute(
                r#"
                INSERT INTO chapters (
                    book_id, chapter_key, spine_index, title, subtitle, source_href,
                    output_file, status, previous_status, model_name, key_identifier,
                    chunks, qa_failed, qa_issues_json, qa_issue_previews_json,
                    content_hash, refinement_status, refined_at, refinement_error,
                    unrefined_backup_file, updated_at
                ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17, ?18, ?19, ?20, ?21)
                ON CONFLICT(book_id, chapter_key) DO UPDATE SET
                    spine_index = excluded.spine_index,
                    title = excluded.title,
                    subtitle = excluded.subtitle,
                    source_href = excluded.source_href,
                    output_file = excluded.output_file,
                    status = excluded.status,
                    model_name = excluded.model_name,
                    chunks = excluded.chunks,
                    qa_failed = excluded.qa_failed,
                    qa_issues_json = excluded.qa_issues_json,
                    qa_issue_previews_json = excluded.qa_issue_previews_json,
                    content_hash = CASE WHEN excluded.content_hash != '' THEN excluded.content_hash ELSE chapters.content_hash END,
                    qa_ignored = CASE WHEN excluded.status = 'qa_failed' THEN chapters.qa_ignored ELSE 0 END,
                    updated_at = excluded.updated_at
                "#,
                params![
                    ch.book_id,
                    ch.key,
                    ch.spine_index,
                    ch.title,
                    ch.subtitle,
                    ch.source_href,
                    ch.output_file,
                    ch.status,
                    ch.previous_status,
                    ch.model,
                    ch.key_identifier,
                    ch.chunks,
                    if ch.qa_failed { 1 } else { 0 },
                    issues_json,
                    previews_json,
                    ch.content_hash,
                    ch.refinement_status,
                    ch.refined_at,
                    ch.refinement_error,
                    ch.unrefined_backup_file,
                    now,
                ],
            )?;
            Ok(())
        })
    }

    pub fn list_chapters(&self, book_id: &str) -> Result<(ProgressSummary, Vec<ChapterProgress>)> {
        let chapters = self.db.with_conn(|c| {
            let mut stmt = c.prepare(
                r#"
                SELECT book_id, chapter_key, spine_index, title, subtitle, source_href,
                       output_file, status, previous_status, model_name, key_identifier,
                       chunks, qa_failed, qa_issues_json, qa_issue_previews_json,
                       content_hash, refinement_status, refined_at, refinement_error,
                       unrefined_backup_file, refinement_model, qa_ignored
                FROM chapters
                WHERE book_id = ?1
                ORDER BY spine_index ASC, chapter_key ASC
                "#,
            )?;
            let rows = stmt.query_map(params![book_id], |r| {
                let qa_flag: i64 = r.get(12)?;
                let issues_raw: String = r.get(13)?;
                let previews_raw: String = r.get(14)?;
                let qa_issues: Vec<String> = serde_json::from_str(&issues_raw).unwrap_or_default();
                let qa_issue_previews: Vec<String> =
                    serde_json::from_str(&previews_raw).unwrap_or_default();
                Ok(ChapterProgress {
                    book_id: r.get(0)?,
                    key: r.get(1)?,
                    spine_index: r.get(2)?,
                    title: r.get(3)?,
                    subtitle: r.get(4)?,
                    source_href: r.get(5)?,
                    output_file: r.get(6)?,
                    status: r.get(7)?,
                    previous_status: r.get(8)?,
                    model: r.get(9)?,
                    key_identifier: r.get(10)?,
                    chunks: r.get(11)?,
                    qa_failed: qa_flag != 0,
                    qa_issues,
                    qa_issue_previews,
                    content_hash: r.get(15)?,
                    refinement_status: r.get(16)?,
                    refinement_model: r.get::<_, String>(20).unwrap_or_default(),
                    refined_at: r.get(17)?,
                    refinement_error: r.get(18)?,
                    unrefined_backup_file: r.get(19)?,
                    qa_ignored: r.get::<_, i64>(21).unwrap_or(0) != 0,
                })
            })?;
            let mut out = Vec::new();
            for row in rows {
                out.push(row?);
            }
            Ok(out)
        })?;

        let mut summary = ProgressSummary {
            total: chapters.len(),
            completed: 0,
            failed: 0,
            in_progress: 0,
            pending: 0,
            qa_failed: 0,
            refined: 0,
            qa_ignored: 0,
        };
        for ch in &chapters {
            if ch.refinement_status == "refined" {
                summary.refined += 1;
            }
            // An ignored QA failure counts as completed (and as ignored), never as flagged.
            if ch.is_qa_ignored() {
                summary.qa_ignored += 1;
                summary.completed += 1;
                continue;
            }
            if ch.qa_failed || ch.status == "qa_failed" {
                summary.qa_failed += 1;
            }
            match ch.status.as_str() {
                "completed" | "completed_empty" | "completed_image_only" => summary.completed += 1,
                "failed" | "error" => summary.failed += 1,
                "qa_failed" => {}
                "in_progress" | "running" | "translating" => summary.in_progress += 1,
                _ => summary.pending += 1,
            }
        }
        Ok((summary, chapters))
    }

    pub fn mark_status(&self, book_id: &str, key: &str, status: &str, model: &str) -> Result<()> {
        self.mark_status_with_key(book_id, key, status, model, "")
    }

    pub fn mark_status_with_key(
        &self,
        book_id: &str,
        key: &str,
        status: &str,
        model: &str,
        key_identifier: &str,
    ) -> Result<()> {
        let now = Utc::now().timestamp();
        self.db.with_conn(|c| {
            if status == "in_progress" {
                c.execute(
                    r#"
                    UPDATE chapters
                    SET previous_status = CASE WHEN status != 'in_progress' THEN status ELSE previous_status END,
                        status = 'in_progress',
                        model_name = CASE WHEN ?1 != '' THEN ?1 ELSE model_name END,
                        key_identifier = CASE WHEN ?2 != '' THEN ?2 ELSE key_identifier END,
                        updated_at = ?3
                    WHERE book_id = ?4 AND chapter_key = ?5
                    "#,
                    params![model, key_identifier, now, book_id, key],
                )?;
            } else {
                // A new result of the chapter (completed / failed / qa_failed again / pending) ends
                // an ignored QA failure; in_progress above keeps it so an interrupted run restores it.
                c.execute(
                    r#"
                    UPDATE chapters
                    SET status = ?1,
                        qa_ignored = 0,
                        previous_status = CASE WHEN ?1 IN ('completed', 'completed_empty', 'completed_image_only', 'failed', 'pending', 'qa_failed') THEN ?1 ELSE previous_status END,
                        model_name = CASE WHEN ?2 != '' THEN ?2 ELSE model_name END,
                        key_identifier = CASE WHEN ?3 != '' THEN ?3 ELSE key_identifier END,
                        updated_at = ?4
                    WHERE book_id = ?5 AND chapter_key = ?6
                    "#,
                    params![status, model, key_identifier, now, book_id, key],
                )?;
            }
            Ok(())
        })?;
        self.sync_book_counts(book_id)
    }

    /// A chapter copied without a request (PySide6's image-only / empty page paths): `status` with
    /// exactly `model` (empty for `completed_empty`, like PySide6 which records no model for it), no
    /// key, no QA result.
    pub fn mark_copied(&self, book_id: &str, key: &str, status: &str, model: &str) -> Result<()> {
        let now = Utc::now().timestamp();
        self.db.with_conn(|c| {
            c.execute(
                r#"
                UPDATE chapters
                SET status = ?1, previous_status = ?1, model_name = ?2, key_identifier = '',
                    chunks = 1, qa_failed = 0, qa_ignored = 0, qa_issues_json = '[]', qa_issue_previews_json = '[]',
                    updated_at = ?3
                WHERE book_id = ?4 AND chapter_key = ?5
                "#,
                params![status, model, now, book_id, key],
            )?;
            Ok(())
        })?;
        self.sync_book_counts(book_id)
    }

    /// Restore any chapters left in `in_progress` back to their exact `previous_status`
    /// (called on hard stop so interrupted chapters never lose prior `qa_failed` / `completed` state).
    pub fn restore_in_progress_to_previous(&self, book_id: &str) -> Result<usize> {
        let now = Utc::now().timestamp();
        let n = self.db.with_conn(|c| {
            let changed = c.execute(
                r#"
                UPDATE chapters
                SET status = CASE
                        WHEN previous_status IS NOT NULL
                             AND TRIM(previous_status) != ''
                             AND previous_status != 'in_progress'
                        THEN previous_status
                        ELSE 'pending'
                    END,
                    model_name = CASE
                        WHEN previous_status IS NULL
                             OR TRIM(previous_status) = ''
                             OR previous_status IN ('pending', 'in_progress')
                        THEN ''
                        ELSE model_name
                    END,
                    key_identifier = CASE
                        WHEN previous_status IS NULL
                             OR TRIM(previous_status) = ''
                             OR previous_status IN ('pending', 'in_progress')
                        THEN ''
                        ELSE key_identifier
                    END,
                    refinement_status = CASE
                        WHEN refinement_status = 'in_progress' THEN ''
                        ELSE refinement_status
                    END,
                    updated_at = ?1
                WHERE book_id = ?2 AND (status = 'in_progress' OR refinement_status = 'in_progress')
                "#,
                params![now, book_id],
            )?;
            c.execute(
                "UPDATE chapter_chunks SET status = 'pending', updated_at = ?1 WHERE book_id = ?2 AND status = 'in_progress'",
                params![now, book_id],
            )?;
            Ok(changed)
        })?;
        self.sync_book_counts(book_id)?;
        Ok(n)
    }

    pub fn update_chapter_chunk_count(
        &self,
        book_id: &str,
        key: &str,
        chunks: usize,
        content_hash: &str,
    ) -> Result<()> {
        let now = Utc::now().timestamp();
        self.db.with_conn(|c| {
            c.execute(
                r#"
                UPDATE chapters
                SET chunks = ?1,
                    content_hash = CASE WHEN ?2 != '' THEN ?2 ELSE content_hash END,
                    updated_at = ?3
                WHERE book_id = ?4 AND chapter_key = ?5
                "#,
                params![chunks.max(1) as i64, content_hash, now, book_id, key],
            )?;
            Ok(())
        })
    }

    pub fn mark_refinement_status(
        &self,
        book_id: &str,
        key: &str,
        refinement_status: &str,
        backup_file: Option<&str>,
        error: Option<&str>,
    ) -> Result<()> {
        self.mark_refinement_status_with_model(
            book_id,
            key,
            refinement_status,
            backup_file,
            error,
            None,
        )
    }

    pub fn mark_refinement_status_with_model(
        &self,
        book_id: &str,
        key: &str,
        refinement_status: &str,
        backup_file: Option<&str>,
        error: Option<&str>,
        refinement_model: Option<&str>,
    ) -> Result<()> {
        let now = Utc::now().timestamp();
        let refined_at = if refinement_status == "refined" {
            Some(now)
        } else {
            None
        };
        let bkp = backup_file.unwrap_or("");
        let err = error.unwrap_or("");
        let r_model = refinement_model.unwrap_or("");
        self.db.with_conn(|c| {
            c.execute(
                r#"
                UPDATE chapters
                SET refinement_status = ?1,
                    refined_at = COALESCE(?2, refined_at),
                    unrefined_backup_file = CASE WHEN ?3 != '' THEN ?3 ELSE unrefined_backup_file END,
                    refinement_error = ?4,
                    refinement_model = CASE WHEN ?5 != '' THEN ?5 ELSE refinement_model END,
                    updated_at = ?6
                WHERE book_id = ?7 AND chapter_key = ?8
                "#,
                params![refinement_status, refined_at, bkp, err, r_model, now, book_id, key],
            )?;
            Ok(())
        })
    }

    /// Persist QA results on a chapter. When `qa_failed == true`, transitions `status` to `qa_failed`
    /// so resume/retranslate runs do NOT silently skip flagged chapters. A scan that still fails the
    /// chapter keeps an ignored QA failure ignored (its output is unchanged); a passing scan clears it.
    pub fn set_chapter_qa(
        &self,
        book_id: &str,
        key: &str,
        qa_failed: bool,
        issues: &[String],
    ) -> Result<()> {
        let now = Utc::now().timestamp();
        let issues_json = serde_json::to_string(issues).unwrap_or_else(|_| "[]".into());
        self.db.with_conn(|c| {
            c.execute(
                r#"
                UPDATE chapters
                SET qa_failed = ?1,
                    qa_issues_json = ?2,
                    status = CASE
                        WHEN ?1 = 1 AND status = 'completed' THEN 'qa_failed'
                        WHEN ?1 = 0 AND status = 'qa_failed' THEN 'completed'
                        ELSE status
                    END,
                    qa_ignored = CASE WHEN ?1 = 1 THEN qa_ignored ELSE 0 END,
                    updated_at = ?3
                WHERE book_id = ?4 AND chapter_key = ?5
                "#,
                params![
                    if qa_failed { 1i64 } else { 0i64 },
                    issues_json,
                    now,
                    book_id,
                    key
                ],
            )?;
            Ok(())
        })?;
        self.sync_book_counts(book_id)
    }

    /// "Ignore QA failure" (`ignored == true`) / "Unignore" (`false`) on the given chapters.
    /// Only chapters whose status is `qa_failed` change (ignore: not yet ignored; unignore: ignored);
    /// everything else in the selection is left alone. Status, QA flag, issues and previews are never
    /// touched, so unignoring gives back exactly the QA-failed state. Returns how many changed.
    pub fn set_qa_ignored(&self, book_id: &str, keys: &[String], ignored: bool) -> Result<usize> {
        let now = Utc::now().timestamp();
        let flag: i64 = if ignored { 1 } else { 0 };
        let changed = self.db.with_conn(|c| {
            let tx = c.unchecked_transaction()?;
            let mut count = 0usize;
            for k in keys {
                count += tx.execute(
                    r#"
                    UPDATE chapters
                    SET qa_ignored = ?1, updated_at = ?2
                    WHERE book_id = ?3 AND chapter_key = ?4
                      AND status = 'qa_failed' AND qa_ignored != ?1
                    "#,
                    params![flag, now, book_id, k],
                )?;
            }
            tx.commit()?;
            Ok(count)
        })?;
        if changed > 0 {
            self.sync_book_counts(book_id)?;
        }
        Ok(changed)
    }

    /// Reconcile missing on-disk HTML outputs: if a chapter is marked `completed` in SQLite
    /// but its output HTML file does not exist on disk, reset it back to `pending`.
    pub fn reconcile_missing_outputs(
        &self,
        book_id: &str,
        output_folder: &Path,
    ) -> Result<Vec<String>> {
        let (_, chapters) = self.list_chapters(book_id)?;
        let mut missing = Vec::new();
        for ch in chapters {
            // An ignored QA failure is done only while its output exists, like a completed chapter.
            if ch.is_done() {
                let p = if ch.output_file.is_empty() {
                    output_folder.join(format!("chapter_{:04}.html", ch.spine_index + 1))
                } else {
                    let candidate = Path::new(&ch.output_file);
                    if candidate.is_absolute() {
                        candidate.to_path_buf()
                    } else {
                        output_folder.join(candidate)
                    }
                };
                if !p.is_file() {
                    missing.push(ch.key);
                }
            }
        }
        if !missing.is_empty() {
            let _ = self.reset_chapters(book_id, &missing);
        }
        Ok(missing)
    }

    /// Mark selected chapters as Pending for retranslation (does NOT auto-start a run).
    pub fn reset_chapters(&self, book_id: &str, keys: &[String]) -> Result<usize> {
        let now = Utc::now().timestamp();
        let changed = self.db.with_conn(|c| {
            let tx = c.unchecked_transaction()?;
            let mut count = 0;
            if keys.is_empty() {
                count += tx.execute(
                    r#"
                    UPDATE chapters
                    SET status = 'pending', previous_status = 'pending',
                        model_name = '', key_identifier = '',
                        qa_failed = 0, qa_ignored = 0, qa_issues_json = '[]', qa_issue_previews_json = '[]',
                        content_hash = '',
                        refinement_status = '', refinement_model = '', refined_at = NULL,
                        refinement_error = '', unrefined_backup_file = '', updated_at = ?1
                    WHERE book_id = ?2
                    "#,
                    params![now, book_id],
                )?;
                let _ = tx.execute(
                    "DELETE FROM chapter_chunks WHERE book_id = ?1",
                    params![book_id],
                );
            } else {
                for k in keys {
                    count += tx.execute(
                        r#"
                        UPDATE chapters
                        SET status = 'pending', previous_status = 'pending',
                            model_name = '', key_identifier = '',
                            qa_failed = 0, qa_ignored = 0, qa_issues_json = '[]', qa_issue_previews_json = '[]',
                            content_hash = '',
                            refinement_status = '', refinement_model = '', refined_at = NULL,
                            refinement_error = '', unrefined_backup_file = '', updated_at = ?1
                        WHERE book_id = ?2 AND chapter_key = ?3
                        "#,
                        params![now, book_id, k],
                    )?;
                    let _ = tx.execute(
                        "DELETE FROM chapter_chunks WHERE book_id = ?1 AND chapter_key = ?2",
                        params![book_id, k],
                    );
                }
            }
            tx.commit()?;
            Ok(count)
        })?;
        self.sync_book_counts(book_id)?;
        Ok(changed)
    }

    /// Reset chapters in DB AND optionally remove their output HTML, `.sdlxliff` sidecars,
    /// and unrefined backup files on disk. Returns `(chapters_reset, files_deleted)`.
    pub fn reset_chapters_and_files_detailed(
        &self,
        book_id: &str,
        output_folder: &Path,
        keys: &[String],
        delete_files: bool,
    ) -> Result<(usize, usize)> {
        let mut files_deleted = 0usize;
        if delete_files {
            if let Ok((_, chapters)) = self.list_chapters(book_id) {
                // another row's own file (a game's `Map001.json` next to `scenario/Map001.json`)
                let own: std::collections::HashSet<String> =
                    chapters.iter().map(|c| c.output_file.clone()).collect();
                let mut seen_paths = std::collections::HashSet::new();
                let mut remove_if_exists = |p: std::path::PathBuf| {
                    if !seen_paths.insert(p.clone()) {
                        return;
                    }
                    if p.is_file() && std::fs::remove_file(&p).is_ok() {
                        files_deleted += 1;
                    }
                };
                for ch in chapters {
                    if !keys.is_empty() && !keys.iter().any(|k| k == &ch.key) {
                        continue;
                    }
                    let mut candidates: Vec<std::path::PathBuf> = Vec::new();
                    if !ch.output_file.is_empty() {
                        let raw = Path::new(&ch.output_file);
                        if raw.is_absolute() {
                            candidates.push(raw.to_path_buf());
                        } else {
                            candidates.push(output_folder.join(raw));
                        }
                        if let Some(fname) = raw.file_name().filter(|n| !own.contains(n.to_string_lossy().as_ref())) {
                            candidates.push(output_folder.join(fname));
                        }
                    }
                    let idx1 = ch.spine_index.max(0) + 1;
                    for fallback_name in [
                        format!("chapter_{idx1:04}.html"),
                        format!("response_chapter_{idx1:04}.html"),
                        format!("translated_chapter_{idx1:04}.html"),
                    ] {
                        let fb = output_folder.join(&fallback_name);
                        if ch.output_file.is_empty() || fb.is_file() {
                            candidates.push(fb);
                        }
                    }
                    for p in candidates {
                        let sdl = p.with_extension("sdlxliff");
                        remove_if_exists(p);
                        remove_if_exists(sdl);
                    }
                    if !ch.unrefined_backup_file.is_empty() {
                        let bp = Path::new(&ch.unrefined_backup_file);
                        if bp.is_absolute() {
                            remove_if_exists(bp.to_path_buf());
                        } else {
                            remove_if_exists(output_folder.join(bp));
                        }
                    }
                }
            }
        }
        let reset_count = self.reset_chapters(book_id, keys)?;
        Ok((reset_count, files_deleted))
    }

    /// Reset chapters in DB AND optionally remove their output HTML + `.sdlxliff` sidecars on disk.
    pub fn reset_chapters_and_files(
        &self,
        book_id: &str,
        output_folder: &Path,
        keys: &[String],
        delete_files: bool,
    ) -> Result<usize> {
        let (reset_count, _) =
            self.reset_chapters_and_files_detailed(book_id, output_folder, keys, delete_files)?;
        Ok(reset_count)
    }

    pub fn save_chunk(
        &self,
        book_id: &str,
        chapter_key: &str,
        chunk_index: usize,
        total_chunks: usize,
        result_html: &str,
    ) -> Result<()> {
        self.save_chunk_v2(
            book_id,
            chapter_key,
            chunk_index,
            total_chunks,
            result_html,
            "",
            "",
            "",
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn save_chunk_v2(
        &self,
        book_id: &str,
        chapter_key: &str,
        chunk_index: usize,
        total_chunks: usize,
        result_html: &str,
        budget_fingerprint: &str,
        model_name: &str,
        key_identifier: &str,
    ) -> Result<()> {
        let now = Utc::now().timestamp();
        self.db.with_conn(|c| {
            c.execute(
                r#"
                INSERT INTO chapter_chunks (
                    book_id, chapter_key, chunk_index, total_chunks, result_html, status,
                    budget_fingerprint, model_name, key_identifier, updated_at
                )
                VALUES (?1, ?2, ?3, ?4, ?5, 'completed', ?6, ?7, ?8, ?9)
                ON CONFLICT(book_id, chapter_key, chunk_index) DO UPDATE SET
                    total_chunks = excluded.total_chunks,
                    result_html = excluded.result_html,
                    status = 'completed',
                    budget_fingerprint = excluded.budget_fingerprint,
                    model_name = excluded.model_name,
                    key_identifier = excluded.key_identifier,
                    updated_at = excluded.updated_at
                "#,
                params![
                    book_id,
                    chapter_key,
                    chunk_index as i64,
                    total_chunks as i64,
                    result_html,
                    budget_fingerprint,
                    model_name,
                    key_identifier,
                    now
                ],
            )?;
            Ok(())
        })
    }

    /// One chunk's state with what it brought so far (`pending`, `in_progress`, `failed` or
    /// `completed`); `save_chunk_v2` is the completed-only form the book translator uses.
    #[allow(clippy::too_many_arguments)]
    pub fn set_chunk(
        &self,
        book_id: &str,
        chapter_key: &str,
        chunk_index: usize,
        total_chunks: usize,
        status: &str,
        result: &str,
        fingerprint: &str,
        model_name: &str,
    ) -> Result<()> {
        self.save_chunk_v2(book_id, chapter_key, chunk_index, total_chunks, result, fingerprint, model_name, "")?;
        if status == "completed" {
            return Ok(());
        }
        self.db.with_conn(|c| {
            c.execute(
                "UPDATE chapter_chunks SET status = ?1 WHERE book_id = ?2 AND chapter_key = ?3 AND chunk_index = ?4",
                params![status, book_id, chapter_key, chunk_index as i64],
            )?;
            Ok(())
        })
    }

    /// The chunk records of a chapter that is about to be translated in `fingerprints.len()` requests:
    /// a record of the same text stays, every other one becomes a new one with what `carry` has for it
    /// (completed when that is all of it, else pending).
    pub fn plan_chunks(
        &self,
        book_id: &str,
        chapter_key: &str,
        fingerprints: &[String],
        carry: impl Fn(usize) -> CarriedChunk,
    ) -> Result<()> {
        let total = fingerprints.len();
        let old = self.list_chapter_chunks(book_id, chapter_key)?;
        for (idx, print) in fingerprints.iter().enumerate() {
            let same = old
                .iter()
                .any(|c| c.chunk_index == idx && c.total_chunks == total && c.budget_fingerprint == *print);
            if !same {
                let kept = carry(idx);
                let status = if kept.complete { "completed" } else { "pending" };
                self.set_chunk(book_id, chapter_key, idx, total, status, &kept.result, print, &kept.model)?;
            }
        }
        self.db.with_conn(|c| {
            c.execute(
                "DELETE FROM chapter_chunks WHERE book_id = ?1 AND chapter_key = ?2 AND chunk_index >= ?3",
                params![book_id, chapter_key, total as i64],
            )?;
            Ok(())
        })
    }

    /// Send only this chunk of the chapter again: its result is dropped, the chapter is pending and
    /// keeps its other chunks. False when there is no such chunk.
    pub fn reset_chunk(&self, book_id: &str, chapter_key: &str, chunk_index: usize) -> Result<bool> {
        let now = Utc::now().timestamp();
        let changed = self.db.with_conn(|c| {
            Ok(c.execute(
                r#"
                UPDATE chapter_chunks
                SET status = 'pending', result_html = '', model_name = '', key_identifier = '',
                    qa_failed = 0, qa_issues_json = '[]', refinement_status = '', updated_at = ?1
                WHERE book_id = ?2 AND chapter_key = ?3 AND chunk_index = ?4
                "#,
                params![now, book_id, chapter_key, chunk_index as i64],
            )?)
        })?;
        if changed > 0 {
            self.mark_status(book_id, chapter_key, "pending", "")?;
        }
        Ok(changed > 0)
    }

    pub fn load_completed_chunks(
        &self,
        book_id: &str,
        chapter_key: &str,
        expected_total: usize,
    ) -> Result<BTreeMap<usize, String>> {
        self.load_completed_chunks_with_budget(book_id, chapter_key, expected_total, "")
    }

    pub fn load_completed_chunks_with_budget(
        &self,
        book_id: &str,
        chapter_key: &str,
        expected_total: usize,
        budget_fingerprint: &str,
    ) -> Result<BTreeMap<usize, String>> {
        self.db.with_conn(|c| {
            let mut stmt = c.prepare(
                r#"
                SELECT chunk_index, result_html, budget_fingerprint
                FROM chapter_chunks
                WHERE book_id = ?1 AND chapter_key = ?2 AND total_chunks = ?3 AND status = 'completed'
                  -- an unsplit chapter's only chunk is the whole translation: never reuse it (as PySide6)
                  AND total_chunks > 1
                  -- QA marks the chapter, not its chunks: a QA-failed chapter's chunks may hold the
                  -- truncated or broken text, so retranslating it must send every chunk again
                  AND NOT EXISTS (
                      SELECT 1 FROM chapters
                      WHERE chapters.book_id = ?1 AND chapters.chapter_key = ?2
                        AND (chapters.qa_failed != 0 OR chapters.status = 'qa_failed')
                  )
                "#,
            )?;
            let rows = stmt.query_map(params![book_id, chapter_key, expected_total as i64], |r| {
                let idx: i64 = r.get(0)?;
                let html: String = r.get(1)?;
                let fp: String = r.get(2)?;
                Ok((idx as usize, html, fp))
            })?;
            let mut map = BTreeMap::new();
            for r in rows {
                let (idx, html, fp) = r?;
                if !budget_fingerprint.is_empty() && !fp.is_empty() && fp != budget_fingerprint {
                    continue;
                }
                map.insert(idx, html);
            }
            Ok(map)
        })
    }

    pub fn list_chapter_chunks(
        &self,
        book_id: &str,
        chapter_key: &str,
    ) -> Result<Vec<ChunkRecord>> {
        self.db.with_conn(|c| {
            let mut stmt = c.prepare(
                r#"
                SELECT chunk_index, total_chunks, result_html, status, budget_fingerprint,
                       model_name, key_identifier, qa_failed, qa_issues_json, refinement_status,
                       source_html
                FROM chapter_chunks
                WHERE book_id = ?1 AND chapter_key = ?2
                ORDER BY chunk_index ASC
                "#,
            )?;
            let rows = stmt.query_map(params![book_id, chapter_key], |r| {
                let qa_flag: i64 = r.get(7)?;
                let issues_raw: String = r.get(8)?;
                Ok(ChunkRecord {
                    chunk_index: r.get::<_, i64>(0)?.max(0) as usize,
                    total_chunks: r.get::<_, i64>(1)?.max(1) as usize,
                    result_html: r.get(2)?,
                    status: r.get(3)?,
                    budget_fingerprint: r.get(4)?,
                    model_name: r.get(5)?,
                    key_identifier: r.get(6)?,
                    qa_failed: qa_flag != 0,
                    qa_issues: serde_json::from_str(&issues_raw).unwrap_or_default(),
                    refinement_status: r.get(9)?,
                    source_html: r.get(10)?,
                })
            })?;
            let mut out = Vec::new();
            for r in rows {
                out.push(r?);
            }
            Ok(out)
        })
    }

    /// Put a chapter row back exactly as `snapshot` had it (status, QA state and refinement state):
    /// PySide6's `_restore_interrupted_refinement_snapshot` after a stopped refinement.
    pub fn restore_refinement_snapshot(&self, snapshot: &ChapterProgress) -> Result<()> {
        let now = Utc::now().timestamp();
        let issues_json = serde_json::to_string(&snapshot.qa_issues)?;
        let previews_json = serde_json::to_string(&snapshot.qa_issue_previews)?;
        self.db.with_conn(|c| {
            c.execute(
                r#"
                UPDATE chapters
                SET status = ?1, qa_failed = ?2, qa_issues_json = ?3, qa_issue_previews_json = ?4,
                    qa_ignored = ?5, refinement_status = ?6, refined_at = ?7, refinement_error = ?8,
                    unrefined_backup_file = ?9, refinement_model = ?10, updated_at = ?11
                WHERE book_id = ?12 AND chapter_key = ?13
                "#,
                params![
                    snapshot.status,
                    if snapshot.qa_failed { 1i64 } else { 0i64 },
                    issues_json,
                    previews_json,
                    if snapshot.qa_ignored { 1i64 } else { 0i64 },
                    snapshot.refinement_status,
                    snapshot.refined_at,
                    snapshot.refinement_error,
                    snapshot.unrefined_backup_file,
                    snapshot.refinement_model,
                    now,
                    snapshot.book_id,
                    snapshot.key
                ],
            )?;
            Ok(())
        })?;
        self.sync_book_counts(&snapshot.book_id)
    }

    /// Store the source a chunk was translated from (PySide6 keeps it in the chunk ledger as
    /// `source`): Full + raw refinement sends it and the glossary is compressed against it.
    pub fn save_chunk_source(
        &self,
        book_id: &str,
        chapter_key: &str,
        chunk_index: usize,
        source: &str,
    ) -> Result<()> {
        self.db.with_conn(|c| {
            c.execute(
                "UPDATE chapter_chunks SET source_html = ?1 WHERE book_id = ?2 AND chapter_key = ?3 AND chunk_index = ?4",
                params![source, book_id, chapter_key, chunk_index as i64],
            )?;
            Ok(())
        })
    }

    pub fn mark_chunk_refined(
        &self,
        book_id: &str,
        chapter_key: &str,
        chunk_index: usize,
        refined_html: &str,
    ) -> Result<()> {
        let now = Utc::now().timestamp();
        self.db.with_conn(|c| {
            c.execute(
                r#"
                UPDATE chapter_chunks
                SET result_html = ?1, refinement_status = 'refined', qa_failed = 0, qa_issues_json = '[]', updated_at = ?2
                WHERE book_id = ?3 AND chapter_key = ?4 AND chunk_index = ?5
                "#,
                params![refined_html, now, book_id, chapter_key, chunk_index as i64],
            )?;
            Ok(())
        })
    }

    pub fn clear_chunks(&self, book_id: &str, chapter_key: &str) -> Result<()> {
        self.db.with_conn(|c| {
            c.execute(
                "DELETE FROM chapter_chunks WHERE book_id = ?1 AND chapter_key = ?2",
                params![book_id, chapter_key],
            )?;
            Ok(())
        })
    }

    pub fn sync_book_counts(&self, book_id: &str) -> Result<()> {
        let (summary, _) = self.list_chapters(book_id)?;
        let status = if summary.total > 0 && summary.completed == summary.total {
            "completed"
        } else if summary.completed > 0 || summary.in_progress > 0 || summary.qa_failed > 0 {
            "translating"
        } else {
            "not_started"
        };
        let now = Utc::now().timestamp();
        self.db.with_conn(|c| {
            c.execute(
                "UPDATE books SET total_chapters = ?1, completed_chapters = ?2, status = ?3, updated_at = ?4 WHERE id = ?5",
                params![summary.total as i64, summary.completed as i64, status, now, book_id],
            )?;
            Ok(())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunk_markers_roundtrip_and_replace() {
        let c0 = wrap_chunk_html("abcdef1234567890", 0, 2, "<p>One</p>");
        let c1 = wrap_chunk_html("abcdef1234567890", 1, 2, "<p>Two</p>");
        let combined = format!("{c0}\n{c1}");
        let parsed = extract_marked_chunks(&combined);
        assert_eq!(parsed.len(), 2);
        assert_eq!(parsed[0].2, "<p>One</p>");
        assert_eq!(parsed[1].2, "<p>Two</p>");

        let replaced =
            replace_marked_chunk(&combined, "abcdef1234567890", 1, "<p>Two Refined</p>").unwrap();
        let parsed2 = extract_marked_chunks(&replaced);
        assert_eq!(parsed2[0].2, "<p>One</p>");
        assert_eq!(parsed2[1].2, "<p>Two Refined</p>");
    }

    #[test]
    fn chunk_states_are_planned_reset_and_restored() {
        let db = Db::open_in_memory().unwrap();
        let store = ProgressStore::new(db.clone());
        let prints = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let states = || -> Vec<(String, String)> {
            let rows = store.list_chapter_chunks("b1", "Map001.json").unwrap();
            rows.into_iter().map(|c| (c.status, c.result_html)).collect()
        };
        let state = |s: &str, r: &str| (s.to_string(), r.to_string());
        let nothing = |_: usize| CarriedChunk::default();
        store.plan_chunks("b1", "Map001.json", &prints(&["a", "b", "c"]), nothing).unwrap();
        assert_eq!(states(), vec![state("pending", ""); 3]);
        store.set_chunk("b1", "Map001.json", 0, 3, "completed", "one", "a", "m").unwrap();
        store.set_chunk("b1", "Map001.json", 1, 3, "failed", "part", "b", "m").unwrap();
        store.set_chunk("b1", "Map001.json", 2, 3, "in_progress", "", "c", "m").unwrap();
        // the same plan keeps every record
        store.plan_chunks("b1", "Map001.json", &prints(&["a", "b", "c"]), nothing).unwrap();
        assert_eq!(states(), [state("completed", "one"), state("failed", "part"), state("in_progress", "")]);
        // a stopped run leaves nothing in progress
        store.restore_in_progress_to_previous("b1").unwrap();
        assert_eq!(states()[2], state("pending", ""));
        // one chunk again: the others stay
        assert!(store.reset_chunk("b1", "Map001.json", 0).unwrap());
        assert!(!store.reset_chunk("b1", "Map001.json", 9).unwrap());
        assert_eq!(states(), [state("pending", ""), state("failed", "part"), state("pending", "")]);
        // the text of the second one changed, and the file has one chunk less
        let carry = |idx: usize| CarriedChunk { complete: idx == 0, result: format!("kept {idx}"), model: "m".into() };
        store.plan_chunks("b1", "Map001.json", &prints(&["a", "x"]), carry).unwrap();
        assert_eq!(states(), [state("completed", "kept 0"), state("pending", "kept 1")]);
        store.plan_chunks("b1", "Map001.json", &prints(&["y"]), nothing).unwrap();
        assert_eq!(states(), [state("pending", "")]);
    }

    #[test]
    fn reset_chapters_deletes_html_sdlxliff_and_backup_files() {
        let tmp = tempfile::tempdir().unwrap();
        let db = Db::open_in_memory().unwrap();
        let now = Utc::now().timestamp();
        db.upsert_book(&crate::db::BookRecord {
            id: "b1".into(),
            title: "Book".into(),
            translated_title: None,
            author: String::new(),
            source_path: tmp.path().join("book.epub").to_string_lossy().into_owned(),
            output_folder: tmp.path().to_string_lossy().into_owned(),
            cover_href: None,
            accent: "#8b6df7".into(),
            total_chapters: 1,
            completed_chapters: 1,
            status: "completed".into(),
            created_at: now,
            updated_at: now,
        })
        .unwrap();

        let store = ProgressStore::new(db);
        let html_path = tmp.path().join("chapter_0001.html");
        let sdl_path = tmp.path().join("chapter_0001.sdlxliff");
        let backup_dir = tmp.path().join("unrefined_backup");
        std::fs::create_dir_all(&backup_dir).unwrap();
        let backup_path = backup_dir.join("chapter_0001.html");
        std::fs::write(&html_path, "<p>Done</p>").unwrap();
        std::fs::write(&sdl_path, "<xliff/>").unwrap();
        std::fs::write(&backup_path, "<p>Raw</p>").unwrap();

        store
            .upsert_chapter(&ChapterProgress {
                book_id: "b1".into(),
                key: "ch1.xhtml".into(),
                spine_index: 0,
                title: "Chapter 1".into(),
                subtitle: String::new(),
                source_href: "ch1.xhtml".into(),
                output_file: "chapter_0001.html".into(),
                status: "completed".into(),
                previous_status: "completed".into(),
                model: "gpt-4o".into(),
                key_identifier: String::new(),
                chunks: 1,
                qa_failed: false,
                qa_issues: vec![],
                qa_issue_previews: vec![],
                content_hash: "abc".into(),
                refinement_status: "refined".into(),
                refinement_model: "gpt-4o".into(),
                refined_at: Some(now),
                refinement_error: String::new(),
                unrefined_backup_file: "unrefined_backup/chapter_0001.html".into(),
                qa_ignored: false,
            })
            .unwrap();

        let (reset, deleted) = store
            .reset_chapters_and_files_detailed("b1", tmp.path(), &["ch1.xhtml".into()], true)
            .unwrap();
        assert_eq!(reset, 1);
        assert_eq!(deleted, 3);
        assert!(!html_path.exists());
        assert!(!sdl_path.exists());
        assert!(!backup_path.exists());
    }

    fn qa_store(dir: &Path) -> ProgressStore {
        let db = Db::open_in_memory().unwrap();
        let now = Utc::now().timestamp();
        db.upsert_book(&crate::db::BookRecord {
            id: "b1".into(),
            title: "Book".into(),
            translated_title: None,
            author: String::new(),
            source_path: dir.join("book.epub").to_string_lossy().into_owned(),
            output_folder: dir.to_string_lossy().into_owned(),
            cover_href: None,
            accent: "#8b6df7".into(),
            total_chapters: 3,
            completed_chapters: 0,
            status: "translating".into(),
            created_at: now,
            updated_at: now,
        })
        .unwrap();
        let store = ProgressStore::new(db);
        for (i, status) in ["completed", "completed", "completed"].iter().enumerate() {
            let out = format!("chapter_{:04}.html", i + 1);
            std::fs::write(dir.join(&out), "<p>Done</p>").unwrap();
            store
                .upsert_chapter(&ChapterProgress {
                    book_id: "b1".into(),
                    key: format!("{}", i + 1),
                    spine_index: i as i64,
                    title: format!("Chapter {}", i + 1),
                    subtitle: String::new(),
                    source_href: format!("ch{}.xhtml", i + 1),
                    output_file: out,
                    status: (*status).into(),
                    previous_status: String::new(),
                    model: "m".into(),
                    key_identifier: String::new(),
                    chunks: 1,
                    qa_failed: false,
                    qa_issues: vec![],
                    qa_issue_previews: vec![],
                    content_hash: String::new(),
                    refinement_status: String::new(),
                    refinement_model: String::new(),
                    refined_at: None,
                    refinement_error: String::new(),
                    unrefined_backup_file: String::new(),
                    qa_ignored: false,
                })
                .unwrap();
        }
        // Chapters 1 and 2 fail QA; chapter 3 stays completed.
        for k in ["1", "2"] {
            store
                .set_chapter_qa("b1", k, true, &["raw_foreign_text_3".to_string()])
                .unwrap();
        }
        store
    }

    fn chapter(store: &ProgressStore, key: &str) -> ChapterProgress {
        let (_, chapters) = store.list_chapters("b1").unwrap();
        chapters.into_iter().find(|c| c.key == key).unwrap()
    }

    fn keys(list: &[&str]) -> Vec<String> {
        list.iter().map(|k| k.to_string()).collect()
    }

    #[test]
    fn chunk_cache_skips_qa_failed_chapters_and_unsplit_chapters() {
        let tmp = tempfile::tempdir().unwrap();
        let store = qa_store(tmp.path());
        // chapter 1 failed QA, chapter 3 is clean; both have a finished 2-chunk plan
        for k in ["1", "3"] {
            store.save_chunk_v2("b1", k, 0, 2, "<p>A</p>", "fp", "m", "").unwrap();
            store.save_chunk_v2("b1", k, 1, 2, "<p>B</p>", "fp", "m", "").unwrap();
        }
        // a QA-failed chapter is translated again from scratch: its chunks may be the bad text
        assert!(store.load_completed_chunks_with_budget("b1", "1", 2, "fp").unwrap().is_empty());
        // a clean split chapter still resumes from its finished chunks
        assert_eq!(store.load_completed_chunks_with_budget("b1", "3", 2, "fp").unwrap().len(), 2);
        // an unsplit chapter's single chunk is never reused
        store.save_chunk_v2("b1", "3", 0, 1, "<p>Whole</p>", "fp", "m", "").unwrap();
        assert!(store.load_completed_chunks_with_budget("b1", "3", 1, "fp").unwrap().is_empty());
    }

    #[test]
    fn ignore_touches_only_qa_failed_chapters_and_unignore_restores_qa_failed() {
        let tmp = tempfile::tempdir().unwrap();
        let store = qa_store(tmp.path());
        // A selection with a QA-failed chapter and a completed one: only the failed one changes.
        assert_eq!(store.set_qa_ignored("b1", &keys(&["1", "3"]), true).unwrap(), 1);
        // Ignoring it again changes nothing.
        assert_eq!(store.set_qa_ignored("b1", &keys(&["1"]), true).unwrap(), 0);
        let one = chapter(&store, "1");
        assert!(one.qa_ignored && one.is_qa_ignored() && one.is_done() && !one.needs_qa_retry());
        assert_eq!(one.status, "qa_failed");
        assert!(one.qa_failed);
        assert_eq!(one.qa_issues, vec!["raw_foreign_text_3".to_string()]);
        assert!(!chapter(&store, "3").qa_ignored);

        // Unignore only touches ignored chapters (2 is QA failed but not ignored).
        assert_eq!(store.set_qa_ignored("b1", &keys(&["1", "2", "3"]), false).unwrap(), 1);
        let one = chapter(&store, "1");
        assert!(!one.qa_ignored && one.needs_qa_retry());
        assert_eq!(one.status, "qa_failed");
        assert_eq!(one.qa_issues, vec!["raw_foreign_text_3".to_string()]);
    }

    #[test]
    fn ignored_qa_failure_counts_as_completed() {
        let tmp = tempfile::tempdir().unwrap();
        let store = qa_store(tmp.path());
        store.set_qa_ignored("b1", &keys(&["1"]), true).unwrap();
        let (summary, _) = store.list_chapters("b1").unwrap();
        assert_eq!(summary.total, 3);
        assert_eq!(summary.completed, 2);
        assert_eq!(summary.qa_ignored, 1);
        assert_eq!(summary.qa_failed, 1);
        assert_eq!(summary.pending, 0);
        assert_eq!(store.db.book_failed_count("b1"), 1);
    }

    #[test]
    fn qa_scan_keeps_ignore_while_failing_and_clears_it_when_resolved() {
        let tmp = tempfile::tempdir().unwrap();
        let store = qa_store(tmp.path());
        store.set_qa_ignored("b1", &keys(&["1"]), true).unwrap();
        // A new scan that still fails the unchanged chapter keeps it ignored.
        store
            .set_chapter_qa("b1", "1", true, &["raw_foreign_text_3".to_string()])
            .unwrap();
        assert!(chapter(&store, "1").is_qa_ignored());
        // A scan that passes makes it completed and drops the ignore.
        store.set_chapter_qa("b1", "1", false, &[]).unwrap();
        let one = chapter(&store, "1");
        assert_eq!(one.status, "completed");
        assert!(!one.qa_ignored);
        // Failing again later is a plain (not ignored) QA failure.
        store
            .set_chapter_qa("b1", "1", true, &["raw_foreign_text_3".to_string()])
            .unwrap();
        assert!(chapter(&store, "1").needs_qa_retry());
    }

    #[test]
    fn retranslation_clears_ignore_and_interrupted_runs_keep_it() {
        let tmp = tempfile::tempdir().unwrap();
        let store = qa_store(tmp.path());
        store.set_qa_ignored("b1", &keys(&["1", "2"]), true).unwrap();
        // Started then stopped: the ignored QA failure comes back as it was.
        store.mark_status("b1", "1", "in_progress", "m").unwrap();
        store.restore_in_progress_to_previous("b1").unwrap();
        assert!(chapter(&store, "1").is_qa_ignored());
        // A new translation result ends the ignore.
        store.mark_status("b1", "1", "qa_failed", "m").unwrap();
        assert!(!chapter(&store, "1").qa_ignored);
        // Retranslate Selected (reset) ends it too.
        store.reset_chapters("b1", &keys(&["2"])).unwrap();
        let two = chapter(&store, "2");
        assert_eq!(two.status, "pending");
        assert!(!two.qa_ignored);
    }

    /// PySide6's copied entries: an image-only copy (`completed` + `COPIED`), an empty page
    /// (`completed_empty`, no model) and the older `completed_image_only` count and show as Completed,
    /// are done for resume, and go back to Pending on Retranslate.
    #[test]
    fn copied_statuses_count_and_show_as_completed() {
        let tmp = tempfile::tempdir().unwrap();
        let store = qa_store(tmp.path());
        store.set_chapter_qa("b1", "1", false, &[]).unwrap();
        store.set_chapter_qa("b1", "2", false, &[]).unwrap();
        store.mark_status("b1", "1", "in_progress", "model-x").unwrap();
        store.mark_copied("b1", "1", "completed", COPIED_MODEL).unwrap();
        store.mark_status("b1", "2", "in_progress", "model-x").unwrap();
        store.mark_copied("b1", "2", "completed_empty", "").unwrap();
        store.mark_copied("b1", "3", "completed_image_only", "").unwrap();

        let (summary, _) = store.list_chapters("b1").unwrap();
        assert_eq!((summary.total, summary.completed, summary.pending), (3, 3, 0));
        let one = chapter(&store, "1");
        assert!(one.is_done() && one.is_copied());
        assert_eq!((one.display_status(), one.display_model()), ("completed", "COPIED"));
        let two = chapter(&store, "2");
        assert_eq!(two.status, "completed_empty");
        assert!(two.is_done() && two.is_copied());
        // the in-progress model is not kept: PySide6 records no model for an empty page
        assert_eq!((two.display_status(), two.display_model()), ("completed", ""));
        let three = chapter(&store, "3");
        assert!(three.is_done() && three.is_copied());
        assert_eq!((three.display_status(), three.display_model()), ("completed", "COPIED"));

        // what the runner queues on resume: none of them
        let (_, chapters) = store.list_chapters("b1").unwrap();
        assert!(chapters.iter().all(|c| c.is_done()));
        // an interrupted retry of a copied page comes back as it was
        store.mark_status("b1", "2", "in_progress", "model-x").unwrap();
        store.restore_in_progress_to_previous("b1").unwrap();
        assert_eq!(chapter(&store, "2").status, "completed_empty");

        // Retranslate Selected: Pending, no model
        store.reset_chapters("b1", &keys(&["1", "2"])).unwrap();
        for k in ["1", "2"] {
            let c = chapter(&store, k);
            assert_eq!((c.status.as_str(), c.display_model()), ("pending", ""));
            assert!(!c.is_copied());
        }
        // a copied page whose output went missing is translated again
        std::fs::remove_file(tmp.path().join("chapter_0003.html")).unwrap();
        assert_eq!(store.reconcile_missing_outputs("b1", tmp.path()).unwrap(), keys(&["3"]));
    }

    #[test]
    fn ignored_chapter_is_done_only_while_its_output_exists() {
        let tmp = tempfile::tempdir().unwrap();
        let store = qa_store(tmp.path());
        store.set_qa_ignored("b1", &keys(&["1"]), true).unwrap();
        let (_, chapters) = store.list_chapters("b1").unwrap();
        // What the translation runner queues: chapters that are not done.
        let queued: Vec<String> = chapters.iter().filter(|c| !c.is_done()).map(|c| c.key.clone()).collect();
        assert_eq!(queued, keys(&["2"]));
        std::fs::remove_file(tmp.path().join("chapter_0001.html")).unwrap();
        let missing = store.reconcile_missing_outputs("b1", tmp.path()).unwrap();
        assert_eq!(missing, keys(&["1"]));
        let one = chapter(&store, "1");
        assert_eq!(one.status, "pending");
        assert!(!one.qa_ignored);
    }
}
