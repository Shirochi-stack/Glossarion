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
                       unrefined_backup_file, refinement_model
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
        };
        for ch in &chapters {
            if ch.qa_failed || ch.status == "qa_failed" {
                summary.qa_failed += 1;
            }
            if ch.refinement_status == "refined" {
                summary.refined += 1;
            }
            match ch.status.as_str() {
                "completed" => summary.completed += 1,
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
                c.execute(
                    r#"
                    UPDATE chapters
                    SET status = ?1,
                        previous_status = CASE WHEN ?1 IN ('completed', 'failed', 'pending', 'qa_failed') THEN ?1 ELSE previous_status END,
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
    /// so resume/retranslate runs do NOT silently skip flagged chapters.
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
            if ch.status == "completed" {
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
                        qa_failed = 0, qa_issues_json = '[]', qa_issue_previews_json = '[]',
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
                            qa_failed = 0, qa_issues_json = '[]', qa_issue_previews_json = '[]',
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
                        if let Some(fname) = raw.file_name() {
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
                       model_name, key_identifier, qa_failed, qa_issues_json, refinement_status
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
                })
            })?;
            let mut out = Vec::new();
            for r in rows {
                out.push(r?);
            }
            Ok(out)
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
}
