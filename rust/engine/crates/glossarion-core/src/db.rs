use anyhow::Result;
use rusqlite::{params, Connection};
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::sync::{Arc, Mutex};

/// Thread-safe SQLite (WAL mode) handle shared across engine services.
#[derive(Clone)]
pub struct Db {
    conn: Arc<Mutex<Connection>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BookRecord {
    pub id: String,
    pub title: String,
    pub translated_title: Option<String>,
    pub author: String,
    pub source_path: String,
    pub output_folder: String,
    pub cover_href: Option<String>,
    pub accent: String,
    pub total_chapters: i64,
    pub completed_chapters: i64,
    pub status: String,
    pub created_at: i64,
    pub updated_at: i64,
}

/// One output language of a video is a book of its own (its batches), `<video's book id>::<language tag>`. The library
/// lists only the video.
pub const LANGUAGE_BOOK_MARK: &str = "::";

/// `(the video's book id, the language's tag)` when `book_id` is one output language of a video.
pub fn language_book_parts(book_id: &str) -> Option<(&str, &str)> {
    book_id.split_once(LANGUAGE_BOOK_MARK)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JobLogEntry {
    pub id: i64,
    pub seq: u64,
    pub job_id: String,
    pub book_id: String,
    pub stage: String,
    pub level: String,
    pub category: String,
    pub text: String,
    #[serde(default)]
    pub detail_json: String,
    pub ts: f64,
}

#[derive(Debug, Clone, Default)]
pub struct LogQuery {
    pub job_id: Option<String>,
    pub book_id: Option<String>,
    pub stage: Option<String>,
    pub level: Option<String>,
    pub search: Option<String>,
    pub before_id: Option<i64>,
    pub after_id: Option<i64>,
    pub limit: Option<usize>,
}

fn ensure_column(conn: &Connection, table: &str, column: &str, col_def: &str) -> Result<()> {
    let pragma = format!("PRAGMA table_info({table})");
    let mut stmt = conn.prepare(&pragma)?;
    let existing: Vec<String> = stmt
        .query_map([], |r| r.get::<_, String>(1))?
        .filter_map(|r| r.ok())
        .collect();
    if !existing.iter().any(|c| c.eq_ignore_ascii_case(column)) {
        let sql = format!("ALTER TABLE {table} ADD COLUMN {column} {col_def}");
        conn.execute(&sql, [])?;
    }
    Ok(())
}

impl Db {
    pub fn open(path: &Path) -> Result<Self> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let conn = Connection::open(path)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600));
        }
        conn.pragma_update(None, "journal_mode", "WAL")?;
        conn.pragma_update(None, "synchronous", "NORMAL")?;
        conn.pragma_update(None, "temp_store", "MEMORY")?;
        conn.pragma_update(None, "cache_size", -16000i64)?;
        conn.pragma_update(None, "foreign_keys", "ON")?;
        conn.busy_timeout(std::time::Duration::from_secs(5))?;
        let db = Self {
            conn: Arc::new(Mutex::new(conn)),
        };
        db.migrate()?;
        let _ = db.reset_stale_in_progress();
        Ok(db)
    }

    /// Recover chapters left stuck in `in_progress` after an unexpected crash or power loss,
    /// restoring their exact `previous_status` (e.g. `qa_failed`, `completed`, or `pending`).
    pub fn reset_stale_in_progress(&self) -> Result<usize> {
        self.with_conn(|c| {
            let n = c.execute(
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
                    END
                WHERE status = 'in_progress' OR refinement_status = 'in_progress'
                "#,
                [],
            )?;
            let _ = c.execute("UPDATE chapter_chunks SET status = 'pending' WHERE status = 'in_progress'", []);
            let _ = c.execute(
                "UPDATE glossary_refinement_progress SET status = 'not_refined' WHERE status = 'in_progress'",
                [],
            );
            Ok(n)
        })
    }

    pub fn open_in_memory() -> Result<Self> {
        let conn = Connection::open_in_memory()?;
        conn.pragma_update(None, "foreign_keys", "ON")?;
        let db = Self {
            conn: Arc::new(Mutex::new(conn)),
        };
        db.migrate()?;
        let _ = db.reset_stale_in_progress();
        Ok(db)
    }

    pub fn with_conn<F, T>(&self, f: F) -> Result<T>
    where
        F: FnOnce(&Connection) -> Result<T>,
    {
        let guard = self
            .conn
            .lock()
            .map_err(|_| anyhow::anyhow!("SQLite mutex poisoned"))?;
        f(&guard)
    }

    fn migrate(&self) -> Result<()> {
        self.with_conn(|c| {
            c.execute_batch(
                r#"
                CREATE TABLE IF NOT EXISTS settings (
                    key TEXT PRIMARY KEY,
                    value_json TEXT NOT NULL,
                    updated_at INTEGER NOT NULL
                );

                CREATE TABLE IF NOT EXISTS books (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    translated_title TEXT,
                    author TEXT NOT NULL DEFAULT '',
                    source_path TEXT NOT NULL,
                    output_folder TEXT NOT NULL,
                    cover_href TEXT,
                    accent TEXT NOT NULL DEFAULT '#8b6df7',
                    total_chapters INTEGER NOT NULL DEFAULT 0,
                    completed_chapters INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'not_started',
                    created_at INTEGER NOT NULL,
                    updated_at INTEGER NOT NULL
                );

                CREATE TABLE IF NOT EXISTS chapters (
                    book_id TEXT NOT NULL,
                    chapter_key TEXT NOT NULL,
                    spine_index INTEGER NOT NULL DEFAULT 0,
                    title TEXT NOT NULL,
                    subtitle TEXT NOT NULL DEFAULT '',
                    source_href TEXT NOT NULL DEFAULT '',
                    output_file TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'pending',
                    previous_status TEXT NOT NULL DEFAULT '',
                    model_name TEXT NOT NULL DEFAULT '',
                    key_identifier TEXT NOT NULL DEFAULT '',
                    chunks INTEGER NOT NULL DEFAULT 1,
                    qa_failed INTEGER NOT NULL DEFAULT 0,
                    qa_issues_json TEXT NOT NULL DEFAULT '[]',
                    qa_issue_previews_json TEXT NOT NULL DEFAULT '[]',
                    qa_ignored INTEGER NOT NULL DEFAULT 0,
                    content_hash TEXT NOT NULL DEFAULT '',
                    refinement_status TEXT NOT NULL DEFAULT '',
                    refined_at INTEGER,
                    refinement_error TEXT NOT NULL DEFAULT '',
                    unrefined_backup_file TEXT NOT NULL DEFAULT '',
                    updated_at INTEGER NOT NULL,
                    PRIMARY KEY (book_id, chapter_key),
                    FOREIGN KEY (book_id) REFERENCES books(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_chapters_book_spine
                    ON chapters(book_id, spine_index);

                CREATE TABLE IF NOT EXISTS glossary_terms (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    book_id TEXT NOT NULL DEFAULT '',
                    source TEXT NOT NULL,
                    translation TEXT NOT NULL,
                    category TEXT NOT NULL DEFAULT 'Character',
                    gender TEXT NOT NULL DEFAULT '',
                    aliases_json TEXT NOT NULL DEFAULT '[]',
                    note TEXT NOT NULL DEFAULT '',
                    auto_inject INTEGER NOT NULL DEFAULT 1,
                    occurrences INTEGER NOT NULL DEFAULT 1,
                    first_chapter TEXT NOT NULL DEFAULT '',
                    updated_at INTEGER NOT NULL,
                    extra_json TEXT NOT NULL DEFAULT '{}'
                );

                CREATE INDEX IF NOT EXISTS idx_glossary_book
                    ON glossary_terms(book_id);

                CREATE TABLE IF NOT EXISTS glossary_progress (
                    book_id TEXT NOT NULL,
                    chapter_key TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    model_name TEXT NOT NULL DEFAULT '',
                    key_identifier TEXT NOT NULL DEFAULT '',
                    extracted_count INTEGER NOT NULL DEFAULT 0,
                    qa_issues_json TEXT NOT NULL DEFAULT '[]',
                    updated_at INTEGER NOT NULL,
                    PRIMARY KEY (book_id, chapter_key)
                );

                CREATE TABLE IF NOT EXISTS glossary_refinement_progress (
                    book_id TEXT NOT NULL,
                    type_key TEXT NOT NULL,
                    entry_type TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'not_refined',
                    input_identity_hash TEXT NOT NULL DEFAULT '',
                    output_identity_hash TEXT NOT NULL DEFAULT '',
                    model_name TEXT NOT NULL DEFAULT '',
                    entry_count_before INTEGER NOT NULL DEFAULT 0,
                    entry_count_after INTEGER NOT NULL DEFAULT 0,
                    completed_chunks INTEGER NOT NULL DEFAULT 0,
                    total_chunks INTEGER NOT NULL DEFAULT 0,
                    error TEXT NOT NULL DEFAULT '',
                    updated_at INTEGER NOT NULL,
                    PRIMARY KEY (book_id, type_key)
                );

                CREATE TABLE IF NOT EXISTS glossary_refinement_chunks (
                    book_id TEXT NOT NULL,
                    chunk_hash TEXT NOT NULL,
                    type_keys_json TEXT NOT NULL DEFAULT '[]',
                    label TEXT NOT NULL DEFAULT '',
                    model_name TEXT NOT NULL DEFAULT '',
                    refined_terms_json TEXT NOT NULL DEFAULT '[]',
                    updated_at INTEGER NOT NULL,
                    PRIMARY KEY (book_id, chunk_hash)
                );

                CREATE TABLE IF NOT EXISTS key_pools (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    pool_id TEXT NOT NULL,
                    name TEXT NOT NULL,
                    api_key TEXT NOT NULL,
                    model TEXT NOT NULL DEFAULT '',
                    custom_endpoint TEXT NOT NULL DEFAULT '',
                    enabled INTEGER NOT NULL DEFAULT 1,
                    cooldown_until INTEGER NOT NULL DEFAULT 0
                );

                CREATE INDEX IF NOT EXISTS idx_key_pools_pool
                    ON key_pools(pool_id);

                CREATE TABLE IF NOT EXISTS chapter_chunks (
                    book_id TEXT NOT NULL,
                    chapter_key TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    total_chunks INTEGER NOT NULL,
                    result_html TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'pending',
                    budget_fingerprint TEXT NOT NULL DEFAULT '',
                    model_name TEXT NOT NULL DEFAULT '',
                    key_identifier TEXT NOT NULL DEFAULT '',
                    qa_failed INTEGER NOT NULL DEFAULT 0,
                    qa_issues_json TEXT NOT NULL DEFAULT '[]',
                    refinement_status TEXT NOT NULL DEFAULT '',
                    updated_at INTEGER NOT NULL,
                    PRIMARY KEY (book_id, chapter_key, chunk_index)
                );

                CREATE TABLE IF NOT EXISTS book_context (
                    book_id TEXT PRIMARY KEY,
                    rolling_summary TEXT NOT NULL DEFAULT '',
                    history_json TEXT NOT NULL DEFAULT '[]',
                    updated_at INTEGER NOT NULL
                );

                CREATE TABLE IF NOT EXISTS job_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    seq INTEGER NOT NULL,
                    job_id TEXT NOT NULL,
                    book_id TEXT NOT NULL DEFAULT '',
                    stage TEXT NOT NULL DEFAULT 'general',
                    level TEXT NOT NULL DEFAULT 'info',
                    category TEXT NOT NULL DEFAULT '',
                    text TEXT NOT NULL,
                    detail_json TEXT NOT NULL DEFAULT '',
                    ts REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS book_source_fingerprints (
                    book_id TEXT PRIMARY KEY,
                    algorithm TEXT NOT NULL,
                    sha256 TEXT NOT NULL,
                    size INTEGER NOT NULL,
                    updated_at INTEGER NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_job_logs_job
                    ON job_logs(job_id, id);
                CREATE INDEX IF NOT EXISTS idx_job_logs_book
                    ON job_logs(book_id, id);
                CREATE INDEX IF NOT EXISTS idx_job_logs_seq
                    ON job_logs(seq);
                "#,
            )?;

            // Forward-migrate existing databases safely.
            ensure_column(c, "chapters", "previous_status", "TEXT NOT NULL DEFAULT ''")?;
            ensure_column(c, "chapters", "key_identifier", "TEXT NOT NULL DEFAULT ''")?;
            ensure_column(
                c,
                "chapters",
                "qa_issue_previews_json",
                "TEXT NOT NULL DEFAULT '[]'",
            )?;
            ensure_column(c, "chapters", "content_hash", "TEXT NOT NULL DEFAULT ''")?;
            // "Ignore QA failure": a qa_failed chapter the user accepted (treated as completed).
            ensure_column(c, "chapters", "qa_ignored", "INTEGER NOT NULL DEFAULT 0")?;
            ensure_column(c, "chapters", "refinement_model", "TEXT NOT NULL DEFAULT ''")?;
            ensure_column(
                c,
                "chapters",
                "refinement_status",
                "TEXT NOT NULL DEFAULT ''",
            )?;
            ensure_column(c, "chapters", "refined_at", "INTEGER")?;
            ensure_column(
                c,
                "chapters",
                "refinement_error",
                "TEXT NOT NULL DEFAULT ''",
            )?;
            ensure_column(
                c,
                "chapters",
                "unrefined_backup_file",
                "TEXT NOT NULL DEFAULT ''",
            )?;

            ensure_column(
                c,
                "chapter_chunks",
                "budget_fingerprint",
                "TEXT NOT NULL DEFAULT ''",
            )?;
            ensure_column(
                c,
                "chapter_chunks",
                "model_name",
                "TEXT NOT NULL DEFAULT ''",
            )?;
            ensure_column(
                c,
                "chapter_chunks",
                "key_identifier",
                "TEXT NOT NULL DEFAULT ''",
            )?;
            ensure_column(
                c,
                "chapter_chunks",
                "qa_failed",
                "INTEGER NOT NULL DEFAULT 0",
            )?;
            ensure_column(
                c,
                "chapter_chunks",
                "qa_issues_json",
                "TEXT NOT NULL DEFAULT '[]'",
            )?;
            ensure_column(
                c,
                "chapter_chunks",
                "refinement_status",
                "TEXT NOT NULL DEFAULT ''",
            )?;
            ensure_column(
                c,
                "chapter_chunks",
                "source_html",
                "TEXT NOT NULL DEFAULT ''",
            )?;

            ensure_column(
                c,
                "glossary_terms",
                "occurrences",
                "INTEGER NOT NULL DEFAULT 1",
            )?;
            ensure_column(
                c,
                "glossary_terms",
                "first_chapter",
                "TEXT NOT NULL DEFAULT ''",
            )?;
            // The custom column values (`custom_glossary_fields` other than description).
            ensure_column(
                c,
                "glossary_terms",
                "extra_json",
                "TEXT NOT NULL DEFAULT '{}'",
            )?;

            // settings that no longer exist (the Glossary Name Check's old NER toggle): dropped once
            for key in crate::legacy_settings::RETIRED_KEYS {
                c.execute("DELETE FROM settings WHERE key = ?1", rusqlite::params![key])?;
            }
            // Review first became the Glossary Name Check's default: a saved "auto" moves to
            // "review" once, recorded in glossary_name_check_migrations (a later Auto-fix is kept)
            {
                use crate::legacy_settings::NAME_CHECK_MIGRATIONS;
                let mut saved = serde_json::Map::new();
                for key in ["glossary_name_check_mode", NAME_CHECK_MIGRATIONS] {
                    let raw: Option<String> = c
                        .query_row("SELECT value_json FROM settings WHERE key = ?1", params![key], |r| r.get(0))
                        .ok();
                    if let Some(v) = raw.and_then(|r| serde_json::from_str::<serde_json::Value>(&r).ok()) {
                        saved.insert(key.to_string(), v);
                    }
                }
                if crate::legacy_settings::migrate_name_check_mode(&mut saved) {
                    let now = chrono::Utc::now().timestamp();
                    for (key, value) in &saved {
                        c.execute(
                            "INSERT INTO settings (key, value_json, updated_at) VALUES (?1, ?2, ?3)
                             ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json, updated_at = excluded.updated_at",
                            params![key, value.to_string(), now],
                        )?;
                    }
                }
            }

            Ok(())
        })
    }

    pub fn upsert_book(&self, book: &BookRecord) -> Result<()> {
        self.with_conn(|c| {
            c.execute(
                r#"
                INSERT INTO books (
                    id, title, translated_title, author, source_path, output_folder,
                    cover_href, accent, total_chapters, completed_chapters, status,
                    created_at, updated_at
                ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13)
                ON CONFLICT(id) DO UPDATE SET
                    title = excluded.title,
                    translated_title = COALESCE(excluded.translated_title, books.translated_title),
                    author = excluded.author,
                    source_path = excluded.source_path,
                    output_folder = excluded.output_folder,
                    cover_href = COALESCE(excluded.cover_href, books.cover_href),
                    total_chapters = excluded.total_chapters,
                    completed_chapters = excluded.completed_chapters,
                    status = excluded.status,
                    updated_at = excluded.updated_at
                "#,
                params![
                    book.id,
                    book.title,
                    book.translated_title,
                    book.author,
                    book.source_path,
                    book.output_folder,
                    book.cover_href,
                    book.accent,
                    book.total_chapters,
                    book.completed_chapters,
                    book.status,
                    book.created_at,
                    book.updated_at,
                ],
            )?;
            Ok(())
        })
    }

    pub fn list_books(&self) -> Result<Vec<BookRecord>> {
        self.with_conn(|c| {
            let mut stmt = c.prepare(
                r#"
                SELECT id, title, translated_title, author, source_path, output_folder,
                       cover_href, accent, total_chapters, completed_chapters, status,
                       created_at, updated_at
                FROM books
                WHERE instr(id, '::') = 0
                ORDER BY updated_at DESC
                "#,
            )?;
            let rows = stmt.query_map([], |r| {
                Ok(BookRecord {
                    id: r.get(0)?,
                    title: r.get(1)?,
                    translated_title: r.get(2)?,
                    author: r.get(3)?,
                    source_path: r.get(4)?,
                    output_folder: r.get(5)?,
                    cover_href: r.get(6)?,
                    accent: r.get(7)?,
                    total_chapters: r.get(8)?,
                    completed_chapters: r.get(9)?,
                    status: r.get(10)?,
                    created_at: r.get(11)?,
                    updated_at: r.get(12)?,
                })
            })?;
            let mut out = Vec::new();
            for item in rows {
                out.push(item?);
            }
            Ok(out)
        })
    }

    pub fn book_failed_count(&self, book_id: &str) -> i64 {
        self.with_conn(|c| {
            let mut stmt = c.prepare(
                "SELECT COUNT(*) FROM chapters WHERE book_id = ?1 AND (status IN ('failed', 'error', 'qa_failed') OR qa_failed != 0) AND NOT (status = 'qa_failed' AND qa_ignored != 0)",
            )?;
            let count: i64 = stmt.query_row(params![book_id], |r| r.get(0))?;
            Ok(count)
        })
        .unwrap_or(0)
    }

    pub fn set_book_translated_title(&self, book_id: &str, translated_title: &str) -> Result<()> {
        let now = chrono::Utc::now().timestamp();
        self.with_conn(|c| {
            c.execute(
                "UPDATE books SET translated_title = ?2, updated_at = ?3 WHERE id = ?1",
                params![book_id, translated_title, now],
            )?;
            Ok(())
        })
    }

    pub fn get_book(&self, id: &str) -> Result<Option<BookRecord>> {
        self.with_conn(|c| {
            let mut stmt = c.prepare(
                r#"
                SELECT id, title, translated_title, author, source_path, output_folder,
                       cover_href, accent, total_chapters, completed_chapters, status,
                       created_at, updated_at
                FROM books WHERE id = ?1 OR source_path = ?1 OR output_folder = ?1
                LIMIT 1
                "#,
            )?;
            let mut rows = stmt.query_map(params![id], |r| {
                Ok(BookRecord {
                    id: r.get(0)?,
                    title: r.get(1)?,
                    translated_title: r.get(2)?,
                    author: r.get(3)?,
                    source_path: r.get(4)?,
                    output_folder: r.get(5)?,
                    cover_href: r.get(6)?,
                    accent: r.get(7)?,
                    total_chapters: r.get(8)?,
                    completed_chapters: r.get(9)?,
                    status: r.get(10)?,
                    created_at: r.get(11)?,
                    updated_at: r.get(12)?,
                })
            })?;
            Ok(rows.next().transpose()?)
        })
    }

    /// The language books of a video.
    pub fn language_books(&self, id: &str) -> Result<Vec<String>> {
        self.with_conn(|c| {
            let mut stmt = c.prepare("SELECT id FROM books WHERE substr(id, 1, length(?1) + 2) = ?1 || '::'")?;
            let ids = stmt.query_map(params![id], |r| r.get(0))?.collect::<rusqlite::Result<Vec<String>>>()?;
            Ok(ids)
        })
    }

    pub fn delete_book(&self, id: &str) -> Result<bool> {
        for language in self.language_books(id)? {
            self.delete_book(&language)?;
        }
        self.with_conn(|c| {
            let n = c.execute("DELETE FROM books WHERE id = ?1", params![id])?;
            let _ = c.execute("DELETE FROM chapters WHERE book_id = ?1", params![id]);
            let _ = c.execute("DELETE FROM chapter_chunks WHERE book_id = ?1", params![id]);
            let _ = c.execute("DELETE FROM book_context WHERE book_id = ?1", params![id]);
            let _ = c.execute("DELETE FROM glossary_terms WHERE book_id = ?1", params![id]);
            let _ = c.execute(
                "DELETE FROM glossary_progress WHERE book_id = ?1",
                params![id],
            );
            let _ = c.execute(
                "DELETE FROM glossary_refinement_progress WHERE book_id = ?1",
                params![id],
            );
            let _ = c.execute(
                "DELETE FROM book_source_fingerprints WHERE book_id = ?1",
                params![id],
            );
            Ok(n > 0)
        })
    }

    /// A chapter row's place in a (new) source spine; every other column stays.
    pub fn move_chapter_row(
        &self,
        book_id: &str,
        chapter_key: &str,
        spine_index: i64,
        subtitle: &str,
        source_href: &str,
    ) -> Result<()> {
        let now = chrono::Utc::now().timestamp();
        self.with_conn(|c| {
            c.execute(
                "UPDATE chapters SET spine_index = ?3, subtitle = ?4, source_href = ?5, updated_at = ?6 WHERE book_id = ?1 AND chapter_key = ?2",
                params![book_id, chapter_key, spine_index, subtitle, source_href, now],
            )?;
            Ok(())
        })
    }

    /// Remove a chapter row (and its chunk results) whose source document left the book.
    pub fn delete_chapter_row(&self, book_id: &str, chapter_key: &str) -> Result<()> {
        self.with_conn(|c| {
            c.execute(
                "DELETE FROM chapters WHERE book_id = ?1 AND chapter_key = ?2",
                params![book_id, chapter_key],
            )?;
            c.execute(
                "DELETE FROM chapter_chunks WHERE book_id = ?1 AND chapter_key = ?2",
                params![book_id, chapter_key],
            )?;
            Ok(())
        })
    }

    /// The source EPUB fingerprint the book was imported (or last refreshed) with.
    pub fn get_source_fingerprint(
        &self,
        book_id: &str,
    ) -> Result<Option<crate::source_fingerprint::SourceFingerprint>> {
        self.with_conn(|c| {
            let mut stmt = c.prepare(
                "SELECT algorithm, sha256, size FROM book_source_fingerprints WHERE book_id = ?1",
            )?;
            let mut rows = stmt.query_map(params![book_id], |r| {
                Ok(crate::source_fingerprint::SourceFingerprint {
                    algorithm: r.get(0)?,
                    sha256: r.get(1)?,
                    size: r.get::<_, i64>(2)?.max(0) as u64,
                })
            })?;
            Ok(rows.next().transpose()?)
        })
    }

    pub fn set_source_fingerprint(
        &self,
        book_id: &str,
        fp: &crate::source_fingerprint::SourceFingerprint,
    ) -> Result<()> {
        let now = chrono::Utc::now().timestamp();
        self.with_conn(|c| {
            c.execute(
                r#"
                INSERT INTO book_source_fingerprints (book_id, algorithm, sha256, size, updated_at)
                VALUES (?1, ?2, ?3, ?4, ?5)
                ON CONFLICT(book_id) DO UPDATE SET
                    algorithm = excluded.algorithm,
                    sha256 = excluded.sha256,
                    size = excluded.size,
                    updated_at = excluded.updated_at
                "#,
                params![book_id, fp.algorithm, fp.sha256, fp.size as i64, now],
            )?;
            Ok(())
        })
    }

    pub fn load_book_context(&self, book_id: &str) -> Result<(String, Vec<(String, String)>)> {
        self.with_conn(|c| {
            let mut stmt = c.prepare(
                "SELECT rolling_summary, history_json FROM book_context WHERE book_id = ?1",
            )?;
            let mut rows = stmt.query(params![book_id])?;
            if let Some(r) = rows.next()? {
                let summary: String = r.get(0)?;
                let hist_raw: String = r.get(1)?;
                let history: Vec<(String, String)> =
                    serde_json::from_str(&hist_raw).unwrap_or_default();
                Ok((summary, history))
            } else {
                Ok((String::new(), Vec::new()))
            }
        })
    }

    pub fn save_book_context(
        &self,
        book_id: &str,
        rolling_summary: &str,
        history: &[(String, String)],
    ) -> Result<()> {
        let now = chrono::Utc::now().timestamp();
        let hist_json = serde_json::to_string(history).unwrap_or_else(|_| "[]".into());
        self.with_conn(|c| {
            c.execute(
                r#"
                INSERT INTO book_context (book_id, rolling_summary, history_json, updated_at)
                VALUES (?1, ?2, ?3, ?4)
                ON CONFLICT(book_id) DO UPDATE SET
                    rolling_summary = excluded.rolling_summary,
                    history_json = excluded.history_json,
                    updated_at = excluded.updated_at
                "#,
                params![book_id, rolling_summary, hist_json, now],
            )?;
            Ok(())
        })
    }

    // -----------------------------------------------------------------------
    // Unbounded Persistent Job Logs
    // -----------------------------------------------------------------------
    #[allow(clippy::too_many_arguments)]
    pub fn insert_log(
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
    ) -> Result<i64> {
        self.with_conn(|c| {
            c.execute(
                r#"
                INSERT INTO job_logs (seq, job_id, book_id, stage, level, category, text, detail_json, ts)
                VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)
                "#,
                params![
                    seq as i64,
                    job_id,
                    book_id,
                    stage,
                    level,
                    category,
                    text,
                    detail_json,
                    ts,
                ],
            )?;
            Ok(c.last_insert_rowid())
        })
    }

    pub fn query_logs(&self, q: &LogQuery) -> Result<(Vec<JobLogEntry>, i64)> {
        self.with_conn(|c| {
            let mut where_clauses: Vec<String> = Vec::new();
            let mut values: Vec<rusqlite::types::Value> = Vec::new();

            if let Some(ref jid) = q.job_id {
                if !jid.trim().is_empty() {
                    where_clauses.push("job_id = ?".into());
                    values.push(rusqlite::types::Value::Text(jid.trim().to_string()));
                }
            }
            if let Some(ref bid) = q.book_id {
                if !bid.trim().is_empty() {
                    where_clauses.push("book_id = ?".into());
                    values.push(rusqlite::types::Value::Text(bid.trim().to_string()));
                }
            }
            if let Some(ref stage) = q.stage {
                let s = stage.trim().to_ascii_lowercase();
                if !s.is_empty() && s != "all" {
                    where_clauses.push("LOWER(stage) = ?".into());
                    values.push(rusqlite::types::Value::Text(s));
                }
            }
            if let Some(ref level) = q.level {
                let l = level.trim().to_ascii_lowercase();
                if !l.is_empty() && l != "all" {
                    where_clauses.push("LOWER(level) = ?".into());
                    values.push(rusqlite::types::Value::Text(l));
                }
            }
            if let Some(ref search) = q.search {
                let s = search.trim();
                if !s.is_empty() {
                    where_clauses.push("(LOWER(text) LIKE ? OR LOWER(detail_json) LIKE ?)".into());
                    let pat = format!("%{}%", s.to_ascii_lowercase());
                    values.push(rusqlite::types::Value::Text(pat.clone()));
                    values.push(rusqlite::types::Value::Text(pat));
                }
            }

            let base_where = if where_clauses.is_empty() {
                String::new()
            } else {
                format!(" WHERE {}", where_clauses.join(" AND "))
            };

            let count_sql = format!("SELECT COUNT(*) FROM job_logs{base_where}");
            let total: i64 = c.query_row(
                &count_sql,
                rusqlite::params_from_iter(values.iter()),
                |r| r.get(0),
            )?;

            let mut page_clauses = where_clauses.clone();
            let mut page_values = values.clone();
            if let Some(before) = q.before_id {
                page_clauses.push("id < ?".into());
                page_values.push(rusqlite::types::Value::Integer(before));
            }
            if let Some(after) = q.after_id {
                page_clauses.push("id > ?".into());
                page_values.push(rusqlite::types::Value::Integer(after));
            }

            let page_where = if page_clauses.is_empty() {
                String::new()
            } else {
                format!(" WHERE {}", page_clauses.join(" AND "))
            };

            // If after_id is set or limit is None, return ascending from start/after_id.
            // If before_id is set or loading latest tail with a limit, select newest `limit` then reverse to chronological order.
            let mut rows_out = Vec::new();
            if q.after_id.is_some() || q.limit.is_none() {
                let limit_clause = q
                    .limit
                    .map(|l| format!(" LIMIT {}", l.max(1)))
                    .unwrap_or_default();
                let sql = format!(
                    "SELECT id, seq, job_id, book_id, stage, level, category, text, detail_json, ts \
                     FROM job_logs{page_where} ORDER BY id ASC{limit_clause}"
                );
                let mut stmt = c.prepare(&sql)?;
                let mapped = stmt.query_map(rusqlite::params_from_iter(page_values.iter()), |r| {
                    Ok(JobLogEntry {
                        id: r.get(0)?,
                        seq: r.get::<_, i64>(1)?.max(0) as u64,
                        job_id: r.get(2)?,
                        book_id: r.get(3)?,
                        stage: r.get(4)?,
                        level: r.get(5)?,
                        category: r.get(6)?,
                        text: r.get(7)?,
                        detail_json: r.get(8)?,
                        ts: r.get(9)?,
                    })
                })?;
                for item in mapped {
                    rows_out.push(item?);
                }
            } else {
                let lim = q.limit.unwrap_or(5000).max(1);
                let sql = format!(
                    "SELECT id, seq, job_id, book_id, stage, level, category, text, detail_json, ts \
                     FROM job_logs{page_where} ORDER BY id DESC LIMIT {lim}"
                );
                let mut stmt = c.prepare(&sql)?;
                let mapped = stmt.query_map(rusqlite::params_from_iter(page_values.iter()), |r| {
                    Ok(JobLogEntry {
                        id: r.get(0)?,
                        seq: r.get::<_, i64>(1)?.max(0) as u64,
                        job_id: r.get(2)?,
                        book_id: r.get(3)?,
                        stage: r.get(4)?,
                        level: r.get(5)?,
                        category: r.get(6)?,
                        text: r.get(7)?,
                        detail_json: r.get(8)?,
                        ts: r.get(9)?,
                    })
                })?;
                for item in mapped {
                    rows_out.push(item?);
                }
                rows_out.reverse();
            }

            Ok((rows_out, total))
        })
    }

    pub fn max_log_seq(&self) -> Result<u64> {
        self.with_conn(|c| {
            let max_seq: i64 = c.query_row(
                "SELECT COALESCE(MAX(seq), 0) FROM job_logs",
                [],
                |r| r.get(0),
            )?;
            Ok(max_seq.max(0) as u64)
        })
    }

    pub fn clear_logs(&self, job_id: Option<&str>) -> Result<usize> {
        self.with_conn(|c| {
            let n = if let Some(jid) = job_id.filter(|s| !s.trim().is_empty()) {
                c.execute(
                    "DELETE FROM job_logs WHERE job_id = ?1",
                    params![jid.trim()],
                )?
            } else {
                c.execute("DELETE FROM job_logs", [])?
            };
            Ok(n)
        })
    }
}
