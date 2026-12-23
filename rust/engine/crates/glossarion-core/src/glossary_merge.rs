//! A book's stored glossary under PySide6's deduplication ([`crate::glossary_dedup`]): every path that
//! adds rows to a glossary or cleans it (extraction, Single Pass, import, copy, refinement, Remove
//! Duplicates) goes through [`GlossaryStore::merge_terms`].
//!
//! What only the stored rows have survives a fold: the row's id, the aliases the user typed, the
//! Auto-inject switch, the occurrences and the first chapter. A dropped spelling is not made an alias.

use crate::gender_tracking;
use crate::glossary::{insert_term, extra_to_json, GlossaryStore, GlossaryTerm, NewGlossaryTerm};
use crate::glossary_dedup::{collapse_gender_variants, deduplicate, DedupSettings, Deduped, Row};
use crate::glossary_output::ExportOptions;
use crate::relations_tracking::{self, GlossaryName};
use anyhow::Result;
use rusqlite::params;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

/// The order the rows are deduplicated in (an earlier row keeps its names).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RowOrder {
    /// The glossary as its file has it, then the stored new rows by type and raw name, then the rows given.
    #[default]
    File,
    /// The list an extraction run holds between batches: the glossary as its file has it, then the new
    /// rows in the order they came.
    Run,
    /// All rows as they are stored.
    Stored,
    /// Minimal: the new rows, then the older rows whose raw name none of them has
    /// (`_merge_csv_entries`).
    NewFirst,
    /// The new rows alone, in the order they came.
    NewOnly,
}

#[derive(Debug, Clone, Default)]
pub struct MergeOptions {
    pub order: RowOrder,
    /// Stored rows with a greater id are new too (rows [`GlossaryStore::append_terms`] stored).
    pub new_since: Option<i64>,
    /// The glossary file whose gender tracker decides; None: the book's own.
    pub glossary_csv: Option<PathBuf>,
    /// Leave the gender tracker's decisions out (Minimal, refinement).
    pub without_tracker: bool,
    /// Only let the new rows take the place of older ones ([`RowOrder::NewFirst`]).
    pub only_replace: bool,
    /// Only fold the male and female rows the gender tracker decides.
    pub only_genders: bool,
}

/// What a merge did.
#[derive(Debug, Clone, Default)]
pub struct MergeReport {
    /// The rows given to the deduplication, new ones included, and the rows it left.
    pub before: Vec<GlossaryTerm>,
    pub after: Vec<GlossaryTerm>,
    /// `(kept, dropped)` raw names.
    pub folded: Vec<(String, String)>,
    /// Older rows a new row of the same raw name took the place of ([`RowOrder::NewFirst`]).
    pub replaced: Vec<GlossaryTerm>,
    /// New rows that stayed, and new rows that were folded or rejected.
    pub added: usize,
    pub merged: usize,
    /// Stored rows that are gone.
    pub removed: usize,
}

struct Plan {
    report: MergeReport,
    stored: HashMap<i64, GlossaryTerm>,
}

fn new_row(book_id: &str, term: &NewGlossaryTerm, chapter: &str) -> Option<GlossaryTerm> {
    let (source, translation) = (term.source.trim(), term.translation.trim());
    if source.is_empty() || translation.is_empty() {
        return None;
    }
    let category = term.category.trim();
    Some(GlossaryTerm {
        id: 0,
        book_id: book_id.into(),
        source: source.into(),
        translation: translation.into(),
        category: if category.is_empty() { "Other" } else { category }.into(),
        gender: term.gender.trim().into(),
        aliases: term.aliases.iter().map(|a| a.trim()).filter(|a| !a.is_empty()).map(String::from).collect(),
        note: term.note.trim().into(),
        auto_inject: term.auto_inject,
        occurrences: 1,
        first_chapter: chapter.into(),
        extra: term.extra.clone(),
    })
}

/// The rows as they stand in the glossary file of `folder`, or as a run sorts them when that is not known.
fn as_in_file(folder: Option<&Path>, mut rows: Vec<GlossaryTerm>, export: &ExportOptions) -> Vec<GlossaryTerm> {
    if let Some(rows) = folder.and_then(|f| crate::glossary_files::in_file_order(f, &rows)) {
        return rows.into_iter().cloned().collect();
    }
    rows.sort_by_cached_key(|t| export.sort_key(t));
    rows
}

/// The aliases of a row and of the rows folded into it, without the row's own name.
fn joined_aliases<'a>(raw: &str, own: &[String], folded: impl Iterator<Item = &'a String>) -> Vec<String> {
    let mut aliases = own.to_vec();
    for alias in folded {
        if !alias.eq_ignore_ascii_case(raw) && !aliases.iter().any(|a| a.eq_ignore_ascii_case(alias)) {
            aliases.push(alias.clone());
        }
    }
    aliases
}

impl GlossaryStore {
    /// The id of a book's newest row ([`MergeOptions::new_since`]).
    pub fn last_id(&self, book_id: &str) -> Result<i64> {
        self.db().with_conn(|c| {
            Ok(c.query_row("SELECT COALESCE(MAX(id), 0) FROM glossary_terms WHERE book_id = ?1", params![book_id], |r| {
                r.get(0)
            })?)
        })
    }

    /// Store rows as they came (a request's entries, before the batch is deduplicated). Rows without a
    /// raw or a translated name are left out. Returns how many were stored.
    pub fn append_terms(&self, book_id: &str, items: &[(NewGlossaryTerm, String)]) -> Result<usize> {
        let rows: Vec<GlossaryTerm> =
            items.iter().filter_map(|(t, chapter)| new_row(book_id, t, chapter)).collect();
        self.db().with_conn(|c| {
            let tx = c.unchecked_transaction()?;
            for row in &rows {
                insert_term(&tx, row)?;
            }
            tx.commit()?;
            Ok(rows.len())
        })
    }

    /// Add `items` (with the chapter they come from) to a book's glossary and deduplicate it.
    pub fn merge_terms(
        &self,
        book_id: &str,
        items: &[(NewGlossaryTerm, String)],
        options: &MergeOptions,
    ) -> Result<MergeReport> {
        static MERGE: Mutex<()> = Mutex::new(());
        let _guard = MERGE.lock().unwrap_or_else(|e| e.into_inner());
        let Plan { mut report, stored } = self.plan_merge(book_id, items, options)?;
        let now = chrono::Utc::now().timestamp();
        self.db().with_conn(|c| {
            let tx = c.unchecked_transaction()?;
            let kept: HashSet<i64> = report.after.iter().map(|t| t.id).collect();
            for id in stored.keys().filter(|id| !kept.contains(id)) {
                tx.prepare_cached("DELETE FROM glossary_terms WHERE id = ?1")?.execute(params![id])?;
            }
            for row in &mut report.after {
                let Some(old) = stored.get(&row.id) else {
                    row.id = insert_term(&tx, row)?;
                    continue;
                };
                if *old == *row {
                    continue;
                }
                tx.prepare_cached(
                    "UPDATE glossary_terms SET source = ?1, translation = ?2, category = ?3, gender = ?4, \
                     aliases_json = ?5, note = ?6, occurrences = ?7, first_chapter = ?8, extra_json = ?9, \
                     updated_at = ?10 WHERE id = ?11",
                )?
                .execute(params![
                    row.source,
                    row.translation,
                    row.category,
                    row.gender,
                    serde_json::to_string(&row.aliases)?,
                    row.note,
                    row.occurrences,
                    row.first_chapter,
                    extra_to_json(&row.extra),
                    now,
                    row.id,
                ])?;
            }
            tx.commit()?;
            Ok(())
        })?;
        let folder = options.glossary_csv.clone().or_else(|| self.glossary_path(book_id));
        if let Some(folder) = folder.as_deref().and_then(Path::parent).filter(|_| options.order == RowOrder::File) {
            crate::glossary_files::remember_row_order(folder, &report.after);
        }
        Ok(report)
    }

    /// "Remove Duplicates".
    pub fn deduplicate(&self, book_id: &str) -> Result<MergeReport> {
        self.merge_terms(book_id, &[], &MergeOptions::default())
    }

    /// What saving a glossary does with its trackers: a name the gender tracker saw as male and as
    /// female (or whose gender the user set or excluded) is one row, then both trackers take over the
    /// glossary's names (`resolve_glossary_gender_variants`, `sync_gender_tracker_with_glossary`,
    /// `sync_relations_tracker_with_glossary`).
    pub fn settle_with_trackers(&self, book_id: &str, glossary_csv: &Path) -> Result<()> {
        let cfg = self.settings();
        let has_genders = gender_tracking::load_for_glossary(&cfg, glossary_csv).is_some();
        let has_relations = relations_tracking::tracker_path_for_glossary(glossary_csv).is_file()
            && cfg.get_bool_any(&[relations_tracking::CONFIG_ENABLE], false);
        if has_genders {
            let options = MergeOptions {
                glossary_csv: Some(glossary_csv.to_path_buf()),
                only_genders: true,
                ..Default::default()
            };
            self.merge_terms(book_id, &[], &options)?;
        }
        if has_genders || has_relations {
            let terms = as_in_file(glossary_csv.parent(), self.list(book_id)?, &ExportOptions::from_config(&cfg));
            let names: Vec<_> =
                terms.iter().map(|t| (t.category.clone(), t.source.clone(), t.translation.clone())).collect();
            gender_tracking::sync_tracker_file(&cfg, glossary_csv, &names)?;
            if has_relations {
                let names: Vec<GlossaryName> = terms.iter().map(Into::into).collect();
                relations_tracking::sync_file(glossary_csv, &names).map_err(anyhow::Error::msg)?;
            }
        }
        Ok(())
    }

    /// How many rows [`Self::deduplicate`] would remove.
    pub fn count_duplicates(&self, book_id: &str) -> Result<usize> {
        Ok(self.plan_merge(book_id, &[], &MergeOptions::default())?.report.removed)
    }

    /// Deduplicate rows that are not stored yet, without a gender tracker (one entry type's refined rows).
    pub fn deduplicate_rows(&self, book_id: &str, terms: &[NewGlossaryTerm]) -> Vec<NewGlossaryTerm> {
        deduplicate(&self.dedup_settings(book_id), terms.iter().map(Row::from), None)
            .rows
            .into_iter()
            .map(|row| {
                let first = &terms[row.origin];
                NewGlossaryTerm {
                    aliases: joined_aliases(&row.raw, &first.aliases, row.merged.iter().flat_map(|i| &terms[*i].aliases)),
                    auto_inject: first.auto_inject,
                    source: row.raw,
                    translation: row.translated,
                    category: row.kind,
                    gender: row.gender,
                    note: row.note,
                    extra: row.extra,
                }
            })
            .collect()
    }

    fn dedup_settings(&self, book_id: &str) -> DedupSettings {
        let mut settings = DedupSettings::from_config(&self.settings());
        if settings.cjk_filter {
            settings.cjk_source = crate::unified_glossary::book_source_is_cjk(self, book_id);
        }
        settings
    }

    fn plan_merge(
        &self,
        book_id: &str,
        items: &[(NewGlossaryTerm, String)],
        options: &MergeOptions,
    ) -> Result<Plan> {
        let cfg = self.settings();
        let since = options.new_since.unwrap_or(i64::MAX);
        let is_old = |t: &GlossaryTerm| t.id > 0 && t.id <= since;
        let stored = self.list(book_id)?;
        let (mut old, mut new): (Vec<_>, Vec<_>) = stored.into_iter().partition(is_old);
        if options.order == RowOrder::NewOnly {
            old.clear();
        }
        let by_id: HashMap<i64, GlossaryTerm> = old.iter().chain(&new).map(|t| (t.id, t.clone())).collect();
        if options.order != RowOrder::Stored {
            let export = ExportOptions::from_config(&cfg);
            old = as_in_file(self.glossary_path(book_id).as_deref().and_then(Path::parent), old, &export);
            if options.order == RowOrder::File {
                new.sort_by_cached_key(|t| export.sort_key(t));
            }
        }

        new.extend(items.iter().filter_map(|(t, chapter)| new_row(book_id, t, chapter)));
        let n_new = new.len();

        let mut report = MergeReport::default();
        // the older rows that go with a row of the same raw name, by that row's place
        let mut carried: HashMap<usize, Vec<GlossaryTerm>> = HashMap::new();
        report.before = if options.order == RowOrder::NewFirst {
            let mut place: HashMap<String, usize> = HashMap::new();
            for (i, t) in new.iter().enumerate() {
                place.entry(t.source.clone()).or_insert(i);
            }
            for t in old {
                match place.get(&t.source) {
                    Some(i) => {
                        carried.entry(*i).or_default().push(t.clone());
                        report.replaced.push(t);
                    }
                    None => {
                        place.insert(t.source.clone(), new.len());
                        new.push(t);
                    }
                }
            }
            new
        } else {
            old.extend(new);
            old
        };

        let glossary_csv = options.glossary_csv.clone().or_else(|| {
            let book = self.db().get_book(book_id).ok().flatten()?;
            Some(PathBuf::from(book.output_folder).join("glossary.csv"))
        });
        let tracker = glossary_csv
            .filter(|_| !options.without_tracker)
            .and_then(|csv| gender_tracking::load_for_glossary(&cfg, &csv));
        let rows = report.before.iter().map(Row::from);
        let deduped = if options.only_replace || options.only_genders {
            let rows = rows.enumerate().map(|(origin, row)| Row { origin, ..row }).collect();
            let rows = match &tracker {
                Some(tracker) if options.only_genders => {
                    collapse_gender_variants(&self.dedup_settings(book_id), rows, tracker)
                }
                _ => rows,
            };
            Deduped { rows, folded: Vec::new() }
        } else {
            deduplicate(&self.dedup_settings(book_id), rows, tracker.as_ref())
        };

        for row in deduped.rows {
            let parts: Vec<&GlossaryTerm> = std::iter::once(row.origin)
                .chain(row.merged)
                .flat_map(|i| std::iter::once(&report.before[i]).chain(carried.get(&i).into_iter().flatten()))
                .collect();
            // the stored row it stays: the one whose names it has, else the oldest
            let base = *parts[..1]
                .iter()
                .find(|t| is_old(t))
                .or_else(|| parts.iter().filter(|t| is_old(t)).min_by_key(|t| t.id))
                .or_else(|| parts.iter().find(|t| t.id > 0))
                .unwrap_or(&parts[0]);
            if !parts.iter().any(|t| is_old(t)) {
                report.added += 1;
            }
            let aliases = joined_aliases(&row.raw, &base.aliases, parts.iter().flat_map(|t| &t.aliases));
            report.after.push(GlossaryTerm {
                id: base.id,
                book_id: book_id.into(),
                source: row.raw,
                translation: row.translated,
                category: row.kind,
                gender: row.gender,
                aliases,
                note: row.note,
                auto_inject: base.auto_inject,
                occurrences: match parts.as_slice() {
                    [only] => only.occurrences,
                    all => all.iter().map(|t| t.occurrences.max(1)).sum(),
                },
                first_chapter: std::iter::once(&base.first_chapter)
                    .chain(parts.iter().map(|t| &t.first_chapter))
                    .find(|c| !c.is_empty())
                    .cloned()
                    .unwrap_or_default(),
                extra: row.extra,
            });
        }
        report.folded = deduped.folded;
        report.merged = n_new.saturating_sub(report.added);
        report.removed = by_id.len() - report.after.iter().filter(|t| t.id > 0).count();
        Ok(Plan { report, stored: by_id })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::db::Db;
    use serde_json::json;

    fn store(settings: &[(&str, serde_json::Value)]) -> GlossaryStore {
        let store = GlossaryStore::new(Db::open_in_memory().unwrap());
        let values = settings.iter().map(|(k, v)| (k.to_string(), v.clone())).collect();
        store.settings().patch(&values).unwrap();
        store
    }

    fn term(category: &str, source: &str, translation: &str, gender: &str) -> NewGlossaryTerm {
        NewGlossaryTerm {
            source: source.into(),
            translation: translation.into(),
            category: category.into(),
            gender: gender.into(),
            aliases: vec![],
            note: String::new(),
            auto_inject: true,
            extra: Default::default(),
        }
    }

    fn names(store: &GlossaryStore) -> Vec<(String, String, String)> {
        store.list("b").unwrap().into_iter().map(|t| (t.source, t.translation, t.gender)).collect()
    }

    #[test]
    fn a_fold_keeps_what_the_user_set() {
        let store = store(&[]);
        let id = store.add_with_chapter("b", &term("character", "유카리", "Yukari", ""), "Chapter 1").unwrap();
        let patch = json!({"aliases": ["Yu"], "auto_inject": false});
        store.update(id, patch.as_object().unwrap()).unwrap();
        let report = store
            .merge_terms("b", &[(term("character", "유카리님", "Lady Yukari", "Female"), "Chapter 2".into())], &Default::default())
            .unwrap();
        assert_eq!((report.added, report.merged, report.removed), (0, 1, 0));
        let rows = store.list("b").unwrap();
        assert_eq!(rows.len(), 1);
        let row = &rows[0];
        assert_eq!((row.id, row.source.as_str(), row.translation.as_str()), (id, "유카리", "Yukari"));
        // the richer row's data, and no alias from the dropped spelling
        assert_eq!((row.gender.as_str(), &row.aliases), ("Female", &vec!["Yu".to_string()]));
        assert_eq!((row.auto_inject, row.occurrences, row.first_chapter.as_str()), (false, 2, "Chapter 1"));
    }

    #[test]
    fn a_glossary_without_duplicates_is_not_touched() {
        let store = store(&[]);
        for (raw, translated) in [("성좌", "Constellation"), ("마왕", "Demon King"), ("검", "Sword")] {
            store.add("b", &term("term", raw, translated, "")).unwrap();
        }
        let before = store.list("b").unwrap();
        assert_eq!(store.count_duplicates("b").unwrap(), 0);
        assert_eq!(store.deduplicate("b").unwrap().removed, 0);
        assert_eq!(store.list("b").unwrap(), before);
    }

    #[test]
    fn appended_rows_are_deduplicated_together() {
        let store = store(&[]);
        store.add("b", &term("term", "검", "Sword", "")).unwrap();
        let since = store.last_id("b").unwrap();
        let rows = [term("term", "칼", "Sword", ""), term("character", "아서", "Arthur", ""), term("term", "", "x", "")];
        let rows: Vec<_> = rows.into_iter().map(|t| (t, String::new())).collect();
        assert_eq!(store.append_terms("b", &rows).unwrap(), 2);
        assert_eq!(names(&store).len(), 3);
        let options = MergeOptions { order: RowOrder::Run, new_since: Some(since), ..Default::default() };
        let report = store.merge_terms("b", &[], &options).unwrap();
        assert_eq!((report.before.len(), report.added, report.merged), (3, 1, 1));
        assert_eq!(report.folded, [("검".to_string(), "칼".to_string())]);
        assert_eq!(names(&store).len(), 2);
    }

    #[test]
    fn minimal_puts_the_new_rows_first() {
        let store = store(&[]);
        let old = store.add("b", &term("term", "검", "Blade", "")).unwrap();
        store.add("b", &term("term", "칼", "Sword", "")).unwrap();
        store.update(old, json!({"aliases": ["Sabre"]}).as_object().unwrap()).unwrap();
        let options = MergeOptions { order: RowOrder::NewFirst, ..Default::default() };
        let report = store.merge_terms("b", &[(term("term", "검", "Sword", ""), String::new())], &options).unwrap();
        assert_eq!(report.replaced.len(), 1);
        let rows = store.list("b").unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!((rows[0].id, rows[0].translation.as_str(), &rows[0].aliases), (old, "Sword", &vec!["Sabre".to_string()]));
    }

    #[test]
    fn a_tracked_name_becomes_one_row() {
        let store = store(&[]);
        let dir = tempfile::tempdir().unwrap();
        let csv = dir.path().join("glossary.csv");
        let seen = |gender: &str, chapter: i64| json!({"gender": gender, "chapter_num": chapter, "chapter_file": ""});
        let entry = json!({"occurrences": [seen("male", 1), seen("female", 2), seen("female", 3)]});
        let tracker = json!({"version": 2, "entries": {gender_tracking::tracker_key("아서"): entry}});
        std::fs::write(gender_tracking::tracker_path_for_glossary(&csv), tracker.to_string()).unwrap();
        store.add("b", &term("character", "아서", "Arthur", "Male")).unwrap();
        store.add("b", &term("character", "아서", "Arthur", "Female")).unwrap();
        // without the tracker both rows stay
        assert_eq!(store.count_duplicates("b").unwrap(), 0);
        let options = MergeOptions { glossary_csv: Some(csv), ..Default::default() };
        let report = store.merge_terms("b", &[], &options).unwrap();
        assert_eq!(report.removed, 1);
        assert_eq!(names(&store), [("아서".to_string(), "Arthur".to_string(), "Female".to_string())]);
    }
}
