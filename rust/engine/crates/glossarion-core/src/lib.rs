pub mod auto_redaction;
pub mod book_formats;
pub mod config;
pub mod db;
pub mod description_tracker;
pub mod epub;
pub mod epub_compiler;
pub mod epub_package;
pub mod fernet;
pub mod gender_tracking;
pub mod glossary;
pub mod glossary_compressor;
pub mod glossary_dedup;
pub mod glossary_files;
pub mod glossary_history;
pub mod glossary_matching;
pub mod glossary_merge;
pub mod glossary_rules;
pub mod glossary_output;
pub mod glossary_prompt;
pub mod glossary_request;
pub mod glossary_translit;
pub mod html_book;
pub mod image_codec;
pub mod image_archive;
pub mod legacy_settings;
pub mod output_mode;
pub mod pdf_book;
pub mod pdf_images;
pub mod pdf_render;
pub mod pdf_writer;
pub mod profiles;
pub mod progress;
pub mod py_text;
pub mod relations_layout;
pub mod relations_settings;
pub mod relations_tracking;
pub mod relations_view;
pub mod sdlxliff;
pub mod sdlxliff_book;
pub mod sidecar;
pub mod source_fingerprint;
pub mod source_headers;
pub mod srt;
pub mod subtitle_formats;
pub mod text_fixes;
pub mod taxonomy;
pub mod tracker_files;
pub mod txt;
pub mod unified_glossary;
pub mod vision_models;
pub mod zip_files;

use std::path::{Path, PathBuf};

/// Canonical filesystem layout for a Glossarion engine instance.
#[derive(Debug, Clone)]
pub struct EnginePaths {
    pub data_dir: PathBuf,
    pub db_path: PathBuf,
    pub providers_dir: PathBuf,
    pub library_dir: PathBuf,
    pub backups_dir: PathBuf,
    pub logs_dir: PathBuf,
    pub payloads_dir: PathBuf,
}

impl EnginePaths {
    pub fn new(data_dir: impl AsRef<Path>) -> anyhow::Result<Self> {
        let root = data_dir.as_ref().to_path_buf();
        let providers_dir = root.join("providers");
        let library_dir = root.join("library");
        let backups_dir = root.join("backups");
        let logs_dir = root.join("logs");
        let payloads_dir = root.join("payloads");
        std::fs::create_dir_all(&root)?;
        std::fs::create_dir_all(&providers_dir)?;
        std::fs::create_dir_all(&library_dir)?;
        std::fs::create_dir_all(&backups_dir)?;
        std::fs::create_dir_all(&logs_dir)?;
        std::fs::create_dir_all(&payloads_dir)?;
        Ok(Self {
            db_path: root.join("glossarion.db"),
            data_dir: root,
            providers_dir,
            library_dir,
            backups_dir,
            logs_dir,
            payloads_dir,
        })
    }
}
