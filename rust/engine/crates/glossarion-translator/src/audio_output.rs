//! The Audio output mode (PySide6 `_process_refinement_or_tts_mode` with mode `audio`): every
//! translated chapter is read aloud into `text_to_speech/<output name>.<ext>` in the output
//! folder, with the Audio / TTS settings read-aloud uses (`tts::resolve_setup`).

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use regex::Regex;

/// Extensions an earlier run may have written (`_audio_candidates_for_output`).
const AUDIO_EXTENSIONS: [&str; 7] = ["mp3", "wav", "flac", "opus", "aac", "pcm", "ogg"];

fn rx(cell: &'static OnceLock<Regex>, pattern: &str) -> &'static Regex {
    cell.get_or_init(|| Regex::new(pattern).expect("valid regex"))
}

/// `tts_core.html_to_tts_text`: the text of the chapter, scripts / styles / navigation removed,
/// each piece of text stripped and on its own line (BeautifulSoup `get_text("\n", strip=True)`).
pub fn html_to_tts_text(html: &str) -> String {
    static COMMENT: OnceLock<Regex> = OnceLock::new();
    static DROP: OnceLock<Regex> = OnceLock::new();
    static TAG: OnceLock<Regex> = OnceLock::new();
    let s = rx(&COMMENT, r"(?s)<!--.*?-->").replace_all(html, "<br>");
    let s = rx(&DROP, r"(?is)<script\b.*?</script\s*>|<style\b.*?</style\s*>|<nav\b.*?</nav\s*>").replace_all(&s, "<br>");
    rx(&TAG, r"<[^>]*>")
        .split(&s)
        .map(|piece| crate::interactive_images::decode_entities(piece).trim().to_string())
        .filter(|piece| !piece.is_empty())
        .collect::<Vec<_>>()
        .join("\n")
}

/// `text_to_speech/<stem of the output file>.<ext>` in the output folder.
pub fn audio_path(out_dir: &Path, output_file: &str, ext: &str) -> PathBuf {
    let stem = Path::new(output_file)
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| output_file.to_string());
    out_dir.join("text_to_speech").join(format!("{stem}.{ext}"))
}

/// The audio file an earlier run made for this output, in any format.
pub fn existing_audio(out_dir: &Path, output_file: &str, preferred: &Path) -> Option<PathBuf> {
    if preferred.is_file() {
        return Some(preferred.to_path_buf());
    }
    AUDIO_EXTENSIONS
        .iter()
        .map(|ext| audio_path(out_dir, output_file, ext))
        .find(|p| p.is_file())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chapter_html_becomes_reading_text() {
        let html = "<html><head><style>p{}</style><script>x()</script></head><body><nav>Contents</nav>\
                    <h1>Chapter 1</h1><p>Hello &amp; welcome.</p>\n<p>  Second   line </p><!-- note --></body></html>";
        assert_eq!(html_to_tts_text(html), "Chapter 1\nHello & welcome.\nSecond   line");
        assert_eq!(html_to_tts_text("<p> </p>"), "");
    }

    #[test]
    fn audio_goes_next_to_the_output() {
        let dir = tempfile::tempdir().unwrap();
        let p = audio_path(dir.path(), "response_001_ch1.html", "mp3");
        assert_eq!(p, dir.path().join("text_to_speech").join("response_001_ch1.mp3"));
        assert!(existing_audio(dir.path(), "response_001_ch1.html", &p).is_none());
        std::fs::create_dir_all(dir.path().join("text_to_speech")).unwrap();
        std::fs::write(dir.path().join("text_to_speech").join("response_001_ch1.wav"), b"x").unwrap();
        assert!(existing_audio(dir.path(), "response_001_ch1.html", &p).unwrap().ends_with("response_001_ch1.wav"));
    }
}
