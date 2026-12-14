//! RPG Maker MV / MZ game images in the Image output mode (PySide6 `rpgmaker_handler`:
//! `discover_translatable_images`, `filter_images_with_vision`, `translate_game_images` and the
//! RPGMV decryption / encryption). The file work lives here; the runner sends the requests.
//!
//! Everything goes into `<game>/GTool_Translation/`: `image_scan_cache.json` (which images have
//! text), `originals_backup/` (the untouched files), `translated_images/` (the generated PNGs) and
//! `progress.json` (`__images__`: status and MD5 of each image).

use anyhow::{bail, Result};
use md5::{Digest, Md5};
use serde_json::{json, Map, Value};
use std::path::{Path, PathBuf};

/// The header RPG Maker MV / MZ writes before an encrypted image.
pub const RPGMV_HEADER: [u8; 16] = [0x52, 0x50, 0x47, 0x4D, 0x56, 0, 0, 0, 0, 0x03, 0x01, 0, 0, 0, 0, 0];
/// Folders of `img/` likely to hold text (`_IMAGE_SCAN_DIRS`).
pub const SCAN_DIRS: [&str; 4] = ["titles1", "titles2", "pictures", "system"];
const ENCRYPTED_EXT: [&str; 2] = ["rpgmvp", "png_"];
const PLAIN_EXT: [&str; 4] = ["png", "jpg", "jpeg", "webp"];

/// The YES / NO filter's system prompt when the setting is empty (`filter_images_with_vision`).
pub const DEFAULT_FILTER_SYSTEM_PROMPT: &str = "You are an image analyst. Does this image contain readable text (Japanese, Chinese, Korean, or any language)? Reply with only YES or NO.";

/// The image system prompt when the RPGMaker_GTool_Image profile is empty (`translate_game_images`).
pub fn default_image_system_prompt(target_lang: &str) -> String {
    format!(
        "You are a game UI image translator specializing in RPG Maker games.\n\n\
TASK:\n\
Generate a new version of this game image with all visible text translated to {target_lang}.\n\n\
RULES:\n\
- Translate ALL readable text in the image (menus, labels, titles, buttons, tooltips).\n\
- Preserve the original visual style exactly: background art, colors, gradients, effects, and layout.\n\
- Match the original font style as closely as possible (weight, size, shadow, outline, glow).\n\
- Keep text positioning identical — translated text should occupy the same regions.\n\
- If text is part of a decorative element (e.g. stylized title logo), recreate the decoration with the translated text.\n\
- Do NOT add, remove, or reposition any non-text visual elements.\n\
- Do NOT add watermarks, signatures, or any extra markings.\n\
- Output the translated image at the same resolution as the input.\n"
    )
}

/// The user text of an image request (`translate_game_images`).
pub fn image_user_text(target_lang: &str) -> String {
    format!("Translate all visible text in this game image to {target_lang}. Generate the translated image.")
}

/// The filter's verdict: the answer starts with YES.
pub fn filter_says_text(answer: &str) -> bool {
    answer.trim().to_uppercase().starts_with("YES")
}

#[derive(Debug, Clone)]
pub struct GameImage {
    pub original_path: PathBuf,
    pub data: Vec<u8>,
    pub encrypted: bool,
    /// `img/<folder>/<file>` (with `/`), the key of the caches.
    pub relative_path: String,
}

pub fn gtool_dir(game_dir: &Path) -> PathBuf {
    game_dir.join("GTool_Translation")
}

/// The game folder of a project / `www` / `data` folder.
pub fn game_dir_of(folder: &Path) -> PathBuf {
    let name = folder.file_name().map(|n| n.to_string_lossy().to_ascii_lowercase()).unwrap_or_default();
    if name == "data" {
        let parent = folder.parent().unwrap_or(folder);
        if parent.file_name().map(|n| n.to_string_lossy().eq_ignore_ascii_case("www")).unwrap_or(false) {
            return parent.parent().unwrap_or(parent).to_path_buf();
        }
        return parent.to_path_buf();
    }
    if name == "www" {
        return folder.parent().unwrap_or(folder).to_path_buf();
    }
    folder.to_path_buf()
}

/// `game/www/img` or `game/img`.
pub fn img_root(game_dir: &Path) -> Option<PathBuf> {
    [game_dir.join("www").join("img"), game_dir.join("img")].into_iter().find(|p| p.is_dir())
}

/// `data/System.json`'s `encryptionKey` when `hasEncryptedImages` is on.
pub fn encryption_key(data_dir: &Path) -> Option<String> {
    let text = std::fs::read_to_string(data_dir.join("System.json")).ok()?;
    let v: Value = serde_json::from_str(text.trim_start_matches('\u{feff}')).ok()?;
    if !v.get("hasEncryptedImages").map(truthy).unwrap_or(false) {
        return None;
    }
    v.get("encryptionKey").and_then(|k| k.as_str()).filter(|k| !k.is_empty()).map(String::from)
}

fn truthy(v: &Value) -> bool {
    match v {
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().map(|f| f != 0.0).unwrap_or(false),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
        Value::Null => false,
    }
}

/// The key as 16 bytes (hex padded with 0 / cut to 32 digits).
pub fn key_bytes(hex_key: &str) -> Result<[u8; 16]> {
    let mut padded: String = hex_key.chars().take(32).collect();
    while padded.len() < 32 {
        padded.push('0');
    }
    let mut out = [0u8; 16];
    for (i, byte) in out.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&padded[i * 2..i * 2 + 2], 16)
            .map_err(|_| anyhow::anyhow!("the encryption key is not hexadecimal"))?;
    }
    Ok(out)
}

/// `decrypt_rpgmv_image`: drop the 16-byte header, XOR the next 16 bytes with the key.
pub fn decrypt(data: &[u8], key: &str) -> Result<Vec<u8>> {
    if data.len() < 32 {
        bail!("File too small to be encrypted");
    }
    let k = key_bytes(key)?;
    let body = &data[16..];
    let mut out: Vec<u8> = body[..16].iter().zip(k.iter()).map(|(b, k)| b ^ k).collect();
    out.extend_from_slice(&body[16..]);
    Ok(out)
}

/// `encrypt_to_rpgmv`: the header, the first 16 bytes XORed with the key, the rest.
pub fn encrypt(png: &[u8], key: &str) -> Result<Vec<u8>> {
    let k = key_bytes(key)?;
    let mut out = RPGMV_HEADER.to_vec();
    out.extend(png.iter().take(16).zip(k.iter()).map(|(b, k)| b ^ k));
    if png.len() > 16 {
        out.extend_from_slice(&png[16..]);
    }
    Ok(out)
}

/// `fnmatch` with `*` and `?`, case-insensitive.
pub fn glob_match(name: &str, pattern: &str) -> bool {
    fn go(n: &[char], p: &[char]) -> bool {
        match p.first() {
            None => n.is_empty(),
            Some('*') => (0..=n.len()).any(|i| go(&n[i..], &p[1..])),
            Some('?') => !n.is_empty() && go(&n[1..], &p[1..]),
            Some(c) => n.first() == Some(c) && go(&n[1..], &p[1..]),
        }
    }
    let n: Vec<char> = name.to_lowercase().chars().collect();
    let p: Vec<char> = pattern.to_lowercase().chars().collect();
    go(&n, &p)
}

/// `GTool_Translation/settings.json`'s `imageTranslation`: `(scan folders, skip patterns)`.
pub fn image_settings(game_dir: &Path) -> (Vec<String>, Vec<String>) {
    let block = std::fs::read_to_string(gtool_dir(game_dir).join("settings.json"))
        .ok()
        .and_then(|t| serde_json::from_str::<Value>(&t).ok())
        .and_then(|v| v.get("imageTranslation").cloned())
        .unwrap_or(Value::Null);
    let list = |key: &str| -> Option<Vec<String>> {
        block.get(key).and_then(|v| v.as_array()).map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect())
    };
    (
        list("scanDirectories").unwrap_or_else(|| SCAN_DIRS.iter().map(|s| s.to_string()).collect()),
        list("skipPatterns").unwrap_or_default(),
    )
}

/// `discover_translatable_images`: the images of the scanned `img/` folders, decrypted.
/// Returns the images and the files that could not be read (`(relative path, error)`).
pub fn discover(game_dir: &Path, key: Option<&str>) -> (Vec<GameImage>, Vec<(String, String)>) {
    let mut found = Vec::new();
    let mut errors = Vec::new();
    let Some(root) = img_root(game_dir) else {
        return (found, errors);
    };
    let (dirs, skip) = image_settings(game_dir);
    for sub in dirs {
        let dir = root.join(&sub);
        let Ok(rd) = std::fs::read_dir(&dir) else { continue };
        let mut names: Vec<String> = rd.flatten().map(|e| e.file_name().to_string_lossy().into_owned()).collect();
        names.sort();
        for name in names {
            let ext = Path::new(&name).extension().map(|e| e.to_string_lossy().to_ascii_lowercase()).unwrap_or_default();
            let is_enc = ENCRYPTED_EXT.contains(&ext.as_str());
            if !is_enc && !PLAIN_EXT.contains(&ext.as_str()) {
                continue;
            }
            if skip.iter().any(|p| glob_match(&name, p)) {
                continue;
            }
            let path = dir.join(&name);
            let rel = format!("img/{sub}/{name}");
            let read = std::fs::read(&path).map_err(anyhow::Error::from).and_then(|bytes| match (is_enc, key) {
                (true, Some(k)) => decrypt(&bytes, k).map(|d| (d, true)),
                _ => Ok((bytes, false)),
            });
            match read {
                Ok((data, encrypted)) => found.push(GameImage { original_path: path, data, encrypted, relative_path: rel }),
                Err(e) => errors.push((rel, e.to_string())),
            }
        }
    }
    (found, errors)
}

fn read_json(path: &Path) -> Map<String, Value> {
    std::fs::read_to_string(path)
        .ok()
        .and_then(|t| serde_json::from_str::<Value>(&t).ok())
        .and_then(|v| v.as_object().cloned())
        .unwrap_or_default()
}

fn write_json(path: &Path, value: &Value) -> Result<()> {
    if let Some(p) = path.parent() {
        std::fs::create_dir_all(p)?;
    }
    std::fs::write(path, serde_json::to_string_pretty(value)?)?;
    Ok(())
}

pub fn scan_cache_path(game_dir: &Path) -> PathBuf {
    gtool_dir(game_dir).join("image_scan_cache.json")
}

/// `image_scan_cache.json`: relative path -> has text.
pub fn load_scan_cache(game_dir: &Path) -> Map<String, Value> {
    read_json(&scan_cache_path(game_dir))
}

pub fn save_scan_cache(game_dir: &Path, cache: &Map<String, Value>) -> Result<()> {
    write_json(&scan_cache_path(game_dir), &Value::Object(cache.clone()))
}

pub fn md5_hex(data: &[u8]) -> String {
    let digest = Md5::digest(data);
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

fn progress_path(game_dir: &Path) -> PathBuf {
    gtool_dir(game_dir).join("progress.json")
}

/// `_is_image_already_translated`: translated before, and the image is the same (MD5).
pub fn already_translated(game_dir: &Path, image: &GameImage) -> bool {
    let progress = read_json(&progress_path(game_dir));
    let Some(record) = progress.get("__images__").and_then(|i| i.get(&image.relative_path)) else {
        return false;
    };
    record.get("status").and_then(|s| s.as_str()) == Some("translated")
        && record.get("hash").and_then(|h| h.as_str()) == Some(md5_hex(&image.data).as_str())
}

/// `update_image_progress`: `__images__[relative path] = {status, hash}` in `progress.json`.
pub fn record_progress(game_dir: &Path, image: &GameImage, status: &str) -> Result<()> {
    let path = progress_path(game_dir);
    let mut progress = read_json(&path);
    let images = progress.entry("__images__").or_insert_with(|| json!({}));
    if !images.is_object() {
        *images = json!({});
    }
    images[&image.relative_path] = json!({ "status": status, "hash": md5_hex(&image.data) });
    write_json(&path, &Value::Object(progress))
}

/// `backup_game_image`: the original file into `originals_backup/<relative path>` (once).
pub fn backup(game_dir: &Path, image: &GameImage) -> Result<bool> {
    let target = gtool_dir(game_dir).join("originals_backup").join(&image.relative_path);
    if target.exists() {
        return Ok(false);
    }
    if let Some(p) = target.parent() {
        std::fs::create_dir_all(p)?;
    }
    std::fs::copy(&image.original_path, &target)?;
    Ok(true)
}

/// `translated_images/<relative path>.png`: where the generated picture is kept.
pub fn translated_path(game_dir: &Path, image: &GameImage) -> PathBuf {
    let rel = Path::new(&image.relative_path).with_extension("png");
    gtool_dir(game_dir).join("translated_images").join(rel)
}

/// The generated picture at the original's size (Lanczos) as PNG; unchanged when the size is the same.
pub fn fit_to_original(original: &[u8], generated: &[u8]) -> Result<Vec<u8>> {
    let orig = image::load_from_memory(original)?;
    let gen = image::load_from_memory(generated)?;
    let is_png = generated.starts_with(b"\x89PNG");
    if gen.width() == orig.width() && gen.height() == orig.height() && is_png {
        return Ok(generated.to_vec());
    }
    let fitted = if gen.width() == orig.width() && gen.height() == orig.height() {
        gen
    } else {
        gen.resize_exact(orig.width(), orig.height(), image::imageops::FilterType::Lanczos3)
    };
    let mut out = std::io::Cursor::new(Vec::new());
    fitted.write_to(&mut out, image::ImageFormat::Png)?;
    Ok(out.into_inner())
}

/// `inject_translated_image`: the translated picture over the game's file (encrypted again when
/// the original was).
pub fn inject(image: &GameImage, png: &[u8], key: Option<&str>) -> Result<()> {
    let bytes = match (image.encrypted, key) {
        (true, Some(k)) => encrypt(png, k)?,
        _ => png.to_vec(),
    };
    std::fs::write(&image.original_path, bytes)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rpgmv_images_round_trip() {
        let png: Vec<u8> = (0u8..40).collect();
        let key = "d41d8cd98f00b204e9800998ecf8427e";
        let enc = encrypt(&png, key).unwrap();
        assert_eq!(&enc[..16], &RPGMV_HEADER);
        assert_ne!(&enc[16..32], &png[..16]);
        assert_eq!(decrypt(&enc, key).unwrap(), png);
        // a short key is padded with zeros
        assert_eq!(key_bytes("ff").unwrap()[0], 0xff);
        assert_eq!(key_bytes("ff").unwrap()[1], 0);
    }

    #[test]
    fn images_are_found_skipped_and_tracked() {
        let dir = tempfile::tempdir().unwrap();
        let game = dir.path();
        std::fs::create_dir_all(game.join("www/img/pictures")).unwrap();
        std::fs::create_dir_all(game.join("www/img/faces")).unwrap();
        std::fs::create_dir_all(game.join("www/data")).unwrap();
        std::fs::write(game.join("www/img/pictures/title.png"), b"plain").unwrap();
        std::fs::write(game.join("www/img/pictures/battle_bg.png"), b"x").unwrap();
        std::fs::write(game.join("www/img/pictures/notes.txt"), b"x").unwrap();
        std::fs::write(game.join("www/img/faces/actor.png"), b"x").unwrap();
        assert_eq!(game_dir_of(&game.join("www/data")), game.to_path_buf());
        std::fs::create_dir_all(gtool_dir(game)).unwrap();
        std::fs::write(
            gtool_dir(game).join("settings.json"),
            r#"{"imageTranslation":{"scanDirectories":["pictures"],"skipPatterns":["*battle*"]}}"#,
        )
        .unwrap();
        let (images, errors) = discover(game, None);
        assert!(errors.is_empty());
        assert_eq!(images.len(), 1);
        assert_eq!(images[0].relative_path, "img/pictures/title.png");
        assert!(!already_translated(game, &images[0]));
        record_progress(game, &images[0], "translated").unwrap();
        assert!(already_translated(game, &images[0]));
        assert!(backup(game, &images[0]).unwrap());
        assert!(!backup(game, &images[0]).unwrap());
        assert!(translated_path(game, &images[0]).ends_with("translated_images/img/pictures/title.png"));
        assert!(filter_says_text(" yes.") && !filter_says_text("No"));
        assert!(glob_match("Battle_BG.png", "*battle*") && !glob_match("title.png", "*battle*"));
    }

    #[test]
    fn system_json_names_the_key() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("System.json"), r#"{"hasEncryptedImages":true,"encryptionKey":"abc"}"#).unwrap();
        assert_eq!(encryption_key(dir.path()).as_deref(), Some("abc"));
        std::fs::write(dir.path().join("System.json"), r#"{"hasEncryptedImages":false,"encryptionKey":"abc"}"#).unwrap();
        assert_eq!(encryption_key(dir.path()), None);
    }
}
