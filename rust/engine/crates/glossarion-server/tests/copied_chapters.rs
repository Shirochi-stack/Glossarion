//! Pages PySide6 copies instead of translating are recorded, counted and shown the way PySide6 does
//! (`TransateKRtoEN.py` image-only / empty paths, `progress_core._progress_display_status`):
//! - a cover / image-only page: `completed`, model `COPIED`, shown Completed with COPIED;
//! - an empty page: `completed_empty`, no model, shown Completed;
//! both copied before the first chapter is sent in batch mode (PySide6's batch queue pass), counted
//! as completed, never
//! sent on a later run, and back to Pending (and copied again) after Retranslate.

use axum::extract::State;
use axum::response::IntoResponse;
use axum::routing::post;
use axum::{Json, Router};
use glossarion_server::start_server;
use serde_json::{json, Value};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

#[derive(Clone, Default)]
struct Mock {
    /// user prompts received
    calls: Arc<Mutex<Vec<String>>>,
    /// (progress URL, token) of the app under test, set once it runs
    app: Arc<Mutex<Option<(String, String)>>>,
    /// the progress rows (href, status, model) seen when the first request arrived
    at_first_call: Arc<Mutex<Option<Vec<(String, String, String)>>>>,
}

fn rows_of(prog: &Value) -> Vec<(String, String, String)> {
    prog["chapters"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|c| c["key"] != "metadata.json")
        .map(|c| {
            (
                c["source_href"].as_str().unwrap_or("").rsplit('/').next().unwrap_or("").to_string(),
                c["status"].as_str().unwrap_or("").to_string(),
                c["model"].as_str().unwrap_or("").to_string(),
            )
        })
        .collect()
}

async fn mock_chat(State(m): State<Mock>, Json(body): Json<Value>) -> impl IntoResponse {
    let user = body["messages"]
        .as_array()
        .map(|msgs| msgs.iter().filter(|x| x["role"] == "user").filter_map(|x| x["content"].as_str()).collect::<Vec<_>>().join("\n"))
        .unwrap_or_default();
    // an image-only page's title-only request gets its <title> back
    let title_only = user.contains("<title>") && !user.contains("<p>");
    let n = {
        let mut calls = m.calls.lock().unwrap();
        calls.push(user);
        calls.len()
    };
    let first = n == 1;
    let app = m.app.lock().unwrap().clone();
    if let (true, Some((url, token))) = (first, app) {
        let prog: Value = reqwest::Client::new().get(url).bearer_auth(token).send().await.unwrap().json().await.unwrap();
        *m.at_first_call.lock().unwrap() = Some(rows_of(&prog));
    }
    let text = if title_only {
        "<title>Front Cover</title>".to_string()
    } else {
        format!(
            "<h1>Chapter {n}</h1><p>On day {n} Lin Feng walked through the great gate of the Heavenly Sword Sect and saw many disciples practising their swordplay in the wide courtyard.</p>"
        )
    };
    Json(json!({
        "id": "c", "object": "chat.completion", "model": "m",
        "choices": [{ "index": 0, "message": { "role": "assistant", "content": text }, "finish_reason": "stop" }],
        "usage": { "prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20 }
    }))
}

/// A source EPUB: two text chapters, then a cover-style picture page, then an empty spacer page. With
/// Batch Size 2 in Direct batching the copied pages are in the second group, so only a queue pass
/// copies them before the first request goes out.
fn book_epub(path: &Path) {
    let mut zw = zip::ZipWriter::new(std::fs::File::create(path).unwrap());
    let o = zip::write::SimpleFileOptions::default();
    let mut put = |name: &str, body: &[u8]| {
        zw.start_file(name, o).unwrap();
        zw.write_all(body).unwrap();
    };
    put("mimetype", b"application/epub+zip");
    put(
        "META-INF/container.xml",
        br#"<?xml version="1.0"?><container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container"><rootfiles><rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/></rootfiles></container>"#,
    );
    put(
        "OEBPS/content.opf",
        br#"<?xml version="1.0"?><package xmlns="http://www.idpf.org/2007/opf" version="3.0"><metadata xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:title>Mist</dc:title></metadata><manifest><item id="img" href="Images/cover.jpg" media-type="image/jpeg" properties="cover-image"/><item id="ch1" href="Text/chapter0001.xhtml" media-type="application/xhtml+xml"/><item id="ch2" href="Text/chapter0002.xhtml" media-type="application/xhtml+xml"/><item id="cover" href="Text/cover.xhtml" media-type="application/xhtml+xml"/><item id="blank" href="Text/blank0001.xhtml" media-type="application/xhtml+xml"/></manifest><spine><itemref idref="ch1"/><itemref idref="ch2"/><itemref idref="cover"/><itemref idref="blank"/></spine></package>"#,
    );
    put("OEBPS/Images/cover.jpg", &[0xFF, 0xD8, 0xFF, 0xE0, 0, 0x10, b'J', b'F', b'I', b'F', 0, 0xFF, 0xD9]);
    put(
        "OEBPS/Text/chapter0001.xhtml",
        "<?xml version=\"1.0\" encoding=\"utf-8\"?><html xmlns=\"http://www.w3.org/1999/xhtml\"><head><title>第一章</title></head><body><h1>第一章</h1><p>林风走进了天剑宗的大门，看见许多弟子正在宽阔的庭院里练剑。</p></body></html>".as_bytes(),
    );
    put(
        "OEBPS/Text/chapter0002.xhtml",
        "<?xml version=\"1.0\" encoding=\"utf-8\"?><html xmlns=\"http://www.w3.org/1999/xhtml\"><head><title>第二章</title></head><body><h1>第二章</h1><p>第二天，林风在藏经阁里读了一整天的剑谱，直到夜深人静。</p></body></html>".as_bytes(),
    );
    put(
        "OEBPS/Text/cover.xhtml",
        br#"<?xml version="1.0" encoding="utf-8"?><html xmlns="http://www.w3.org/1999/xhtml"><head><title>Cover</title></head><body><div class="cover"><img src="../Images/cover.jpg" alt="cover"/></div></body></html>"#,
    );
    put(
        "OEBPS/Text/blank0001.xhtml",
        br#"<?xml version="1.0" encoding="utf-8"?><html xmlns="http://www.w3.org/1999/xhtml"><head><title></title></head><body><p> </p></body></html>"#,
    );
    zw.finish().unwrap();
}

async fn get(client: &reqwest::Client, url: &str, token: &str) -> Value {
    client.get(url).bearer_auth(token).send().await.unwrap().json().await.unwrap()
}

async fn run_translate(client: &reqwest::Client, base: &str, token: &str, epub: &Path) {
    let job: Value = client
        .post(format!("{base}/api/jobs"))
        .bearer_auth(token)
        .json(&json!({ "kind": "translate", "inputs": [epub.to_string_lossy()], "params": { "mode": "translate_only" } }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let id = job["id"].as_str().unwrap().to_string();
    for _ in 0..400 {
        let snap = get(client, &format!("{base}/api/jobs"), token).await;
        if let Some(found) = snap["history"].as_array().and_then(|h| h.iter().find(|j| j["id"].as_str() == Some(id.as_str())).cloned()) {
            assert_eq!(found["state"], "done", "{found}");
            return;
        }
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    }
    panic!("translation job did not finish");
}

fn row<'a>(rows: &'a [(String, String, String)], file: &str) -> &'a (String, String, String) {
    rows.iter().find(|r| r.0 == file).unwrap_or_else(|| panic!("{file} missing from {rows:?}"))
}

struct App {
    _tmp: tempfile::TempDir,
    mock: Mock,
    client: reqwest::Client,
    base: String,
    token: String,
    epub: PathBuf,
    book_id: String,
    folder: PathBuf,
    progress_url: String,
    tasks: Vec<tokio::task::AbortHandle>,
}

impl Drop for App {
    fn drop(&mut self) {
        for t in &self.tasks {
            t.abort();
        }
    }
}

/// The app under test with a mock provider, `settings` applied and the sample book imported.
async fn app_with(settings: Value) -> App {
    let tmp = tempfile::tempdir().unwrap();
    let mock = Mock::default();
    let app = Router::new().route("/v1/chat/completions", post(mock_chat)).with_state(mock.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let mock_url = format!("http://{}/v1", listener.local_addr().unwrap());
    let mock_task = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let token = "copied".to_string();
    let (addr, server_task) = start_server(tmp.path(), "127.0.0.1:0".parse().unwrap(), token.clone()).await.unwrap();
    let base = format!("http://{addr}");
    let client = reqwest::Client::new();
    let r = client
        .post(format!("{base}/api/providers"))
        .bearer_auth(&token)
        .json(&json!({
            "id": "mockllm", "name": "Mock", "adapter": "openai_compatible", "base_url": mock_url,
            "default_models": ["mockllm/test-1"], "route_prefixes": ["mockllm/"],
            "supports_streaming": false, "requires_api_key": true
        }))
        .send()
        .await
        .unwrap();
    assert!(r.status().is_success());
    let mut config = json!({
        "model": "mockllm/test-1", "delay": 0, "api_key": "sk-x", "auto_glossary_mode": "no_glossary",
        "enable_streaming": false
    });
    for (k, v) in settings.as_object().unwrap() {
        config[k] = v.clone();
    }
    client.patch(format!("{base}/api/config")).bearer_auth(&token).json(&config).send().await.unwrap();

    let epub = tmp.path().join("mist.epub");
    book_epub(&epub);
    let lib: Value = client
        .post(format!("{base}/api/library/import"))
        .bearer_auth(&token)
        .json(&json!({ "paths": [epub.to_string_lossy()] }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(lib["imported"].as_array().unwrap().len(), 1, "{lib}");
    let books = get(&client, &format!("{base}/api/library"), &token).await;
    let book_id = books["books"][0]["id"].as_str().unwrap().to_string();
    let folder = PathBuf::from(books["books"][0]["output_folder"].as_str().unwrap());
    let progress_url = format!("{base}/api/progress?folder={}", folder.to_string_lossy());
    *mock.app.lock().unwrap() = Some((progress_url.clone(), token.clone()));
    App {
        _tmp: tmp,
        mock,
        client,
        base,
        token,
        epub,
        book_id,
        folder,
        progress_url,
        tasks: vec![mock_task.abort_handle(), server_task.abort_handle()],
    }
}

#[tokio::test]
async fn copied_pages_are_recorded_counted_and_shown_like_pyside6() {
    let app = app_with(json!({ "batch_translation": true, "batch_size": 2, "batching_mode": "direct" })).await;
    let App { mock, client, base, token, epub, book_id, folder, progress_url, .. } = &app;
    let (base, token, progress_url) = (base.as_str(), token.as_str(), progress_url.as_str());

    let before = rows_of(&get(client, progress_url, token).await);
    assert_eq!(row(&before, "cover.xhtml").1, "pending");

    run_translate(client, base, token, epub).await;

    // Copied before the first request was sent (PySide6's batch queue pass), though they come after
    // the text chapters.
    let seen = mock.at_first_call.lock().unwrap().clone().expect("the text chapter was sent");
    assert_eq!(row(&seen, "cover.xhtml").1, "completed", "cover still pending when the first chapter went out: {seen:?}");
    assert_eq!(row(&seen, "blank0001.xhtml").1, "completed", "{seen:?}");

    let prog = get(client, progress_url, token).await;
    let rows = rows_of(&prog);
    eprintln!("after run: {rows:?}\nsummary: {}", prog["summary"]);
    // cover / image-only: Completed + COPIED; empty: Completed, no model (PySide6 records none)
    assert_eq!(row(&rows, "cover.xhtml").1, "completed");
    assert_eq!(row(&rows, "cover.xhtml").2, "COPIED");
    assert_eq!(row(&rows, "blank0001.xhtml").1, "completed");
    assert_eq!(row(&rows, "blank0001.xhtml").2, "");
    // counted as completed, never as pending
    assert!(prog["summary"]["pending"].as_u64().unwrap() <= 1, "only the metadata row may be pending: {}", prog["summary"]);
    assert!(rows.iter().all(|r| r.1 != "pending"), "{rows:?}");
    assert!(prog["summary"]["completed"].as_u64().unwrap() >= 2);
    // the copies are on disk, untouched
    let cover_out = std::fs::read_dir(folder)
        .unwrap()
        .flatten()
        .map(|e| e.path())
        .find(|p| std::fs::read_to_string(p).map(|t| t.contains("../Images/cover.jpg")).unwrap_or(false));
    assert!(cover_out.is_some(), "the cover page copy was not written");
    // neither copied page went to the model
    assert!(mock.calls.lock().unwrap().iter().all(|u| !u.contains("cover.jpg")), "the cover page was sent");
    let calls_after_first = mock.calls.lock().unwrap().len();

    // Resume: nothing is copied or sent again for them.
    run_translate(client, base, token, epub).await;
    let again = rows_of(&get(client, progress_url, token).await);
    assert_eq!(row(&again, "cover.xhtml").2, "COPIED");
    assert!(mock.calls.lock().unwrap()[calls_after_first..].iter().all(|u| !u.contains("cover.jpg")));

    // Retranslate Selected: back to Pending, then copied again on the next run.
    let cover_key = prog["chapters"].as_array().unwrap().iter().find(|c| c["source_href"].as_str().unwrap_or("").ends_with("cover.xhtml")).unwrap()["key"]
        .as_str()
        .unwrap()
        .to_string();
    let reset = client
        .post(format!("{base}/api/progress/reset"))
        .bearer_auth(token)
        .json(&json!({ "book_id": book_id, "keys": [cover_key] }))
        .send()
        .await
        .unwrap();
    assert!(reset.status().is_success());
    let after_reset = rows_of(&get(client, progress_url, token).await);
    assert_eq!(row(&after_reset, "cover.xhtml").1, "pending");
    assert_eq!(row(&after_reset, "cover.xhtml").2, "");
    run_translate(client, base, token, epub).await;
    let recopied = rows_of(&get(client, progress_url, token).await);
    assert_eq!(row(&recopied, "cover.xhtml").1, "completed");
    assert_eq!(row(&recopied, "cover.xhtml").2, "COPIED");

}

/// One chapter at a time (PySide6's sequential path) the pages are copied when the run reaches them,
/// with the same statuses; an image-only page whose <title> was translated records the model that
/// translated it, not COPIED (PySide6 sends the title as a normal translation request).
#[tokio::test]
async fn sequential_run_copies_in_order_and_a_translated_title_records_its_model() {
    let app = app_with(json!({ "batch_translation": false, "skip_title_tag_translation": false })).await;
    let (client, base, token, progress_url) = (&app.client, app.base.as_str(), app.token.as_str(), app.progress_url.as_str());

    run_translate(client, base, token, &app.epub).await;

    // sequential: nothing was copied before the first chapter went out
    let seen = app.mock.at_first_call.lock().unwrap().clone().expect("the text chapter was sent");
    assert_eq!(row(&seen, "cover.xhtml").1, "pending", "{seen:?}");

    let prog = get(client, progress_url, token).await;
    let rows = rows_of(&prog);
    eprintln!("after run: {rows:?}\nsummary: {}", prog["summary"]);
    assert_eq!(row(&rows, "cover.xhtml").1, "completed");
    assert_eq!(row(&rows, "cover.xhtml").2, "mockllm/test-1", "a translated <title> is model work, not a copy");
    assert_eq!(row(&rows, "blank0001.xhtml").1, "completed");
    assert_eq!(row(&rows, "blank0001.xhtml").2, "");
    assert!(rows.iter().all(|r| r.1 != "pending"), "{rows:?}");
    // the page went out as its <title> only, never with its picture
    let calls = app.mock.calls.lock().unwrap().clone();
    assert!(calls.iter().any(|u| u.contains("<title>Cover</title>") && !u.contains("cover.jpg")), "{calls:?}");
    assert!(calls.iter().all(|u| !u.contains("cover.jpg")));
    let cover = std::fs::read_dir(&app.folder)
        .unwrap()
        .flatten()
        .map(|e| e.path())
        .find_map(|p| std::fs::read_to_string(p).ok().filter(|t| t.contains("../Images/cover.jpg")))
        .expect("the cover page was written");
    assert!(cover.contains("Front Cover"), "{cover}");
}