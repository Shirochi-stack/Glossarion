//! Video inputs through the server: the two questions, transcription in parts that continues where it stopped, one
//! subtitle run per language with one glossary, the output, a language that fails, a run without ffmpeg, picture
//! subtitles read by a vision model, and the Progress manager's buttons. ffmpeg and ffprobe
//! are a small program built here (the "video" is the JSON ffprobe answers with); the real ones are tested in
//! `video_media.rs`.

use axum::body::Bytes;
use axum::extract::{DefaultBodyLimit, State};
use axum::http::StatusCode;
use axum::routing::post;
use axum::{Json, Router};
use base64::Engine as _;
use glossarion_server::start_server;
use serde_json::{json, Value};
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Duration;

const TOOL: &str = r#"
use std::io::Write;
fn main() {
    let args: Vec<String> = std::env::args().collect();
    let last = args.last().unwrap().clone();
    if args[0].to_lowercase().replace(".exe", "").ends_with("ffprobe") {
        return print!("{}", std::fs::read_to_string(last).unwrap());
    }
    let format = args.iter().rposition(|a| a == "-f").map(|at| args[at + 1].clone()).unwrap_or_default();
    match format.as_str() {
        "null" => eprintln!("[silencedetect] silence_start: 700\n[silencedetect] silence_end: 702 | silence_duration: 2"),
        "wav" => {
            let size = 800u32 * 32000;
            let mut out = Vec::from(&b"RIFF"[..]);
            out.extend((36 + size).to_le_bytes());
            out.extend(b"WAVEfmt \x10\0\0\0\x01\0\x01\0");
            out.extend(16000u32.to_le_bytes());
            out.extend(32000u32.to_le_bytes());
            out.extend(b"\x02\0\x10\0data");
            out.extend(size.to_le_bytes());
            out.resize(44 + size as usize, 0);
            std::fs::File::create(last).unwrap().write_all(&out).unwrap();
        }
        // a picture track: its events, then one picture for each
        "matroska" if last.ends_with("track.mks") => {
            let event = |at: u32, late: u32, rects: u32| {
                format!("{{\"pts_time\": \"{at}\", \"start_display_time\": {late}, \"num_rects\": {rects}}}")
            };
            let frames = [event(1, 0, 1), event(2, 0, 0), event(3, 100, 1), event(4, 0, 0), event(5, 0, 1), event(6, 0, 0)].join(",");
            std::fs::write(last, format!("{{\"frames\": [{frames}]}}")).unwrap()
        }
        "image2" => {
            let me = std::env::current_exe().unwrap();
            for at in ["1000", "3100", "5000"] {
                std::fs::copy(me.with_file_name(format!("{at}.png")), last.replace("%d", at)).unwrap();
            }
        }
        "srt" => std::fs::write(last, "1\n00:00:01,000 --> 00:00:02,000\nこんばんは\n").unwrap(),
        _ => std::fs::write(last, args.join("\n")).unwrap(),
    }
}
"#;

#[derive(Clone, Default)]
struct Mock {
    /// The language each translation asked for, and "glossary" with its language for a glossary request.
    chat: Arc<Mutex<Vec<String>>>,
    /// The size of each transcribed part; one after the first fails until `ready`.
    parts: Arc<Mutex<Vec<usize>>>,
    ready: Arc<Mutex<bool>>,
    /// `(model, prompts)` of each picture; the second one fails until `ready`, the third one has no text.
    pictures: Arc<Mutex<Vec<(String, String)>>>,
}

/// A picture of one line: the vision model of the mock tells them apart by their width.
fn picture(width: u32) -> Vec<u8> {
    let mut out = std::io::Cursor::new(Vec::new());
    let picture = image::RgbaImage::from_fn(200, 50, |x, y| image::Rgba([255, 255, 255, if x < width && y > 9 { 255 } else { 0 }]));
    picture.write_to(&mut out, image::ImageFormat::Png).unwrap();
    out.into_inner()
}

async fn read_picture(State(mock): State<Mock>, Json(body): Json<Value>) -> (StatusCode, Json<Value>) {
    let messages = body["messages"].as_array().unwrap();
    let parts = messages.last().unwrap()["content"].as_array().unwrap();
    let url = parts.iter().find_map(|p| p["image_url"]["url"].as_str()).unwrap();
    let png = base64::engine::general_purpose::STANDARD.decode(url.split_once(',').unwrap().1).unwrap();
    let width = image::load_from_memory(&png).unwrap().width();
    let (first, second) = (width < 150, width > 200);
    let user = parts.iter().find_map(|p| p["text"].as_str()).unwrap();
    let prompts = format!("{}|{user}", messages[0]["content"].as_str().unwrap());
    mock.pictures.lock().unwrap().push((body["model"].as_str().unwrap().into(), prompts));
    if second && !*mock.ready.lock().unwrap() {
        return (StatusCode::BAD_REQUEST, Json(json!({"error": {"message": "no such picture"}})));
    }
    let text = match (first, second) {
        (true, _) => "kon ban wa\nこんばんは",
        (_, true) => "さようなら",
        _ => "",
    };
    let answer = json!({"model": "llava", "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": text}}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}});
    (StatusCode::OK, Json(answer))
}

async fn chat(State(mock): State<Mock>, Json(body): Json<Value>) -> Json<Value> {
    let texts = |role: &str| -> String {
        let messages = body["messages"].as_array().unwrap().iter();
        messages.filter(|m| m["role"] == role).filter_map(|m| m["content"].as_str()).collect::<Vec<_>>().join("\n")
    };
    let (system, user) = (texts("system"), texts("user"));
    let content = if let Some(language) = ["TO English", "TO Korean", "TO French", "TO Spanish"].into_iter().find(|l| system.contains(l)) {
        mock.chat.lock().unwrap().push(format!("{} {}", &language[3..], system.contains("Aoi")));
        user.replace("こんにちは、アオイ", &format!("Hello {language}, Aoi")).replace("さようなら", "Bye").replace("こんばんは", "Evening")
    } else {
        let asked = ["English", "Spanish", "French"].into_iter().filter(|l| system.contains(l) || user.contains(l));
        mock.chat.lock().unwrap().push(format!("glossary {}", asked.collect::<Vec<_>>().join(" ")));
        r#"[{"source":"アオイ","translation":"Aoi","category":"character","gender":"female"}]"#.into()
    };
    Json(json!({"model": "mock", "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": content}}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}))
}

async fn transcribe(State(mock): State<Mock>, body: Bytes) -> (StatusCode, Json<Value>) {
    let mut parts = mock.parts.lock().unwrap();
    parts.push(body.len());
    let first = body.len() > 10_000_000;
    if !first && !*mock.ready.lock().unwrap() {
        return (StatusCode::BAD_REQUEST, Json(json!({"error": {"message": "no such file"}})));
    }
    let text = if first { "こんにちは、アオイ" } else { "さようなら" };
    (StatusCode::OK, Json(json!({"text": text, "language": "japanese", "segments": [{"start": 1.0, "end": 3.0, "text": text}]})))
}

struct Client {
    http: reqwest::Client,
    base: String,
}

impl Client {
    async fn get(&self, path: &str) -> Value {
        self.http.get(format!("{}{path}", self.base)).bearer_auth("t").send().await.unwrap().json().await.unwrap()
    }

    async fn post(&self, path: &str, body: Value) -> Value {
        self.http.post(format!("{}{path}", self.base)).bearer_auth("t").json(&body).send().await.unwrap().json().await.unwrap()
    }

    async fn job(&self, body: Value) -> String {
        let job = self.post("/api/jobs", body).await;
        job["id"].as_str().unwrap_or_else(|| panic!("{job}")).to_string()
    }

    /// The job once it is waiting for an answer to `kind`, or finished.
    async fn wait(&self, id: &str, kind: &str) -> Value {
        for _ in 0..1200 {
            let jobs = self.get("/api/jobs").await;
            let history = jobs["history"].as_array().cloned().unwrap_or_default();
            for job in std::iter::once(&jobs["current"]).chain(&history).filter(|j| j["id"] == id) {
                let state = job["state"].as_str().unwrap();
                if matches!(state, "done" | "failed" | "stopped") || (state == "waiting" && job["question"]["kind"] == kind) {
                    return job.clone();
                }
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        panic!("job {id} did not finish");
    }

    /// `(label, text, detail)` of a video's stages.
    async fn stages(&self, book: &str) -> Vec<String> {
        let page = self.get(&format!("/api/video/progress?book={book}")).await;
        let row = |s: &Value| format!("{} = {} {}", s["label"].as_str().unwrap(), s["text"].as_str().unwrap(), s["detail"].as_str().unwrap());
        page["stages"].as_array().unwrap_or_else(|| panic!("{page}")).iter().map(row).collect()
    }
}

fn build_tools(folder: &Path) {
    let source = folder.join("tool.rs");
    std::fs::write(&source, TOOL).unwrap();
    let suffix = std::env::consts::EXE_SUFFIX;
    let program = folder.join(format!("ffmpeg{suffix}"));
    let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
    assert!(std::process::Command::new(rustc).arg(&source).arg("-o").arg(&program).status().unwrap().success());
    std::fs::copy(&program, folder.join(format!("ffprobe{suffix}"))).unwrap();
    std::fs::write(folder.join("1000.png"), picture(60)).unwrap();
    std::fs::write(folder.join("3100.png"), picture(180)).unwrap();
    std::fs::write(folder.join("5000.png"), picture(120)).unwrap();
    let path = std::env::var_os("PATH").unwrap_or_default();
    let all = std::iter::once(folder.to_path_buf()).chain(std::env::split_paths(&path));
    std::env::set_var("PATH", std::env::join_paths(all).unwrap());
}

/// `subtitles`: the codec of its subtitle track, "" for none.
fn video(path: &Path, subtitles: &str) {
    let mut streams = vec![
        json!({"index": 0, "codec_type": "video", "codec_name": "h264"}),
        json!({"index": 1, "codec_type": "audio", "codec_name": "aac", "tags": {"language": "jpn"}}),
    ];
    if !subtitles.is_empty() {
        streams.push(json!({"index": 2, "codec_type": "subtitle", "codec_name": subtitles, "tags": {"language": "jpn"}}));
    }
    std::fs::write(path, json!({"format": {"duration": "800"}, "streams": streams}).to_string()).unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn videos_are_translated_into_every_language() {
    let tmp = tempfile::tempdir().unwrap();
    let programs = std::env::var_os("PATH").unwrap_or_default();
    std::env::set_var("PATH", ""); // no ffmpeg yet
    let mock = Mock::default();
    let app = Router::new()
        .route("/v1/chat/completions", post(chat))
        .route("/v1/audio/transcriptions", post(transcribe))
        .route("/vision/chat/completions", post(read_picture))
        .layer(DefaultBodyLimit::disable())
        .with_state(mock.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let mock_url = format!("http://{}/v1", listener.local_addr().unwrap());
    let vision_url = mock_url.replace("/v1", "/vision");
    tokio::spawn(async move { axum::serve(listener, app).await });

    let data = tmp.path().join("data");
    let (addr, _server) = start_server(&data, "127.0.0.1:0".parse().unwrap(), "t".into()).await.unwrap();
    let c = Client { http: reqwest::Client::new(), base: format!("http://{addr}") };
    c.post(
        "/api/providers",
        json!({"id": "mockllm", "name": "Mock", "adapter": "openai_compatible", "base_url": mock_url, "default_models": ["mockllm/test-1"],
            "route_prefixes": ["mockllm/"], "supports_streaming": true, "supports_reasoning": true, "requires_api_key": true}),
    )
    .await;
    let out = tmp.path().join("out");
    let config = json!({
        "model": "mockllm/test-1", "delay": 0, "api_key": "k", "enable_streaming": false, "batch_translation": false,
        "auto_glossary_mode": "balanced", "output_language": "Spanish", "glossary_target_language": "Spanish", "output_mode": "image",
        "active_profile": "Test", "prompt_profiles": {"Test": "TO {target_lang}. Keep the tags."},
        "output_directory": out, "use_transcription_keys": true,
        "transcription_keys": [{"provider": "custom", "model": "my-whisper", "api_key": "k", "custom_endpoint": mock_url, "use_individual_endpoint": true}],
    });
    c.http.patch(format!("{}/api/config", c.base)).bearer_auth("t").json(&config).send().await.unwrap();
    c.get("/api/download-confirm").await; // a window is there: the run asks

    let (ep01, ep02) = (tmp.path().join("ep01.mkv"), tmp.path().join("ep02.mkv"));
    video(&ep01, "");
    video(&ep02, "subrip");
    let talk = tmp.path().join("talk.srt");
    std::fs::write(&talk, "1\n00:00:01,000 --> 00:00:02,000\nこんばんは\n").unwrap();
    let imported = c.post("/api/library/import", json!({"paths": [ep01, ep02, talk]})).await;
    assert_eq!(imported["imported"].as_array().unwrap().len(), 3, "each file is a book of its own: {imported}");
    let library = c.get("/api/library").await;
    let books = library["books"].as_array().unwrap();
    let find = |name: &str| books.iter().find(|b| b["title"] == name).unwrap().clone();
    let (one, two) = (find("ep01"), find("ep02"));
    let (id, id2) = (one["id"].as_str().unwrap().to_string(), two["id"].as_str().unwrap().to_string());
    let folder = Path::new(one["output_folder"].as_str().unwrap()).to_path_buf();
    let folder2 = Path::new(two["output_folder"].as_str().unwrap()).to_path_buf();

    // ffmpeg can't be downloaded: the video fails and the book of the same run is translated
    std::env::set_var("HTTPS_PROXY", "http://127.0.0.1:9");
    let talk = find("talk")["id"].clone();
    let job = c.job(json!({"kind": "translate", "inputs": [id2, talk]})).await;
    let done = c.wait(&job, "").await;
    assert_eq!(done["state"], "failed", "{done}");
    assert!(done["error"].as_str().unwrap().contains("ffmpeg"), "{done}");
    let progress = c.get(&format!("/api/progress?book={}", talk.as_str().unwrap())).await;
    assert_eq!(progress["chapters"][0]["status"], "completed", "{progress}");
    assert_eq!(std::mem::take(&mut *mock.chat.lock().unwrap()), ["glossary Spanish", "Spanish false"]);
    std::env::remove_var("HTTPS_PROXY");
    std::env::set_var("PATH", programs);
    build_tools(tmp.path());

    // closing a question starts nothing
    let run = || json!({"kind": "translate", "inputs": [id, id2]});
    let job = c.job(run()).await;
    assert_eq!(c.wait(&job, "video_source").await["state"], "waiting");
    c.post(&format!("/api/jobs/{job}/answer"), json!({"answer": null})).await;
    c.wait(&job, "").await;
    assert!(mock.parts.lock().unwrap().is_empty() && mock.chat.lock().unwrap().is_empty());

    // ep02 has subtitles, ep01 only speech
    let job = c.job(run()).await;
    let question = c.wait(&job, "video_source").await["question"].clone();
    assert_eq!((&question["name"], &question["others"]), (&json!("ep02.mkv"), &json!(true)));
    let choice = question["rows"][0]["choice"].clone();
    c.post(&format!("/api/jobs/{job}/answer"), json!({"answer": {"choice": choice, "other_language": "auto", "dont_ask": false}})).await;
    let question = c.wait(&job, "video_options").await["question"].clone();
    assert_eq!(question["transcribe"], true, "for ep01");
    let answer = json!({"backend": "api", "audio_language": "ja", "output_mode": "mux", "languages": ["English", "Korean"], "dont_ask": true});
    c.post(&format!("/api/jobs/{job}/answer"), json!({"answer": answer})).await;
    let done = c.wait(&job, "").await;
    assert_eq!(done["state"], "failed", "{done}");
    assert!(done["error"].as_str().unwrap().contains("ep01.mkv: 1 of 2 audio parts could not be transcribed."), "{done}");
    assert_eq!(
        c.stages(&id2).await,
        [
            "Subtitles (Japanese) = Taken from the file ep02.srt",
            "English = Done ep02.en.srt",
            "Korean = Done ep02.ko.srt",
            "Output: Video with translated subtitles added (no re-encode) = Video written ep02.translated.mkv",
        ]
    );
    assert!(std::fs::read_to_string(folder2.join("ep02.en.srt")).unwrap().contains("Evening"));
    let mux = std::fs::read_to_string(folder2.join("ep02.translated.mkv")).unwrap();
    assert!(mux.contains("ep02.en.srt") && mux.contains("ep02.ko.srt"), "{mux}");
    let progress = c.get(&format!("/api/progress?book={id2}")).await;
    let row = progress["chapters"].as_array().unwrap().iter().find(|r| r["key"] == "1").unwrap();
    assert_eq!((&row["status"], &row["output_file"]), (&json!("completed"), &json!("ep02.translated.mkv")));

    // the next run asks nothing and sends the missing part only; both languages use the names of the first
    assert_eq!(mock.parts.lock().unwrap().len(), 2);
    *mock.ready.lock().unwrap() = true;
    mock.chat.lock().unwrap().clear();
    let job = c.job(run()).await;
    let done = c.wait(&job, "").await;
    assert_eq!(done["state"], "done", "{done}");
    assert_eq!(mock.parts.lock().unwrap().len(), 3);
    assert_eq!(*mock.chat.lock().unwrap(), ["glossary English", "English true", "Korean true"], "the names are in the first language");
    let stages = c.stages(&id).await;
    assert_eq!(
        stages[..4],
        [
            "Subtitles (Japanese) = Transcribed ep01.srt",
            "Audio part 1 · 0:00 to 11:41 = Done 1 lines",
            "Audio part 2 · 11:41 to 13:20 = Done 1 lines",
            "English = Done ep01.en.srt",
        ]
    );
    let korean = std::fs::read_to_string(folder.join("ep01.ko.srt")).unwrap();
    assert!(korean.contains("00:00:01,000 -->") && korean.contains("Hello TO Korean") && korean.contains("00:11:42,000 -->"), "{korean}");
    assert!(folder.join("ep01.ja.srt").is_file(), "the transcript");
    assert_eq!(c.get("/api/library").await["books"].as_array().unwrap().len(), 3, "the languages are not books of their own");

    // the Progress manager: a language again, a part again, the output again
    let calls = |mock: &Mock| std::mem::take(&mut *mock.chat.lock().unwrap());
    calls(&mock);
    assert_eq!(c.post("/api/video/retranslate", json!({"book": id, "tag": "ko"})).await["ok"], true);
    assert!(c.stages(&id).await[4].starts_with("Korean = Pending"));
    let again = json!({"kind": "translate", "inputs": [id]});
    assert_eq!(c.wait(&c.job(again.clone()).await, "").await["state"], "done");
    assert_eq!(calls(&mock), ["Korean true"]);

    let page = c.get(&format!("/api/video/progress?book={id}")).await;
    let english = page["stages"][3]["book_id"].as_str().unwrap().to_string();
    let progress = c.get(&format!("/api/progress?book={english}")).await;
    assert!(progress["chapters"].as_array().unwrap().iter().any(|r| r["key"] == "1" && r["status"] == "completed"), "{progress}");
    let batch = json!({"kind": "retranslate", "inputs": [english], "params": {"chapter_keys": ["1"]}});
    assert_eq!(c.wait(&c.job(batch).await, "").await["state"], "done");
    assert_eq!(calls(&mock), ["English true"], "a batch of one language");

    assert_eq!(c.post("/api/video/retranscribe", json!({"book": id, "parts": [1]})).await["ok"], true);
    assert_eq!(c.wait(&c.job(again.clone()).await, "").await["state"], "done");
    assert_eq!(mock.parts.lock().unwrap().len(), 4);
    assert_eq!(calls(&mock), ["English true", "Korean true"], "the batch that covers the part");

    std::fs::remove_file(folder.join("ep01.translated.mkv")).unwrap();
    std::fs::remove_file(folder.join("ep01.en.srt")).unwrap();
    let job = c.post("/api/video/output", json!({"book": id})).await;
    assert_eq!(c.wait(job["id"].as_str().unwrap(), "").await["state"], "done");
    assert!(folder.join("ep01.translated.mkv").is_file() && folder.join("ep01.en.srt").is_file());
    assert!(calls(&mock).is_empty());

    // a batch set back to pending on the language's page shows on the video's page too
    let korean = page["stages"][4]["book_id"].as_str().unwrap();
    c.post("/api/progress/reset", json!({"folder": korean, "keys": ["1"], "delete_files": true})).await;
    let stages = c.stages(&id).await;
    assert!(stages[3].starts_with("English = Done") && stages[4].starts_with("Korean = Pending"), "{stages:?}");
    assert_eq!(c.wait(&c.job(again.clone()).await, "").await["state"], "done");
    assert_eq!(calls(&mock), ["Korean true"]);
    assert_eq!(c.get("/api/video/backends").await["backends"][1][1], "With an API key (Transcription Keys): my-whisper");

    // nothing is left to do
    assert_eq!(c.wait(&c.job(again).await, "").await["state"], "done");
    assert!(calls(&mock).is_empty());
    assert_eq!(mock.parts.lock().unwrap().len(), 4);

    // the output again with a style: MKV files keep all of it, and the font goes along
    let style = tmp.path().join("mine.ass");
    std::fs::write(&style, "[V4+ Styles]\nFormat: Name, Fontname, Fontsize\nStyle: Mine,Noto Sans,20\n[Events]\n").unwrap();
    let styles = c.post("/api/video/style/load", json!({"path": style})).await;
    assert_eq!(styles["styles"][0][0], "Mine", "{styles}");
    let line = styles["styles"][0][1].as_str().unwrap();
    assert!(line.starts_with("Style: Mine,Noto Sans,75,"), "sized for 1080 lines: {line}");
    let answer = c.post("/api/video/style/font", json!({"path": style})).await;
    assert!(answer.to_string().contains("mine.ass is not a font file that can be read."), "{answer}");
    let look = |mode: &str| json!({"video_subtitle_style_mode": mode, "video_subtitle_style": line, "video_subtitle_font_file": style});
    let set = |values: Value| c.http.patch(format!("{}/api/config", c.base)).bearer_auth("t").json(&values).send();
    set(look("custom")).await.unwrap();
    let job = c.post("/api/video/output", json!({"book": id})).await;
    assert_eq!(c.wait(job["id"].as_str().unwrap(), "").await["state"], "done");
    assert!(std::fs::read_to_string(folder.join("ep01.en.ass")).unwrap().contains("Style: Default,Noto Sans,75,"));
    assert!(!folder.join("ep01.en.srt").exists() && folder.join("en").join("ep01.en.srt").is_file());
    let mux = std::fs::read_to_string(folder.join("ep01.translated.mkv")).unwrap();
    assert!(mux.contains("ep01.en.ass") && mux.contains("mine.ass"), "{mux}");
    set(look("keep")).await.unwrap();

    // a language that fails (its file can't be written) stops neither the next one nor the output
    std::fs::create_dir_all(folder2.join("ep02.fr.srt/in the way")).unwrap();
    assert_eq!(c.post("/api/video/retranslate", json!({"book": id2, "tag": "ko"})).await["ok"], true);
    let config = json!({"video_output_languages": ["French", "Korean"]});
    c.http.patch(format!("{}/api/config", c.base)).bearer_auth("t").json(&config).send().await.unwrap();
    let done = c.wait(&c.job(json!({"kind": "translate", "inputs": [id2]})).await, "").await;
    assert_eq!(done["state"], "failed", "{done}");
    assert!(done["error"].as_str().unwrap().contains("ep02.fr.srt"), "{done}");
    let words = calls(&mock).iter().map(|c| c.replace(" true", "").replace(" false", "")).collect::<Vec<_>>();
    assert_eq!(words, ["glossary French", "French", "Korean"]);
    let stages = c.stages(&id2).await;
    assert!(stages[1].starts_with("French = Failed") && stages[1].contains("ep02.fr.srt"), "{stages:?}");
    assert_eq!(stages[2], "Korean = Done ep02.ko.srt");
    assert!(stages[3].ends_with("Video written ep02.translated.mkv"), "{stages:?}");
    let mux = std::fs::read_to_string(folder2.join("ep02.translated.mkv")).unwrap();
    assert!(mux.contains("ep02.ko.srt") && !mux.contains("ep02.fr.srt"), "{mux}");

    // picture subtitles: read with the vision models of Vision Keys (it takes any model); the next run reads only what failed
    let models = c.get("/api/video/ocr/models").await;
    assert_eq!(models["models"][0][0], "auto", "{models}");
    assert_eq!(c.post("/api/video/ocr/custom", json!({"id": "owner/name"})).await["model"], "hf:owner/name");
    let refused = c.post("/api/video/ocr/custom", json!({"id": "name"})).await;
    assert!(refused.to_string().contains("owner/name or owner/name/folder"), "{refused}");
    let ep03 = tmp.path().join("ep03.mkv");
    video(&ep03, "hdmv_pgs_subtitle");
    c.post("/api/library/import", json!({"paths": [ep03]})).await;
    let library = c.get("/api/library").await;
    let three = library["books"].as_array().unwrap().iter().find(|b| b["title"] == "ep03").unwrap();
    let id3 = three["id"].as_str().unwrap();
    let folder3 = Path::new(three["output_folder"].as_str().unwrap());
    let key = |model: &str| {
        json!({"provider": "custom", "model": model, "api_key": "k", "custom_endpoint": vision_url, "use_individual_endpoint": true})
    };
    set(json!({
        "video_subtitle_ask_again": true, "video_output_languages": ["Korean"], "video_ocr_model": "pool", "video_ocr_workers": 1,
        "video_ocr_system_prompt": "Read.", "video_ocr_user_prompt": "The text:", "max_retries": 1,
        "use_qa_scan_keys": true, "qa_scan_keys": [key("llava"), key("deepseek-chat"), key("llava-13b")],
    }))
    .await
    .unwrap();
    *mock.ready.lock().unwrap() = false;
    let read = |mock: &Mock| std::mem::take(&mut *mock.pictures.lock().unwrap()).len();
    let run = json!({"kind": "translate", "inputs": [id3]});
    let job = c.job(run.clone()).await;
    let question = c.wait(&job, "video_source").await["question"].clone();
    let row = &question["rows"][0];
    assert_eq!(row["label"], "Track 2 · Japanese · PGS · Read with OCR (picture subtitles)");
    assert_eq!((&row["choice"]["kind"], &question["selected"]), (&json!("ocr"), &row["choice"]));
    let answer = json!({"choice": row["choice"], "other_language": "auto", "dont_ask": true});
    c.post(&format!("/api/jobs/{job}/answer"), json!({"answer": answer})).await;
    let question = c.wait(&job, "video_options").await["question"].clone();
    assert_eq!(question["transcribe"], false, "{question}");
    let answer = json!({"output_mode": "files", "languages": ["Korean"], "dont_ask": true});
    c.post(&format!("/api/jobs/{job}/answer"), json!({"answer": answer})).await;
    let done = c.wait(&job, "").await;
    assert_eq!(done["state"], "failed", "{done}");
    assert_eq!(mock.pictures.lock().unwrap()[0], ("llava".to_string(), "Read.|The text:".to_string()), "nothing else is in the request");
    assert!(read(&mock) >= 2 && calls(&mock).is_empty());
    let stages = c.stages(id3).await;
    assert!(stages[1].starts_with("Subtitle pictures = Failed 2 of 3 read, 1 failed: "), "{stages:?}");

    *mock.ready.lock().unwrap() = true;
    assert_eq!(c.wait(&c.job(run.clone()).await, "").await["state"], "done");
    assert_eq!(read(&mock), 1);
    let stages = c.stages(id3).await;
    assert_eq!(stages[..2], ["Subtitles (Japanese) = Read with OCR ep03.srt", "Subtitle pictures = Done 3 of 3 read"]);
    let korean = std::fs::read_to_string(folder3.join("ep03.ko.srt")).unwrap();
    assert!(korean.contains("00:00:01,000 --> 00:00:02,000\nEvening") && korean.contains("00:00:03,100 --> 00:00:04,000\nBye"), "{korean}");
    assert_eq!(korean.matches("-->").count(), 2, "the picture without text is no line: {korean}");
    assert!(!korean.contains("kon ban wa"), "the reading above the line: {korean}");

    // "Read the pictures again"
    calls(&mock);
    assert_eq!(c.post("/api/video/reread", json!({"book": id3})).await["ok"], true);
    assert!(c.stages(id3).await[1].starts_with("Subtitle pictures = Pending"));
    assert_eq!(c.wait(&c.job(run).await, "").await["state"], "done");
    assert_eq!(read(&mock), 4, "both keys look at the picture without text, once");
}