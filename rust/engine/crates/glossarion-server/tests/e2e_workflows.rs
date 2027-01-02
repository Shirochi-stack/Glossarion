use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use axum::{Json, Router};
use base64::Engine as _;
use glossarion_core::epub_compiler::{compile_epub, CompileChapter, CompileEpubRequest};
use glossarion_server::start_server;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use tokio::net::TcpListener;

#[derive(Debug, Clone)]
struct RecordedCall {
    auth: String,
    _model: String,
    stream: bool,
    system_prompt: String,
    user_prompt: String,
    /// Width of the picture sent with the request.
    picture: Option<u32>,
}

type MockHandler = Arc<
    dyn Fn(&RecordedCall, usize) -> (StatusCode, Vec<(String, String)>, String, bool) + Send + Sync,
>;

#[derive(Clone)]
struct MockState {
    calls: Arc<Mutex<Vec<RecordedCall>>>,
    handler: MockHandler,
}

async fn mock_chat_completions(
    State(st): State<MockState>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    let auth = headers
        .get("authorization")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    let model = body
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let stream = body
        .get("stream")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let msgs = body
        .get("messages")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    let system_prompt = msgs
        .iter()
        .filter(|m| m.get("role").and_then(|r| r.as_str()) == Some("system"))
        .filter_map(|m| m.get("content").and_then(|c| c.as_str()))
        .collect::<Vec<_>>()
        .join("\n");
    let user_prompt = msgs
        .iter()
        .filter(|m| m.get("role").and_then(|r| r.as_str()) == Some("user"))
        .filter_map(|m| m.get("content").and_then(|c| c.as_str()))
        .collect::<Vec<_>>()
        .join("\n");

    let picture = msgs
        .iter()
        .filter_map(|m| m.get("content").and_then(|c| c.as_array()))
        .flatten()
        .filter_map(|part| part.pointer("/image_url/url").and_then(|u| u.as_str()))
        .filter_map(|url| url.split_once(','))
        .filter_map(|(_, data)| base64::engine::general_purpose::STANDARD.decode(data).ok())
        .filter_map(|bytes| image::load_from_memory(&bytes).ok())
        .map(|img| img.width())
        .next();
    let rec = RecordedCall {
        picture,
        auth,
        _model: model,
        stream,
        system_prompt,
        user_prompt,
    };
    let idx = {
        let mut g = st.calls.lock().unwrap();
        let i = g.len();
        g.push(rec.clone());
        i
    };

    let (status, extra_headers, reply_body, is_sse) = (st.handler)(&rec, idx);
    let mut builder = Response::builder().status(status);
    if is_sse {
        builder = builder.header("content-type", "text/event-stream");
    } else {
        builder = builder.header("content-type", "application/json");
    }
    for (k, v) in extra_headers {
        builder = builder.header(k, v);
    }
    builder
        .body(axum::body::Body::from(reply_body))
        .unwrap()
        .into_response()
}

async fn start_mock_llm(
    handler: MockHandler,
) -> (
    String,
    Arc<Mutex<Vec<RecordedCall>>>,
    tokio::task::JoinHandle<()>,
) {
    let calls = Arc::new(Mutex::new(Vec::new()));
    let state = MockState {
        calls: calls.clone(),
        handler,
    };
    let app = Router::new()
        .route("/v1/chat/completions", post(mock_chat_completions))
        .with_state(state);
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (format!("http://{addr}/v1"), calls, handle)
}

fn json_chat_reply(content: &str) -> String {
    json!({
        "id": "chatcmpl-mock",
        "object": "chat.completion",
        "model": "mock-model",
        "choices": [{
            "index": 0,
            "message": { "role": "assistant", "content": content },
            "finish_reason": "stop"
        }],
        "usage": {
            "prompt_tokens": 120,
            "completion_tokens": 60,
            "total_tokens": 180
        }
    })
    .to_string()
}

fn sse_chat_reply(thinking: Option<&str>, content_chunks: &[&str]) -> String {
    let mut out = String::new();
    if let Some(th) = thinking {
        let ev = json!({
            "choices": [{
                "index": 0,
                "delta": { "reasoning_content": th },
                "finish_reason": null
            }]
        });
        out.push_str(&format!("data: {ev}\n\n"));
    }
    for chunk in content_chunks {
        let ev = json!({
            "choices": [{
                "index": 0,
                "delta": { "content": chunk },
                "finish_reason": null
            }]
        });
        out.push_str(&format!("data: {ev}\n\n"));
    }
    let fin = json!({
        "choices": [{
            "index": 0,
            "delta": {},
            "finish_reason": "stop"
        }],
        "usage": {
            "prompt_tokens": 140,
            "completion_tokens": 75
        }
    });
    out.push_str(&format!("data: {fin}\n\n"));
    out.push_str("data: [DONE]\n\n");
    out
}

fn build_sample_epub(dir: &Path, filename: &str, chapters: Vec<(&str, &str)>) -> PathBuf {
    let out = dir.join(filename);
    let req = CompileEpubRequest {
        title: "Chronicles of Mist".into(),
        author: "Author Lin".into(),
        language: "zh".into(),
        chapters: chapters
            .into_iter()
            .enumerate()
            .map(|(i, (title, body))| CompileChapter {
                id: format!("ch{}", i + 1),
                title: title.into(),
                html: format!("<html><body><h1>{title}</h1>{body}</body></html>"),
                source_title: String::new(),
            })
            .collect(),
        output_path: out.clone(),
        ..Default::default()
    };
    compile_epub(&req).expect("compile sample epub");
    out
}

async fn register_mock_provider(client: &reqwest::Client, base: &str, token: &str, mock_url: &str) {
    let resp = client
        .post(format!("{base}/api/providers"))
        .bearer_auth(token)
        .json(&json!({
            "id": "mockllm",
            "name": "Mock LLM",
            "adapter": "openai_compatible",
            "base_url": mock_url,
            "default_models": ["mockllm/test-1"],
            "route_prefixes": ["mockllm/"],
            "supports_streaming": true,
            "supports_reasoning": true,
            "requires_api_key": true
        }))
        .send()
        .await
        .unwrap();
    assert!(resp.status().is_success(), "register provider failed");
}

async fn wait_for_job_state(
    client: &reqwest::Client,
    base: &str,
    token: &str,
    job_id: &str,
    target_states: &[&str],
) -> Value {
    for _ in 0..200 {
        let snap: Value = client
            .get(format!("{base}/api/jobs"))
            .bearer_auth(token)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        if let Some(cur) = snap.get("current").filter(|v| !v.is_null()) {
            if cur["id"].as_str() == Some(job_id) {
                let st = cur["state"].as_str().unwrap_or("");
                if target_states.contains(&st) {
                    return cur.clone();
                }
            }
        }
        if let Some(hist) = snap.get("history").and_then(|v| v.as_array()) {
            if let Some(found) = hist.iter().find(|j| j["id"].as_str() == Some(job_id)) {
                let st = found["state"].as_str().unwrap_or("");
                if target_states.contains(&st) || matches!(st, "done" | "failed" | "stopped") {
                    return found.clone();
                }
            }
        }
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    }
    panic!(
        "Timed out waiting for job {job_id} to reach {:?}",
        target_states
    );
}

#[tokio::test]
async fn flow1_full_pipeline_extract_gate_stream_refine_qa_compile() {
    let tmp = tempfile::tempdir().unwrap();
    let handler: MockHandler = Arc::new(|call, _idx| {
        let sp = call.system_prompt.to_lowercase();
        let is_refine = sp.contains("editor")
            || sp.contains("refine")
            || call.user_prompt.contains("[ORIGINAL SOURCE TEXT]");
        let is_extract = !is_refine
            && (sp.contains("glossary")
                || sp.contains("proper nouns")
                || sp.contains("json array")
                || call.user_prompt.contains("Extract"));

        if is_extract && !is_refine {
            let reply = r#"[{"source":"林风","translation":"Lin Feng","category":"Character","gender":"male","note":"Protagonist"},{"source":"天剑宗","translation":"Heavenly Sword Sect","category":"Organization"}]"#;
            return (StatusCode::OK, vec![], json_chat_reply(reply), false);
        }
        if is_refine {
            let refined = if call.user_prompt.contains("Chapter 1")
                || call.user_prompt.contains("林风来到")
            {
                "<h1>Chapter 1</h1><p>Refined: Lin Feng stepped boldly into the Heavenly Sword Sect.</p>"
            } else {
                "<h1>Chapter 2</h1><p>Refined: The elders of the Heavenly Sword Sect welcomed Lin Feng.</p>"
            };
            if call.stream {
                return (
                    StatusCode::OK,
                    vec![],
                    sse_chat_reply(Some("Polishing prose cleanly."), &[refined]),
                    true,
                );
            }
            return (StatusCode::OK, vec![], json_chat_reply(refined), false);
        }
        // Translation call (SSE streaming with thinking + content chunks)
        let html = if call.user_prompt.contains("林风来到") {
            "<h1>Chapter 1</h1><p>Lin Feng arrived at the Heavenly Sword Sect.</p>"
        } else {
            "<h1>Chapter 2</h1><p>The elders of the Heavenly Sword Sect greeted Lin Feng.</p>"
        };
        if call.stream {
            (
                StatusCode::OK,
                vec![],
                sse_chat_reply(
                    Some("Checking glossary terms for Lin Feng."),
                    &[&html[..html.len() / 2], &html[html.len() / 2..]],
                ),
                true,
            )
        } else {
            (StatusCode::OK, vec![], json_chat_reply(html), false)
        }
    });
    let (mock_url, calls, mock_task) = start_mock_llm(handler).await;

    let token = "e2e-flow1".to_string();
    let (addr, server_task) =
        start_server(tmp.path(), "127.0.0.1:0".parse().unwrap(), token.clone())
            .await
            .unwrap();
    let base = format!("http://{addr}");
    let client = reqwest::Client::new();
    register_mock_provider(&client, &base, &token, &mock_url).await;

    // Configure full pipeline: extract -> review gate -> streaming translate -> multipass refine -> QA -> auto-compile
    client
        .patch(format!("{base}/api/config"))
        .bearer_auth(&token)
        .json(&json!({
            "model": "mockllm/test-1",
            "delay": 0,
            "api_key": "sk-flow1-secret",
            "auto_glossary_mode": "balanced",
            "glossary_review_gate": true,
            "enable_streaming": true,
            "stream_thinking_logs": true,
            "batch_translation": false,
            "multipass_mode": true,
            "multipass_refinement_mode": "full_with_raw",
            "post_qa_scan": true,
            "auto_compile_output": true,
            "debug_payload_logging": true
        }))
        .send()
        .await
        .unwrap();

    let epub = build_sample_epub(
        tmp.path(),
        "mist.epub",
        vec![
            ("第一章", "<p>林风来到天剑宗。</p>"),
            ("第二章", "<p>天剑宗的长老迎接了林风。</p>"),
        ],
    );
    let imp: Value = client
        .post(format!("{base}/api/library/import"))
        .bearer_auth(&token)
        .json(&json!({ "paths": [epub.to_string_lossy()] }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(imp["imported"].as_array().unwrap().len(), 1);

    let lib: Value = client
        .get(format!("{base}/api/library"))
        .bearer_auth(&token)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let book = &lib["books"][0];
    let out_folder = PathBuf::from(book["output_folder"].as_str().unwrap());

    // Submit full pipeline
    let job: Value = client
        .post(format!("{base}/api/jobs"))
        .bearer_auth(&token)
        .json(&json!({ "kind": "translate", "inputs": [epub.to_string_lossy()], "params": { "mode": "auto" } }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let job_id = job["id"].as_str().unwrap().to_string();

    // Wait for Glossary Review Gate pause
    let waiting = wait_for_job_state(&client, &base, &token, &job_id, &["waiting"]).await;
    assert_eq!(waiting["state"], "waiting");

    // Verify glossary is already live in DB AND on disk BEFORE translation starts!
    let gl: Value = client
        .get(format!(
            "{base}/api/glossary?book={}",
            book["id"].as_str().unwrap()
        ))
        .bearer_auth(&token)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(gl["rows"].as_array().unwrap().len(), 2);
    assert!(out_folder.join("glossary.csv").is_file());
    // glossary.json only with "Output legacy JSON format" (off by default, as in PySide6)
    assert!(!out_folder.join("glossary.json").exists());

    // Approve Review Gate
    let ans: Value = client
        .post(format!("{base}/api/jobs/{job_id}/answer"))
        .bearer_auth(&token)
        .json(&json!({ "answer": true }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(ans["ok"], true);

    // Wait for full pipeline completion
    let done = wait_for_job_state(&client, &base, &token, &job_id, &["done", "failed"]).await;
    assert_eq!(done["state"], "done", "pipeline failed: {:?}", done);

    // Verify pre-refinement unrefined_backup/ was created and refined prose saved
    let backup_dir = out_folder.join("unrefined_backup");
    assert!(backup_dir.is_dir(), "unrefined_backup/ should exist");
    assert!(std::fs::read_dir(&backup_dir).unwrap().count() >= 2);

    // Verify progress shows both chapters completed and refined
    let prog: Value = client
        .get(format!(
            "{base}/api/progress?folder={}",
            out_folder.to_string_lossy()
        ))
        .bearer_auth(&token)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    // 2 chapters + 1 metadata.json = 3 completed in progress summary
    assert!(prog["summary"]["completed"].as_u64().unwrap() >= 2);
    for ch in prog["chapters"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|c| c["key"].as_str() != Some("metadata.json"))
    {
        assert_eq!(ch["refinement_status"], "refined");
    }

    // Verify auto-compile produced an EPUB output
    let has_compiled_epub = std::fs::read_dir(&out_folder)
        .unwrap()
        .filter_map(|e| e.ok())
        .any(|e| e.path().extension().and_then(|s| s.to_str()) == Some("epub"));
    assert!(
        has_compiled_epub,
        "auto-compiled EPUB should exist in output folder"
    );

    // Verify debug payloads were written
    let payload_files = std::fs::read_dir(tmp.path().join("payloads"))
        .unwrap()
        .count();
    assert!(
        payload_files > 0,
        "debug payload snapshots should be written"
    );

    // Verify streaming was actually used on translation calls
    let recorded = calls.lock().unwrap().clone();
    assert!(
        recorded.iter().any(|c| c.stream),
        "expected SSE stream=true calls"
    );

    // Verify persistent verbose logs in SQLite and logs/run.log
    let logs_resp: Value = client
        .get(format!("{base}/api/logs?limit=1000"))
        .bearer_auth(&token)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(logs_resp["logs"].as_array().unwrap().len() >= 10);
    assert!(tmp.path().join("logs").join("run.log").is_file());

    server_task.abort();
    mock_task.abort();
}

#[tokio::test]
async fn cut_stream_without_finish_reason_is_truncated_and_retranslated() {
    let tmp = tempfile::tempdir().unwrap();
    // A proxy that closes the stream early: content chunks, then EOF with no finish_reason and no [DONE].
    let handler: MockHandler = Arc::new(|_call, _idx| {
        let ev = json!({
            "choices": [{ "index": 0, "delta": { "content": "<p>Lin Feng walked into the" }, "finish_reason": null }]
        });
        (StatusCode::OK, vec![], format!("data: {ev}\n\n"), true)
    });
    let (mock_url, calls, mock_task) = start_mock_llm(handler).await;
    let token = "e2e-cut-stream".to_string();
    let (addr, server_task) =
        start_server(tmp.path(), "127.0.0.1:0".parse().unwrap(), token.clone())
            .await
            .unwrap();
    let base = format!("http://{addr}");
    let client = reqwest::Client::new();
    register_mock_provider(&client, &base, &token, &mock_url).await;
    client
        .patch(format!("{base}/api/config"))
        .bearer_auth(&token)
        .json(&json!({
            "model": "mockllm/test-1",
            "delay": 0,
            "api_key": "sk-cut",
            "auto_glossary_mode": "no_glossary",
            "enable_streaming": true,
            "batch_translation": false,
            "retry_truncated": false
        }))
        .send()
        .await
        .unwrap();
    let epub = build_sample_epub(tmp.path(), "cut.epub", vec![("Ch1", "<p>林风走进了天剑宗的大门。</p>")]);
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
    assert_eq!(lib["imported"].as_array().unwrap().len(), 1);
    let out_folder = {
        let lib: Value = client
            .get(format!("{base}/api/library"))
            .bearer_auth(&token)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        PathBuf::from(lib["books"][0]["output_folder"].as_str().unwrap())
    };

    let run = |client: reqwest::Client, base: String, token: String, epub: PathBuf| async move {
        let job: Value = client
            .post(format!("{base}/api/jobs"))
            .bearer_auth(&token)
            .json(&json!({ "kind": "translate", "inputs": [epub.to_string_lossy()], "params": { "mode": "translate_only" } }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        wait_for_job_state(&client, &base, &token, job["id"].as_str().unwrap(), &["done", "failed", "stopped"]).await
    };
    let chapter_status = |client: reqwest::Client, base: String, token: String, folder: PathBuf| async move {
        let prog: Value = client
            .get(format!("{base}/api/progress?folder={}", folder.to_string_lossy()))
            .bearer_auth(&token)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        prog["chapters"]
            .as_array()
            .unwrap()
            .iter()
            .find(|c| c["key"].as_str() != Some("metadata.json"))
            .map(|c| c["status"].as_str().unwrap_or("").to_string())
            .unwrap_or_default()
    };

    run(client.clone(), base.clone(), token.clone(), epub.clone()).await;
    // the cut text is not accepted as a finished chapter
    let status = chapter_status(client.clone(), base.clone(), token.clone(), out_folder.clone()).await;
    assert_ne!(status, "completed", "a stream cut without finish_reason must not count as complete");
    let first_calls = calls.lock().unwrap().len();
    assert!(first_calls >= 1);

    // translating the failed chapter again sends a new request instead of reusing the cut text
    run(client.clone(), base.clone(), token.clone(), epub.clone()).await;
    assert!(
        calls.lock().unwrap().len() > first_calls,
        "the retranslation reused the cached cut chunk instead of calling the API"
    );

    server_task.abort();
    mock_task.abort();
}

#[tokio::test]
async fn flow2_translate_only_no_glossary_skips_extract_and_refine() {
    let tmp = tempfile::tempdir().unwrap();
    let handler: MockHandler = Arc::new(|_call, _idx| {
        (
            StatusCode::OK,
            vec![],
            json_chat_reply("<p>Plain direct translation without glossary.</p>"),
            false,
        )
    });
    let (mock_url, calls, mock_task) = start_mock_llm(handler).await;
    let token = "e2e-flow2".to_string();
    let (addr, server_task) =
        start_server(tmp.path(), "127.0.0.1:0".parse().unwrap(), token.clone())
            .await
            .unwrap();
    let base = format!("http://{addr}");
    let client = reqwest::Client::new();
    register_mock_provider(&client, &base, &token, &mock_url).await;

    client
        .patch(format!("{base}/api/config"))
        .bearer_auth(&token)
        .json(&json!({
            "model": "mockllm/test-1",
            "delay": 0,
            "api_key": "sk-flow2",
            "auto_glossary_mode": "no_glossary",
            "multipass_mode": true,
            "enable_streaming": false,
            "batch_translation": false
        }))
        .send()
        .await
        .unwrap();

    let epub = build_sample_epub(tmp.path(), "plain.epub", vec![("Ch1", "<p>林风走了。</p>")]);
    client
        .post(format!("{base}/api/library/import"))
        .bearer_auth(&token)
        .json(&json!({ "paths": [epub.to_string_lossy()] }))
        .send()
        .await
        .unwrap();

    // Also add a global glossary term to prove no_glossary suppresses injection
    client
        .post(format!("{base}/api/glossary/entry"))
        .bearer_auth(&token)
        .json(&json!({
            "book_id": "global",
            "entry": { "source": "林风", "translation": "SHOULD_NOT_APPEAR", "category": "Character" }
        }))
        .send()
        .await
        .unwrap();

    let job: Value = client
        .post(format!("{base}/api/jobs"))
        .bearer_auth(&token)
        .json(&json!({
            "kind": "translate",
            "inputs": [epub.to_string_lossy()],
            "params": { "mode": "translate_only" }
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let done = wait_for_job_state(
        &client,
        &base,
        &token,
        job["id"].as_str().unwrap(),
        &["done", "failed"],
    )
    .await;
    assert_eq!(done["state"], "done");

    // Exactly 1 LLM call (translation only — 0 extraction, 0 refinement, 0 glossary injection!)
    let rec = calls.lock().unwrap().clone();
    assert_eq!(rec.len(), 1, "expected exactly 1 call, got {}", rec.len());
    assert!(!rec[0].system_prompt.contains("SHOULD_NOT_APPEAR"));
    assert!(!rec[0].user_prompt.contains("SHOULD_NOT_APPEAR"));

    server_task.abort();
    mock_task.abort();
}

/// The source EPUB replaced under the same name and path with a longer one (chapters 1-3 translated,
/// then the 1-5 edition): reloading the app (Ctrl+R re-reads the library and the chapter list) shows
/// the new chapters, and the translated ones keep their progress and output files.
#[tokio::test]
async fn a_source_epub_replaced_under_the_same_name_shows_its_new_chapters_on_reload() {
    let tmp = tempfile::tempdir().unwrap();
    let handler: MockHandler = Arc::new(|_call, _idx| {
        (StatusCode::OK, vec![], json_chat_reply("<p>Lin Feng walked on through the mist, step after step.</p>"), false)
    });
    let (mock_url, _calls, mock_task) = start_mock_llm(handler).await;
    let token = "e2e-replaced-source".to_string();
    let (addr, server_task) =
        start_server(tmp.path(), "127.0.0.1:0".parse().unwrap(), token.clone())
            .await
            .unwrap();
    let base = format!("http://{addr}");
    let client = reqwest::Client::new();
    register_mock_provider(&client, &base, &token, &mock_url).await;
    client
        .patch(format!("{base}/api/config"))
        .bearer_auth(&token)
        .json(&json!({
            "model": "mockllm/test-1",
            "delay": 0,
            "api_key": "sk-replaced",
            "multipass_mode": true,
            "auto_glossary_mode": "no_glossary",
            "enable_streaming": false,
            "batch_translation": false
        }))
        .send()
        .await
        .unwrap();

    let chapters = |n: usize| -> Vec<(String, String)> {
        (1..=n).map(|i| (format!("第{i}章"), format!("<p>林风走了第{i}步。</p>"))).collect()
    };
    fn as_refs(v: &[(String, String)]) -> Vec<(&str, &str)> {
        v.iter().map(|(t, b)| (t.as_str(), b.as_str())).collect()
    }
    let first = chapters(3);
    let epub = build_sample_epub(tmp.path(), "novel.epub", as_refs(&first));
    client
        .post(format!("{base}/api/library/import"))
        .bearer_auth(&token)
        .json(&json!({ "paths": [epub.to_string_lossy()] }))
        .send()
        .await
        .unwrap();
    let job: Value = client
        .post(format!("{base}/api/jobs"))
        .bearer_auth(&token)
        .json(&json!({
            "kind": "translate",
            "inputs": [epub.to_string_lossy()],
            "params": { "mode": "translate_only" }
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let done = wait_for_job_state(&client, &base, &token, job["id"].as_str().unwrap(), &["done", "failed"]).await;
    assert_eq!(done["state"], "done");

    let get = |path: String| {
        let (client, token) = (client.clone(), token.clone());
        async move { client.get(path).bearer_auth(&token).send().await.unwrap().json::<Value>().await.unwrap() }
    };
    let lib = get(format!("{base}/api/library")).await;
    let book = lib["books"][0].clone();
    assert_eq!(book["total_chapters"], 3, "{book}");
    let out_folder = PathBuf::from(book["output_folder"].as_str().unwrap());
    let progress_url = format!("{base}/api/progress?folder={}", out_folder.to_string_lossy());
    let before = get(progress_url.clone()).await;
    // (the mock's replies are flagged by QA: what counts is that nothing about them changes)
    let translated: Vec<(String, String, Value, Value)> = before["chapters"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|c| c["key"] != "metadata.json")
        .map(|c| (c["key"].as_str().unwrap().to_string(), c["output_file"].as_str().unwrap().to_string(), c["status"].clone(), c["qa_failed"].clone()))
        .collect();
    assert_eq!(translated.len(), 3);
    assert!(translated.iter().all(|(_, _, status, _)| status != "pending"));

    // the 1-5 edition replaces the file under the same name and path
    let longer = chapters(5);
    build_sample_epub(tmp.path(), "novel.epub", as_refs(&longer));

    // the reload: the library cards first, then the chapter list
    let lib = get(format!("{base}/api/library")).await;
    assert_eq!(lib["books"].as_array().unwrap().len(), 1);
    assert_eq!(lib["books"][0]["total_chapters"], 5, "the library card still shows the old chapter count");
    assert_eq!(lib["books"][0]["completed_chapters"], book["completed_chapters"]);
    assert_eq!(lib["books"][0]["failed_chapters"], book["failed_chapters"]);
    let after = get(progress_url).await;
    let rows: Vec<&Value> = after["chapters"].as_array().unwrap().iter().filter(|c| c["key"] != "metadata.json").collect();
    assert_eq!(rows.len(), 5, "the chapter list does not show the new chapters");
    for (key, output_file, status, qa_failed) in &translated {
        let row = rows.iter().find(|r| r["key"] == key.as_str()).expect("a translated chapter lost its row");
        assert_eq!(&row["status"], status);
        assert_eq!(&row["qa_failed"], qa_failed);
        assert_eq!(row["output_file"], output_file.as_str());
        assert!(out_folder.join(output_file).is_file(), "{output_file} is gone");
    }
    assert_eq!(rows.iter().filter(|r| r["status"] == "pending").count(), 2);

    server_task.abort();
    mock_task.abort();
}

/// "🔄 Update EPUB…": chapters 1-3 of "novel 1-3.epub" translated, then "novel 1-5.epub" (another
/// name) picked for the same book: the summary counts 3 kept and 2 new, Update keeps the old file as
/// `.bak`, copies the new one in under the old name and the same book shows 5 chapters, the
/// translated ones with their progress.
#[tokio::test]
async fn update_epub_gives_a_book_a_renamed_newer_source() {
    let tmp = tempfile::tempdir().unwrap();
    let handler: MockHandler = Arc::new(|_call, _idx| {
        (StatusCode::OK, vec![], json_chat_reply("<p>Lin Feng walked on through the mist, step after step.</p>"), false)
    });
    let (mock_url, _calls, mock_task) = start_mock_llm(handler).await;
    let token = "e2e-update-epub".to_string();
    let (addr, server_task) = start_server(tmp.path(), "127.0.0.1:0".parse().unwrap(), token.clone()).await.unwrap();
    let base = format!("http://{addr}");
    let client = reqwest::Client::new();
    register_mock_provider(&client, &base, &token, &mock_url).await;
    client
        .patch(format!("{base}/api/config"))
        .bearer_auth(&token)
        .json(&json!({
            "model": "mockllm/test-1",
            "delay": 0,
            "api_key": "sk-update",
            "multipass_mode": true,
            "auto_glossary_mode": "no_glossary",
            "enable_streaming": false,
            "batch_translation": false
        }))
        .send()
        .await
        .unwrap();
    let chapters = |n: usize| -> Vec<(String, String)> {
        (1..=n).map(|i| (format!("第{i}章"), format!("<p>林风走了第{i}步。</p>"))).collect()
    };
    fn as_refs(v: &[(String, String)]) -> Vec<(&str, &str)> {
        v.iter().map(|(t, b)| (t.as_str(), b.as_str())).collect()
    }
    let books_dir = tmp.path().join("books");
    std::fs::create_dir_all(&books_dir).unwrap();
    let epub = build_sample_epub(&books_dir, "novel 1-3.epub", as_refs(&chapters(3)));
    let original = std::fs::read(&epub).unwrap();
    client
        .post(format!("{base}/api/library/import"))
        .bearer_auth(&token)
        .json(&json!({ "paths": [epub.to_string_lossy()] }))
        .send()
        .await
        .unwrap();
    let job: Value = client
        .post(format!("{base}/api/jobs"))
        .bearer_auth(&token)
        .json(&json!({ "kind": "translate", "inputs": [epub.to_string_lossy()], "params": { "mode": "translate_only" } }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let done = wait_for_job_state(&client, &base, &token, job["id"].as_str().unwrap(), &["done", "failed"]).await;
    assert_eq!(done["state"], "done");

    let get = |path: String| {
        let (client, token) = (client.clone(), token.clone());
        async move { client.get(path).bearer_auth(&token).send().await.unwrap().json::<Value>().await.unwrap() }
    };
    let post = |path: String, body: Value| {
        let (client, token) = (client.clone(), token.clone());
        async move {
            let r = client.post(path).bearer_auth(&token).json(&body).send().await.unwrap();
            (r.status(), r.json::<Value>().await.unwrap())
        }
    };
    let lib = get(format!("{base}/api/library")).await;
    let book = lib["books"][0].clone();
    let book_id = book["id"].as_str().unwrap().to_string();
    let out_folder = PathBuf::from(book["output_folder"].as_str().unwrap());
    let progress_url = format!("{base}/api/progress?folder={}", out_folder.to_string_lossy());
    let before = get(progress_url.clone()).await;
    let translated: Vec<(String, String, Value)> = before["chapters"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|c| c["key"] != "metadata.json")
        .map(|c| (c["key"].as_str().unwrap().to_string(), c["output_file"].as_str().unwrap().to_string(), c["status"].clone()))
        .collect();
    assert_eq!(translated.len(), 3);

    let plan_url = format!("{base}/api/library/update-source/plan");
    // before the picker: the book can be updated
    let (status, pre) = post(plan_url.clone(), json!({ "book": book_id })).await;
    assert_eq!(status, StatusCode::OK, "{pre}");
    // the current source itself is refused
    let (status, same) = post(plan_url.clone(), json!({ "book": book_id, "new_path": epub.to_string_lossy() })).await;
    assert_eq!(status, StatusCode::CONFLICT);
    assert_eq!(same["error"], "The picked file is this book's current source EPUB. Pick the newer EPUB.");

    let newer = build_sample_epub(&books_dir, "novel 1-5.epub", as_refs(&chapters(5)));
    let (status, planned) = post(plan_url, json!({ "book": book_id, "new_path": newer.to_string_lossy() })).await;
    assert_eq!(status, StatusCode::OK, "{planned}");
    let plan = &planned["plan"];
    assert_eq!((plan["old_chapters"].as_u64(), plan["new_chapters"].as_u64()), (Some(3), Some(5)), "{plan}");
    assert_eq!((plan["kept"].as_u64(), plan["new"].as_u64(), plan["missing"].as_u64()), (Some(3), Some(2), Some(0)), "{plan}");
    assert!(plan["text"].as_str().unwrap().contains("Current file: novel 1-3.epub (3 chapters)\nNew file: novel 1-5.epub (5 chapters)"));
    assert!(!books_dir.join("novel 1-3.epub.bak").exists(), "the plan changed a file");

    let (status, applied) =
        post(format!("{base}/api/library/update-source/apply"), json!({ "book": book_id, "new_path": newer.to_string_lossy() })).await;
    assert_eq!(status, StatusCode::OK, "{applied}");
    assert_eq!(applied["result"]["message"], "Updated novel 1-3.epub from novel 1-5.epub.\nThe old file is kept as novel 1-3.epub.bak.");
    assert_eq!(std::fs::read(books_dir.join("novel 1-3.epub.bak")).unwrap(), original);
    assert_eq!(std::fs::read(&epub).unwrap(), std::fs::read(&newer).unwrap());
    let cards = applied["books"].as_array().unwrap();
    assert_eq!(cards.len(), 1, "a second book appeared");
    assert_eq!(cards[0]["total_chapters"], 5);
    assert_eq!(cards[0]["output_folder"], book["output_folder"]);

    let after = get(progress_url).await;
    let rows: Vec<&Value> = after["chapters"].as_array().unwrap().iter().filter(|c| c["key"] != "metadata.json").collect();
    assert_eq!(rows.len(), 5);
    for (key, output_file, status) in &translated {
        let row = rows.iter().find(|r| r["key"] == key.as_str()).expect("a translated chapter lost its row");
        assert_eq!(&row["status"], status);
        assert_eq!(row["output_file"], output_file.as_str());
        assert!(out_folder.join(output_file).is_file());
    }
    assert_eq!(rows.iter().filter(|r| r["status"] == "pending").count(), 2);

    server_task.abort();
    mock_task.abort();
}

#[tokio::test]
async fn flow3_single_pass_inline_glossary_updates_realtime_between_chapters() {
    let tmp = tempfile::tempdir().unwrap();
    let handler: MockHandler = Arc::new(|call, _idx| {
        if call.user_prompt.contains("青云城初见") {
            let reply = "<p>First sight of Azure Cloud City.</p>\n<glossary>\n青云城 = Azure Cloud City\n</glossary>";
            (StatusCode::OK, vec![], json_chat_reply(reply), false)
        } else {
            let reply = "<p>Returning to Azure Cloud City at dusk.</p>";
            (StatusCode::OK, vec![], json_chat_reply(reply), false)
        }
    });
    let (mock_url, calls, mock_task) = start_mock_llm(handler).await;
    let token = "e2e-flow3".to_string();
    let (addr, server_task) =
        start_server(tmp.path(), "127.0.0.1:0".parse().unwrap(), token.clone())
            .await
            .unwrap();
    let base = format!("http://{addr}");
    let client = reqwest::Client::new();
    register_mock_provider(&client, &base, &token, &mock_url).await;

    client
        .patch(format!("{base}/api/config"))
        .bearer_auth(&token)
        .json(&json!({
            "model": "mockllm/test-1",
            "delay": 0,
            "api_key": "sk-flow3",
            "auto_glossary_mode": "single_pass",
            "enable_streaming": false,
            "batch_translation": false,
            "multipass_mode": false
        }))
        .send()
        .await
        .unwrap();

    let epub = build_sample_epub(
        tmp.path(),
        "single_pass.epub",
        vec![
            ("Ch1", "<p>青云城初见。</p>"),
            ("Ch2", "<p>黄昏再回青云城。</p>"),
        ],
    );
    client
        .post(format!("{base}/api/library/import"))
        .bearer_auth(&token)
        .json(&json!({ "paths": [epub.to_string_lossy()] }))
        .send()
        .await
        .unwrap();
    let lib: Value = client
        .get(format!("{base}/api/library"))
        .bearer_auth(&token)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let book_id = lib["books"][0]["id"].as_str().unwrap().to_string();
    let out_folder = PathBuf::from(lib["books"][0]["output_folder"].as_str().unwrap());

    let job: Value = client
        .post(format!("{base}/api/jobs"))
        .bearer_auth(&token)
        .json(&json!({ "kind": "translate", "inputs": [epub.to_string_lossy()] }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let done = wait_for_job_state(
        &client,
        &base,
        &token,
        job["id"].as_str().unwrap(),
        &["done", "failed"],
    )
    .await;
    assert_eq!(done["state"], "done");

    // 1. Glossary harvested from chapter 1 is in SQLite + CSV/JSON
    let gl: Value = client
        .get(format!("{base}/api/glossary?book={book_id}"))
        .bearer_auth(&token)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let rows = gl["rows"].as_array().unwrap();
    assert!(rows
        .iter()
        .any(|r| r["source"] == "青云城" && r["translation"] == "Azure Cloud City"));
    assert!(out_folder.join("glossary.csv").is_file());

    // 2. Chapter 1 output file does NOT contain raw `<glossary>` tags
    let prog: Value = client
        .get(format!(
            "{base}/api/progress?folder={}",
            out_folder.to_string_lossy()
        ))
        .bearer_auth(&token)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let ch1_row = prog["chapters"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["key"].as_str() != Some("metadata.json"))
        .expect("chapter 1 row");
    let ch1_file = out_folder.join(ch1_row["output_file"].as_str().unwrap());
    let ch1_html = std::fs::read_to_string(&ch1_file).unwrap();
    assert!(
        !ch1_html.contains("<glossary>"),
        "inline glossary block must be stripped from HTML"
    );

    // 3. Chapter 2 prompt IMMEDIATELY received Chapter 1's harvested term!
    let rec = calls.lock().unwrap().clone();
    assert_eq!(rec.len(), 2);
    assert!(
        rec[1].system_prompt.contains("Azure Cloud City")
            || rec[1].user_prompt.contains("Azure Cloud City"),
        "Chapter 2 must receive Chapter 1's harvested glossary term in real time"
    );

    server_task.abort();
    mock_task.abort();
}

#[tokio::test]
async fn flow4_and_5_standalone_glossary_extract_refine_and_standalone_multipass() {
    let tmp = tempfile::tempdir().unwrap();
    let handler: MockHandler = Arc::new(|call, _idx| {
        let sp = call.system_prompt.to_lowercase();
        if (sp.contains("refine") && call.user_prompt.contains("glossary"))
            || sp.contains("deduplicate")
            || call.user_prompt.contains("Existing glossary")
            || call.system_prompt.contains("Glossary Refiner")
        {
            let refined_gl = r#"[{"source":"叶尘","translation":"Ye Chen","category":"Character","gender":"male","note":"Main lead"}]"#;
            return (StatusCode::OK, vec![], json_chat_reply(refined_gl), false);
        }
        // PySide6's refinement prompts (refinement_prompts.py) start "You are refining an existing".
        if sp.contains("you are refining an existing")
            || sp.contains("literary editor")
            || sp.contains("full literary refinement")
            || call.user_prompt.contains("[ORIGINAL SOURCE TEXT]")
        {
            return (
                StatusCode::OK,
                vec![],
                json_chat_reply("<p>Standalone refined prose for Ye Chen.</p>"),
                false,
            );
        }
        if sp.contains("glossary") || sp.contains("proper nouns") || sp.contains("json array") {
            let extracted = r#"[{"source":"叶尘","translation":"Ye Chen","category":"Character"},{"source":"叶尘 ","translation":"Ye Chen","category":"Character"}]"#;
            return (StatusCode::OK, vec![], json_chat_reply(extracted), false);
        }
        (
            StatusCode::OK,
            vec![],
            json_chat_reply("<p>Initial draft prose for Ye Chen.</p>"),
            false,
        )
    });
    let (mock_url, _calls, mock_task) = start_mock_llm(handler).await;
    let token = "e2e-flow45".to_string();
    let (addr, server_task) =
        start_server(tmp.path(), "127.0.0.1:0".parse().unwrap(), token.clone())
            .await
            .unwrap();
    let base = format!("http://{addr}");
    let client = reqwest::Client::new();
    register_mock_provider(&client, &base, &token, &mock_url).await;

    client
        .patch(format!("{base}/api/config"))
        .bearer_auth(&token)
        .json(&json!({
            "model": "mockllm/test-1",
            "delay": 0,
            "api_key": "sk-flow45",
            "auto_glossary_mode": "off",
            "enable_streaming": false,
            "multipass_mode": false
        }))
        .send()
        .await
        .unwrap();

    let epub = build_sample_epub(
        tmp.path(),
        "standalone.epub",
        vec![("Ch1", "<p>叶尘拔剑。</p>")],
    );
    client
        .post(format!("{base}/api/library/import"))
        .bearer_auth(&token)
        .json(&json!({ "paths": [epub.to_string_lossy()] }))
        .send()
        .await
        .unwrap();
    let lib: Value = client
        .get(format!("{base}/api/library"))
        .bearer_auth(&token)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let out_folder = PathBuf::from(lib["books"][0]["output_folder"].as_str().unwrap());

    // Standalone Extract Glossary Only
    let j_ext: Value = client
        .post(format!("{base}/api/jobs"))
        .bearer_auth(&token)
        .json(&json!({ "kind": "glossary", "inputs": [epub.to_string_lossy()], "params": { "action": "extract" } }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(
        wait_for_job_state(
            &client,
            &base,
            &token,
            j_ext["id"].as_str().unwrap(),
            &["done", "failed"]
        )
        .await["state"],
        "done"
    );
    assert!(out_folder.join("glossary.csv").is_file());

    // Standalone LLM Glossary Refinement Only
    let j_gref: Value = client
        .post(format!("{base}/api/jobs"))
        .bearer_auth(&token)
        .json(&json!({
            "kind": "glossary",
            "inputs": [epub.to_string_lossy()],
            "params": { "action": "refine", "enable_refinement": true }
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(
        wait_for_job_state(
            &client,
            &base,
            &token,
            j_gref["id"].as_str().unwrap(),
            &["done", "failed"]
        )
        .await["state"],
        "done"
    );

    // Translate Only
    let j_tl: Value = client
        .post(format!("{base}/api/jobs"))
        .bearer_auth(&token)
        .json(&json!({ "kind": "translate", "inputs": [epub.to_string_lossy()], "params": { "mode": "translate_only" } }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(
        wait_for_job_state(
            &client,
            &base,
            &token,
            j_tl["id"].as_str().unwrap(),
            &["done", "failed"]
        )
        .await["state"],
        "done"
    );

    // Standalone Multipass Refinement Only (`kind: "refine"`)
    let j_ref: Value = client
        .post(format!("{base}/api/jobs"))
        .bearer_auth(&token)
        .json(&json!({
            "kind": "refine",
            "inputs": [epub.to_string_lossy()],
            "params": { "mode": "full", "force": true }
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let ref_done = wait_for_job_state(
        &client,
        &base,
        &token,
        j_ref["id"].as_str().unwrap(),
        &["done", "failed"],
    )
    .await;
    assert_eq!(ref_done["state"], "done");
    assert!(out_folder.join("unrefined_backup").is_dir());

    let prog: Value = client
        .get(format!(
            "{base}/api/progress?folder={}",
            out_folder.to_string_lossy()
        ))
        .bearer_auth(&token)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let ch1 = prog["chapters"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["key"].as_str() != Some("metadata.json"))
        .expect("chapter 1 row");
    assert_eq!(ch1["refinement_status"], "refined");
    let out_file = out_folder.join(ch1["output_file"].as_str().unwrap());
    assert!(std::fs::read_to_string(out_file)
        .unwrap()
        .contains("Standalone refined prose"));

    server_task.abort();
    mock_task.abort();
}

#[tokio::test]
async fn flow6_key_pools_masking_429_rotation_and_refusal_fallback() {
    let tmp = tempfile::tempdir().unwrap();
    let handler: MockHandler = Arc::new(|call, _idx| {
        // Probe call
        if call.user_prompt.trim() == "ping" {
            return (StatusCode::OK, vec![], json_chat_reply("OK"), false);
        }
        // Key 1 always returns 429 with Retry-After: 30
        if call.auth.contains("sk-rate-limited-1") {
            return (
                StatusCode::TOO_MANY_REQUESTS,
                vec![("retry-after".into(), "30".into())],
                json!({ "error": { "message": "Rate limit exceeded" } }).to_string(),
                false,
            );
        }
        // Key 2 succeeds on Chapter 1, refuses on Chapter 2
        if call.auth.contains("sk-healthy-2") {
            if call.user_prompt.contains("敏感测试") {
                return (
                    StatusCode::OK,
                    vec![],
                    json_chat_reply("I'm sorry, I cannot fulfill this request as an AI."),
                    false,
                );
            }
            return (
                StatusCode::OK,
                vec![],
                json_chat_reply("<p>Translated by healthy pool key #2.</p>"),
                false,
            );
        }
        // Fallback pool key rescues Chapter 2!
        if call.auth.contains("sk-fallback-rescue") {
            return (
                StatusCode::OK,
                vec![],
                json_chat_reply("<p>Rescued cleanly by fallback pool key.</p>"),
                false,
            );
        }
        (
            StatusCode::UNAUTHORIZED,
            vec![],
            json!({ "error": "unexpected key" }).to_string(),
            false,
        )
    });
    let (mock_url, calls, mock_task) = start_mock_llm(handler).await;
    let token = "e2e-flow6".to_string();
    let (addr, server_task) =
        start_server(tmp.path(), "127.0.0.1:0".parse().unwrap(), token.clone())
            .await
            .unwrap();
    let base = format!("http://{addr}");
    let client = reqwest::Client::new();
    register_mock_provider(&client, &base, &token, &mock_url).await;

    // Configure pools via API
    client
        .patch(format!("{base}/api/config"))
        .bearer_auth(&token)
        .json(&json!({
            "model": "mockllm/test-1",
            "delay": 0,
            "auto_glossary_mode": "no_glossary",
            "enable_streaming": false,
            // PySide6 turns refusal checks off by default; this flow tests them.
            "disable_refusal_checks": false,
            "batch_translation": false,
            "multipass_mode": false
        }))
        .send()
        .await
        .unwrap();

    client
        .patch(format!("{base}/api/keys/pools/multi/toggle"))
        .bearer_auth(&token)
        .json(&json!({ "enabled": true }))
        .send()
        .await
        .unwrap();
    client
        .post(format!("{base}/api/keys/pools/multi/entry"))
        .bearer_auth(&token)
        .json(&json!({ "name": "Key1-429", "provider": "mockllm", "model": "mockllm/test-1", "api_key": "sk-rate-limited-1" }))
        .send()
        .await
        .unwrap();
    client
        .post(format!("{base}/api/keys/pools/multi/entry"))
        .bearer_auth(&token)
        .json(&json!({ "name": "Key2-OK", "provider": "mockllm", "model": "mockllm/test-1", "api_key": "sk-healthy-2" }))
        .send()
        .await
        .unwrap();

    client
        .patch(format!("{base}/api/keys/pools/fallback/toggle"))
        .bearer_auth(&token)
        .json(&json!({ "enabled": true }))
        .send()
        .await
        .unwrap();
    client
        .post(format!("{base}/api/keys/pools/fallback/entry"))
        .bearer_auth(&token)
        .json(&json!({ "name": "Fallback-Rescue", "provider": "mockllm", "model": "mockllm/test-1", "api_key": "sk-fallback-rescue" }))
        .send()
        .await
        .unwrap();

    // 1. Verify recursive secret masking on GET /api/config & redacted export
    let cfg_view: Value = client
        .get(format!("{base}/api/config"))
        .bearer_auth(&token)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let cfg_str = cfg_view.to_string();
    assert!(!cfg_str.contains("sk-rate-limited-1"));
    assert!(!cfg_str.contains("sk-healthy-2"));
    assert!(!cfg_str.contains("sk-fallback-rescue"));

    let redacted_export: Value = client
        .get(format!("{base}/api/config/export?redact=1"))
        .bearer_auth(&token)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(!redacted_export.to_string().contains("sk-fallback-rescue"));

    // 2. Real completion-probe test on healthy key #2 persists last_test_ok=true
    let test_res: Value = client
        .post(format!("{base}/api/keys/test"))
        .bearer_auth(&token)
        .json(&json!({ "pool_id": "multi", "index": 1 }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(test_res["ok"], true);
    let pools_after: Value = client
        .get(format!("{base}/api/keys/pools"))
        .bearer_auth(&token)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let multi_pool = pools_after["pools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|p| p["id"] == "multi")
        .unwrap();
    assert_eq!(multi_pool["entries"][1]["last_test_ok"], true);

    // 3. Run translation: Key 1 gets 429 -> instant zero-sleep rotation to Key 2 -> Ch2 refusal -> Fallback rescue!
    let epub = build_sample_epub(
        tmp.path(),
        "failover.epub",
        vec![
            ("Ch1", "<p>普通章节内容。</p>"),
            ("Ch2", "<p>敏感测试段落。</p>"),
        ],
    );
    client
        .post(format!("{base}/api/library/import"))
        .bearer_auth(&token)
        .json(&json!({ "paths": [epub.to_string_lossy()] }))
        .send()
        .await
        .unwrap();

    let started = std::time::Instant::now();
    let job: Value = client
        .post(format!("{base}/api/jobs"))
        .bearer_auth(&token)
        .json(&json!({ "kind": "translate", "inputs": [epub.to_string_lossy()] }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let done = wait_for_job_state(
        &client,
        &base,
        &token,
        job["id"].as_str().unwrap(),
        &["done", "failed"],
    )
    .await;
    assert_eq!(
        done["state"], "done",
        "failover job should succeed: {:?}",
        done
    );
    // Must NOT have slept for Key 1's 30s Retry-After because Key 2 was healthy!
    assert!(
        started.elapsed().as_secs() < 10,
        "zero-sleep rotation failed; elapsed {:?}",
        started.elapsed()
    );

    let rec = calls.lock().unwrap().clone();
    assert!(rec.iter().any(|c| c.auth.contains("sk-rate-limited-1")));
    assert!(rec.iter().any(|c| c.auth.contains("sk-healthy-2")));
    assert!(rec.iter().any(|c| c.auth.contains("sk-fallback-rescue")));

    server_task.abort();
    mock_task.abort();
}

#[tokio::test]
async fn flow7_and_8_unbounded_logs_backups_dotted_keys_and_srt_roundtrip() {
    let tmp = tempfile::tempdir().unwrap();
    let handler: MockHandler = Arc::new(|_call, _idx| {
        (
            StatusCode::OK,
            vec![],
            json_chat_reply(
                "<p data-cue-index=\"0\">Hello world!</p><p data-cue-index=\"1\">Goodbye!</p>",
            ),
            false,
        )
    });
    let (mock_url, _calls, mock_task) = start_mock_llm(handler).await;
    let token = "e2e-flow78".to_string();
    let (addr, server_task) =
        start_server(tmp.path(), "127.0.0.1:0".parse().unwrap(), token.clone())
            .await
            .unwrap();
    let base = format!("http://{addr}");
    let client = reqwest::Client::new();
    register_mock_provider(&client, &base, &token, &mock_url).await;

    // 1. Dotted key persistence + auto-backup + latest restore (empty body)
    client
        .patch(format!("{base}/api/config"))
        .bearer_auth(&token)
        .json(&json!({
            "model": "mockllm/test-1",
            "delay": 0,
            "api_key": "sk-srt",
            "qa_scanner_settings.foreign_char_threshold": 7,
            "auto_glossary_mode": "no_glossary",
            "enable_streaming": false
        }))
        .send()
        .await
        .unwrap();
    let cfg1: Value = client
        .get(format!("{base}/api/config"))
        .bearer_auth(&token)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(
        cfg1["config"]["qa_scanner_settings.foreign_char_threshold"],
        7
    );

    // Second patch creates a backup capturing the previous state (=7)
    client
        .patch(format!("{base}/api/config"))
        .bearer_auth(&token)
        .json(&json!({ "qa_scanner_settings.foreign_char_threshold": 42 }))
        .send()
        .await
        .unwrap();

    // Restore latest backup with empty JSON body `{}`
    let restored: Value = client
        .post(format!("{base}/api/config/backups/restore"))
        .bearer_auth(&token)
        .json(&json!({}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(restored["restored"].as_str().is_some());
    let cfg2: Value = client
        .get(format!("{base}/api/config"))
        .bearer_auth(&token)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(
        cfg2["config"]["qa_scanner_settings.foreign_char_threshold"],
        7
    );

    // 2. Unbounded SQLite log storage & pagination (>2,500 lines)
    {
        let db = glossarion_core::db::Db::open(&tmp.path().join("glossarion.db")).unwrap();
        for i in 1..=2600i64 {
            db.insert_log(
                i as u64,
                "bulk-job",
                "",
                "translate",
                "info",
                "log",
                &format!("Bulk persistent log entry #{i}"),
                "",
                1700000000.0 + i as f64,
            )
            .unwrap();
        }
    }
    let page1: Value = client
        .get(format!("{base}/api/logs?job_id=bulk-job&limit=1000"))
        .bearer_auth(&token)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(page1["total"], 2600);
    assert_eq!(page1["has_more"], true);
    assert_eq!(page1["logs"].as_array().unwrap().len(), 1000);
    let earliest_id = page1["logs"][0]["id"].as_i64().unwrap();

    let page2: Value = client
        .get(format!(
            "{base}/api/logs?job_id=bulk-job&before_id={earliest_id}&limit=2000"
        ))
        .bearer_auth(&token)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(page2["logs"].as_array().unwrap().len(), 1600);
    assert_eq!(page2["logs"][0]["text"], "Bulk persistent log entry #1");

    // 3. Browser base64 upload + SRT import + translate + SRT compile roundtrip
    let srt_src = "1\n00:00:01,000 --> 00:00:03,500\n你好世界！\n\n2\n00:00:04,000 --> 00:00:06,250\n再见！\n";
    let b64 = base64::engine::general_purpose::STANDARD.encode(srt_src.as_bytes());
    let imp: Value = client
        .post(format!("{base}/api/library/import"))
        .bearer_auth(&token)
        .json(&json!({ "files": [{ "name": "episode01.srt", "data_base64": b64 }] }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(imp["imported"].as_array().unwrap().len(), 1);
    let srt_path = imp["selected_path"].as_str().unwrap().to_string();

    let j_tl: Value = client
        .post(format!("{base}/api/jobs"))
        .bearer_auth(&token)
        .json(&json!({ "kind": "translate", "inputs": [srt_path.clone()] }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(
        wait_for_job_state(
            &client,
            &base,
            &token,
            j_tl["id"].as_str().unwrap(),
            &["done", "failed"]
        )
        .await["state"],
        "done"
    );

    let j_cmp: Value = client
        .post(format!("{base}/api/jobs"))
        .bearer_auth(&token)
        .json(&json!({ "kind": "compile", "inputs": [srt_path.clone()] }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let cmp_done = wait_for_job_state(
        &client,
        &base,
        &token,
        j_cmp["id"].as_str().unwrap(),
        &["done", "failed"],
    )
    .await;
    assert_eq!(cmp_done["state"], "done");
    let compiled_srt_path = cmp_done["outputs"][0].as_str().unwrap();
    assert!(compiled_srt_path.ends_with(".srt"));
    let compiled_srt = std::fs::read_to_string(compiled_srt_path).unwrap();
    assert!(compiled_srt.contains("00:00:01,000 --> 00:00:03,500"));
    assert!(compiled_srt.contains("Hello world!"));
    assert!(compiled_srt.contains("Goodbye!"));

    server_task.abort();
    mock_task.abort();
}

#[tokio::test]
async fn config_import_decrypts_glossarion_enc_keys_with_its_key_file() {
    // The Fernet specification's test secret, and "hello" encrypted with it as PySide6 stores
    // it in config.json ("ENC:" + base64(token)).
    const KEY: &str = "cw_0x689RpI-jtRR7oE8h_eQsKImvJapLeSbXpwF4e4=";
    const ENC_HELLO: &str = "ENC:Z0FBQUFBQWR3SjZ3QUFFQ0F3UUZCZ2NJQ1FvTERBME9EeTAyMWNwR1ZXS1pfZUV3Q0dNNEJMTEZfNUNWOWRPUG1yaHVWVVBnSm9id096N0pjYm1yUjY0alZtcFU0SXdxREE9PQ==";
    let tmp = tempfile::tempdir().unwrap();
    let token = "e2e-enc".to_string();
    let (addr, server_task) =
        start_server(&tmp.path().join("data"), "127.0.0.1:0".parse().unwrap(), token.clone())
            .await
            .unwrap();
    let base = format!("http://{addr}");
    let client = reqwest::Client::new();

    let glossarion = tmp.path().join("Glossarion");
    std::fs::create_dir_all(&glossarion).unwrap();
    let config_path = glossarion.join("config.json");
    std::fs::write(
        &config_path,
        serde_json::to_string(&json!({
            "model": "gpt-4o",
            "api_key": ENC_HELLO,
            "multi_api_keys": [{ "name": "k1", "api_key": ENC_HELLO }]
        }))
        .unwrap(),
    )
    .unwrap();
    let import = |body: Value| {
        let client = client.clone();
        let base = base.clone();
        let token = token.clone();
        async move {
            client
                .post(format!("{base}/api/config/import"))
                .bearer_auth(&token)
                .json(&body)
                .send()
                .await
                .unwrap()
                .json::<Value>()
                .await
                .unwrap()
        }
    };

    // The key file is somewhere else: both ENC: places are reported as skipped.
    let key_elsewhere = tmp.path().join("keys").join(".glossarion_key");
    std::fs::create_dir_all(key_elsewhere.parent().unwrap()).unwrap();
    std::fs::write(&key_elsewhere, KEY).unwrap();
    let res = import(json!({ "import_request": { "source_path": config_path.to_string_lossy() } })).await;
    assert_eq!(res["skipped_encrypted"].as_array().unwrap().len(), 2, "{res}");

    // The user picks the key file: both come back.
    let res = import(json!({ "import_request": {
        "source_path": config_path.to_string_lossy(),
        "key_file": key_elsewhere.to_string_lossy()
    } }))
    .await;
    assert_eq!(res["skipped_encrypted"].as_array().unwrap().len(), 0, "{res}");
    assert_eq!(res["decrypted"].as_array().unwrap().len(), 2, "{res}");

    // The key file next to config.json is found without picking it.
    std::fs::write(glossarion.join(".glossarion_key"), KEY).unwrap();
    let res = import(json!({ "import_request": { "source_path": config_path.to_string_lossy() } })).await;
    assert_eq!(res["decrypted"].as_array().unwrap().len(), 2, "{res}");

    let db = glossarion_core::db::Db::open(&tmp.path().join("data").join("glossarion.db")).unwrap();
    let cfg = glossarion_core::config::ConfigStore::new(db);
    assert_eq!(cfg.get_str("api_key").as_deref(), Some("hello"));
    let all = cfg.get_all().unwrap();
    assert_eq!(all["multi_api_keys"][0]["api_key"], "hello");

    server_task.abort();
}

/// An RPG Maker game: Game.exe is opened as a book, the Progress Manager lists every data file with
/// text and the chunks of a long one, a failed request marks its chunk and file, the next run sends
/// only what is missing, and resetting a chunk or a file sends exactly its strings again.
#[tokio::test]
async fn an_rpg_maker_game_shows_its_files_and_chunks_in_the_progress_manager() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("My Game v1.0");
    let data = root.join("data");
    std::fs::create_dir_all(&data).unwrap();
    std::fs::write(root.join("Game.exe"), b"MZ").unwrap();
    let write = |name: &str, v: Value| std::fs::write(data.join(name), v.to_string()).unwrap();
    write("Actors.json", json!([null, { "id": 1, "name": "勇者" }]));
    write("Items.json", json!([null]));
    let line = |i: usize| format!("第{i}話、{}", "王都の長い物語。".repeat(24));
    // one dialogue box a line (consecutive 401 lines are one box, one string)
    let list: Vec<Value> = (0..12)
        .flat_map(|i| {
            [json!({ "code": 101, "indent": 0, "parameters": ["", 0, 0, 2] }), json!({ "code": 401, "indent": 0, "parameters": [line(i)] })]
        })
        .collect();
    write("Map001.json", json!({ "displayName": "", "events": [null, { "id": 1, "pages": [{ "list": list }] }] }));

    // dialogue a plugin reads from its own folder
    std::fs::create_dir_all(root.join("scenario")).unwrap();
    let story = json!({ "序章_01": [{ "code": 401, "indent": 0, "parameters": ["昔の話。"] }] });
    std::fs::write(root.join("scenario/Scenario.json"), story.to_string()).unwrap();

    // every numbered entry gets a translation; the requests with line 11 fail while `broken` is on
    let broken = Arc::new(std::sync::atomic::AtomicBool::new(true));
    let fail = broken.clone();
    let handler: MockHandler = Arc::new(move |call, _idx| {
        if fail.load(std::sync::atomic::Ordering::SeqCst) && call.user_prompt.contains("第11話") {
            return (StatusCode::BAD_REQUEST, vec![], json!({ "error": { "message": "invalid request" } }).to_string(), false);
        }
        let reply: Vec<String> = call
            .user_prompt
            .lines()
            .filter_map(|l| l.strip_prefix('[').and_then(|r| r.split_once(']')).map(|(n, _)| format!("[{n}] Line {n}")))
            .collect();
        (StatusCode::OK, vec![], json_chat_reply(&reply.join("\n")), false)
    });
    let (mock_url, calls, mock_task) = start_mock_llm(handler).await;
    let token = "e2e-rpg".to_string();
    let (addr, server_task) =
        start_server(&tmp.path().join("app"), "127.0.0.1:0".parse().unwrap(), token.clone()).await.unwrap();
    let base = format!("http://{addr}");
    let client = reqwest::Client::new();
    register_mock_provider(&client, &base, &token, &mock_url).await;
    client
        .patch(format!("{base}/api/config"))
        .bearer_auth(&token)
        .json(&json!({
            "model": "mockllm/test-1", "delay": 0, "api_key": "sk-rpg", "max_output_tokens": 1700,
            "compression_factor": 3.0, "enable_streaming": false, "max_retries": 0
        }))
        .send()
        .await
        .unwrap();

    let exe = root.join("Game.exe").to_string_lossy().into_owned();
    let post = |path: &str, body: Value| {
        let req = client.post(format!("{base}{path}")).bearer_auth(&token).json(&body);
        async move { req.send().await.unwrap().json::<Value>().await.unwrap() }
    };
    let progress = || {
        let req = client.get(format!("{base}/api/progress")).query(&[("folder", exe.as_str())]).bearer_auth(&token);
        async move { req.send().await.unwrap().json::<Value>().await.unwrap() }
    };
    let translate = || async {
        let job = post("/api/jobs", json!({ "kind": "translate", "inputs": [exe], "params": {} })).await;
        let done = wait_for_job_state(&client, &base, &token, job["id"].as_str().unwrap(), &["done", "failed"]).await;
        assert_eq!(done["state"], "done", "{done}");
    };
    let statuses = |rows: &Value| -> Vec<String> {
        rows.as_array().unwrap().iter().map(|r| r["status"].as_str().unwrap().to_string()).collect()
    };

    // opened: every file with text, not translated yet, no metadata.json row
    let imported = post("/api/library/import", json!({ "paths": [exe] })).await;
    assert_eq!(imported["selected_path"], exe.as_str(), "{imported}");
    let view = progress().await;
    assert_eq!(view["game"], true);
    let keys: Vec<&str> = view["chapters"].as_array().unwrap().iter().map(|r| r["key"].as_str().unwrap()).collect();
    assert_eq!(keys, ["Actors.json", "Map001.json", "scenario/Scenario.json"]);
    assert_eq!(statuses(&view["chapters"]), ["pending", "pending", "pending"]);
    assert_eq!((view["summary"]["total"].as_u64(), view["summary"]["pending"].as_u64()), (Some(3), Some(3)));
    assert!(view["chapters"][0].get("chunk_rows").is_none());
    let chunks = view["chapters"][1]["chunk_rows"].as_array().unwrap().len();
    assert!(chunks >= 3, "{view}");

    // the first run: the last chunk fails, and the file with it
    translate().await;
    let view = progress().await;
    assert_eq!(statuses(&view["chapters"]), ["completed", "failed", "completed"]);
    assert_eq!((view["summary"]["completed"].as_u64(), view["summary"]["failed"].as_u64()), (Some(2), Some(1)));
    let rows = statuses(&view["chapters"][1]["chunk_rows"]);
    assert!(rows[..chunks - 1].iter().all(|s| s == "completed"), "{rows:?}");
    assert_eq!(rows[chunks - 1], "failed");

    // the second run sends the failed chunk only; the other rows keep the model that translated them
    let set_config = |body: Value| {
        let req = client.patch(format!("{base}/api/config")).bearer_auth(&token).json(&body);
        async move { assert!(req.send().await.unwrap().status().is_success()) }
    };
    let models = |rows: &Value| -> Vec<String> {
        rows.as_array().unwrap().iter().map(|r| r["model"].as_str().unwrap().to_string()).collect()
    };
    set_config(json!({ "model": "mockllm/test-2" })).await;
    broken.store(false, std::sync::atomic::Ordering::SeqCst);
    calls.lock().unwrap().clear();
    translate().await;
    assert_eq!(calls.lock().unwrap().len(), 1);
    let view = progress().await;
    assert_eq!(statuses(&view["chapters"]), ["completed", "completed", "completed"]);
    let mut expected = vec!["mockllm/test-1"; chunks - 1];
    expected.push("mockllm/test-2");
    assert_eq!(models(&view["chapters"][1]["chunk_rows"]), expected);
    let saved: Value =
        serde_json::from_str(&std::fs::read_to_string(root.join("translated_data/Map001.json")).unwrap()).unwrap();
    let texts: Vec<&str> = saved["events"][1]["pages"][0]["list"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|c| c["code"] == 401)
        .map(|c| c["parameters"][0].as_str().unwrap())
        .collect();
    assert_eq!(texts.len(), 12);
    assert!(texts.iter().all(|t| t.starts_with("Line ")), "{texts:?}");
    let story: Value =
        serde_json::from_str(&std::fs::read_to_string(root.join("translated_data/scenario/Scenario.json")).unwrap()).unwrap();
    assert_eq!(story["序章_01"][0]["parameters"][0], "Line 1");

    // Retranslate Selected on chunk 2: only its strings go out again
    calls.lock().unwrap().clear();
    let reset = post("/api/progress/reset", json!({ "folder": exe, "keys": ["Map001.json::chunk_2"], "delete_files": true })).await;
    assert_eq!(reset["reset"], 1);
    assert_eq!(statuses(&reset["chapters"]), ["completed", "pending", "completed"]);
    assert_eq!(statuses(&reset["chapters"][1]["chunk_rows"])[..3], ["completed", "pending", "completed"]);
    translate().await;
    {
        let sent = calls.lock().unwrap();
        assert_eq!(sent.len(), 1);
        assert!(!sent[0].user_prompt.contains("第0話") && !sent[0].user_prompt.contains("第11話"));
    }

    // ... and on the file: all of it, its translated file removed first
    calls.lock().unwrap().clear();
    let reset = post("/api/progress/reset", json!({ "folder": exe, "keys": ["Map001.json"], "delete_files": true })).await;
    assert_eq!(reset["deleted_files"], 1);
    assert_eq!(statuses(&reset["chapters"][1]["chunk_rows"]), vec!["pending"; chunks]);
    translate().await;
    assert_eq!(calls.lock().unwrap().len(), chunks);
    assert_eq!(statuses(&progress().await["chapters"]), ["completed", "completed", "completed"]);

    // a chunk reset after the Output Token Limit changed: the file is split anew, still only that
    // chunk's strings go out
    calls.lock().unwrap().clear();
    let lines_of = |prompt: &str| -> Vec<usize> { (0..12).filter(|i| prompt.contains(&format!("第{i}話、"))).collect() };
    set_config(json!({ "max_output_tokens": 3200 })).await;
    let reset = post("/api/progress/reset", json!({ "folder": exe, "keys": ["Map001.json::chunk_1"], "delete_files": true })).await;
    let new_rows = statuses(&reset["chapters"][1]["chunk_rows"]);
    assert!(new_rows.len() > 1 && new_rows.len() < chunks, "{reset}");
    assert_eq!((new_rows[0].as_str(), new_rows.last().unwrap().as_str()), ("pending", "completed"));
    translate().await;
    {
        let sent = calls.lock().unwrap();
        assert_eq!(sent.len(), 1);
        let lines = lines_of(&sent[0].user_prompt);
        assert!(!lines.is_empty() && lines.len() < 12 / new_rows.len(), "{lines:?}");
        assert_eq!(lines, (0..lines.len()).collect::<Vec<_>>());
    }
    assert_eq!(statuses(&progress().await["chapters"]), ["completed", "completed", "completed"]);

    // the card counts the files
    let library: Value =
        client.get(format!("{base}/api/library")).bearer_auth(&token).send().await.unwrap().json().await.unwrap();
    let card = &library["books"][0];
    assert_eq!((card["title"].as_str(), card["total_chapters"].as_i64()), (Some("My Game v1.0"), Some(3)));
    assert_eq!(card["completed_chapters"], 3);

    server_task.abort();
    mock_task.abort();
}

/// Runs "Extract Glossary" and then the refinement on a book of three chapters whose answers repeat names;
/// returns the glossary's names after each and the deduplications the diff history has.
async fn extract_and_refine(settings: Value) -> (Vec<Vec<[String; 3]>>, Vec<String>) {
    let tmp = tempfile::tempdir().unwrap();
    let handler: MockHandler = Arc::new(|call, _idx| {
        let row = |rows: &str| format!("type,raw_name,translated_name,gender\n{rows}\n");
        let reply = if call.user_prompt.contains("第一城") {
            row("character,岳临渊,Yue Linyuan,\nterm,青铜古镜,Bronze Mirror,")
        } else if call.user_prompt.contains("第二城") {
            row("character,岳临渊,Yue Linyuan,male")
        } else if call.user_prompt.contains("第三城") {
            row("term,古铜宝鉴,Bronze Mirror,\nterm,寒霜剑,Frost Sword,")
        } else {
            row("character,岳临渊,Yue Linyuan,male\ncharacter,岳临渊大侠,Yue Linyuan,male\nterm,青铜古镜,Old Mirror,\nterm,寒霜剑,Frost Sword,")
        };
        (StatusCode::OK, vec![], json_chat_reply(&reply), false)
    });
    let (mock_url, _calls, mock_task) = start_mock_llm(handler).await;
    let token = "e2e-dedup".to_string();
    let (addr, server_task) =
        start_server(tmp.path(), "127.0.0.1:0".parse().unwrap(), token.clone()).await.unwrap();
    let base = format!("http://{addr}");
    let client = reqwest::Client::new();
    register_mock_provider(&client, &base, &token, &mock_url).await;
    let mut config = json!({
        "model": "mockllm/test-1", "delay": 0, "api_key": "sk-dedup", "auto_glossary_mode": "balanced",
        "enable_streaming": false, "multipass_mode": false, "glossary_diff_tracking": true, "glossary_request_merge_count": 1,
    });
    config.as_object_mut().unwrap().extend(settings.as_object().unwrap().clone());
    client.patch(format!("{base}/api/config")).bearer_auth(&token).json(&config).send().await.unwrap();

    let body = "<p>岳临渊手持寒霜剑与青铜古镜,走进城门。古铜宝鉴在月光下闪着微光。</p>";
    let chapters: Vec<String> = ["第一城", "第二城", "第三城"].iter().map(|c| format!("<p>{c}</p>{body}")).collect();
    let epub = build_sample_epub(
        tmp.path(),
        "repeats.epub",
        vec![("Ch1", &chapters[0]), ("Ch2", &chapters[1]), ("Ch3", &chapters[2])],
    );
    let import = json!({ "paths": [epub.to_string_lossy()] });
    client.post(format!("{base}/api/library/import")).bearer_auth(&token).json(&import).send().await.unwrap();
    let get = |path: &'static str| client.get(format!("{base}{path}")).bearer_auth(&token);
    let library: Value = get("/api/library").send().await.unwrap().json().await.unwrap();
    let folder = PathBuf::from(library["books"][0]["output_folder"].as_str().unwrap());
    let book = library["books"][0]["id"].as_str().unwrap().to_string();

    let mut names = Vec::new();
    for params in [json!({"action": "extract"}), json!({"action": "refine", "enable_refinement": true})] {
        let job = json!({ "kind": "glossary", "inputs": [epub.to_string_lossy()], "params": params });
        let job: Value =
            client.post(format!("{base}/api/jobs")).bearer_auth(&token).json(&job).send().await.unwrap().json().await.unwrap();
        let ended = wait_for_job_state(&client, &base, &token, job["id"].as_str().unwrap(), &["done", "failed"]).await;
        assert_eq!(ended["state"], "done");
        let glossary: Value =
            get("/api/glossary").query(&[("book", &book)]).send().await.unwrap().json().await.unwrap();
        names.push(
            glossary["rows"]
                .as_array()
                .unwrap()
                .iter()
                .map(|r| ["source", "translation", "gender"].map(|k| r[k].as_str().unwrap_or("").to_string()))
                .collect(),
        );
    }
    let mut passes: Vec<_> = glossarion_core::glossary_history::versions(&folder.join("glossary.csv"))
        .into_iter()
        .filter(|v| v.kind == "dedup")
        .collect();
    passes.sort_by(|a, b| a.time.total_cmp(&b.time).then(a.id.cmp(&b.id)));
    let passes = passes.into_iter().map(|v| format!("{} {}->{}", v.context, v.entries_before.unwrap_or(0), v.entries)).collect();
    server_task.abort();
    mock_task.abort();
    (names, passes)
}

/// PySide6 deduplicates the glossary after every batch (Minimal: once, at the end), and in the refinement
/// every entry type and then the whole glossary.
#[tokio::test]
async fn repeated_names_are_deduplicated_where_pyside6_does_it() {
    let extracted = [["岳临渊", "Yue Linyuan", "male"], ["青铜古镜", "Bronze Mirror", ""], ["寒霜剑", "Frost Sword", ""]];
    // the parallel requests of one batch are stored as they arrive; both orders give these rows
    let (names, passes) =
        extract_and_refine(json!({"batch_translation": true, "batch_size": 2, "glossary_batch_size": 2})).await;
    assert_eq!(names[0], extracted);
    assert_eq!(names[1], [["岳临渊", "Yue Linyuan", "male"], ["青铜古镜", "Old Mirror", ""], ["寒霜剑", "Frost Sword", ""]]);
    assert_eq!(
        passes,
        [
            "Glossary extraction – batch 1/2 dedup (2 chapters, parallel requests) 3->2",
            "Glossary extraction – batch 2/2 dedup (1 chapter, parallel requests) 4->3",
            "Glossary refinement – character entries dedup (1 chunk(s) of 1 entries) 2->1",
            "Glossary refinement – term entries dedup (1 chunk(s) of 2 entries) 2->2",
            "Glossary refinement – final merge dedup (character, term) 3->3",
        ]
    );
    let (names, passes) = extract_and_refine(json!({"batch_translation": false})).await;
    assert_eq!(names[0], extracted);
    assert_eq!(
        passes[..3],
        [
            "Glossary extraction – chapter 1 dedup (sequential) 2->2",
            "Glossary extraction – chapter 2 dedup (sequential) 3->2",
            "Glossary extraction – chapter 3 dedup (sequential) 4->3",
        ]
    );
    let (names, passes) = extract_and_refine(json!({"auto_glossary_mode": "minimal"})).await;
    assert_eq!(names[0].len(), 2);
    assert_eq!(
        passes[..2],
        [
            "Glossary extraction – chunk 1/1 (2 entries, sequential requests) 0->2",
            "Glossary extraction – dedup (single request) 2->2",
        ]
    );
}

/// Vision mode on a page with prose and pictures, where the model drops the picture tags: each picture's
/// text stays at its picture, and retranslating the chapter does not read or translate the pictures again.
/// The PySide6 / Flet twin is `tests/test_image_text_placement_e2e.py`.
#[tokio::test]
async fn picture_text_stays_at_its_picture_and_is_not_translated_again() {
    let tmp = tempfile::tempdir().unwrap();
    let handler: MockHandler = Arc::new(|call, _idx| {
        let reply = if let Some(width) = call.picture {
            format!("그림 속의 글 PIC{width} 입니다")
        } else if let Some(at) = call.user_prompt.find("PIC") {
            format!("Picture text DONE{}.", &call.user_prompt[at + 3..at + 5])
        } else {
            (1..=4).map(|n| format!("<p>Story EN{n} goes on for a while.</p>")).collect::<String>()
        };
        (StatusCode::OK, vec![], json_chat_reply(&reply), false)
    });
    let (mock_url, calls, mock_task) = start_mock_llm(handler).await;
    let token = "e2e-pictures".to_string();
    let (addr, server_task) = start_server(tmp.path(), "127.0.0.1:0".parse().unwrap(), token.clone()).await.unwrap();
    let base = format!("http://{addr}");
    let client = reqwest::Client::new();
    register_mock_provider(&client, &base, &token, &mock_url).await;
    client
        .patch(format!("{base}/api/config"))
        .bearer_auth(&token)
        .json(&json!({
            "model": "mockllm/test-1", "delay": 0, "api_key": "sk-pictures", "auto_glossary_mode": "no_glossary",
            "enable_streaming": false, "batch_translation": false,
            "output_mode": "vision", "emergency_image_restore": true
        }))
        .send()
        .await
        .unwrap();

    let prose = "그는 천천히 문을 열고 어두운 복도를 따라 걸어갔다. 아무도 그의 발소리를 듣지 못했다.";
    let body = format!(
        r#"<p>PARA1 {prose}</p><p>PARA2 {prose}</p><p><img src="p51.png"/></p><p>PARA3 {prose}</p><p><img src="p52.png"/></p><p>PARA4 {prose}</p>"#
    );
    let epub = build_sample_epub(tmp.path(), "pictures.epub", vec![("제1장", &body)]);
    // the pictures, beside the chapter that shows them
    let folder = {
        let zip = zip::ZipArchive::new(std::fs::File::open(&epub).unwrap()).unwrap();
        let names: Vec<String> = zip.file_names().flatten().map(|n| n.to_string()).collect();
        let mut found = None;
        let mut zip = zip;
        for name in names.iter().filter(|n| n.ends_with("html")) {
            let mut text = String::new();
            std::io::Read::read_to_string(&mut zip.by_name(name).unwrap(), &mut text).unwrap();
            if text.contains("PARA1") {
                found = Some(name.rsplit_once('/').map(|(dir, _)| format!("{dir}/")).unwrap_or_default());
            }
        }
        found.expect("the chapter is in the EPUB")
    };
    let file = std::fs::OpenOptions::new().read(true).write(true).open(&epub).unwrap();
    let mut zip = zip::ZipWriter::new_append(file).unwrap();
    for width in [51u32, 52] {
        let mut png = std::io::Cursor::new(Vec::new());
        image::DynamicImage::new_rgb8(width, 40).write_to(&mut png, image::ImageFormat::Png).unwrap();
        zip.start_file(format!("{folder}p{width}.png"), zip::write::SimpleFileOptions::default()).unwrap();
        std::io::Write::write_all(&mut zip, png.get_ref()).unwrap();
    }
    zip.finish().unwrap();

    client
        .post(format!("{base}/api/library/import"))
        .bearer_auth(&token)
        .json(&json!({ "paths": [epub.to_string_lossy()] }))
        .send()
        .await
        .unwrap();
    let get = |url: String| {
        let (client, token) = (client.clone(), token.clone());
        async move { client.get(url).bearer_auth(token).send().await.unwrap().json::<Value>().await.unwrap() }
    };
    let lib = get(format!("{base}/api/library")).await;
    let book_id = lib["books"][0]["id"].as_str().unwrap().to_string();
    let out_folder = PathBuf::from(lib["books"][0]["output_folder"].as_str().unwrap());

    let mut requests = Vec::new();
    for round in 0..2 {
        let rows = get(format!("{base}/api/progress?folder={}", out_folder.to_string_lossy())).await;
        let row = rows["chapters"]
            .as_array()
            .unwrap()
            .iter()
            .find(|c| c["key"] != "metadata.json")
            .expect("the chapter has a row")
            .clone();
        let request = if round == 0 {
            json!({ "kind": "translate", "inputs": [epub.to_string_lossy()], "params": { "mode": "translate_only" } })
        } else {
            json!({ "kind": "retranslate", "inputs": [book_id], "params": { "chapter_keys": [row["key"]] } })
        };
        let job: Value =
            client.post(format!("{base}/api/jobs")).bearer_auth(&token).json(&request).send().await.unwrap().json().await.unwrap();
        let done = wait_for_job_state(&client, &base, &token, job["id"].as_str().expect("a job"), &["done", "failed"]).await;
        assert_eq!(done["state"], "done");

        let html = std::fs::read_to_string(out_folder.join(row["output_file"].as_str().unwrap())).unwrap();
        let places: Vec<usize> = ["EN1", "EN2", "p51.png", "DONE51", "EN3", "p52.png", "DONE52", "EN4"]
            .iter()
            .map(|mark| html.find(mark).unwrap_or_else(|| panic!("{mark} is missing: {html}")))
            .collect();
        assert!(places.windows(2).all(|w| w[0] < w[1]), "{html}");
        requests.push(std::mem::take(&mut *calls.lock().unwrap()));
    }
    let of_pictures = |calls: &[RecordedCall]| {
        calls.iter().filter(|c| c.picture.is_some() || c.user_prompt.contains("PIC")).count()
    };
    assert_eq!(of_pictures(&requests[0]), 4, "each picture is read, then its text translated");
    assert_eq!(of_pictures(&requests[1]), 0, "the finished pictures were sent again");
    assert!(requests[1].iter().any(|c| c.user_prompt.contains("PARA1")), "the prose was not translated again");

    server_task.abort();
    mock_task.abort();
}
