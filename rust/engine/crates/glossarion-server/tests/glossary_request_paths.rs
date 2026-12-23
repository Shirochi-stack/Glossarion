//! Every request of a whole run carries the glossary PySide6's request carries: chapters (in chunks),
//! refinement, headers and the title. `glossary_request_paths.json` holds an invented book and what the real
//! `TransateKRtoEN.main()` sends for it (`tests/test_glossary_request_paths.py --write` writes it).

use axum::extract::State;
use axum::routing::post;
use axum::{Json, Router};
use glossarion_server::start_server;
use regex::Regex;
use reqwest::Method;
use serde_json::{json, Map, Value};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

const MARK: &str = "@@GLOSSARY@@";
type Requests = Arc<Mutex<Vec<(String, String)>>>;

/// The marked paragraphs of a request: `P0101` in the source, `E0101` in the translation.
fn marks(kind: &str, text: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for found in Regex::new(&format!(r"{kind}(\d{{4}})")).unwrap().captures_iter(text) {
        if !out.contains(&found[1].to_string()) {
            out.push(found[1].to_string());
        }
    }
    out
}

const NAMES: [(&str, &str); 7] = [
    ("민호", "Minho"),
    ("수아", "Sua"),
    ("하준", "Hajun"),
    ("서린", "Seorin"),
    ("세드릭", "Cedric"),
    ("백작", "Count"),
    ("검은 성", "Black Castle"),
];
const WORDS: [&str; 10] =
    ["amber", "bridge", "candle", "dagger", "ember", "forest", "garden", "harbor", "island", "jungle"];

/// The fake model of the Python test.
fn reply(user: &str) -> String {
    let names = |text: &str| -> Vec<&str> {
        NAMES.iter().filter(|(raw, name)| text.contains(raw) || text.contains(name)).map(|(_, name)| *name).collect()
    };
    let mut lines: Vec<(String, String)> = Vec::new();
    for found in Regex::new(r"[PE](\d{4})([^<]*)").unwrap().captures_iter(user) {
        let (mark, text) = (&found[1], &found[2]);
        if lines.iter().any(|(m, _)| m == mark) {
            continue;
        }
        let digits = mark.repeat(6);
        let words = digits.bytes().enumerate().map(|(place, digit)| WORDS[(usize::from(digit - b'0') + 3 * place) % 10]);
        lines.push((mark.into(), format!("<p>E{mark} {}.</p>", names(text).into_iter().chain(words).collect::<Vec<_>>().join(" "))));
    }
    if !lines.is_empty() {
        let title = Regex::new("<h1>([^<]*)").unwrap().captures(user).map(|found| names(&found[1]));
        let title = title.map(|names| format!("<h1>{}</h1>", [vec!["Chapter"], names].concat().join(" ")));
        return title.into_iter().chain(lines.into_iter().map(|(_, line)| line)).collect::<Vec<_>>().join("\n");
    }    let start = user.rfind("\n{").unwrap_or_else(|| panic!("no fields in {user:?}"));
    let fields: Map<String, Value> = serde_json::from_str(&user[start..=user.rfind('}').unwrap()]).unwrap();
    let name = |key: &String| if key == "title" { "The Black Castle".into() } else { format!("Chapter {key}: Letter") };
    Value::Object(fields.keys().map(|key| (key.clone(), json!(name(key)))).collect()).to_string()
}

/// What the request is for, and the glossary it carries.
fn request_of((system, user): &(String, String)) -> Value {
    let (source, translated) = (marks("P", user), marks("E", user));
    let name = match (translated.as_slice(), source.as_slice()) {
        ([first, .., last], _) => format!("refine {first}-{last}"),
        (_, [first, .., last]) => format!("translate {first}-{last}"),
        _ if user.contains("\"title\"") => "title".to_string(),
        _ => "headers".to_string(),
    };
    json!([name, system.split_once(MARK).map(|(_, glossary)| glossary.trim())])
}

async fn chat(State(seen): State<Requests>, Json(body): Json<Value>) -> Json<Value> {
    let text = |role: &str| {
        let of_role = body["messages"].as_array().unwrap().iter().filter(|m| m["role"] == role);
        of_role.filter_map(|m| m["content"].as_str()).collect::<Vec<_>>().join("\n")
    };
    let (system, user) = (text("system"), text("user"));
    let content = reply(&user);
    seen.lock().unwrap().push((system, user));
    Json(json!({
        "id": "x", "object": "chat.completion", "model": "m",
        "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": content}}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
    }))
}

fn write_epub(path: &Path, files: &Map<String, Value>) {
    let mut zip = zip::ZipWriter::new(std::fs::File::create(path).unwrap());
    for (name, text) in files {
        zip.start_file(name.as_str(), zip::write::SimpleFileOptions::default()).unwrap();
        zip.write_all(text.as_str().unwrap().as_bytes()).unwrap();
    }
    zip.finish().unwrap();
}

struct App {
    client: reqwest::Client,
    base: String,
    server: tokio::task::JoinHandle<anyhow::Result<()>>,
}

impl App {
    async fn start(data: &Path) -> Self {
        let (addr, server) =
            start_server(&data.join("app"), "127.0.0.1:0".parse().unwrap(), "paths".into()).await.unwrap();
        Self { client: reqwest::Client::new(), base: format!("http://{addr}/api"), server }
    }

    async fn send(&self, method: Method, path: &str, body: Value) -> Value {
        let request = self.client.request(method, format!("{}/{path}", self.base)).bearer_auth("paths").json(&body);
        let response = request.send().await.unwrap();
        assert!(response.status().is_success(), "{}", response.text().await.unwrap());
        response.json().await.unwrap()
    }

    /// Import the invented book; its output folder.
    async fn import(&self, book: &Path, data: &Value) -> PathBuf {
        write_epub(book, data["epub"].as_object().unwrap());
        self.send(Method::POST, "library/import", json!({"paths": [book.to_string_lossy()]})).await;
        let library = self.send(Method::GET, "library", json!({})).await;
        PathBuf::from(library["books"][0]["output_folder"].as_str().unwrap())
    }
}

impl Drop for App {
    fn drop(&mut self) {
        self.server.abort();
    }
}

async fn run(data: &Value, case: &Value) -> Vec<Value> {
    let tmp = tempfile::tempdir().unwrap();
    let work = tmp.path().join("work");
    std::fs::create_dir_all(&work).unwrap();
    let seen: Requests = Default::default();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let mock = format!("http://{}/v1", listener.local_addr().unwrap());
    let model = Router::new().route("/v1/chat/completions", post(chat)).with_state(seen.clone());
    tokio::spawn(async move { axum::serve(listener, model).await });

    let app = App::start(tmp.path()).await;
    let provider = json!({
        "id": "mockllm", "name": "Mock", "adapter": "openai_compatible", "base_url": mock,
        "default_models": ["mockllm/test-1"], "route_prefixes": ["mockllm/"], "requires_api_key": true
    });
    app.send(Method::POST, "providers", provider).await;
    let mut config = data["config"].as_object().unwrap().clone();
    config.extend(case["config"].as_object().cloned().unwrap_or_default());
    config.extend([("model".into(), json!("mockllm/test-1")), ("api_key".into(), json!("sk-test"))]);
    config.entry("auto_compile_output").or_insert(json!(true)); // the headers are translated then
    for key in ["additional_glossary_path", "manual_glossary_path"] {
        if let Some(path) = config.get(key).and_then(Value::as_str) {
            let path = json!(work.join(path).to_string_lossy());
            config.insert(key.into(), path);
        }
    }
    app.send(Method::PATCH, "config", Value::Object(config)).await;

    let book = work.join("Book.epub");
    let folder = app.import(&book, data).await;
    let own = data["files"].as_object().unwrap().iter();
    for (name, content) in own.chain(case["files"].as_object().into_iter().flatten()) {
        let path = case["places"][name].as_str().map_or_else(|| folder.join(name), |place| work.join(place));
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, content.as_str().map_or_else(|| content.to_string(), String::from)).unwrap();
    }

    let job = json!({"kind": "translate", "inputs": [book.to_string_lossy()], "params": {"mode": "auto"}});
    let job = app.send(Method::POST, "jobs", job).await;
    let mut state = Value::Null;
    for _ in 0..1200 {
        let jobs = app.send(Method::GET, "jobs", json!({})).await;
        let ended = jobs["history"].as_array().unwrap().iter().find(|j| j["id"] == job["id"]);
        state = ended.map(|j| j["state"].clone()).unwrap_or_default();
        if ["done", "failed", "stopped"].iter().any(|end| state == *end) {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    }
    assert_eq!(state, "done", "{}", case["name"]);
    let requests = seen.lock().unwrap();
    requests.iter().map(request_of).collect()
}

#[tokio::test]
async fn every_request_carries_the_glossary_of_pyside6() {
    let data: Value = serde_json::from_str(include_str!("fixtures/glossary_request_paths.json")).unwrap();
    let mut wrong = Vec::new();
    for case in data["cases"].as_array().unwrap() {
        let got = run(&data, case).await;
        let expected = case["requests"].as_array().unwrap();
        for request in got.iter().filter(|r| !expected.contains(r)) {
            wrong.push(format!("{}: this app sends {}\n{}", case["name"], request[0], request[1].as_str().unwrap_or("none")));
        }
        for request in expected.iter().filter(|r| !got.contains(r)) {
            wrong.push(format!("{}: PySide6 sends {}\n{}", case["name"], request[0], request[1].as_str().unwrap_or("none")));
        }
        assert_eq!(got.len(), expected.len(), "{}: number of requests", case["name"]);
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n\n"));
}

/// "Load Glossary": the file becomes the book's glossary, as PySide6's run copies it into the output folder.
#[tokio::test]
async fn a_loaded_glossary_replaces_the_one_of_the_book() {
    let data: Value = serde_json::from_str(include_str!("fixtures/glossary_request_paths.json")).unwrap();
    let tmp = tempfile::tempdir().unwrap();
    let app = App::start(tmp.path()).await;
    let folder = app.import(&tmp.path().join("Book.epub"), &data).await;
    let library = app.send(Method::GET, "library", json!({})).await;
    let book = &library["books"][0]["id"];
    let texts = [data["files"]["glossary.csv"].as_str().unwrap(), "=== TERMS ===\r\n* 등불 = Lamp\r\n* 검 = Sword\r\n"];
    for (n, text) in texts.iter().enumerate() {
        let file = tmp.path().join(format!("{n}.csv"));
        std::fs::write(&file, text).unwrap();
        app.send(Method::POST, "glossary/attach", json!({"book": book, "path": file.to_string_lossy()})).await;
        assert_eq!(std::fs::read_to_string(folder.join("glossary.csv")).unwrap(), *text);
    }
    let view = app.send(Method::GET, &format!("glossary?book={}", book.as_str().unwrap()), json!({})).await;
    assert_eq!(view["rows"].as_array().unwrap().len(), 2);
}