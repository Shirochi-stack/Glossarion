//! The install end to end against a fake release feed: a local HTTP server that serves releases.json, the
//! files with GitHub-style digests (or `.sha256.json` sidecars), honours Range requests and can cut a download in half. The
//! "installed app" is a tiny exe compiled by the test (tests/fixtures/fake_glossarion.rs) that answers
//! `--package-install` like the real one.

use axum::body::{Body, Bytes};
use axum::extract::{Path as AxPath, State};
use axum::http::{header, HeaderMap, StatusCode};
use axum::response::Response;
use axum::routing::get;
use axum::Router;
use glossarion_setup::install::{resolve, run_install, Env, InstallRequest, Progress, Reporter};
use glossarion_setup::os::Target;
use glossarion_setup::release::Feed;
use glossarion_setup::{plan, record, AppId};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;
use tokio_util::sync::CancellationToken;

const FAKE_SRC: &str = include_str!("fixtures/fake_glossarion.rs");

fn fake_exe_bytes() -> &'static Vec<u8> {
    static EXE: OnceLock<Vec<u8>> = OnceLock::new();
    EXE.get_or_init(|| {
        let dir = tempfile::tempdir().unwrap();
        let src = dir.path().join("fake_glossarion.rs");
        std::fs::write(&src, FAKE_SRC).unwrap();
        let out = dir.path().join(if cfg!(windows) { "fake.exe" } else { "fake" });
        let status = std::process::Command::new("rustc")
            .args(["--edition", "2021", "-o"])
            .arg(&out)
            .arg(&src)
            .status()
            .expect("rustc is on the PATH in cargo test");
        assert!(status.success());
        std::fs::read(&out).unwrap()
    })
}

fn sha(bytes: &[u8]) -> String {
    Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect()
}

fn app_zip(top: &str, exe_name: &str, filler: usize) -> Vec<u8> {
    let mut buf = std::io::Cursor::new(Vec::new());
    {
        let mut zw = zip::ZipWriter::new(&mut buf);
        let o = zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);
        zw.add_directory(format!("{top}/"), o).unwrap();
        zw.start_file(format!("{top}/{exe_name}"), o.unix_permissions(0o755)).unwrap();
        zw.write_all(fake_exe_bytes()).unwrap();
        zw.start_file(format!("{top}/_internal/data.bin"), o).unwrap();
        let mut x = 12345u32;
        let filler: Vec<u8> = (0..filler)
            .map(|_| {
                x = x.wrapping_mul(1664525).wrapping_add(1013904223);
                (x >> 24) as u8
            })
            .collect();
        zw.write_all(&filler).unwrap();
        zw.finish().unwrap();
    }
    buf.into_inner()
}

struct Srv {
    files: BTreeMap<String, Vec<u8>>,
    releases: String,
    /// first full request of this file is cut after half of it
    cut_once: Option<String>,
    cut_done: AtomicBool,
    /// send the file in small slow chunks
    slow: bool,
    corrupt: Option<String>,
    ranges: Mutex<Vec<(String, Option<u64>)>>,
    bytes_sent: AtomicU64,
}

async fn releases_json(State(s): State<Arc<Srv>>) -> Response {
    Response::builder().header(header::CONTENT_TYPE, "application/json").body(Body::from(s.releases.clone())).unwrap()
}

async fn file(State(s): State<Arc<Srv>>, AxPath((tag, fname)): AxPath<(String, String)>, headers: HeaderMap) -> Response {
    let name = format!("{tag}__{fname}");
    let Some(data) = s.files.get(&name) else {
        return Response::builder().status(StatusCode::NOT_FOUND).body(Body::empty()).unwrap();
    };
    let start = headers
        .get(header::RANGE)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("bytes="))
        .and_then(|v| v.trim_end_matches('-').parse::<u64>().ok());
    s.ranges.lock().unwrap().push((name.clone(), start));
    let from = start.unwrap_or(0) as usize;
    let mut body = data[from..].to_vec();
    if s.corrupt.as_deref() == Some(name.as_str()) && body.len() > 100 {
        body[50] ^= 0xff;
    }
    let cut = start.is_none() && s.cut_once.as_deref() == Some(name.as_str()) && !s.cut_done.swap(true, Ordering::SeqCst);
    let total = body.len();
    let chunk = if s.slow { 16 * 1024 } else { 256 * 1024 };
    let s2 = s.clone();
    let stream = futures::stream::unfold(0usize, move |pos| {
        let body = body.clone();
        let s = s2.clone();
        async move {
            if pos >= total {
                return None;
            }
            if cut && pos >= total / 2 {
                return Some((Err(std::io::Error::other("connection cut")), total));
            }
            if s.slow {
                tokio::time::sleep(Duration::from_millis(15)).await;
            }
            let end = (pos + chunk).min(total);
            s.bytes_sent.fetch_add((end - pos) as u64, Ordering::SeqCst);
            Some((Ok::<Bytes, std::io::Error>(Bytes::from(body[pos..end].to_vec())), end))
        }
    });
    let mut rb = Response::builder().header(header::CONTENT_LENGTH, total.to_string());
    rb = if start.is_some() {
        rb.status(StatusCode::PARTIAL_CONTENT).header(
            header::CONTENT_RANGE,
            format!("bytes {from}-{}/{}", data.len() - 1, data.len()),
        )
    } else {
        rb.status(StatusCode::OK)
    };
    rb.body(Body::from_stream(stream)).unwrap()
}

/// How the feed publishes a file's SHA-256.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Chk {
    /// GitHub's asset `digest` only (GitHub releases since v9.15.35: no sidecars)
    Digest,
    /// a `<file>.sha256.json` sidecar only (the GitLab mirror, older releases)
    Sidecar,
    /// neither
    Nothing,
}

struct Rel {
    tag: &'static str,
    /// (file name, bytes, how its checksum is published)
    files: Vec<(String, Vec<u8>, Chk)>,
}

struct Feeder {
    base: String,
    srv: Arc<Srv>,
}

async fn serve(releases: Vec<Rel>, cut_once: Option<&str>, slow: bool) -> Feeder {
    serve_with(releases, cut_once, slow, None).await
}

async fn serve_with(releases: Vec<Rel>, cut_once: Option<&str>, slow: bool, corrupt: Option<&str>) -> Feeder {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://127.0.0.1:{}/", listener.local_addr().unwrap().port());
    let mut files = BTreeMap::new();
    let mut json = Vec::new();
    for r in &releases {
        let mut assets = Vec::new();
        for (name, bytes, chk) in &r.files {
            let key = format!("{}__{}", r.tag, name);
            files.insert(key.clone(), bytes.clone());
            let mut asset = serde_json::json!({"name": name, "size": bytes.len(), "browser_download_url": format!("{base}dl/{}/{name}", r.tag)});
            if *chk == Chk::Digest {
                asset["digest"] = serde_json::json!(format!("sha256:{}", sha(bytes)));
            }
            assets.push(asset);
            if *chk == Chk::Sidecar {
                let sc = serde_json::to_vec(&serde_json::json!({"schema_version": 1, "tag": r.tag, "name": name, "size": bytes.len(), "sha256": sha(bytes)})).unwrap();
                let sname = format!("{name}.sha256.json");
                let skey = format!("{}__{}", r.tag, sname);
                assets.push(serde_json::json!({"name": sname, "size": sc.len(), "browser_download_url": format!("{base}dl/{}/{sname}", r.tag)}));
                files.insert(skey, sc);
            }
        }
        json.push(serde_json::json!({"tag_name": r.tag, "name": r.tag, "draft": false, "prerelease": false, "assets": assets}));
    }
    let srv = Arc::new(Srv {
        files,
        releases: serde_json::to_string(&json).unwrap(),
        cut_once: cut_once.map(|n| format!("{}__{}", releases[0].tag, n)),
        cut_done: AtomicBool::new(false),
        slow,
        corrupt: corrupt.map(|n| format!("{}__{}", releases[0].tag, n)),
        ranges: Mutex::new(vec![]),
        bytes_sent: AtomicU64::new(0),
    });
    let app = Router::new().route("/releases.json", get(releases_json)).route("/dl/{tag}/{name}", get(file)).with_state(srv.clone());
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    Feeder { base, srv }
}

fn manifest_json() -> Vec<u8> {
    serde_json::to_vec(&serde_json::json!({
        "schema_version": 1, "target": "cp312-win_amd64", "app_version": "9.15.35",
        "packages": {
            "manga": {"wheels": [{"name": "onnxruntime", "version": "1", "filename": "a-1-py3-none-any.whl", "url": "https://x/a.whl", "sha256": "00", "size": 1000}]},
            "pytorch": {"wheels": [{"size": 5000}]},
            "gpu": {"wheels": [{"size": 90000}]},
            "argos": {"wheels": [{"size": 3000}]},
            "huggingface": {"wheels": [{"size": 2000}]}
        }
    }))
    .unwrap()
}

/// The PySide6 base: the standard folder build, one top folder `Glossarion_v<ver>/` holding `Glossarion v<ver>.exe`.
const BASE_ZIP: &str = "Glossarion_v9.15.35.zip";
const BASE_EXE: &str = "Glossarion v9.15.35.exe";
const MANIFEST: &str = "Glossarion_packages_manifest_cp312-win_amd64.json";

/// A release as GitHub serves it from v9.15.35: the asset digests, no sidecars, the setup exe and the
/// one-file builds beside the app files.
fn pyside_release(tag: &'static str, filler: usize) -> Rel {
    Rel {
        tag,
        files: vec![
            (BASE_ZIP.to_string(), app_zip("Glossarion_v9.15.35", BASE_EXE, filler), Chk::Digest),
            (MANIFEST.to_string(), manifest_json(), Chk::Digest),
            ("X_Glossarion_Flet_Mini_v9.15.35_Windows_x64.zip".to_string(), app_zip("Flet_Mini", "Glossarion Flet Mini.exe", 1000), Chk::Digest),
            ("R_Glossarion_Rust_v9.15.35_Windows_x64.zip".to_string(), app_zip("Glossarion_Rust", "glossarion-rust.exe", 1000), Chk::Digest),
            ("B_Glossarion_Setup_v9.15.35.exe".to_string(), b"setup".to_vec(), Chk::Digest),
            ("Glossarion.v9.15.35.exe".to_string(), b"standard".to_vec(), Chk::Digest),
            ("Z_Glossarion_v9.15.35_Linux.zip".to_string(), app_zip("linux", "Glossarion", 1000), Chk::Digest),
            ("L_Glossarion_Lite.v9.15.35.exe".to_string(), b"lite".to_vec(), Chk::Digest),
        ],
    }
}

/// The same files with `.sha256.json` sidecars and no digests (the GitLab mirror, releases before v9.15.35).
fn with_sidecars(mut rel: Rel) -> Rel {
    for f in &mut rel.files {
        f.2 = Chk::Sidecar;
    }
    rel
}

struct Sandbox {
    _tmp: tempfile::TempDir,
    base: PathBuf,
    env: Env,
}

fn sandbox(feed: &Feeder, tag: Option<&str>) -> Sandbox {
    let tmp = tempfile::tempdir().unwrap();
    let base = tmp.path().join("Glossarion");
    let mut env = Env::new(Feed::parse(&feed.base).unwrap(), tag.map(String::from), &base);
    // the Windows files on any machine (the macOS / Linux flows have their own tests below)
    env.target = Target::WINDOWS_X64;
    env.rust_data_dir = tmp.path().join("rust-data");
    env.desktop_dir = Some(tmp.path().join("Desktop"));
    env.start_menu_dir = Some(tmp.path().join("StartMenu").join("Glossarion"));
    let me = tmp.path().join("setup-self.exe");
    std::fs::write(&me, b"installer").unwrap();
    env.self_exe = Some(me);
    env.retry_delay = Duration::from_millis(20);
    Sandbox { base, env, _tmp: tmp }
}

fn collect() -> (Reporter, Arc<Mutex<Vec<Progress>>>) {
    let log = Arc::new(Mutex::new(Vec::new()));
    let l2 = log.clone();
    (Arc::new(move |p| l2.lock().unwrap().push(p)), log)
}

fn request(sb: &Sandbox, app: AppId, packages: &[&str]) -> InstallRequest {
    InstallRequest {
        app,
        folder: sb.base.join(app.folder_name()),
        packages: packages.iter().map(|s| s.to_string()).collect(),
        desktop_shortcut: true,
        start_menu_shortcut: true,
        packages_only: false,
    }
}

#[tokio::test]
async fn pyside6_installs_resumes_a_cut_download_and_runs_the_apps_own_package_install() {
    let feed = serve(vec![pyside_release("v9.15.35", 1_500_000)], Some(BASE_ZIP), false).await;
    let sb = sandbox(&feed, None);
    let req = request(&sb, AppId::Pyside6, &["manga", "argos"]);
    let (report, log) = collect();
    let done = run_install(&sb.env, &req, report, CancellationToken::new()).await.unwrap();

    // extracted without the zip's top folder, exe found, the record written last
    let exe_name = BASE_EXE;
    assert!(req.folder.join(exe_name).is_file());
    assert!(req.folder.join("_internal").join("data.bin").is_file());
    assert_eq!(done.version, "9.15.35");
    let rec = record::read_record(&req.folder).unwrap();
    assert_eq!((rec.app, rec.exe.as_str(), rec.tag.as_str()), (AppId::Pyside6, BASE_EXE, "v9.15.35"));
    // argos needs PyTorch: it comes with it; order is the plan's
    assert_eq!(rec.packages, ["pytorch", "manga", "argos"]);
    assert!(done.warnings.iter().any(|w| w.contains("needs PyTorch (CPU)")));

    // the cut download resumed with a range request, not from zero
    let ranges = feed.srv.ranges.lock().unwrap().clone();
    let zip_key = format!("v9.15.35__{BASE_ZIP}");
    let zip_reqs: Vec<_> = ranges.iter().filter(|(n, _)| *n == zip_key).collect();
    assert!(zip_reqs.len() >= 2, "{zip_reqs:?}");
    assert!(zip_reqs[1].1.is_some_and(|r| r > 0));
    // the zip is gone, the verified manifest stays for the app's own run
    assert!(!sb.env.work_dir.join(BASE_ZIP).exists());

    // the app ran with the package ids and the release's manifest
    let args = std::fs::read_to_string(req.folder.join("fake_args.txt")).unwrap();
    let a: Vec<&str> = args.lines().collect();
    assert_eq!(&a[..4], ["--package-install", "pytorch", "manga", "argos"]);
    assert!(a.contains(&"--package-manifest") && a.contains(&"--package-out"));

    // progress: every stage, download with sizes and a speed, the app's own package progress
    let log = log.lock().unwrap();
    let stages: Vec<&str> = log.iter().map(|p| p.stage.as_str()).collect();
    for s in ["release", "download", "verify", "extract", "packages", "shortcuts", "done"] {
        assert!(stages.contains(&s), "{s} in {stages:?}");
    }
    let dl_total = log.iter().filter(|p| p.stage == "download").map(|p| p.total).max().unwrap();
    assert_eq!(dl_total as usize, feed.srv.files[&zip_key].len());
    assert!(log.iter().any(|p| p.stage == "packages" && p.title.contains("Manga translation") && p.done == 500 && p.total == 1000 && p.speed == 250.0));
    assert!(log.iter().all(|p| p.step <= p.steps));
    assert_eq!(log.last().unwrap().stage, "done");

    #[cfg(windows)]
    {
        assert_eq!(done.shortcuts.len(), 3, "{:?} {:?}", done.shortcuts, done.warnings);
        assert!(done.shortcuts.iter().all(|s| Path::new(s).is_file()));
        assert!(req.folder.join(record::SETUP_COPY).is_file());
    }

    // Uninstall removes what the record lists
    let out = record::uninstall(&req.folder, None).unwrap();
    assert!(out.removed_folder);
    assert!(!req.folder.exists());
    #[cfg(windows)]
    assert!(done.shortcuts.iter().all(|s| !Path::new(s).exists()));
}

#[tokio::test]
async fn the_apps_package_error_reaches_the_screen_and_a_first_install_leaves_nothing() {
    let feed = serve(vec![pyside_release("v9.15.35", 1000)], None, false).await;
    let sb = sandbox(&feed, None);
    let req = request(&sb, AppId::Pyside6, &["manga", "huggingface"]);
    let (report, _) = collect();
    let err = run_install(&sb.env, &req, report, CancellationToken::new()).await.unwrap_err();
    assert_eq!(err, "Manga translation could not be installed.");
    assert!(!req.folder.exists());
}

#[tokio::test]
async fn a_checksum_mismatch_is_refused_and_nothing_is_kept() {
    // the digest describes the real file; the server hands out the same size with one byte changed
    let feed = serve_with(vec![pyside_release("v9.15.35", 1000)], None, false, Some(BASE_ZIP)).await;
    let sb = sandbox(&feed, None);
    let req = request(&sb, AppId::Pyside6, &[]);
    let (report, _) = collect();
    let err = run_install(&sb.env, &req, report, CancellationToken::new()).await.unwrap_err();
    assert!(err.contains("SHA-256 check"), "{err}");
    assert!(!req.folder.exists());
    assert!(!sb.env.work_dir.join(format!("{BASE_ZIP}.part")).exists());
    assert!(!sb.env.work_dir.join(BASE_ZIP).exists());
}
#[tokio::test]
async fn a_release_without_a_checksum_is_not_downloaded() {
    let mut rel = pyside_release("v9.15.35", 1000);
    rel.files[0].2 = Chk::Nothing; // no sidecar and no GitHub digest for the app file
    let feed = serve(vec![rel], None, false).await;
    let sb = sandbox(&feed, None);
    let req = request(&sb, AppId::Pyside6, &[]);
    let (report, _) = collect();
    let err = run_install(&sb.env, &req, report, CancellationToken::new()).await.unwrap_err();
    assert!(err.contains("no published SHA-256"), "{err}");
    assert_eq!(feed.srv.bytes_sent.load(Ordering::SeqCst), 0, "nothing was downloaded");
}

#[tokio::test]
async fn a_release_with_sidecars_and_no_digests_still_installs() {
    let feed = serve(vec![with_sidecars(pyside_release("v9.15.35", 1000))], None, false).await;
    let sb = sandbox(&feed, None);
    let req = request(&sb, AppId::Pyside6, &[]);
    let (report, _) = collect();
    let done = run_install(&sb.env, &req, report, CancellationToken::new()).await.unwrap();
    assert_eq!(done.version, "9.15.35");
    assert_eq!(record::read_record(&req.folder).unwrap().asset, BASE_ZIP);
}

#[tokio::test]
async fn cancel_stops_the_download_and_the_next_run_resumes_it() {
    let feed = serve(vec![pyside_release("v9.15.35", 600_000)], None, true).await;
    let sb = sandbox(&feed, None);
    let req = request(&sb, AppId::Pyside6, &[]);
    let cancel = CancellationToken::new();
    let c2 = cancel.clone();
    let reporter: Reporter = Arc::new(move |p: Progress| {
        if p.stage == "download" && p.done > 100_000 {
            c2.cancel();
        }
    });
    let err = run_install(&sb.env, &req, reporter, cancel).await.unwrap_err();
    assert_eq!(err, "Cancelled");
    assert!(!req.folder.exists());
    let part = sb.env.work_dir.join(format!("{BASE_ZIP}.part"));
    let have = std::fs::metadata(&part).expect("the partial file stays").len();
    assert!(have > 0);
    // second run: resumes from the partial file
    let (report, _) = collect();
    run_install(&sb.env, &req, report, CancellationToken::new()).await.unwrap();
    let ranges = feed.srv.ranges.lock().unwrap().clone();
    assert!(ranges.iter().any(|(n, r)| n.ends_with(BASE_ZIP) && r.is_some_and(|r| r >= have)), "{ranges:?}");
    assert!(req.folder.join(BASE_EXE).is_file());
}

#[tokio::test]
async fn each_app_gets_its_own_zip_and_flet_has_nothing_to_add() {
    let feed = serve(vec![pyside_release("v9.15.35", 1000)], None, false).await;
    let sb = sandbox(&feed, None);
    let client = glossarion_setup::release::api_client();
    for (app, file, exe) in [
        (AppId::Pyside6, BASE_ZIP, BASE_EXE),
        (AppId::Flet, "X_Glossarion_Flet_Mini_v9.15.35_Windows_x64.zip", "Glossarion Flet Mini.exe"),
        (AppId::Rust, "R_Glossarion_Rust_v9.15.35_Windows_x64.zip", "glossarion-rust.exe"),
    ] {
        let r = resolve(&client, &sb.env, app).await.unwrap();
        assert_eq!(r.app_file.name, file);
        let req = request(&sb, app, &["manga"]);
        let (report, _) = collect();
        // Rust without packages here (its packages download real files); Flet ignores ticks
        let mut req = req;
        if app == AppId::Rust {
            req.packages.clear();
        }
        let done = run_install(&sb.env, &req, report, CancellationToken::new()).await.unwrap();
        assert!(Path::new(&done.exe).ends_with(exe), "{} {exe}", done.exe);
        if app == AppId::Flet {
            assert!(done.packages.is_empty());
        }
    }
    let found = record::find_installs(&sb.base);
    assert_eq!(found.len(), 3);
}

#[tokio::test]
async fn the_release_tag_override_picks_that_release_and_a_missing_one_is_an_error() {
    // the old release: sidecars instead of digests
    let mut old = with_sidecars(pyside_release("v9.15.30", 1000));
    old.files[0].0 = "Glossarion_v9.15.30.zip".into();
    old.files[1].0 = MANIFEST.into();
    let new = pyside_release("v9.15.35", 1000);
    let feed = serve(vec![new, old], None, false).await;
    let client = glossarion_setup::release::api_client();
    let sb = sandbox(&feed, None);
    assert_eq!(resolve(&client, &sb.env, AppId::Pyside6).await.unwrap().tag, "v9.15.35");
    let sb30 = sandbox(&feed, Some("v9.15.30"));
    let r = resolve(&client, &sb30.env, AppId::Pyside6).await.unwrap();
    assert_eq!((r.tag.as_str(), r.app_file.name.as_str()), ("v9.15.30", "Glossarion_v9.15.30.zip"));
    let none = sandbox(&feed, Some("v1.2.3"));
    assert!(resolve(&client, &none.env, AppId::Pyside6).await.unwrap_err().contains("not found"));
}

#[tokio::test]
async fn the_package_list_uses_the_releases_manifest_sizes() {
    let feed = serve(vec![pyside_release("v9.15.35", 1000)], None, false).await;
    let sb = sandbox(&feed, None);
    let client = glossarion_setup::release::api_client();
    let r = resolve(&client, &sb.env, AppId::Pyside6).await.unwrap();
    let (list, path) = glossarion_setup::install::package_list_for(&sb.env, AppId::Pyside6, &r).await.unwrap();
    assert!(path.unwrap().is_file());
    let manga = list.packages.iter().find(|p| p.id == "manga").unwrap();
    assert_eq!(manga.size, 1000);
    assert!(manga.ticked);
    let sel = plan::resolve_selection(&list, &["manga".to_string()]);
    assert_eq!(sel.total, r.app_file.size + 1000);
}

#[tokio::test]
async fn change_packages_adds_and_removes_without_downloading_the_app_again() {
    let feed = serve(vec![pyside_release("v9.15.35", 200_000)], None, false).await;
    let sb = sandbox(&feed, None);
    let mut req = request(&sb, AppId::Pyside6, &["manga"]);
    let (report, _) = collect();
    run_install(&sb.env, &req, report, CancellationToken::new()).await.unwrap();
    assert_eq!(record::read_record(&req.folder).unwrap().packages, ["manga"]);
    let zip_requests = |f: &Feeder| f.srv.ranges.lock().unwrap().iter().filter(|(n, _)| n.ends_with(BASE_ZIP)).count();
    assert_eq!(zip_requests(&feed), 1);

    // a Change packages run on a folder with nothing installed is refused
    let empty = request(&sb, AppId::Flet, &[]);
    let mut change_empty = empty.clone();
    change_empty.packages_only = true;
    let (report, _) = collect();
    assert!(run_install(&sb.env, &change_empty, report, CancellationToken::new()).await.is_err());

    // untick manga, tick argos (which needs PyTorch)
    req.packages = vec!["argos".into()];
    req.packages_only = true;
    let (report, log) = collect();
    let done = run_install(&sb.env, &req, report, CancellationToken::new()).await.unwrap();
    assert_eq!(zip_requests(&feed), 1, "the app was not downloaded again");
    assert_eq!(done.packages, ["pytorch", "argos"]);
    let rec = record::read_record(&req.folder).unwrap();
    assert_eq!(rec.packages, ["pytorch", "argos"]);
    assert!(req.folder.join(BASE_EXE).is_file());
    let args = std::fs::read_to_string(req.folder.join("fake_args.txt")).unwrap();
    assert!(args.starts_with("--package-install\npytorch\nargos"), "{args}");
    let stages: Vec<String> = log.lock().unwrap().iter().map(|p| p.stage.clone()).collect();
    assert!(!stages.iter().any(|s| s == "download" || s == "extract" || s == "shortcuts"), "{stages:?}");
    assert!(log.lock().unwrap().iter().all(|p| p.step <= p.steps));
}

/// A zip with one file at its top (the Rust Linux zip: the AppImage alone).
fn flat_zip(name: &str) -> Vec<u8> {
    let mut buf = std::io::Cursor::new(Vec::new());
    {
        let mut zw = zip::ZipWriter::new(&mut buf);
        let o = zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored).unix_permissions(0o755);
        zw.start_file(name, o).unwrap();
        zw.write_all(fake_exe_bytes()).unwrap();
        zw.finish().unwrap();
    }
    buf.into_inner()
}

/// Every app's file for the three systems, and the Setup files (which are never an app).
fn all_systems_release() -> Rel {
    let mut rel = pyside_release("v9.15.35", 1000);
    rel.files.extend([
        ("X_Glossarion_Flet_Mini_v9.15.35_Linux.zip".to_string(), app_zip("Glossarion_Flet_Mini", "glossarion", 2000), Chk::Digest),
        ("R_Glossarion_Rust_v9.15.35_Linux.zip".to_string(), flat_zip("Glossarion_Rust-x86_64.AppImage"), Chk::Digest),
        ("X_Glossarion_Flet_Mini_v9.15.35_MAC.dmg".to_string(), mac_dmg(), Chk::Digest),
        ("R_Glossarion_Rust_v9.15.35_MAC.dmg".to_string(), mac_dmg(), Chk::Digest),
        ("B_Glossarion_Setup_v9.15.35_MAC.dmg".to_string(), b"setup dmg".to_vec(), Chk::Digest),
        ("B_Glossarion_Setup_v9.15.35_Linux.AppImage".to_string(), b"setup appimage".to_vec(), Chk::Digest),
    ]);
    rel
}

#[tokio::test]
async fn linux_installs_flet_and_the_rust_appimage_with_menu_entries() {
    let feed = serve(vec![all_systems_release()], None, false).await;
    let mut sb = sandbox(&feed, None);
    sb.env.target = Target::LINUX_X64;
    let menu = sb.base.parent().unwrap().join("share").join("applications");
    sb.env.start_menu_dir = Some(menu.clone());
    let setup = sb.base.parent().unwrap().join("Glossarion_Setup-x86_64.AppImage");
    std::fs::write(&setup, b"setup appimage").unwrap();
    sb.env.self_exe = Some(setup);
    let client = glossarion_setup::release::api_client();

    // PySide6 is greyed with a reason; Flet and Rust take their Linux files
    let err = resolve(&client, &sb.env, AppId::Pyside6).await.unwrap_err();
    assert_eq!(err, "Not available on Linux yet. The PySide6 app is built for Windows only.");
    assert_eq!(resolve(&client, &sb.env, AppId::Flet).await.unwrap().app_file.name, "X_Glossarion_Flet_Mini_v9.15.35_Linux.zip");
    assert_eq!(resolve(&client, &sb.env, AppId::Rust).await.unwrap().app_file.name, "R_Glossarion_Rust_v9.15.35_Linux.zip");

    // Flet: the zip's top folder dropped, the binary found, menu and Desktop entries, an Uninstall entry
    let req = request(&sb, AppId::Flet, &[]);
    let (report, _) = collect();
    let done = run_install(&sb.env, &req, report, CancellationToken::new()).await.unwrap();
    assert!(Path::new(&done.exe).ends_with("glossarion"), "{}", done.exe);
    assert_eq!(record::read_record(&req.folder).unwrap().exe, "glossarion");
    assert!(req.folder.join("_internal").join("data.bin").is_file());
    assert!(req.folder.join("glossarion.png").is_file());
    assert!(req.folder.join("Glossarion_Setup.AppImage").is_file());
    let desktop = sb.env.desktop_dir.clone().unwrap().join("glossarion-flet.desktop");
    let entry = menu.join("glossarion-flet.desktop");
    let uninstall = menu.join("glossarion-flet-uninstall.desktop");
    assert_eq!(done.shortcuts, [desktop.display().to_string(), entry.display().to_string(), uninstall.display().to_string()], "{:?}", done.warnings);
    let text = std::fs::read_to_string(&entry).unwrap();
    assert!(text.contains("Name=Glossarion (Flet)\n"), "{text}");
    assert!(text.contains("Icon=") && text.contains("glossarion.png"), "{text}");
    let un = std::fs::read_to_string(&uninstall).unwrap();
    assert!(un.contains("Glossarion_Setup.AppImage") && un.contains("\"--uninstall\""), "{un}");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(&done.exe).unwrap().permissions().mode();
        assert_eq!(mode & 0o111, 0o111, "{mode:o}");
        assert_eq!(std::fs::metadata(&desktop).unwrap().permissions().mode() & 0o111, 0o111);
        // the installed Flet binary starts (the fake answers and writes its arguments)
        let st = std::process::Command::new(&done.exe).arg("--hello").status().unwrap();
        assert!(st.success());
    }

    // Rust: the AppImage alone (no top folder in its zip)
    let req_rust = request(&sb, AppId::Rust, &[]);
    let (report, _) = collect();
    let done_rust = run_install(&sb.env, &req_rust, report, CancellationToken::new()).await.unwrap();
    assert!(Path::new(&done_rust.exe).ends_with("Glossarion_Rust-x86_64.AppImage"), "{}", done_rust.exe);
    assert!(menu.join("glossarion-rust.desktop").is_file());
    assert_eq!(record::find_installs(&sb.base).len(), 2);

    // Repair (the same install again) keeps one set of entries; Uninstall removes them and the folder
    let (report, _) = collect();
    run_install(&sb.env, &req, report, CancellationToken::new()).await.unwrap();
    let out = record::uninstall(&req.folder, None).unwrap();
    assert!(out.removed_folder && !req.folder.exists());
    assert!(!entry.exists() && !uninstall.exists() && !desktop.exists());
    assert!(menu.join("glossarion-rust.desktop").is_file(), "the other app's entry stays");
}

#[tokio::test]
async fn macs_take_the_dmg_and_intel_macs_get_no_flet() {
    let feed = serve(vec![all_systems_release()], None, false).await;
    let client = glossarion_setup::release::api_client();
    let mut sb = sandbox(&feed, None);
    sb.env.target = Target::MAC_X64;
    assert!(resolve(&client, &sb.env, AppId::Flet).await.unwrap_err().contains("Apple silicon"));
    assert!(resolve(&client, &sb.env, AppId::Pyside6).await.unwrap_err().contains("macOS"));
    assert_eq!(resolve(&client, &sb.env, AppId::Rust).await.unwrap().app_file.name, "R_Glossarion_Rust_v9.15.35_MAC.dmg");
    sb.env.target = Target::MAC_ARM64;
    assert_eq!(resolve(&client, &sb.env, AppId::Flet).await.unwrap().app_file.name, "X_Glossarion_Flet_Mini_v9.15.35_MAC.dmg");

    let req = request(&sb, AppId::Rust, &[]);
    let (report, _) = collect();
    let result = run_install(&sb.env, &req, report, CancellationToken::new()).await;
    if !cfg!(target_os = "macos") {
        // a disk image is only opened on a Mac; nothing is left behind
        assert!(result.unwrap_err().contains("only be installed on macOS"));
        assert!(!req.folder.exists());
        return;
    }
    // macOS: the .app copied out of the dmg (hdiutil + ditto), no shortcuts, no quarantine flag
    let done = result.unwrap();
    let app = req.folder.join("Fake Glossarion.app");
    assert!(app.join("Contents").join("MacOS").join("fake").is_file(), "{}", done.exe);
    assert_eq!(record::read_record(&req.folder).unwrap().exe, "Fake Glossarion.app");
    assert!(done.shortcuts.is_empty(), "{:?}", done.shortcuts);
    let q = std::process::Command::new("xattr").args(["-p", "com.apple.quarantine"]).arg(&app).output().unwrap();
    assert!(!q.status.success(), "the copied app still has a quarantine flag");
    // Repair replaces the app; Uninstall removes the folder
    let (report, _) = collect();
    run_install(&sb.env, &req, report, CancellationToken::new()).await.unwrap();
    assert!(app.is_dir());
    assert!(record::uninstall(&req.folder, None).unwrap().removed_folder);
    assert!(!req.folder.exists());
}

/// A dmg holding `Fake Glossarion.app` (with the quarantine flag set) and an Applications link, made with
/// hdiutil on a Mac; elsewhere a stand-in (it is only downloaded and checked there).
fn mac_dmg() -> Vec<u8> {
    static DMG: OnceLock<Vec<u8>> = OnceLock::new();
    DMG.get_or_init(|| {
        if !cfg!(target_os = "macos") {
            return b"not a real disk image".repeat(100);
        }
        let dir = tempfile::tempdir().unwrap();
        let stage = dir.path().join("stage");
        let bin = stage.join("Fake Glossarion.app").join("Contents").join("MacOS");
        std::fs::create_dir_all(&bin).unwrap();
        std::fs::write(bin.join("fake"), fake_exe_bytes()).unwrap();
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink("/Applications", stage.join("Applications")).unwrap();
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(bin.join("fake"), std::fs::Permissions::from_mode(0o755)).unwrap();
        }
        let _ = std::process::Command::new("xattr")
            .args(["-w", "com.apple.quarantine", "0081;00000000;Test;"])
            .arg(stage.join("Fake Glossarion.app"))
            .status();
        let out = dir.path().join("fake.dmg");
        let st = std::process::Command::new("hdiutil")
            .args(["create", "-volname", "Fake Glossarion", "-fs", "HFS+", "-format", "UDZO", "-ov", "-srcfolder"])
            .arg(&stage)
            .arg(&out)
            .status()
            .unwrap();
        assert!(st.success(), "hdiutil create");
        std::fs::read(&out).unwrap()
    })
    .clone()
}