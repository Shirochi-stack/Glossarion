//! Browser pages on a persistent, dedicated Chrome/Edge profile, for the web-chat routes
//! (`authds/`, `authchatgpt/`). The reference is Python Glossarion's `cdp_browser.py`.
//!
//! One browser per route is shared by every request: each request is an independent tab of it.
//! The browser starts on the first lease and is closed gracefully (so the profile's cookies and
//! storage are written) when the last tab is released. A visible window (interactive login)
//! needs the profile, so it waits until a running headless browser has drained.

use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Value};
use std::fmt;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use super::browser::{find_chromium, free_port, wait_for_cdp, BrowserProcess, CdpClient};

/// A failure with the kind Python Glossarion's `error_type` gives it. The message is shown to the
/// user and read by the retry logic (it carries the HTTP status where there is one).
#[derive(Debug, Clone)]
pub struct WebError {
    pub kind: &'static str,
    pub message: String,
}

impl WebError {
    pub fn new(kind: &'static str, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
        }
    }

    /// The error kind of an HTTP status, as the web routes classify it.
    pub fn kind_of_status(status: i64) -> &'static str {
        match status {
            401 => "auth_error",
            403 => "access_denied",
            429 => "rate_limit",
            _ => "api_error",
        }
    }
}

impl fmt::Display for WebError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for WebError {}

/// The kind of a [`WebError`] inside an `anyhow::Error`, when it is one.
pub fn error_kind(error: &anyhow::Error) -> Option<&'static str> {
    error.downcast_ref::<WebError>().map(|e| e.kind)
}

/// How one web route launches its browser.
#[derive(Clone, Copy)]
pub struct WebRoute {
    /// Name in messages, e.g. `AuthDS`.
    pub label: &'static str,
    /// Env var naming the browser executable, e.g. `AUTHDS_BROWSER_BINARY`.
    pub binary_env: &'static str,
    /// Env var overriding the profile folder, e.g. `AUTHDS_PROFILE_DIR`.
    pub profile_env: &'static str,
    /// Folder name of the profile inside the data folder, e.g. `authds_browser`.
    pub profile_name: &'static str,
    pub extra_args: &'static [&'static str],
}

/// The route's profile folder: the env override, else `<data folder>/<profile name>`.
pub fn profile_dir(route: &WebRoute, auth_dir: Option<&Path>) -> PathBuf {
    if let Ok(value) = std::env::var(route.profile_env) {
        let value = value.trim();
        if !value.is_empty() {
            return PathBuf::from(value);
        }
    }
    auth_dir
        .map(Path::to_path_buf)
        .unwrap_or_else(crate::paths::data_dir_or_temp)
        .join(route.profile_name)
}

/// The `.signed_in` hint file: a hint only, the site is always checked before a chapter is sent.
pub fn marker_path(route: &WebRoute, auth_dir: Option<&Path>) -> PathBuf {
    profile_dir(route, auth_dir).join(".signed_in")
}

pub fn has_marker(route: &WebRoute, auth_dir: Option<&Path>) -> bool {
    marker_path(route, auth_dir).is_file()
}

pub fn set_marker(route: &WebRoute, auth_dir: Option<&Path>, present: bool) {
    let path = marker_path(route, auth_dir);
    if present {
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let _ = std::fs::write(&path, b"");
    } else {
        let _ = std::fs::remove_file(&path);
    }
}

/// JavaScript truthiness of a `Runtime.evaluate` result.
pub fn truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().map(|f| f != 0.0).unwrap_or(false),
        Value::String(s) => !s.is_empty(),
        _ => true,
    }
}

fn find_browser(route: &WebRoute) -> Result<PathBuf> {
    if let Ok(value) = std::env::var(route.binary_env) {
        let value = value.trim();
        if !value.is_empty() {
            let path = PathBuf::from(value);
            if path.is_file() {
                return Ok(path);
            }
            bail!(
                "{} must point to Chrome, Edge, Brave, Vivaldi or Chromium.",
                route.binary_env
            );
        }
    }
    find_chromium().ok_or_else(|| {
        anyhow!(
            "{} needs a browser (Chrome, Edge, Brave, Vivaldi or Chromium) installed. You can also set {}.",
            route.label,
            route.binary_env
        )
    })
}

struct Shared {
    process: BrowserProcess,
    port: u16,
    control: CdpClient,
    visible: bool,
    users: usize,
}

/// The shared browser of one route. Declare it as a `static`.
pub struct WebBrowser {
    route: WebRoute,
    state: tokio::sync::Mutex<Option<Shared>>,
}

/// One tab. Close it with [`Tab::close`]; a tab that is dropped (a cancelled request) is closed
/// in the background.
pub struct Tab {
    browser: &'static WebBrowser,
    pub(crate) client: CdpClient,
    pub port: u16,
    pub target_id: String,
    open: bool,
}

impl WebBrowser {
    pub const fn new(route: WebRoute) -> Self {
        Self {
            route,
            state: tokio::sync::Mutex::const_new(None),
        }
    }

    pub fn route(&self) -> &WebRoute {
        &self.route
    }

    /// Lease a new tab on `url`. `visible`: a window the user can see (interactive login).
    pub async fn open(
        &'static self,
        visible: bool,
        url: &str,
        auth_dir: Option<&Path>,
    ) -> Result<Tab> {
        let deadline = Instant::now() + Duration::from_secs(90);
        loop {
            let attempt: Result<Option<(String, u16)>> = {
                let mut guard = self.state.lock().await;
                if guard.is_none() {
                    *guard = Some(self.launch(visible, auth_dir).await?);
                }
                let shared = guard.as_mut().expect("browser was just started");
                if visible && !shared.visible {
                    // A visible login needs the profile released by the headless browser.
                    Ok(None)
                } else {
                    shared.users += 1;
                    match create_target(shared, url).await {
                        Ok(id) => Ok(Some((id, shared.port))),
                        Err(error) => {
                            shared.users -= 1;
                            if shared.users == 0 {
                                if let Some(mut dead) = guard.take() {
                                    shutdown(&mut dead).await;
                                }
                            }
                            Err(error)
                        }
                    }
                }
            };
            match attempt? {
                Some((target_id, port)) => {
                    let ws = format!("ws://127.0.0.1:{port}/devtools/page/{target_id}");
                    return match CdpClient::connect(&ws).await {
                        Ok(client) => Ok(Tab {
                            browser: self,
                            client,
                            port,
                            target_id,
                            open: true,
                        }),
                        Err(error) => {
                            self.release(&target_id).await;
                            Err(error)
                        }
                    };
                }
                None => {
                    if Instant::now() >= deadline {
                        bail!(
                            "{} browser is busy. Close any other {} login window and try again.",
                            self.route.label,
                            self.route.label
                        );
                    }
                    tokio::time::sleep(Duration::from_millis(200)).await;
                }
            }
        }
    }

    async fn launch(&self, visible: bool, auth_dir: Option<&Path>) -> Result<Shared> {
        let binary = find_browser(&self.route)?;
        let profile = profile_dir(&self.route, auth_dir);
        std::fs::create_dir_all(&profile)
            .with_context(|| format!("Creating {}", profile.display()))?;
        let port = free_port()?;
        let mut args = vec![
            format!("--remote-debugging-port={port}"),
            "--remote-debugging-address=127.0.0.1".to_string(),
            format!("--user-data-dir={}", profile.display()),
            "--remote-allow-origins=*".to_string(),
            "--no-first-run".to_string(),
            "--no-default-browser-check".to_string(),
        ];
        args.extend(self.route.extra_args.iter().map(|arg| arg.to_string()));
        if !visible {
            args.push("--headless=new".to_string());
        }
        if cfg!(target_os = "linux") {
            args.insert(0, "--no-sandbox".to_string());
        }
        args.push("about:blank".to_string());
        let process = BrowserProcess::spawn(&binary, &args, &[])?;
        wait_for_cdp(port, Duration::from_secs(40))
            .await
            .map_err(|_| {
                anyhow!(
                    "{} could not connect to its browser. Close any other {} browser window and try again.",
                    self.route.label,
                    self.route.label
                )
            })?;
        let version: Value = crate::adapter::shared_auth_client()
            .get(format!("http://127.0.0.1:{port}/json/version"))
            .timeout(Duration::from_secs(10))
            .send()
            .await
            .context("Reading the browser's DevTools address")?
            .json()
            .await
            .context("Reading the browser's DevTools address")?;
        let ws = version
            .get("webSocketDebuggerUrl")
            .and_then(|v| v.as_str())
            .ok_or_else(|| anyhow!("The browser did not report a DevTools address"))?;
        let control = CdpClient::connect(ws).await?;
        Ok(Shared {
            process,
            port,
            control,
            visible,
            users: 0,
        })
    }

    /// Close a tab; the browser itself closes with its last tab.
    async fn release(&self, target_id: &str) {
        let mut guard = self.state.lock().await;
        let mut last = false;
        if let Some(shared) = guard.as_mut() {
            if !target_id.is_empty() {
                let _ = tokio::time::timeout(
                    Duration::from_secs(5),
                    shared
                        .control
                        .call("Target.closeTarget", json!({ "targetId": target_id })),
                )
                .await;
            }
            shared.users = shared.users.saturating_sub(1);
            last = shared.users == 0;
        }
        if last {
            if let Some(mut shared) = guard.take() {
                shutdown(&mut shared).await;
            }
        }
    }
}

async fn create_target(shared: &mut Shared, url: &str) -> Result<String> {
    let created = tokio::time::timeout(
        Duration::from_secs(15),
        shared
            .control
            .call("Target.createTarget", json!({ "url": url })),
    )
    .await
    .map_err(|_| anyhow!("The browser did not open a tab in time"))??;
    created
        .get("targetId")
        .and_then(|v| v.as_str())
        .map(str::to_string)
        .ok_or_else(|| anyhow!("The browser did not return a tab"))
}

/// Ask the browser to close (it writes its profile), then end the process.
async fn shutdown(shared: &mut Shared) {
    let _ = tokio::time::timeout(
        Duration::from_secs(3),
        shared.control.call("Browser.close", json!({})),
    )
    .await;
    let deadline = Instant::now() + Duration::from_secs(6);
    while Instant::now() < deadline {
        if shared.process.has_exited() {
            return;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
}

impl Tab {
    /// Close the tab (and the browser when it was the last one).
    pub async fn close(mut self) {
        self.open = false;
        self.browser.release(&self.target_id).await;
    }

    /// A DevTools command with a time limit.
    pub async fn call(&mut self, method: &str, params: Value) -> Result<Value> {
        tokio::time::timeout(Duration::from_secs(30), self.client.call(method, params))
            .await
            .map_err(|_| {
                WebError::new(
                    "timeout",
                    format!("{} browser command timed out.", self.browser.route.label),
                )
            })?
    }

    /// Evaluate a JavaScript expression in the page (promises are awaited).
    pub async fn eval(&mut self, expression: &str) -> Result<Value> {
        tokio::time::timeout(
            Duration::from_secs(45),
            self.client.evaluate(expression, 40_000),
        )
        .await
        .map_err(|_| {
            WebError::new(
                "timeout",
                format!("{} browser script timed out.", self.browser.route.label),
            )
        })?
    }

    /// Poll a JavaScript predicate until it is true. Script errors are retried: a navigation
    /// destroys the old JavaScript context.
    pub async fn wait_until(
        &mut self,
        predicate: &str,
        timeout: Duration,
        message: &str,
    ) -> Result<()> {
        let deadline = Instant::now() + timeout;
        while Instant::now() < deadline {
            if let Ok(value) = self.eval(predicate).await {
                if truthy(&value) {
                    return Ok(());
                }
            }
            tokio::time::sleep(Duration::from_millis(250)).await;
        }
        Err(WebError::new("browser_error", message).into())
    }
}

impl Drop for Tab {
    fn drop(&mut self) {
        if !self.open {
            return;
        }
        let browser = self.browser;
        let target_id = std::mem::take(&mut self.target_id);
        if let Ok(handle) = tokio::runtime::Handle::try_current() {
            handle.spawn(async move {
                browser.release(&target_id).await;
            });
        }
    }
}

/// Every DevTools target of the browser on `port` (the HTTP `/json` list).
pub async fn list_targets(port: u16) -> Result<Vec<Value>> {
    let list: Value = crate::adapter::shared_auth_client()
        .get(format!("http://127.0.0.1:{port}/json"))
        .timeout(Duration::from_secs(5))
        .send()
        .await?
        .json()
        .await?;
    Ok(list.as_array().cloned().unwrap_or_default())
}

#[cfg(test)]
mod tests {
    use super::*;

    const ROUTE: WebRoute = WebRoute {
        label: "AuthTest",
        binary_env: "GLOSSARION_TEST_NO_SUCH_BINARY_ENV",
        profile_env: "GLOSSARION_TEST_NO_SUCH_PROFILE_ENV",
        profile_name: "authtest_browser",
        extra_args: &[],
    };

    #[test]
    fn truthiness_follows_javascript() {
        assert!(!truthy(&Value::Null));
        assert!(!truthy(&json!(false)));
        assert!(!truthy(&json!(0)));
        assert!(!truthy(&json!("")));
        assert!(truthy(&json!(true)));
        assert!(truthy(&json!(2)));
        assert!(truthy(&json!("x")));
        assert!(truthy(&json!({})));
    }

    #[test]
    fn profile_and_marker_live_in_the_data_folder() {
        let dir = tempfile::tempdir().unwrap();
        let profile = profile_dir(&ROUTE, Some(dir.path()));
        assert_eq!(profile, dir.path().join("authtest_browser"));
        assert!(!has_marker(&ROUTE, Some(dir.path())));
        set_marker(&ROUTE, Some(dir.path()), true);
        assert!(has_marker(&ROUTE, Some(dir.path())));
        set_marker(&ROUTE, Some(dir.path()), false);
        assert!(!has_marker(&ROUTE, Some(dir.path())));
    }

    #[test]
    fn status_codes_map_to_error_kinds() {
        assert_eq!(WebError::kind_of_status(401), "auth_error");
        assert_eq!(WebError::kind_of_status(403), "access_denied");
        assert_eq!(WebError::kind_of_status(429), "rate_limit");
        assert_eq!(WebError::kind_of_status(500), "api_error");
        let error: anyhow::Error = WebError::new("timeout", "late").into();
        assert_eq!(error_kind(&error), Some("timeout"));
    }
}
