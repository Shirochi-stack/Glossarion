//! The browser sign-in a running job waits for.
//!
//! One per account for all its requests: the first request that needs it opens the browser, the
//! others wait for the same answer, and a failure answers them all instead of opening the browser
//! again for each. Dropping the waiting future (Stop) ends the sign-in and closes its listener.
//! The counterpart of Python Glossarion's `oauth_session.SharedSignIn`.

use crate::adapter::{StreamCallback, StreamDelta};
use anyhow::Result;
use std::collections::{HashMap, HashSet};
use std::future::Future;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, RwLock};
use std::time::{Duration, Instant};

/// How long a run waits for the browser.
pub const SIGN_IN_WAIT: Duration = Duration::from_secs(300);
/// Time between the "still waiting" lines.
const NOTE_EVERY: Duration = Duration::from_secs(60);
/// A failed sign-in answers the later requests of its run at once. This long after the last of
/// them the browser may open again.
const FAILURE_KEPT: Duration = Duration::from_secs(120);

/// Why a request has no usable login.
#[derive(Debug, Clone)]
pub enum SignInError {
    /// No usable login is saved: a sign-in can fix it.
    Needed(String),
    /// The browser sign-in failed or timed out: asking again would only open the browser again.
    Failed(String),
}

impl std::fmt::Display for SignInError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Needed(message) | Self::Failed(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for SignInError {}

/// The sign-in error `error` is, when it is one.
pub fn sign_in_error(error: &anyhow::Error) -> Option<&SignInError> {
    error.downcast_ref::<SignInError>()
}

fn locked<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

#[derive(Default)]
struct Account {
    /// Held by the request whose sign-in the others wait for.
    turn: tokio::sync::Mutex<()>,
    failure: Mutex<Option<(Instant, String)>>,
}

impl Account {
    fn recent_failure(&self) -> Option<String> {
        let mut failure = locked(&self.failure);
        let (used, message) = failure.as_mut()?;
        if used.elapsed() > FAILURE_KEPT {
            *failure = None;
            return None;
        }
        *used = Instant::now();
        Some(message.clone())
    }
}

fn accounts() -> MutexGuard<'static, HashMap<String, Arc<Account>>> {
    static ACCOUNTS: OnceLock<Mutex<HashMap<String, Arc<Account>>>> = OnceLock::new();
    locked(ACCOUNTS.get_or_init(Default::default))
}

/// A new job (or an API key test) starts: its first request may open the browser again, and asks
/// once more for a refresh that was refused (a 403 can come from a proxy or a blocked network).
pub fn forget_sign_in_failures() {
    for account in accounts().values() {
        *locked(&account.failure) = None;
    }
    forget_refused_refreshes();
}

pub(crate) fn forget_refused_refreshes() {
    refused_refreshes().clear();
}

type Credentials = Mutex<HashSet<String>>;

fn refused_tokens() -> MutexGuard<'static, HashSet<String>> {
    static REFUSED: OnceLock<Credentials> = OnceLock::new();
    locked(REFUSED.get_or_init(Default::default))
}

fn refused_refreshes() -> MutexGuard<'static, HashSet<String>> {
    static REFUSED: OnceLock<Credentials> = OnceLock::new();
    locked(REFUSED.get_or_init(Default::default))
}

/// Remember for the session that the server refused this access token, whatever its expiry says.
pub(crate) fn refuse_token(token: &str) {
    refused_tokens().insert(token.to_string());
}

pub(crate) fn token_refused(token: &str) -> bool {
    refused_tokens().contains(token)
}

/// Remember for this job that the server refused to renew this refresh token.
pub(crate) fn refuse_refresh(refresh_token: &str) {
    refused_refreshes().insert(refresh_token.to_string());
}

pub(crate) fn refresh_refused(refresh_token: &str) -> bool {
    refused_refreshes().contains(refresh_token)
}

type UrlOpener = Arc<dyn Fn(&str) + Send + Sync>;

fn url_opener() -> &'static RwLock<Option<UrlOpener>> {
    static OPENER: RwLock<Option<UrlOpener>> = RwLock::new(None);
    &OPENER
}

/// Replace the system browser for every page `open_url` opens (tests).
pub fn set_url_opener(opener: Option<UrlOpener>) {
    *url_opener().write().unwrap_or_else(|p| p.into_inner()) = opener;
}

/// Hand `url` to the opener set with [`set_url_opener`]; false when there is none.
pub(crate) fn opened_by_override(url: &str) -> bool {
    let opener = url_opener().read().unwrap_or_else(|p| p.into_inner()).clone();
    if let Some(open) = opener {
        open(url);
        return true;
    }
    false
}

fn say(on_delta: &Option<StreamCallback>, text: String) {
    if let Some(callback) = on_delta.as_ref() {
        callback(StreamDelta::Status(text));
    }
}

/// Says that the sign-in was cancelled when its future is dropped before it ended.
struct CancelNote<'a> {
    label: &'a str,
    on_delta: &'a Option<StreamCallback>,
    ended: bool,
}

impl Drop for CancelNote<'_> {
    fn drop(&mut self) {
        if !self.ended {
            say(self.on_delta, format!("⏹️ {}: sign-in cancelled.", self.label));
        }
    }
}

/// What a sign-in says in the run log.
pub(crate) struct SignInText<'a> {
    pub label: &'a str,
    /// 0 for the default account.
    pub account: u32,
    /// Why it is needed: "your saved ChatGPT session has expired and could not be renewed".
    pub reason: &'a str,
    pub wait: Duration,
}

/// Run `login` for every request that waits for the login of `account` now. `signed_in` tells
/// whether a login is saved (by another request, or from the Providers panel).
pub(crate) async fn sign_in_once(
    account: &str,
    text: SignInText<'_>,
    on_delta: &Option<StreamCallback>,
    signed_in: impl Fn() -> bool,
    login: impl Future<Output = Result<()>>,
) -> Result<()> {
    let entry = accounts().entry(account.to_string()).or_default().clone();
    let _turn = entry.turn.lock().await;
    if signed_in() {
        return Ok(());
    }
    if let Some(message) = entry.recent_failure() {
        return Err(SignInError::Failed(message).into());
    }
    let label = text.label;
    let number = match text.account {
        0 => String::new(),
        n => format!(" for account #{n}"),
    };
    let minutes = (text.wait.as_secs() / 60).max(1);
    say(
        on_delta,
        format!(
            "🔐 {label}: sign-in needed{number}: {}. A browser window is opening, sign in there. The run waits up to {minutes} minutes for it; press Stop to cancel.",
            text.reason
        ),
    );
    let mut note = CancelNote { label, on_delta, ended: false };
    let started = Instant::now();
    tokio::pin!(login);
    let result = loop {
        tokio::select! {
            result = &mut login => break result,
            _ = tokio::time::sleep(NOTE_EVERY) => {
                let left = text.wait.saturating_sub(started.elapsed()).as_secs().div_ceil(60).max(1);
                say(on_delta, format!("⏳ {label}: still waiting for the browser sign-in ({left} min left; Stop cancels it)."));
            }
        }
    };
    note.ended = true;
    match result {
        Ok(()) => {
            *locked(&entry.failure) = None;
            say(on_delta, format!("✅ {label}: signed in, the run continues."));
            Ok(())
        }
        Err(error) => {
            let message = format!("{label} sign-in failed: {error}");
            *locked(&entry.failure) = Some((Instant::now(), message.clone()));
            say(on_delta, format!("❌ {label}: sign-in failed: {error}"));
            Err(SignInError::Failed(message).into())
        }
    }
}

/// The browser pages opened by the tests of this crate: they never reach a real browser.
#[cfg(test)]
pub(crate) fn recorded_urls() -> Arc<Mutex<Vec<String>>> {
    static URLS: OnceLock<Arc<Mutex<Vec<String>>>> = OnceLock::new();
    URLS.get_or_init(|| {
        let urls: Arc<Mutex<Vec<String>>> = Arc::default();
        let sink = urls.clone();
        set_url_opener(Some(Arc::new(move |url: &str| locked(&sink).push(url.to_string()))));
        urls
    })
    .clone()
}

#[cfg(test)]
pub(crate) fn log_lines() -> (Option<StreamCallback>, Arc<Mutex<Vec<String>>>) {
    let lines: Arc<Mutex<Vec<String>>> = Arc::default();
    let sink = lines.clone();
    let callback: StreamCallback = Arc::new(move |delta| {
        if let StreamDelta::Status(text) = delta {
            locked(&sink).push(text);
        }
    });
    (Some(callback), lines)
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::anyhow;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    fn text(label: &str) -> SignInText<'_> {
        SignInText { label, account: 2, reason: "your saved session has expired", wait: SIGN_IN_WAIT }
    }

    #[tokio::test]
    async fn one_failure_answers_every_waiting_request() {
        let (callback, lines) = log_lines();
        let logins = Arc::new(AtomicUsize::new(0));
        let mut tasks = Vec::new();
        for _ in 0..5 {
            let (callback, logins) = (callback.clone(), logins.clone());
            tasks.push(tokio::spawn(async move {
                let login = async {
                    logins.fetch_add(1, Ordering::SeqCst);
                    tokio::time::sleep(Duration::from_millis(50)).await;
                    Err(anyhow!("access_denied"))
                };
                sign_in_once("test-fails", text("AuthTest"), &callback, || false, login).await
            }));
        }
        for task in tasks {
            let error = task.await.unwrap().unwrap_err();
            assert!(matches!(sign_in_error(&error), Some(SignInError::Failed(_))), "{error}");
            assert_eq!(error.to_string(), "AuthTest sign-in failed: access_denied");
        }
        assert_eq!(logins.load(Ordering::SeqCst), 1);
        assert_eq!(
            *locked(&lines),
            vec![
                "🔐 AuthTest: sign-in needed for account #2: your saved session has expired. A browser window is opening, sign in there. The run waits up to 5 minutes for it; press Stop to cancel.".to_string(),
                "❌ AuthTest: sign-in failed: access_denied".to_string(),
            ]
        );

        // The next job asks again.
        *locked(&accounts()["test-fails"].failure) = None;
        let again = sign_in_once("test-fails", text("AuthTest"), &None, || false, async { Ok(()) }).await;
        assert!(again.is_ok());
    }

    #[tokio::test]
    async fn a_success_serves_every_waiting_request() {
        let signed_in = Arc::new(AtomicBool::new(false));
        let logins = Arc::new(AtomicUsize::new(0));
        let mut tasks = Vec::new();
        for _ in 0..5 {
            let (signed_in, logins) = (signed_in.clone(), logins.clone());
            tasks.push(tokio::spawn(async move {
                let login = async {
                    logins.fetch_add(1, Ordering::SeqCst);
                    tokio::time::sleep(Duration::from_millis(50)).await;
                    signed_in.store(true, Ordering::SeqCst);
                    Ok(())
                };
                let saved = || signed_in.load(Ordering::SeqCst);
                sign_in_once("test-works", text("AuthTest"), &None, saved, login).await
            }));
        }
        for task in tasks {
            task.await.unwrap().unwrap();
        }
        assert_eq!(logins.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn a_dropped_sign_in_says_so_and_is_no_failure() {
        let (callback, lines) = log_lines();
        let wait = sign_in_once("test-stopped", text("AuthTest"), &callback, || false, std::future::pending());
        assert!(tokio::time::timeout(Duration::from_millis(50), wait).await.is_err());
        assert_eq!(locked(&lines).last().unwrap(), "⏹️ AuthTest: sign-in cancelled.");
        let next = sign_in_once("test-stopped", text("AuthTest"), &callback, || false, async { Ok(()) }).await;
        assert!(next.is_ok());
    }
}
