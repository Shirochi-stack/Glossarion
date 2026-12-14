//! Settings > Network > "HTTP & Proxy": the timeouts, connection pool, Retry-After policy, AuthND
//! token helpers and Tor toggle, read the way Glossarion (PySide6) reads them.
//!
//! The engine copies them here with [`apply`] whenever it holds the settings (before every API call,
//! like `provider_settings`); the HTTP client, the dispatcher and the browser/proxy routes read them
//! with [`current`]. A setting nobody stored keeps Glossarion's default.
//!
//! Python references: `UnifiedClient._get_timeouts` / `_get_session` / `respect_retry_after_enabled`
//! (`src/unified_api_client.py`), the chunk timeout retries of `src/TransateKRtoEN.py`, the AuthND
//! token gates of `src/authnd_auth.py` and `run_env.py`'s environment for all of them.

use serde_json::{Map, Value};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use std::time::Duration;

/// Longest server-requested wait honoured in one go (`RETRY_AFTER_MAX_SECONDS`).
pub const RETRY_AFTER_MAX_SECONDS: u64 = 3600;

#[derive(Debug, Clone, PartialEq)]
pub struct HttpSettings {
    /// `enable_http_tuning`: the connect/read timeout overrides and "Ignore provider wait time" act
    /// only while this is on.
    pub enable_http_tuning: bool,
    /// `connect_timeout` (seconds).
    pub connect_timeout: f64,
    /// `read_timeout` (seconds; 0 or less means none).
    pub read_timeout: f64,
    /// `retry_timeout` ("Auto-retry Slow Processing"): enables the per-request timeout and its retries.
    pub retry_timeout: bool,
    /// `chunk_timeout` (seconds; 0 or less means none).
    pub chunk_timeout: f64,
    /// `timeout_retry_attempts`.
    pub timeout_retry_attempts: i64,
    /// `http_pool_maxsize`: connections kept per host.
    pub http_pool_maxsize: i64,
    /// `respect_retry_after`.
    pub respect_retry_after: bool,
    /// `ignore_retry_after`.
    pub ignore_retry_after: bool,
    /// `openrouter_use_http_only`.
    pub openrouter_use_http_only: bool,
    /// `authnd_token_concurrency_auto`.
    pub authnd_token_concurrency_auto: bool,
    /// `authnd_token_concurrency`.
    pub authnd_token_concurrency: i64,
    /// `authnd_token_subprocess_concurrency`.
    pub authnd_token_subprocess_concurrency: i64,
    /// `authnd_token_timeout` (seconds, 30-600).
    pub authnd_token_timeout: i64,
    /// `tor_proxy_enabled`.
    pub tor_proxy_enabled: bool,
}

impl Default for HttpSettings {
    /// Glossarion's defaults (`settings_schema_data.py`, `run_env.py`).
    fn default() -> Self {
        Self {
            enable_http_tuning: false,
            connect_timeout: 10.0,
            read_timeout: 180.0,
            retry_timeout: false,
            chunk_timeout: 1800.0,
            timeout_retry_attempts: 2,
            http_pool_maxsize: 50,
            respect_retry_after: true,
            ignore_retry_after: false,
            openrouter_use_http_only: false,
            authnd_token_concurrency_auto: true,
            authnd_token_concurrency: 1,
            authnd_token_subprocess_concurrency: 1,
            authnd_token_timeout: 180,
            tor_proxy_enabled: false,
        }
    }
}

fn as_bool(v: Option<&Value>, default: bool) -> bool {
    match v {
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64().map(|f| f != 0.0).unwrap_or(default),
        Some(Value::String(s)) => match s.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" | "on" => true,
            "0" | "false" | "no" | "off" | "" => false,
            _ => default,
        },
        _ => default,
    }
}

fn as_f64(v: Option<&Value>, default: f64) -> f64 {
    let parsed = match v {
        Some(Value::Number(n)) => n.as_f64(),
        Some(Value::String(s)) => s.trim().parse::<f64>().ok(),
        _ => None,
    };
    parsed.filter(|f| f.is_finite()).unwrap_or(default)
}

fn as_i64(v: Option<&Value>, default: i64) -> i64 {
    match v {
        Some(Value::Number(n)) => n.as_i64().or_else(|| n.as_f64().map(|f| f as i64)).unwrap_or(default),
        Some(Value::String(s)) => s
            .trim()
            .parse::<i64>()
            .ok()
            .or_else(|| s.trim().parse::<f64>().ok().map(|f| f as i64))
            .unwrap_or(default),
        _ => default,
    }
}

impl HttpSettings {
    /// Read the settings out of the whole settings map; a missing key keeps its default.
    pub fn from_map(all: &Map<String, Value>) -> Self {
        let d = Self::default();
        Self {
            enable_http_tuning: as_bool(all.get("enable_http_tuning"), d.enable_http_tuning),
            connect_timeout: as_f64(all.get("connect_timeout"), d.connect_timeout),
            read_timeout: as_f64(all.get("read_timeout"), d.read_timeout),
            retry_timeout: as_bool(all.get("retry_timeout"), d.retry_timeout),
            chunk_timeout: as_f64(all.get("chunk_timeout"), d.chunk_timeout),
            timeout_retry_attempts: as_i64(all.get("timeout_retry_attempts"), d.timeout_retry_attempts),
            http_pool_maxsize: as_i64(all.get("http_pool_maxsize"), d.http_pool_maxsize),
            respect_retry_after: as_bool(all.get("respect_retry_after"), d.respect_retry_after),
            ignore_retry_after: as_bool(all.get("ignore_retry_after"), d.ignore_retry_after),
            openrouter_use_http_only: as_bool(
                all.get("openrouter_use_http_only"),
                d.openrouter_use_http_only,
            ),
            authnd_token_concurrency_auto: as_bool(
                all.get("authnd_token_concurrency_auto"),
                d.authnd_token_concurrency_auto,
            ),
            authnd_token_concurrency: as_i64(
                all.get("authnd_token_concurrency"),
                d.authnd_token_concurrency,
            ),
            authnd_token_subprocess_concurrency: as_i64(
                all.get("authnd_token_subprocess_concurrency"),
                d.authnd_token_subprocess_concurrency,
            ),
            authnd_token_timeout: as_i64(all.get("authnd_token_timeout"), d.authnd_token_timeout),
            tor_proxy_enabled: as_bool(all.get("tor_proxy_enabled"), d.tor_proxy_enabled),
        }
    }

    /// `(connect, read)` exactly as `UnifiedClient._get_timeouts`: with "Auto-retry Slow Processing"
    /// off there is no read timeout; with the HTTP overrides off the read timeout is the chunk
    /// timeout; with them on it is Connect / Read Timeout. A value of 0 or less means none.
    pub fn timeouts(&self) -> (Duration, Option<Duration>) {
        let default_connect = Duration::from_secs(10);
        let positive = |secs: f64| (secs > 0.0).then(|| Duration::from_secs_f64(secs));
        if !self.retry_timeout {
            return (default_connect, None);
        }
        if !self.enable_http_tuning {
            return (default_connect, positive(self.chunk_timeout));
        }
        let connect = positive(self.connect_timeout).unwrap_or(default_connect);
        (connect, positive(self.read_timeout))
    }

    /// `respect_retry_after_enabled`: "Respect Provider Wait Time", unless "Ignore provider wait
    /// time" is in effect (that one acts only while the HTTP overrides are on).
    pub fn respect_retry_after_enabled(&self) -> bool {
        if self.enable_http_tuning && self.ignore_retry_after {
            return false;
        }
        self.respect_retry_after
    }

    /// The total time one request may take before it is abandoned and retried ("Timeout After"),
    /// or `None` when "Auto-retry Slow Processing" is off or the timeout is 0.
    pub fn chunk_timeout(&self) -> Option<Duration> {
        (self.retry_timeout && self.chunk_timeout > 0.0)
            .then(|| Duration::from_secs_f64(self.chunk_timeout))
    }

    /// How many times a request that hit [`Self::chunk_timeout`] is sent again (0 with the
    /// auto-retry off, like `max_timeout_retries`).
    pub fn timeout_retries(&self) -> usize {
        if self.retry_timeout {
            self.timeout_retry_attempts.max(0) as usize
        } else {
            0
        }
    }

    /// Idle connections the pool keeps per host (`HTTPAdapter(pool_maxsize=...)`).
    pub fn pool_max_idle_per_host(&self) -> usize {
        self.http_pool_maxsize.max(0) as usize
    }

    /// AuthND `(token flows, helper browsers)` limits: the CPU-based ones with "Auto Token Helper
    /// Limits" on (`_auto_token_limits`), else the two counts (at least 1 each).
    pub fn authnd_token_limits(&self) -> (usize, usize) {
        if self.authnd_token_concurrency_auto {
            let cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
            return auto_token_limits(cores);
        }
        (
            self.authnd_token_concurrency.max(1) as usize,
            self.authnd_token_subprocess_concurrency.max(1) as usize,
        )
    }

    /// One end-to-end deadline for an AuthND browser token (`AUTHND_TOKEN_TIMEOUT`, 30-600 s).
    pub fn authnd_token_timeout(&self) -> Duration {
        Duration::from_secs(self.authnd_token_timeout.clamp(30, 600) as u64)
    }
}

/// `_authnd_auto_token_limits`: token flows `min(4, max(1, cores // 2))`, helper processes
/// `min(8, max(token flows, cores))`.
pub fn auto_token_limits(cores: usize) -> (usize, usize) {
    let cores = cores.max(1);
    let token = (cores / 2).clamp(1, 4);
    let subprocess = token.max(cores).min(8);
    (token, subprocess)
}

fn store() -> &'static RwLock<HttpSettings> {
    static STORE: OnceLock<RwLock<HttpSettings>> = OnceLock::new();
    STORE.get_or_init(|| RwLock::new(HttpSettings::default()))
}

/// Copy the settings out of the whole settings map.
pub fn apply(all: &Map<String, Value>) {
    let next = HttpSettings::from_map(all);
    if let Ok(mut guard) = store().write() {
        *guard = next;
    }
}

/// The settings in effect.
pub fn current() -> HttpSettings {
    store().read().map(|g| g.clone()).unwrap_or_default()
}

/// The idle-chunk limit of a streamed answer: the request's own timeout when it set one (clamped
/// as before), else the read timeout in effect, else 180 s.
pub fn stall_timeout(explicit_secs: Option<u64>) -> Duration {
    if let Some(secs) = explicit_secs {
        return Duration::from_secs(secs.clamp(15, 600));
    }
    match current().timeouts().1 {
        Some(read) => read.max(Duration::from_secs(15)),
        None => Duration::from_secs(180),
    }
}

/// A gate that lets at most `limit` holders in, rebuilt when the limit changes
/// (`_get_configured_gate`). Holders of an old gate keep their permit until they finish.
pub fn configured_gate(name: &str, limit: usize) -> Arc<tokio::sync::Semaphore> {
    static GATES: OnceLock<Mutex<HashMap<String, (usize, Arc<tokio::sync::Semaphore>)>>> =
        OnceLock::new();
    let limit = limit.max(1);
    let gates = GATES.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = gates.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((current, gate)) = guard.get(name) {
        if *current == limit {
            return gate.clone();
        }
    }
    let gate = Arc::new(tokio::sync::Semaphore::new(limit));
    guard.insert(name.to_string(), (limit, gate.clone()));
    gate
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn settings(v: Value) -> HttpSettings {
        HttpSettings::from_map(v.as_object().unwrap())
    }

    #[test]
    fn defaults_follow_glossarion() {
        let s = settings(json!({}));
        assert_eq!(s, HttpSettings::default());
        // Auto-retry off: connect 10 s, no read timeout, no request timeout, no timeout retries.
        assert_eq!(s.timeouts(), (Duration::from_secs(10), None));
        assert_eq!(s.chunk_timeout(), None);
        assert_eq!(s.timeout_retries(), 0);
        assert!(s.respect_retry_after_enabled());
        assert_eq!(s.pool_max_idle_per_host(), 50);
        assert_eq!(s.authnd_token_timeout(), Duration::from_secs(180));
    }

    #[test]
    fn timeouts_follow_get_timeouts() {
        // Auto-retry on, overrides off: the chunk timeout is the read timeout, connect stays 10 s.
        let s = settings(json!({ "retry_timeout": true, "chunk_timeout": 900, "connect_timeout": 3 }));
        assert_eq!(s.timeouts(), (Duration::from_secs(10), Some(Duration::from_secs(900))));
        assert_eq!(s.chunk_timeout(), Some(Duration::from_secs(900)));
        assert_eq!(s.timeout_retries(), 2);
        // Overrides on: Connect / Read Timeout (strings as the Qt fields store them).
        let s = settings(json!({
            "retry_timeout": "1", "enable_http_tuning": true,
            "connect_timeout": "4.5", "read_timeout": "60", "timeout_retry_attempts": 5
        }));
        assert_eq!(s.timeouts(), (Duration::from_secs_f64(4.5), Some(Duration::from_secs(60))));
        assert_eq!(s.timeout_retries(), 5);
        // A read timeout of 0 means none; overrides alone do nothing while auto-retry is off.
        let s = settings(json!({ "retry_timeout": true, "enable_http_tuning": true, "read_timeout": 0 }));
        assert_eq!(s.timeouts().1, None);
        let s = settings(json!({ "enable_http_tuning": true, "connect_timeout": 2 }));
        assert_eq!(s.timeouts(), (Duration::from_secs(10), None));
        let s = settings(json!({ "retry_timeout": true, "chunk_timeout": 0 }));
        assert_eq!(s.chunk_timeout(), None);
    }

    #[test]
    fn ignore_retry_after_needs_the_overrides() {
        let s = settings(json!({ "ignore_retry_after": true }));
        assert!(s.respect_retry_after_enabled());
        let s = settings(json!({ "ignore_retry_after": true, "enable_http_tuning": true }));
        assert!(!s.respect_retry_after_enabled());
        let s = settings(json!({ "respect_retry_after": false }));
        assert!(!s.respect_retry_after_enabled());
    }

    #[test]
    fn authnd_limits_follow_auto_and_manual_counts() {
        assert_eq!(auto_token_limits(1), (1, 1));
        assert_eq!(auto_token_limits(4), (2, 4));
        assert_eq!(auto_token_limits(16), (4, 8));
        let s = settings(json!({
            "authnd_token_concurrency_auto": false,
            "authnd_token_concurrency": 3,
            "authnd_token_subprocess_concurrency": 0,
            "authnd_token_timeout": 5
        }));
        assert_eq!(s.authnd_token_limits(), (3, 1));
        assert_eq!(s.authnd_token_timeout(), Duration::from_secs(30));
    }

    #[test]
    fn gates_are_rebuilt_when_the_limit_changes() {
        let a = configured_gate("test_gate", 2);
        assert_eq!(a.available_permits(), 2);
        assert!(Arc::ptr_eq(&a, &configured_gate("test_gate", 2)));
        let b = configured_gate("test_gate", 3);
        assert_eq!(b.available_permits(), 3);
        assert!(!Arc::ptr_eq(&a, &b));
    }
}
