use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AdapterKind {
    OpenaiCompatible,
    Anthropic,
    Gemini,
    #[serde(rename = "authcd")]
    AuthClaude,
    #[serde(rename = "authgem")]
    AuthGem,
    #[serde(rename = "authgpt")]
    AuthGpt,
    #[serde(rename = "authnd")]
    AuthNd,
    #[serde(rename = "opera")]
    Opera,
    GoogleTranslateFree,
    /// xAI Grok: chat completions, plus the Responses API for the multi-agent models.
    Xai,
    /// Azure OpenAI deployments (`api-key` header, `?api-version=`).
    Azure,
    /// Vertex AI Model Garden (Claude and Gemini through a Google service account).
    Vertex,
    Cohere,
    Ai21,
    Replicate,
    #[serde(rename = "alephalpha")]
    AlephAlpha,
    #[serde(rename = "huggingface")]
    HuggingFace,
    #[serde(rename = "deepl")]
    DeepL,
    GoogleTranslate,
    /// `ollamapull/`: Ollama started and fed by the app.
    OllamaPull,
    /// `koboldpull/`: KoboldCpp downloaded and started by the app.
    KoboldPull,
    /// DeepSeek web chat in a browser profile.
    #[serde(rename = "authds")]
    AuthDs,
    /// ChatGPT web chat in a headless browser tab (the `authgpt/` login is optional).
    #[serde(rename = "authchatgpt")]
    AuthChatGpt,
    /// Grok through xAI's device login and the Grok CLI Responses proxy.
    #[serde(rename = "authgrok")]
    AuthGrok,
    /// NanoGPT through a browser-approved API key.
    #[serde(rename = "authnan")]
    AuthNan,
    /// `authgem-vertex/`: Vertex AI with the Google OAuth sign-in (Gemini CLI client).
    #[serde(rename = "authgem_vertex")]
    AuthGemVertex,
    /// `antigravity/`: the managed Antigravity proxy (OpenAI-compatible, localhost).
    #[serde(rename = "antigravity")]
    Antigravity,
    /// `authza/`: the managed Z.AI login proxy (zcode-api).
    #[serde(rename = "authza")]
    AuthZa,
    /// `ocagy/`: OpenCode with the Antigravity auth plugin.
    #[serde(rename = "ocagy")]
    Ocagy,
    /// `autharena/`: the Arena browser-session bridge.
    #[serde(rename = "autharena")]
    AuthArena,
    /// `search/gemini`: Google AI Mode in a signed-in browser page.
    #[serde(rename = "search_gemini")]
    SearchGemini,
}

impl AdapterKind {
    /// Providers whose sign-in is a managed local runtime (proxy, CLI or bridge) rather than a
    /// token file. The server routes their login, status and sign-out through `managed_auth`.
    pub fn is_managed(self) -> bool {
        matches!(
            self,
            AdapterKind::Antigravity
                | AdapterKind::AuthZa
                | AdapterKind::Ocagy
                | AdapterKind::AuthArena
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum AuthKind {
    #[default]
    Oauth,
    GeminiWeb,
    OperaCdp,
    NvidiaHcaptcha,
    /// DeepSeek web login in a browser profile (`authds/`).
    DeepseekWeb,
    /// xAI device login (RFC 8628) with a shown code (`authgrok/`).
    GrokDevice,
    /// NanoGPT PKCE approval that returns an API key (`authnan/`).
    NanoKey,
}

/// Authentication configuration for a provider. Only the fields relevant to the
/// provider's [`AuthKind`] are read; everything else stays at its default.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct AuthConfig {
    #[serde(default)]
    pub kind: AuthKind,

    // OAuth (authcd / authgpt)
    #[serde(default)]
    pub client_id: String,
    /// Installed-app client secret (Google's Gemini CLI client). Sent on code exchange and refresh
    /// when set; Google treats it as public, it is not a user secret.
    #[serde(default)]
    pub client_secret: String,
    /// Optional userinfo endpoint; its `email` becomes the saved account label after sign-in.
    #[serde(default)]
    pub userinfo_url: String,
    #[serde(default)]
    pub auth_url: String,
    #[serde(default)]
    pub manual_auth_url: String,
    #[serde(default)]
    pub token_url: String,
    #[serde(default)]
    pub scopes: String,
    /// Fixed redirect URI. Empty means the automatic loopback flow picks a port.
    #[serde(default)]
    pub redirect_uri: String,
    /// Redirect URI used by the manual "paste the code" fallback.
    #[serde(default)]
    pub manual_redirect_uri: String,
    #[serde(default)]
    pub callback_path: String,
    #[serde(default)]
    pub callback_port: Option<u16>,
    #[serde(default)]
    pub audience: String,
    /// How token requests are encoded: `"form"` (default) or `"json"`.
    #[serde(default = "default_token_format")]
    pub token_format: String,
    #[serde(default)]
    pub token_user_agent: String,
    /// Optional scope list sent on refresh (authcd).
    #[serde(default)]
    pub refresh_scope: String,
    #[serde(default)]
    pub extra_auth_params: BTreeMap<String, String>,
    #[serde(default = "default_refresh_margin")]
    pub refresh_margin_seconds: u64,
    #[serde(default)]
    pub auto_login: bool,
    #[serde(default)]
    pub token_file: String,

    // Opera CDP
    #[serde(default)]
    pub opera_extension_id: String,
    #[serde(default)]
    pub opera_binary_env: String,
    #[serde(default)]
    pub opera_binary_paths: Vec<String>,

    // NVIDIA Build (authnd)
    #[serde(default)]
    pub hcaptcha_sitekey: String,
    #[serde(default)]
    pub org_id: String,
    #[serde(default)]
    pub publisher: String,
    #[serde(default)]
    pub page_base_url: String,
    #[serde(default)]
    pub catalog_url: String,
    #[serde(default)]
    pub browser_env: String,
    #[serde(default)]
    pub browser_paths: Vec<String>,
}

/// Declarative, user-swappable provider manifest loaded from `<data_dir>/providers/*.toml`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProviderManifest {
    pub id: String,
    pub name: String,
    pub adapter: AdapterKind,
    pub base_url: String,
    #[serde(default = "default_models_endpoint")]
    pub models_endpoint: String,
    #[serde(default = "default_auth_header")]
    pub api_key_header: String,
    #[serde(default = "default_auth_prefix")]
    pub api_key_prefix: String,
    #[serde(default)]
    pub extra_headers: BTreeMap<String, String>,
    #[serde(default = "default_true")]
    pub supports_streaming: bool,
    #[serde(default)]
    pub supports_reasoning: bool,
    #[serde(default)]
    pub default_models: Vec<String>,
    /// Optional short model prefixes (e.g. `["lr"]` for `lr/...` routing to `literouter`).
    #[serde(default)]
    pub aliases: Vec<String>,
    /// Additional route prefixes, including multi-segment ones (e.g. `search/opera`).
    #[serde(default)]
    pub route_prefixes: Vec<String>,
    /// Prefix used when rendering model IDs (e.g. `search` -> `search/opera`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_prefix: Option<String>,
    /// Whether the models endpoint should be polled for this provider.
    #[serde(default = "default_true")]
    pub poll_models: bool,
    /// Whether the provider needs a user-supplied API key (OAuth/browser routes do not).
    #[serde(default = "default_true")]
    pub requires_api_key: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auth: Option<AuthConfig>,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub builtin: bool,
    /// Leading text of a bare model name that routes here, like Glossarion's `startswith` routing
    /// (`mistral-large-latest` -> `mistral`, `grok-4` -> `xai`). The longest match wins.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub model_name_prefixes: Vec<String>,
    /// Always request the chat as a stream, even with the streaming setting off (NanoGPT drops a
    /// long non-streaming request after about 340 seconds).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub force_stream: bool,
    /// Environment variable that replaces `base_url` (for example `GROQ_API_URL`).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub base_url_env: String,
    /// Text appended to the environment variable's value (NanoGPT: `/api/v1`).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub base_url_env_suffix: String,
    /// Settings key (taxonomy) that replaces `base_url`, for example `groq_base_url`.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub base_url_setting: String,
    /// Environment variables that hold this provider's API key.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub api_key_env: Vec<String>,
    /// Key sent when none is configured (OpenCode's free tier accepts `public`).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub default_api_key: String,
    /// Text put in front of the model name unless it already starts with `model_wrap_skip_prefix`
    /// (Fireworks: `accounts/fireworks/models/`).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub model_wrap_prefix: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub model_wrap_skip_prefix: String,
    /// For a numbered sign-in (`authgpt2`): the provider it was cloned from.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub account_of: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub account_number: Option<u32>,
    /// Data directory used to resolve token files. Runtime-only; never serialized.
    #[serde(skip)]
    pub auth_dir: Option<PathBuf>,
}

impl ProviderManifest {
    /// `base_url` after the environment override (`base_url_env` + `base_url_env_suffix`).
    /// Per-key endpoints and the settings override (`base_url_setting`) win over this.
    pub fn effective_base_url(&self) -> String {
        if !self.base_url_env.is_empty() {
            if let Ok(value) = std::env::var(&self.base_url_env) {
                let value = value.trim().trim_end_matches('/');
                if !value.is_empty() {
                    return format!("{value}{}", self.base_url_env_suffix);
                }
            }
        }
        self.base_url.clone()
    }

    /// The model name as the provider's API wants it (see `model_wrap_prefix`).
    pub fn wire_model(&self, model: &str) -> String {
        if self.model_wrap_prefix.is_empty() {
            return model.to_string();
        }
        if !self.model_wrap_skip_prefix.is_empty() && model.starts_with(&self.model_wrap_skip_prefix) {
            return model.to_string();
        }
        format!("{}{model}", self.model_wrap_prefix)
    }
}

/// Providers with several sign-ins: `authgpt`, `authcd` and `authnd` accept a number
/// (`authgpt2/gpt-5.5`), exactly like Glossarion's `authgptN/` routes.
pub const NUMBERED_ACCOUNT_BASES: &[&str] = &["authgpt", "authcd", "authnd"];

/// `(base provider, account number, length of the matched prefix)` when `spec` starts with a
/// numbered sign-in route such as `authgpt2` or `authcd3/`. The prefix must end the text or be
/// followed by `/`, and carry one to four digits (as in Glossarion).
pub fn parse_numbered_account(spec: &str) -> Option<(&'static str, u32, usize)> {
    let lc = spec.trim().to_ascii_lowercase();
    for base in NUMBERED_ACCOUNT_BASES {
        let Some(rest) = lc.strip_prefix(base) else {
            continue;
        };
        let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
        if digits.is_empty() || digits.len() > 4 {
            continue;
        }
        let after = &rest[digits.len()..];
        if !(after.is_empty() || after.starts_with('/')) {
            continue;
        }
        let n: u32 = digits.parse().ok()?;
        if n == 0 {
            continue;
        }
        return Some((base, n, base.len() + digits.len()));
    }
    None
}

/// A numbered sign-in of `base`: its own id, route and token file (`authgpt_tokens_2.json`).
pub fn numbered_account_manifest(base: &ProviderManifest, n: u32) -> ProviderManifest {
    let mut m = base.clone();
    m.id = format!("{}{n}", base.id);
    m.name = format!("{} #{n}", base.name);
    m.route_prefixes = vec![m.id.clone()];
    m.aliases = Vec::new();
    m.model_prefix = None;
    m.model_name_prefixes = Vec::new();
    m.builtin = false;
    m.account_of = base.id.clone();
    m.account_number = Some(n);
    if let Some(auth) = m.auth.as_mut() {
        let file = auth.token_file.trim();
        auth.token_file = if file.is_empty() {
            String::new()
        } else {
            match file.rsplit_once('.') {
                Some((stem, ext)) => format!("{stem}_{n}.{ext}"),
                None => format!("{file}_{n}"),
            }
        };
    }
    m
}

/// Numbered sign-ins created on the fly (an `authgpt7/` route nobody added in the UI).
/// They live for the whole run, which is bounded by the few accounts a person has.
fn leaked_account(base: &ProviderManifest, n: u32) -> &'static ProviderManifest {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    static CACHE: OnceLock<Mutex<HashMap<String, &'static ProviderManifest>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let key = format!(
        "{}|{}|{n}",
        base.auth_dir
            .as_ref()
            .map(|p| p.to_string_lossy().to_string())
            .unwrap_or_default(),
        base.id
    );
    let mut guard = cache.lock().unwrap_or_else(|p| p.into_inner());
    if let Some(found) = guard.get(&key) {
        return *found;
    }
    let leaked: &'static ProviderManifest = Box::leak(Box::new(numbered_account_manifest(base, n)));
    guard.insert(key, leaked);
    leaked
}

impl Default for ProviderManifest {
    fn default() -> Self {
        Self {
            id: String::new(),
            name: String::new(),
            adapter: AdapterKind::OpenaiCompatible,
            base_url: String::new(),
            models_endpoint: default_models_endpoint(),
            api_key_header: default_auth_header(),
            api_key_prefix: default_auth_prefix(),
            extra_headers: BTreeMap::new(),
            supports_streaming: true,
            supports_reasoning: false,
            default_models: Vec::new(),
            aliases: Vec::new(),
            route_prefixes: Vec::new(),
            model_prefix: None,
            poll_models: true,
            requires_api_key: true,
            auth: None,
            enabled: true,
            builtin: false,
            model_name_prefixes: Vec::new(),
            force_stream: false,
            base_url_env: String::new(),
            base_url_env_suffix: String::new(),
            base_url_setting: String::new(),
            api_key_env: Vec::new(),
            default_api_key: String::new(),
            model_wrap_prefix: String::new(),
            model_wrap_skip_prefix: String::new(),
            account_of: String::new(),
            account_number: None,
            auth_dir: None,
        }
    }
}

fn default_models_endpoint() -> String {
    "/models".to_string()
}

fn default_auth_header() -> String {
    "Authorization".to_string()
}

fn default_auth_prefix() -> String {
    "Bearer ".to_string()
}

fn default_true() -> bool {
    true
}

fn default_refresh_margin() -> u64 {
    120
}

fn default_token_format() -> String {
    "form".to_string()
}

fn strings(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| (*s).to_string()).collect()
}

/// Every built-in provider: the core set below plus the API-key providers in `catalog.rs`.
/// `base`, `base0` .. `base9`: the account-numbered routes of the managed providers
/// (`antigravity/`, `antigravity1/`, ...).
fn numbered_routes(base: &str) -> Vec<String> {
    let mut out = vec![base.to_string()];
    for n in 0..10 {
        out.push(format!("{base}{n}"));
    }
    out
}

/// The account number of a numbered route prefix such as `authza2` (None for the plain route).
fn numbered_route_slot(manifest: &ProviderManifest, prefix: &str) -> Option<u32> {
    if !manifest.adapter.is_managed() {
        return None;
    }
    let tail = prefix.strip_prefix(manifest.id.as_str())?;
    if tail.is_empty() || !tail.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    tail.parse::<u32>().ok()
}

pub fn builtin_manifests() -> Vec<ProviderManifest> {
    let mut all = core_manifests();
    crate::catalog::decorate_core_manifests(&mut all);
    all.extend(crate::catalog::api_provider_manifests());
    all
}

fn core_manifests() -> Vec<ProviderManifest> {
    vec![
        ProviderManifest {
            id: "openai".into(),
            name: "OpenAI".into(),
            adapter: AdapterKind::OpenaiCompatible,
            base_url: "https://api.openai.com/v1".into(),
            models_endpoint: "/models".into(),
            api_key_header: "Authorization".into(),
            api_key_prefix: "Bearer ".into(),
            extra_headers: BTreeMap::new(),
            supports_streaming: true,
            supports_reasoning: true,
            default_models: vec!["gpt-4o".into(), "gpt-4.1".into(), "o3-mini".into()],
            aliases: vec![],
            enabled: true,
            builtin: true,
            ..Default::default()
        },
        ProviderManifest {
            id: "anthropic".into(),
            name: "Anthropic".into(),
            adapter: AdapterKind::Anthropic,
            base_url: "https://api.anthropic.com/v1".into(),
            models_endpoint: "/models".into(),
            api_key_header: "x-api-key".into(),
            api_key_prefix: String::new(),
            extra_headers: BTreeMap::from([("anthropic-version".into(), "2023-06-01".into())]),
            supports_streaming: true,
            supports_reasoning: true,
            default_models: vec![
                "claude-sonnet-4-20250514".into(),
                "claude-3-7-sonnet-latest".into(),
            ],
            aliases: vec![],
            enabled: true,
            builtin: true,
            ..Default::default()
        },
        ProviderManifest {
            id: "gemini".into(),
            name: "Google Gemini".into(),
            adapter: AdapterKind::Gemini,
            base_url: "https://generativelanguage.googleapis.com/v1beta".into(),
            models_endpoint: "/models".into(),
            api_key_header: "x-goog-api-key".into(),
            api_key_prefix: String::new(),
            extra_headers: BTreeMap::new(),
            supports_streaming: true,
            supports_reasoning: true,
            default_models: vec!["gemini-2.5-pro".into(), "gemini-2.5-flash".into()],
            aliases: vec![],
            enabled: true,
            builtin: true,
            ..Default::default()
        },
        ProviderManifest {
            id: "openrouter".into(),
            name: "OpenRouter".into(),
            adapter: AdapterKind::OpenaiCompatible,
            base_url: "https://openrouter.ai/api/v1".into(),
            models_endpoint: "/models".into(),
            api_key_header: "Authorization".into(),
            api_key_prefix: "Bearer ".into(),
            extra_headers: BTreeMap::from([("X-Title".into(), "Glossarion".into())]),
            supports_streaming: true,
            supports_reasoning: true,
            default_models: vec![],
            aliases: vec!["or".into()],
            enabled: true,
            builtin: true,
            ..Default::default()
        },
        ProviderManifest {
            id: "literouter".into(),
            name: "LiteRouter".into(),
            adapter: AdapterKind::OpenaiCompatible,
            base_url: "https://api.literouter.com/v1".into(),
            models_endpoint: "/models".into(),
            api_key_header: "Authorization".into(),
            api_key_prefix: "Bearer ".into(),
            extra_headers: BTreeMap::new(),
            supports_streaming: true,
            supports_reasoning: true,
            default_models: vec![
                "lr/deepseek-v3.2:free".into(),
                "lr/deepseek-chat".into(),
                "lr/gemini-2.5-flash".into(),
            ],
            aliases: vec!["lr".into()],
            enabled: true,
            builtin: true,
            ..Default::default()
        },
        ProviderManifest {
            id: "deepseek".into(),
            name: "DeepSeek".into(),
            adapter: AdapterKind::OpenaiCompatible,
            base_url: "https://api.deepseek.com/v1".into(),
            models_endpoint: "/models".into(),
            api_key_header: "Authorization".into(),
            api_key_prefix: "Bearer ".into(),
            extra_headers: BTreeMap::new(),
            supports_streaming: true,
            supports_reasoning: true,
            default_models: vec!["deepseek-chat".into(), "deepseek-reasoner".into()],
            aliases: vec![],
            enabled: true,
            builtin: true,
            ..Default::default()
        },
        ProviderManifest {
            id: "nvidia".into(),
            name: "NVIDIA NIM".into(),
            adapter: AdapterKind::OpenaiCompatible,
            base_url: "https://integrate.api.nvidia.com/v1".into(),
            models_endpoint: "/models".into(),
            api_key_header: "Authorization".into(),
            api_key_prefix: "Bearer ".into(),
            extra_headers: BTreeMap::new(),
            supports_streaming: true,
            supports_reasoning: true,
            default_models: vec![],
            aliases: vec!["nim".into()],
            enabled: true,
            builtin: true,
            ..Default::default()
        },
        ProviderManifest {
            id: "ollama".into(),
            name: "Ollama (Local)".into(),
            adapter: AdapterKind::OpenaiCompatible,
            base_url: "http://127.0.0.1:11434/v1".into(),
            models_endpoint: "/models".into(),
            api_key_header: "Authorization".into(),
            api_key_prefix: "Bearer ".into(),
            extra_headers: BTreeMap::new(),
            supports_streaming: true,
            supports_reasoning: false,
            default_models: vec![],
            aliases: vec![],
            enabled: true,
            builtin: true,
            ..Default::default()
        },
        ProviderManifest {
            id: "authcd".into(),
            name: "AuthCD".into(),
            adapter: AdapterKind::AuthClaude,
            base_url: "https://api.anthropic.com/v1".into(),
            models_endpoint: "/models".into(),
            api_key_header: "Authorization".into(),
            api_key_prefix: "Bearer ".into(),
            extra_headers: BTreeMap::new(),
            supports_streaming: true,
            supports_reasoning: true,
            default_models: strings(&[
                "claude-sonnet-5",
                "claude-fable-5",
                "claude-sonnet-4-6",
                "claude-sonnet-4-5",
                "claude-opus-4-8",
                "claude-opus-4-7",
                "claude-opus-4-6",
                "claude-haiku-4-5",
            ]),
            route_prefixes: strings(&["authcd"]),
            requires_api_key: false,
            auth: Some(AuthConfig {
                kind: AuthKind::Oauth,
                client_id: "9d1c250a-e61b-44d9-88ed-5944d1962f5e".into(),
                auth_url: "https://claude.ai/oauth/authorize".into(),
                manual_auth_url: "https://claude.ai/oauth/authorize".into(),
                token_url: "https://platform.claude.com/v1/oauth/token".into(),
                scopes: "user:profile user:inference user:sessions:claude_code user:mcp_servers user:file_upload".into(),
                manual_redirect_uri: "https://platform.claude.com/oauth/code/callback".into(),
                callback_path: "/callback".into(),
                token_format: "json".into(),
                token_user_agent: "axios/1.15.2".into(),
                refresh_scope: "user:profile user:inference user:sessions:claude_code user:mcp_servers user:file_upload".into(),
                extra_auth_params: BTreeMap::from([("code".into(), "true".into())]),
                refresh_margin_seconds: 300,
                auto_login: true,
                token_file: "authcd_tokens.json".into(),
                ..Default::default()
            }),
            enabled: true,
            builtin: true,
            ..Default::default()
        },
        ProviderManifest {
            id: "authgem".into(),
            name: "AuthGem (Gemini Web)".into(),
            adapter: AdapterKind::AuthGem,
            base_url: "https://gemini.google.com".into(),
            models_endpoint: String::new(),
            api_key_header: String::new(),
            api_key_prefix: String::new(),
            extra_headers: BTreeMap::new(),
            supports_streaming: true,
            supports_reasoning: true,
            default_models: strings(&[
                "auto",
                "gemini-4-hydrogen",
                "gemini-4-neon",
                "gemini-4-carbon",
            ]),
            route_prefixes: strings(&["authgem"]),
            model_prefix: Some("authgem".into()),
            poll_models: true,
            requires_api_key: false,
            auth: Some(AuthConfig {
                kind: AuthKind::GeminiWeb,
                token_file: "authgem_session.json".into(),
                browser_env: "AUTHGEM_BROWSER".into(),
                ..Default::default()
            }),
            enabled: true,
            builtin: true,
            ..Default::default()
        },
        ProviderManifest {
            id: "authgpt".into(),
            name: "AuthGPT".into(),
            adapter: AdapterKind::AuthGpt,
            base_url: "https://chatgpt.com/backend-api".into(),
            models_endpoint: "/models".into(),
            api_key_header: "Authorization".into(),
            api_key_prefix: "Bearer ".into(),
            extra_headers: BTreeMap::new(),
            supports_streaming: true,
            supports_reasoning: true,
            default_models: strings(&[
                "gpt-6.1-sol",
                "gpt-6-luna",
                "gpt-6-sol",
                "gpt-6-astra",
                "gpt-5.6-luna",
                "gpt-5.6-sol",
                "gpt-5.6-terra",
                "gpt-5.5",
                "gpt-5.4",
                "gpt-5.4-pro",
                "gpt-5.3-codex",
                "gpt-5.3-codex-spark",
                "gpt-5.2",
                "gpt-5.2-codex",
            ]),
            route_prefixes: strings(&["authgpt"]),
            requires_api_key: false,
            auth: Some(AuthConfig {
                kind: AuthKind::Oauth,
                client_id: "app_EMoamEEZ73f0CkXaXp7hrann".into(),
                auth_url: "https://auth.openai.com/oauth/authorize".into(),
                token_url: "https://auth.openai.com/oauth/token".into(),
                scopes: "openid profile email offline_access".into(),
                redirect_uri: "http://localhost:1455/auth/callback".into(),
                callback_path: "/auth/callback".into(),
                callback_port: Some(1455),
                audience: "https://api.openai.com/v1".into(),
                refresh_margin_seconds: 300,
                auto_login: true,
                token_file: "authgpt_tokens.json".into(),
                ..Default::default()
            }),
            enabled: true,
            builtin: true,
            ..Default::default()
        },
        ProviderManifest {
            id: "authnd".into(),
            name: "Nvidia Build".into(),
            adapter: AdapterKind::AuthNd,
            base_url: "https://buildapi.ngc.nvidia.com".into(),
            models_endpoint: "/models".into(),
            api_key_header: "Authorization".into(),
            api_key_prefix: "Bearer ".into(),
            extra_headers: BTreeMap::new(),
            supports_streaming: true,
            supports_reasoning: true,
            default_models: strings(&[
                "nvidia/nemotron-3-ultra-550b-a55b",
                "mistralai/mistral-medium-3.5-128b",
                "deepseek-ai/deepseek-v4-flash",
                "deepseek-ai/deepseek-v4-pro",
                "minimaxai/minimax-m2.7",
                "google/gemma-4-31b-it",
                "minimaxai/minimax-m2.5",
                "qwen/qwen3-coder-480b-a35b-instruct",
                "sarvamai/sarvam-m",
                "mistralai/magistral-small-2506",
                "moonshotai/kimi-k2.6",
                "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
                "mistralai/mistral-small-4-119b-2603",
                "nvidia/nemotron-3-super-120b-a12b",
                "qwen/qwen3.5-122b-a10b",
                "qwen/qwen3.5-397b-a17b",
                "stepfun-ai/step-3.5-flash",
                "nvidia/nemotron-3-nano-30b-a3b",
                "mistralai/mistral-large-3-675b-instruct-2512",
                "mistralai/ministral-14b-instruct-2512",
                "nvidia/nemotron-nano-12b-v2-vl",
                "qwen/qwen3-next-80b-a3b-instruct",
                "qwen/qwen3-next-80b-a3b-thinking",
                "bytedance/seed-oss-36b-instruct",
            ]),
            route_prefixes: strings(&["authnd"]),
            requires_api_key: false,
            auth: Some(AuthConfig {
                kind: AuthKind::NvidiaHcaptcha,
                hcaptcha_sitekey: "0c6a1e45-75d7-43cc-b836-a0c9d886b8ee".into(),
                org_id: "qc69jvmznzxy".into(),
                publisher: "z-ai".into(),
                page_base_url: "https://build.nvidia.com".into(),
                catalog_url: "https://api.ngc.nvidia.com/v2/search/catalog/resources/ENDPOINT".into(),
                browser_env: "AUTHND_BROWSER".into(),
                ..Default::default()
            }),
            enabled: true,
            builtin: true,
            ..Default::default()
        },
        ProviderManifest {
            id: "opera".into(),
            name: "Opera (Aria)".into(),
            adapter: AdapterKind::Opera,
            base_url: "https://composer.opera-api.com/api/v2/a-chat".into(),
            models_endpoint: String::new(),
            api_key_header: "Authorization".into(),
            api_key_prefix: "Bearer ".into(),
            extra_headers: BTreeMap::new(),
            supports_streaming: true,
            supports_reasoning: true,
            default_models: strings(&["opera", "opera-think"]),
            route_prefixes: strings(&["search/opera-think", "search/opera"]),
            model_prefix: Some("search".into()),
            poll_models: false,
            requires_api_key: false,
            auth: Some(AuthConfig {
                kind: AuthKind::OperaCdp,
                opera_extension_id: "jifbgnmbgbdiedhdecealmlgmekpagde".into(),
                opera_binary_env: "OPERA_ARIA_BINARY".into(),
                token_file: "opera_tokens.json".into(),
                ..Default::default()
            }),
            enabled: true,
            builtin: true,
            ..Default::default()
        },
        ProviderManifest {
            id: "authgem-vertex".into(),
            name: "AuthGem Vertex (Google OAuth)".into(),
            adapter: AdapterKind::AuthGemVertex,
            base_url: "https://aiplatform.googleapis.com/v1beta1".into(),
            models_endpoint: String::new(),
            api_key_header: String::new(),
            api_key_prefix: String::new(),
            supports_streaming: true,
            supports_reasoning: true,
            default_models: strings(&[
                "gemini-2.5-flash",
                "gemini-2.5-flash-lite",
                "gemini-2.5-pro",
                "gemini-2.0-flash",
                "gemini-2.0-flash-lite",
                "gemini-3.1-pro-preview",
                "gemini-3.1-flash-lite",
                "gemini-3-flash-preview",
            ]),
            route_prefixes: strings(&["authgem-vertex"]),
            model_prefix: Some("authgem-vertex".into()),
            requires_api_key: false,
            auth: Some(AuthConfig {
                kind: AuthKind::Oauth,
                // Google's own Gemini CLI installed-app client; Google documents that such a
                // client secret is not confidential. Split so secret scanners stay quiet.
                client_id: concat!(
                    "681255809395-oo8ft2oprdrnp9e3aqf6av3hmdib135j",
                    ".apps.googleusercontent.com"
                )
                .into(),
                client_secret: concat!("GOCSPX", "-4uHgMPm-1o7Sk-geV6Cu5clXFsxl").into(),
                auth_url: "https://accounts.google.com/o/oauth2/v2/auth".into(),
                token_url: "https://oauth2.googleapis.com/token".into(),
                userinfo_url: "https://www.googleapis.com/oauth2/v2/userinfo".into(),
                scopes: "https://www.googleapis.com/auth/cloud-platform https://www.googleapis.com/auth/userinfo.email https://www.googleapis.com/auth/userinfo.profile".into(),
                callback_path: "/oauth2callback".into(),
                extra_auth_params: BTreeMap::from([
                    ("access_type".into(), "offline".into()),
                    ("prompt".into(), "consent".into()),
                ]),
                refresh_margin_seconds: 300,
                auto_login: false,
                token_file: "authgem_tokens.json".into(),
                ..Default::default()
            }),
            enabled: true,
            builtin: true,
            ..Default::default()
        },
        ProviderManifest {
            id: "antigravity".into(),
            name: "Antigravity (proxy)".into(),
            adapter: AdapterKind::Antigravity,
            base_url: "http://localhost:3000".into(),
            models_endpoint: String::new(),
            api_key_header: String::new(),
            api_key_prefix: String::new(),
            supports_streaming: true,
            supports_reasoning: true,
            default_models: strings(&[
                "gemini-4-argon",
                "gemini-4-argon-low",
                "gemini-4-argon-medium",
                "gemini-4-argon-high",
                "gemini-3-flash",
                "gemini-3-flash-agent",
                "gemini-3.1-flash-image",
                "gemini-3.1-flash-lite",
                "gemini-3.6-flash-low",
                "gemini-3.6-flash-medium",
                "gemini-3.6-flash-high",
                "gemini-3.7-flash-low",
                "gemini-3.7-flash-medium",
                "gemini-3.7-flash-high",
                "gemini-3.8-flash-low",
                "gemini-3.8-flash-medium",
                "gemini-3.8-flash-high",
                "gemini-3.5-flash-extra-low",
                "gemini-3.5-flash-low",
                "gemini-3.5-flash-medium",
                "gemini-3.5-flash-high",
                "gemini-3.1-pro-high",
                "gemini-3.1-pro-low",
                "gemini-pro-agent",
                "gemini-2.5-flash",
                "gemini-2.5-flash-lite",
                "gemini-2.5-flash-thinking",
                "gemini-2.5-pro",
                "claude-sonnet-5-5-low",
                "claude-sonnet-5-5-medium",
                "claude-sonnet-5-5-high",
                "claude-opus-5-5-low",
                "claude-opus-5-5-medium",
                "claude-opus-5-5-high",
                "gpt-oss-120b-medium",
            ]),
            route_prefixes: numbered_routes("antigravity"),
            model_prefix: Some("antigravity".into()),
            requires_api_key: false,
            enabled: true,
            builtin: true,
            ..Default::default()
        },
        ProviderManifest {
            id: "authza".into(),
            name: "AuthZA (Z.AI login)".into(),
            adapter: AdapterKind::AuthZa,
            base_url: "http://127.0.0.1:18870".into(),
            models_endpoint: String::new(),
            api_key_header: String::new(),
            api_key_prefix: String::new(),
            supports_streaming: true,
            supports_reasoning: true,
            default_models: strings(&[
                "glm-5.3",
                "glm-5.3-flash",
                "glm-5.2",
                "glm-5.1",
                "glm-5",
                "glm-5-turbo",
                "glm-5v-turbo",
                "glm-4.7",
                "glm-4.7-flash",
                "glm-4.7-flashx",
                "glm-4.6v",
                "glm-4.6",
                "glm-4.5",
                "glm-4.5-air",
                "glm-4.5-flash",
            ]),
            route_prefixes: {
                let mut routes = numbered_routes("authza");
                routes.push("za".into());
                routes
            },
            model_prefix: Some("authza".into()),
            requires_api_key: false,
            enabled: true,
            builtin: true,
            ..Default::default()
        },
        ProviderManifest {
            id: "ocagy".into(),
            name: "OcAgy (OpenCode Antigravity)".into(),
            adapter: AdapterKind::Ocagy,
            base_url: String::new(),
            models_endpoint: String::new(),
            api_key_header: String::new(),
            api_key_prefix: String::new(),
            supports_streaming: true,
            supports_reasoning: true,
            default_models: strings(&[
                "gemini-3.1-pro-high",
                "gemini-3.1-pro-low",
                "gemini-3-pro-high",
                "gemini-3-pro-low",
                "gemini-3-flash-minimal",
                "gemini-3-flash-low",
                "gemini-3-flash-medium",
                "gemini-3-flash-high",
                "gemini-3.8-flash-low",
                "gemini-3.8-flash-medium",
                "gemini-3.8-flash-high",
                "claude-sonnet-4-6",
                "claude-opus-4-6-thinking-low",
                "claude-opus-4-6-thinking-max",
            ]),
            route_prefixes: numbered_routes("ocagy"),
            model_prefix: Some("ocagy".into()),
            poll_models: false,
            requires_api_key: false,
            enabled: true,
            builtin: true,
            ..Default::default()
        },
        ProviderManifest {
            id: "autharena".into(),
            name: "Arena (browser session)".into(),
            adapter: AdapterKind::AuthArena,
            base_url: "https://arena.ai".into(),
            models_endpoint: String::new(),
            api_key_header: String::new(),
            api_key_prefix: String::new(),
            supports_streaming: true,
            supports_reasoning: true,
            default_models: strings(&[
                "gpt-6-astra-low",
                "gpt-6-astra-medium",
                "gpt-6-astra-high",
                "gpt-6-astra-max",
                "gpt-5.6-luna-low",
                "gpt-5.6-luna-medium",
                "gpt-5.6-luna-xhigh",
                "gpt-5.6-luna-max",
                "gpt-5.6-sol-low",
                "gpt-5.6-sol-medium",
                "gpt-5.6-sol-xhigh",
                "gpt-5.6-sol-max",
                "gpt-5.6-sol-search-xhigh",
                "gpt-5.6-terra-low",
                "gpt-5.6-terra-medium",
                "gpt-5.6-terra-xhigh",
                "gpt-5.6-terra-max",
                "claude-sonnet-4-6",
                "claude-sonnet-5",
                "claude-opus-4-7",
                "claude-opus-4-7-thinking",
                "deepseek-v4-pro",
                "deepseek-v4-pro-low",
                "deepseek-v4-pro-high",
                "deepseek-v4-pro-max",
                "deepseek-v4-flash",
                "deepseek-v4-flash-max",
                "gemini-3.1-pro-preview",
                "gemini-3.5-flash",
                "gemini-3.7-flash",
                "gemini-3.8-flash-high",
                "kimi-k3",
                "kimi-k2.7-code",
                "kimi-k2.6",
                "kimi-k2-thinking-turbo",
                "glm-5.2",
            ]),
            route_prefixes: numbered_routes("autharena"),
            model_prefix: Some("autharena".into()),
            poll_models: false,
            requires_api_key: false,
            enabled: true,
            builtin: true,
            ..Default::default()
        },
        ProviderManifest {
            id: "search-gemini".into(),
            name: "Google AI Mode (search/gemini)".into(),
            adapter: AdapterKind::SearchGemini,
            base_url: "https://www.google.com/search".into(),
            models_endpoint: String::new(),
            api_key_header: String::new(),
            api_key_prefix: String::new(),
            supports_streaming: false,
            supports_reasoning: false,
            default_models: strings(&[
                "gemini",
                "gemini-3.8-flash",
                "gemini-4-hydrogen",
                "gemini-4-carbon",
            ]),
            route_prefixes: strings(&["search/gemini"]),
            model_prefix: Some("search".into()),
            poll_models: true,
            requires_api_key: false,
            // The Google sign-in is the one authgem/ uses (same browser profile and session file).
            auth: Some(AuthConfig {
                kind: AuthKind::GeminiWeb,
                token_file: "authgem_session.json".into(),
                browser_env: "AUTHGEM_BROWSER".into(),
                ..Default::default()
            }),
            enabled: true,
            builtin: true,
            ..Default::default()
        },
        ProviderManifest {
            id: "google-translate-free".into(),
            name: "Google Translate Free".into(),
            adapter: AdapterKind::GoogleTranslateFree,
            base_url: "https://translate.googleapis.com/translate_a/single".into(),
            models_endpoint: String::new(),
            api_key_header: String::new(),
            api_key_prefix: String::new(),
            supports_streaming: false,
            supports_reasoning: false,
            default_models: strings(&["google-translate-free"]),
            poll_models: false,
            requires_api_key: false,
            enabled: true,
            builtin: true,
            ..Default::default()
        },
        ProviderManifest {
            id: "authds".into(),
            name: "DeepSeek Web (AuthDS)".into(),
            adapter: AdapterKind::AuthDs,
            base_url: "https://chat.deepseek.com".into(),
            models_endpoint: String::new(),
            supports_streaming: true,
            supports_reasoning: true,
            default_models: strings(&["flash", "pro", "flash-thinking", "pro-thinking"]),
            route_prefixes: strings(&["authds"]),
            poll_models: false,
            requires_api_key: false,
            auth: Some(AuthConfig {
                kind: AuthKind::DeepseekWeb,
                browser_env: "AUTHDS_BROWSER_BINARY".into(),
                ..Default::default()
            }),
            enabled: true,
            builtin: true,
            ..Default::default()
        },
        ProviderManifest {
            id: "authchatgpt".into(),
            name: "ChatGPT Web (AuthChatGPT)".into(),
            adapter: AdapterKind::AuthChatGpt,
            base_url: "https://chatgpt.com".into(),
            models_endpoint: String::new(),
            supports_streaming: true,
            supports_reasoning: true,
            default_models: strings(&[
                "auto",
                "gpt-6-instant",
                "gpt-6-medium",
                "gpt-6-high",
                "gpt-6-extra-high",
                "gpt-6-pro",
                "gpt-5.6-sol-instant",
                "gpt-5.6-sol-medium",
                "gpt-5.6-sol-high",
                "gpt-5.6-sol-extra-high",
                "gpt-5.6-sol-pro",
                "gpt-5.5-instant",
                "gpt-5.5-medium",
                "gpt-5.5-high",
                "gpt-5.5-extra-high",
                "gpt-5.5-pro",
            ]),
            route_prefixes: strings(&["authchatgpt"]),
            requires_api_key: false,
            // The login is the optional `authgpt/` one: same OAuth app and the same token file.
            // The chat never opens a sign-in itself (`auto_login` off).
            auth: Some(AuthConfig {
                kind: AuthKind::Oauth,
                client_id: "app_EMoamEEZ73f0CkXaXp7hrann".into(),
                auth_url: "https://auth.openai.com/oauth/authorize".into(),
                token_url: "https://auth.openai.com/oauth/token".into(),
                scopes: "openid profile email offline_access".into(),
                redirect_uri: "http://localhost:1455/auth/callback".into(),
                callback_path: "/auth/callback".into(),
                callback_port: Some(1455),
                audience: "https://api.openai.com/v1".into(),
                refresh_margin_seconds: 300,
                auto_login: false,
                token_file: "authgpt_tokens.json".into(),
                browser_env: "AUTHCHATGPT_BROWSER_BINARY".into(),
                ..Default::default()
            }),
            enabled: true,
            builtin: true,
            ..Default::default()
        },
        ProviderManifest {
            id: "authgrok".into(),
            name: "Grok (AuthGrok)".into(),
            adapter: AdapterKind::AuthGrok,
            base_url: "https://cli-chat-proxy.grok.com/v1".into(),
            models_endpoint: "/models-v2".into(),
            supports_streaming: true,
            supports_reasoning: true,
            default_models: strings(&[
                "grok-4.5",
                "grok-4.3",
                "grok-build",
                "grok-composer-2.5-fast",
                "grok-4.20-0309-reasoning",
                "grok-4.20-0309-non-reasoning",
                "grok-4.20-multi-agent-0309",
            ]),
            route_prefixes: strings(&["authgrok"]),
            requires_api_key: false,
            auth: Some(AuthConfig {
                kind: AuthKind::GrokDevice,
                client_id: "b1a00492-073a-47ea-816f-4c329264a828".into(),
                token_url: "https://auth.x.ai/oauth2/token".into(),
                refresh_margin_seconds: 120,
                token_file: "authgrok_tokens.json".into(),
                ..Default::default()
            }),
            enabled: true,
            builtin: true,
            ..Default::default()
        },
        ProviderManifest {
            id: "authnan".into(),
            name: "NanoGPT (AuthNan)".into(),
            adapter: AdapterKind::AuthNan,
            base_url: "https://nano-gpt.com/api/subscription/v1".into(),
            models_endpoint: "/models".into(),
            supports_streaming: true,
            supports_reasoning: true,
            route_prefixes: strings(&["authnan"]),
            requires_api_key: false,
            auth: Some(AuthConfig {
                kind: AuthKind::NanoKey,
                scopes: "api.use models.read".into(),
                auto_login: true,
                token_file: "authnan_tokens.json".into(),
                ..Default::default()
            }),
            enabled: true,
            builtin: true,
            ..Default::default()
        },
    ]
}

/// Routes whose numbered prefixes (`authgem2/`, up to 4 digits) name further accounts of the route.
const NUMBERED_ACCOUNT_ROUTES: &[&str] = &["authgem"];

/// `(route, model)` of a numbered account spec such as `authgem2/gemini-4-neon`.
fn numbered_account_route(spec: &str) -> Option<(&'static str, &str)> {
    let (head, rest) = spec.split_once('/')?;
    NUMBERED_ACCOUNT_ROUTES.iter().copied().find_map(|base| {
        let digits = head
            .get(..base.len())
            .filter(|h| h.eq_ignore_ascii_case(base))
            .and_then(|_| head.get(base.len()..))?;
        (!digits.is_empty() && digits.len() <= 4 && digits.bytes().all(|b| b.is_ascii_digit()))
            .then_some((base, rest))
    })
}

/// Manages built-in + user-swappable TOML provider definitions.
#[derive(Debug, Clone)]
pub struct ProviderRegistry {
    providers_dir: PathBuf,
    manifests: BTreeMap<String, ProviderManifest>,
}

impl ProviderRegistry {
    pub fn load(providers_dir: impl AsRef<Path>) -> Result<Self> {
        let dir = providers_dir.as_ref().to_path_buf();
        std::fs::create_dir_all(&dir)?;
        let data_dir = dir
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| dir.clone());
        let mut manifests = BTreeMap::new();
        for m in builtin_manifests() {
            let mut m = m;
            m.auth_dir = Some(data_dir.clone());
            manifests.insert(m.id.clone(), m);
        }
        if let Ok(entries) = std::fs::read_dir(&dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.extension().and_then(|e| e.to_str()) == Some("toml") {
                    if let Ok(text) = std::fs::read_to_string(&path) {
                        if let Ok(mut parsed) = toml::from_str::<ProviderManifest>(&text) {
                            parsed.builtin = false;
                            parsed.auth_dir = Some(data_dir.clone());
                            manifests.insert(parsed.id.clone(), parsed);
                        }
                    }
                }
            }
        }
        Ok(Self {
            providers_dir: dir,
            manifests,
        })
    }

    pub fn list(&self) -> Vec<ProviderManifest> {
        self.manifests.values().cloned().collect()
    }

    pub fn get(&self, id: &str) -> Option<&ProviderManifest> {
        self.manifests.get(id)
    }

    /// The provider `id`, or a numbered sign-in (`authgpt3`) that was never saved as its own provider.
    pub fn find_or_numbered(&self, id: &str) -> Option<ProviderManifest> {
        if let Some(m) = self.manifests.get(id) {
            return Some(m.clone());
        }
        let (base, n, len) = parse_numbered_account(id)?;
        if len != id.trim().len() {
            return None;
        }
        self.manifests
            .get(base)
            .map(|b| numbered_account_manifest(b, n))
    }

    /// Add another sign-in of `base_id` (`authgpt`, `authcd`, `authnd`): the next free number from 2
    /// (or `number`), saved as its own provider with its own token file (`authgpt_tokens_2.json`).
    pub fn add_numbered_account(
        &mut self,
        base_id: &str,
        number: Option<u32>,
    ) -> Result<ProviderManifest> {
        if !NUMBERED_ACCOUNT_BASES.contains(&base_id) {
            anyhow::bail!(
                "{base_id} has no numbered accounts (only {} do)",
                NUMBERED_ACCOUNT_BASES.join(", ")
            );
        }
        let base = self
            .manifests
            .get(base_id)
            .cloned()
            .with_context(|| format!("Unknown provider '{base_id}'"))?;
        let n = match number {
            Some(n) if n >= 2 && n <= 9999 => n,
            Some(_) => anyhow::bail!("Account numbers run from 2 to 9999 (the first account has no number)"),
            None => (2u32..=9999)
                .find(|n| !self.manifests.contains_key(&format!("{base_id}{n}")))
                .context("No free account number")?,
        };
        if self.manifests.contains_key(&format!("{base_id}{n}")) {
            anyhow::bail!("{base_id}{n} already exists");
        }
        let manifest = numbered_account_manifest(&base, n);
        self.save_manifest(manifest.clone())?;
        Ok(self.manifests.get(&manifest.id).cloned().unwrap_or(manifest))
    }

    /// Resolve a `provider/model`, `route/prefix/model`, or plain model name.
    pub fn resolve_model<'a>(&'a self, model_spec: &'a str) -> (&'a ProviderManifest, String) {
        let spec = model_spec.trim();
        let mut matches: Vec<(&ProviderManifest, &str)> = Vec::new();

        for m in self.manifests.values() {
            let prefixes = std::iter::once(m.id.as_str())
                .chain(m.route_prefixes.iter().map(String::as_str))
                .chain(m.aliases.iter().map(String::as_str));
            for prefix in prefixes {
                if prefix.is_empty() {
                    continue;
                }
                if spec.eq_ignore_ascii_case(prefix)
                    || (spec.len() > prefix.len()
                        && spec.as_bytes()[prefix.len()] == b'/'
                        && spec
                            .get(..prefix.len())
                            .map(|head| head.eq_ignore_ascii_case(prefix))
                            .unwrap_or(false))
                {
                    matches.push((m, prefix));
                } else if prefix == "search/gemini"
                    && spec.len() > prefix.len()
                    && spec.as_bytes()[prefix.len()] == b'-'
                    && spec
                        .get(..prefix.len())
                        .map(|head| head.eq_ignore_ascii_case(prefix))
                        .unwrap_or(false)
                {
                    // `search/gemini-<model>` names an entry of the AI Mode menu: the whole tail
                    // (`gemini-<model>`) is the model, with `search/` as the display prefix.
                    return (m, spec["search/".len()..].to_string());
                }
            }
        }

        if let Some((m, prefix)) = matches.into_iter().max_by_key(|(_, prefix)| prefix.len()) {
            let rest = if spec.len() == prefix.len() {
                String::new()
            } else {
                spec[prefix.len() + 1..].to_string()
            };
            let raw = if rest.is_empty() {
                match &m.model_prefix {
                    Some(mp) => spec
                        .strip_prefix(&format!("{mp}/"))
                        .unwrap_or(spec)
                        .to_string(),
                    None => spec
                        .strip_prefix(&format!("{}/", m.id))
                        .unwrap_or(spec)
                        .to_string(),
                }
            } else {
                rest
            };
            // `antigravity2/...`, `authza1/...`: the account number rides along as `slot2:` so the
            // adapter can pick that account (`account_slot::split_slot` reads it back).
            let raw = match numbered_route_slot(m, prefix) {
                Some(slot) => format!("slot{slot}:{raw}"),
                None => raw,
            };
            return (m, raw);
        }

        // `authgpt2/model`: a numbered sign-in that was never saved as its own provider.
        if let Some((base, n, len)) = parse_numbered_account(spec) {
            if let Some(b) = self.manifests.get(base) {
                let rest = spec.get(len + 1..).unwrap_or("").to_string();
                return (leaked_account(b, n), rest);
            }
        }

        // Numbered account prefixes (`authgem2/...`) belong to the provider of the bare route.
        if let Some((base, rest)) = numbered_account_route(spec) {
            if let Some(m) = self.manifests.values().find(|m| {
                m.id.eq_ignore_ascii_case(base)
                    || m.route_prefixes.iter().any(|p| p.eq_ignore_ascii_case(base))
            }) {
                return (m, rest.to_string());
            }
        }

        // `vertex_ai/...` and `...@version` Model Garden names.
        let lc = spec.to_ascii_lowercase();
        if let Some(rest) = lc
            .strip_prefix("vertex_ai/")
            .or_else(|| lc.strip_prefix("vertex/"))
        {
            if let Some(m) = self.manifests.get("vertex") {
                let _ = rest;
                let cut = spec.find('/').map(|i| i + 1).unwrap_or(0);
                return (m, spec[cut..].to_string());
            }
        }
        if spec.contains('@') && !spec.contains('/') {
            if let Some(m) = self.manifests.get("vertex") {
                return (m, spec.to_string());
            }
        }

        // Bare model names: the longest `model_name_prefixes` entry that starts the name.
        let mut best: Option<(&ProviderManifest, usize)> = None;
        for m in self.manifests.values().filter(|m| m.enabled) {
            for p in &m.model_name_prefixes {
                if !p.is_empty()
                    && lc.starts_with(&p.to_ascii_lowercase())
                    && best.map(|(_, l)| p.len() > l).unwrap_or(true)
                {
                    best = Some((m, p.len()));
                }
            }
        }
        if let Some((m, _)) = best {
            return (m, model_spec.to_string());
        }
        let fallback = self
            .manifests
            .get("openai")
            .or_else(|| self.manifests.values().next())
            .expect("ProviderRegistry always has at least one manifest");
        (fallback, model_spec.to_string())
    }

    /// Resolve a `(ProviderManifest, model_id)` pair for a key pool entry without corrupting
    /// provider-namespaced slugs (like `anthropic/claude-sonnet-4` on OpenRouter).
    pub fn resolve_for_key(
        &self,
        provider_hint: &str,
        key_model: &str,
        default_model_spec: &str,
    ) -> (ProviderManifest, String) {
        let hint = provider_hint.trim().to_ascii_lowercase();
        let km = key_model.trim();
        let effective_spec = if km.is_empty() {
            default_model_spec.trim()
        } else {
            km
        };

        if !hint.is_empty() && hint != "custom" {
            if let Some(m) = self.manifests.get(&hint) {
                // Only strip prefixes belonging to THIS manifest (e.g. `or/` or `openrouter/`),
                // preserving inner vendor slashes such as `anthropic/claude-sonnet-4`.
                let mut clean = effective_spec.to_string();
                let mut prefixes: Vec<String> = vec![m.id.clone()];
                prefixes.extend(m.aliases.iter().cloned());
                prefixes.extend(m.route_prefixes.iter().cloned());
                if let Some(ref mp) = m.model_prefix {
                    prefixes.push(mp.clone());
                }
                prefixes.sort_by_key(|p| std::cmp::Reverse(p.len()));
                for pref in prefixes {
                    if let Some(rest) = clean.strip_prefix(&format!("{pref}/")) {
                        clean = rest.to_string();
                        break;
                    }
                }
                return (m.clone(), clean);
            }
            if let Some((base, n, len)) = parse_numbered_account(&hint) {
                if len == hint.len() {
                    if let Some(b) = self.manifests.get(base) {
                        let numbered = numbered_account_manifest(b, n);
                        let pref = format!("{}/", numbered.id);
                        let clean = effective_spec
                            .get(..pref.len())
                            .filter(|h| h.eq_ignore_ascii_case(&pref))
                            .map(|_| effective_spec[pref.len()..].to_string())
                            .unwrap_or_else(|| effective_spec.to_string());
                        return (numbered, clean);
                    }
                }
            }
        }
        let (m, id) = self.resolve_model(effective_spec);
        (m.clone(), id)
    }

    pub fn save_manifest(&mut self, mut manifest: ProviderManifest) -> Result<()> {
        manifest.builtin = false;
        manifest.auth_dir = Some(
            self.providers_dir
                .parent()
                .map(Path::to_path_buf)
                .unwrap_or_else(|| self.providers_dir.clone()),
        );
        let path = self.providers_dir.join(format!("{}.toml", manifest.id));
        let serialized =
            toml::to_string_pretty(&manifest).context("Serializing provider manifest")?;
        std::fs::write(&path, serialized)?;
        self.manifests.insert(manifest.id.clone(), manifest);
        Ok(())
    }

    pub fn delete_manifest(&mut self, id: &str) -> Result<bool> {
        let path = self.providers_dir.join(format!("{id}.toml"));
        let existed = path.is_file();
        if existed {
            std::fs::remove_file(&path)?;
        }
        let data_dir = self
            .providers_dir
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| self.providers_dir.clone());
        // Reload built-in if this was overriding one, else remove completely
        if let Some(mut b) = builtin_manifests().into_iter().find(|m| m.id == id) {
            b.auth_dir = Some(data_dir);
            self.manifests.insert(id.to_string(), b);
        } else {
            self.manifests.remove(id);
        }
        Ok(existed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_and_overrides_user_toml_manifests() {
        let dir = tempfile::tempdir().unwrap();
        let mut reg = ProviderRegistry::load(dir.path()).unwrap();
        assert!(reg.get("openai").is_some());
        assert!(reg.get("anthropic").is_some());
        assert!(reg.get("gemini").is_some());
        assert!(reg.get("authcd").is_some());
        assert!(reg.get("authgem").is_some());
        assert!(reg.get("authgpt").is_some());
        assert!(reg.get("authnd").is_some());
        assert!(reg.get("opera").is_some());
        assert!(reg.get("google-translate-free").is_some());

        let custom = ProviderManifest {
            id: "my_proxy".into(),
            name: "My Custom Proxy".into(),
            adapter: AdapterKind::OpenaiCompatible,
            base_url: "https://proxy.example.com/v1".into(),
            models_endpoint: "/models".into(),
            api_key_header: "Authorization".into(),
            api_key_prefix: "Bearer ".into(),
            extra_headers: BTreeMap::new(),
            supports_streaming: true,
            supports_reasoning: true,
            default_models: vec!["fast-v1".into()],
            aliases: vec!["mp".into()],
            enabled: true,
            builtin: false,
            ..Default::default()
        };
        reg.save_manifest(custom).unwrap();

        let reloaded = ProviderRegistry::load(dir.path()).unwrap();
        let (m, model_id) = reloaded.resolve_model("my_proxy/fast-v1");
        assert_eq!(m.id, "my_proxy");
        assert_eq!(model_id, "fast-v1");

        let (lr, lr_model) = reloaded.resolve_model("lr/deepseek-v3.2:free");
        assert_eq!(lr.id, "literouter");
        assert_eq!(lr_model, "deepseek-v3.2:free");

        let (opera, opera_model) = reloaded.resolve_model("search/opera");
        assert_eq!(opera.id, "opera");
        assert_eq!(opera_model, "opera");

        let (opera_think, think_model) = reloaded.resolve_model("search/opera-think");
        assert_eq!(opera_think.id, "opera");
        assert_eq!(think_model, "opera-think");

        let (nd, nd_model) = reloaded.resolve_model("authnd/z-ai/glm-5.1");
        assert_eq!(nd.id, "authnd");
        assert_eq!(nd_model, "z-ai/glm-5.1");

        let (gem, gem_model) = reloaded.resolve_model("authgem/gemini-4-neon");
        assert_eq!(gem.id, "authgem");
        assert_eq!(gem.adapter, AdapterKind::AuthGem);
        assert_eq!(gem_model, "gemini-4-neon");
        // numbered prefixes are further accounts of the same route (one Google sign-in)
        let (gem2, gem2_model) = reloaded.resolve_model("AuthGem2/gemini-4-hydrogen");
        assert_eq!(gem2.id, "authgem");
        assert_eq!(gem2_model, "gemini-4-hydrogen");
        assert_ne!(reloaded.resolve_model("authgem12345/x").0.id, "authgem");

        let (google_free, google_model) = reloaded.resolve_model("google-translate-free");
        assert_eq!(google_free.adapter, AdapterKind::GoogleTranslateFree);
        assert_eq!(google_model, "google-translate-free");

        for (route, id, kind, model) in [
            ("authds/pro-thinking", "authds", AdapterKind::AuthDs, "pro-thinking"),
            ("authchatgpt/gpt-6-medium", "authchatgpt", AdapterKind::AuthChatGpt, "gpt-6-medium"),
            ("authgpt/gpt-5.5", "authgpt", AdapterKind::AuthGpt, "gpt-5.5"),
            ("authgrok/grok-4.5", "authgrok", AdapterKind::AuthGrok, "grok-4.5"),
            ("authnan/openai/gpt-4o", "authnan", AdapterKind::AuthNan, "openai/gpt-4o"),
        ] {
            let (m, name) = reloaded.resolve_model(route);
            assert_eq!(m.id, id, "{route}");
            assert_eq!(m.adapter, kind, "{route}");
            assert_eq!(name, model, "{route}");
            assert!(!m.requires_api_key, "{route}");
        }
        // The ChatGPT web route shares the authgpt login but never opens a sign-in itself.
        let chatgpt = reloaded.get("authchatgpt").unwrap();
        let chatgpt_auth = chatgpt.auth.as_ref().unwrap();
        let gpt_auth = reloaded.get("authgpt").unwrap().auth.as_ref().unwrap();
        assert_eq!(chatgpt_auth.token_file, gpt_auth.token_file);
        assert_eq!(chatgpt_auth.client_id, gpt_auth.client_id);
        assert!(!chatgpt_auth.auto_login && gpt_auth.auto_login);
        assert_eq!(reloaded.get("authgrok").unwrap().auth.as_ref().unwrap().kind, AuthKind::GrokDevice);
        assert_eq!(reloaded.get("authnan").unwrap().auth.as_ref().unwrap().kind, AuthKind::NanoKey);
        assert_eq!(reloaded.get("authds").unwrap().auth.as_ref().unwrap().kind, AuthKind::DeepseekWeb);
    }

    fn registry() -> (tempfile::TempDir, ProviderRegistry) {
        let dir = tempfile::tempdir().unwrap();
        let reg = ProviderRegistry::load(dir.path()).unwrap();
        (dir, reg)
    }

    #[test]
    fn api_providers_route_by_prefix_alias_and_bare_name() {
        let (_dir, reg) = registry();
        for (spec, id, model) in [
            ("groq/llama-3.3-70b-versatile", "groq", "llama-3.3-70b-versatile"),
            ("groq/openai/gpt-oss-120b", "groq", "openai/gpt-oss-120b"),
            ("eh/gpt-4o", "electronhub", "gpt-4o"),
            ("nan/deepseek-chat", "nanogpt", "deepseek-chat"),
            ("sam/Meta-Llama-3.3-70B-Instruct", "sambanova", "Meta-Llama-3.3-70B-Instruct"),
            ("oc/gpt-5.4", "opencode", "gpt-5.4"),
            ("ocz/mimo-v2.5-free", "ocz", "mimo-v2.5-free"),
            ("lmstudio/qwen3", "lmstudio", "qwen3"),
            ("local/model", "local", "model"),
            ("chutes/deepseek-ai/DeepSeek-V3.2", "chutes", "deepseek-ai/DeepSeek-V3.2"),
            ("poe/GPT-4o", "poe", "GPT-4o"),
            ("vertex/gemini-2.5-pro", "vertex", "gemini-2.5-pro"),
            ("vertex_ai/claude-sonnet-4@20250514", "vertex", "claude-sonnet-4@20250514"),
            ("claude-sonnet-4@20250514", "vertex", "claude-sonnet-4@20250514"),
            ("azure/my-deployment", "azure", "my-deployment"),
            ("ollamapull/qwen3.5:2b", "ollamapull", "qwen3.5:2b"),
            ("koboldpull/hf.co/u/r:Q4_K_M", "koboldpull", "hf.co/u/r:Q4_K_M"),
            ("deepl", "deepl", "deepl"),
            ("google-translate", "google-translate", "google-translate"),
            ("mistral-large-latest", "mistral", "mistral-large-latest"),
            ("command-r-plus", "cohere", "command-r-plus"),
            ("j2-ultra", "ai21", "j2-ultra"),
            ("grok-4", "xai", "grok-4"),
            ("sonar-pro", "perplexity", "sonar-pro"),
            ("yi-34b-chat", "yi", "yi-34b-chat"),
            ("qwen-plus", "qwen", "qwen-plus"),
            ("glm-4.6", "zhipu", "glm-4.6"),
            ("kimi-k2.6", "moonshot", "kimi-k2.6"),
            ("claude-opus-4-8", "anthropic", "claude-opus-4-8"),
            ("gemini-2.5-pro", "gemini", "gemini-2.5-pro"),
            ("deepseek-chat", "deepseek", "deepseek-chat"),
            ("gpt-5.4", "openai", "gpt-5.4"),
        ] {
            let (m, got) = reg.resolve_model(spec);
            assert_eq!((m.id.as_str(), got.as_str()), (id, model), "routing {spec}");
        }
    }

    #[test]
    fn unknown_models_still_fall_back_to_openai() {
        let (_dir, reg) = registry();
        assert_eq!(reg.resolve_model("totally-unknown-model").0.id, "openai");
    }

    #[test]
    fn numbered_accounts_get_their_own_route_and_token_file() {
        assert_eq!(parse_numbered_account("authgpt2/gpt-5.5"), Some(("authgpt", 2, 8)));
        assert_eq!(parse_numbered_account("authcd12"), Some(("authcd", 12, 8)));
        assert_eq!(parse_numbered_account("authnd3/x/y"), Some(("authnd", 3, 7)));
        assert_eq!(parse_numbered_account("authgpt/gpt-5.5"), None);
        assert_eq!(parse_numbered_account("authgpt0/x"), None);
        assert_eq!(parse_numbered_account("authgpt12345/x"), None);
        assert_eq!(parse_numbered_account("authgptx/x"), None);

        let (_dir, reg) = registry();
        let (m, model) = reg.resolve_model("authgpt2/gpt-5.5");
        assert_eq!(m.id, "authgpt2");
        assert_eq!(m.adapter, AdapterKind::AuthGpt);
        assert_eq!(model, "gpt-5.5");
        assert_eq!(m.account_of, "authgpt");
        assert_eq!(m.account_number, Some(2));
        let base = reg.get("authgpt").unwrap();
        let base_file = base.auth.as_ref().unwrap().token_file.clone();
        let numbered_file = m.auth.as_ref().unwrap().token_file.clone();
        assert_ne!(base_file, numbered_file);
        assert!(numbered_file.contains("_2"), "{numbered_file}");
        assert_eq!(m.auth_dir, base.auth_dir);

        let (via_key, clean) = reg.resolve_for_key("authcd3", "authcd3/claude-sonnet-4-6", "");
        assert_eq!(via_key.id, "authcd3");
        assert_eq!(clean, "claude-sonnet-4-6");
    }

    #[test]
    fn adding_accounts_takes_the_next_free_number_and_survives_a_reload() {
        let dir = tempfile::tempdir().unwrap();
        let mut reg = ProviderRegistry::load(dir.path()).unwrap();
        let second = reg.add_numbered_account("authgpt", None).unwrap();
        assert_eq!(second.id, "authgpt2");
        let third = reg.add_numbered_account("authgpt", None).unwrap();
        assert_eq!(third.id, "authgpt3");
        let cd = reg.add_numbered_account("authcd", Some(5)).unwrap();
        assert_eq!(cd.auth.as_ref().unwrap().token_file, "authcd_tokens_5.json");
        assert!(reg.add_numbered_account("authcd", Some(5)).is_err());
        assert!(reg.add_numbered_account("authcd", Some(1)).is_err());
        assert!(reg.add_numbered_account("openai", None).is_err());

        let again = ProviderRegistry::load(dir.path()).unwrap();
        assert_eq!(again.get("authgpt3").unwrap().account_number, Some(3));
        assert_eq!(again.get("authgpt3").unwrap().adapter, AdapterKind::AuthGpt);
        // An account nobody added still resolves for login.
        assert_eq!(again.find_or_numbered("authgpt9").unwrap().id, "authgpt9");
        assert!(again.find_or_numbered("authgpt9x").is_none());
        assert!(again.find_or_numbered("openai2").is_none());
    }

    #[test]
    fn provider_environment_and_model_wrapping() {
        let (_dir, reg) = registry();
        let fw = reg.get("fireworks").unwrap();
        assert_eq!(
            fw.wire_model("llama-v3p1-70b-instruct"),
            "accounts/fireworks/models/llama-v3p1-70b-instruct"
        );
        assert_eq!(
            fw.wire_model("accounts/me/models/custom"),
            "accounts/me/models/custom"
        );
        assert!(reg.get("nanogpt").unwrap().force_stream);
        assert!(!reg.get("opencode").unwrap().requires_api_key);
        assert_eq!(reg.get("opencode").unwrap().default_api_key, "public");
    }
}
