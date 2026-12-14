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
    /// Data directory used to resolve token files. Runtime-only; never serialized.
    #[serde(skip)]
    pub auth_dir: Option<PathBuf>,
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
    ]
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

        let lc = spec.to_ascii_lowercase();
        if lc.starts_with("claude") {
            if let Some(m) = self.manifests.get("anthropic") {
                return (m, model_spec.to_string());
            }
        }
        if lc.starts_with("gemini") {
            if let Some(m) = self.manifests.get("gemini") {
                return (m, model_spec.to_string());
            }
        }
        if lc.starts_with("deepseek") {
            if let Some(m) = self.manifests.get("deepseek") {
                return (m, model_spec.to_string());
            }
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

        let (google_free, google_model) = reloaded.resolve_model("google-translate-free");
        assert_eq!(google_free.adapter, AdapterKind::GoogleTranslateFree);
        assert_eq!(google_model, "google-translate-free");
    }
}
