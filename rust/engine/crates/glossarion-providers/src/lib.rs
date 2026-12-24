pub mod adapter;
pub mod adapter_apis;
pub mod adapter_authchatgpt;
pub mod adapter_authds;
pub mod adapter_antigravity;
pub mod antigravity_patches;
pub mod adapter_authcd;
pub mod adapter_autharena;
pub mod adapter_authgem_vertex;
pub mod adapter_authza;
pub mod adapter_ocagy;
pub mod adapter_search_gemini;
pub mod managed_auth;
pub mod managed_runtime;
pub mod media_output;
pub mod provider_settings;
pub mod http_settings;
pub mod tor;
pub mod adapter_authgem;
pub mod adapter_authgpt;
pub mod adapter_authgrok;
pub mod adapter_authnan;
pub mod adapter_authnd;
pub mod adapter_google_translate_free;
pub mod adapter_search_opera;
pub mod auth;
pub mod catalog;
pub mod download_confirm;
pub mod gemini_levels;
pub mod gguf;
pub mod google_auth;
pub mod keys;
pub mod local_models;
pub mod long_decode;
pub mod manifest;
pub mod output_limits;
pub mod paths;
pub mod schedule;
pub mod stream_guards;

pub use adapter::{
    build_adapter, ChatMessage, CompletionRequest, CompletionResponse, ImageAttachment, ModelEntry,
    ModelProvider, StreamCallback, StreamDelta,
};
pub use adapter_authchatgpt::authchatgpt_has_login;
pub use adapter_authds::{authds_has_session, authds_login, authds_logout};
pub use adapter_authgem::{
    authgem_error_retryable, authgem_has_session, authgem_login, authgem_logout, authgem_logout_warning,
};
pub use adapter_authgrok::{
    authgrok_begin_login, authgrok_has_login, authgrok_login_state, authgrok_logout,
    authgrok_refresh, GrokLogin, GrokLoginState,
};
pub use adapter_authnan::{
    authnan_begin_login, authnan_complete, authnan_has_login, authnan_logout,
};
pub use auth::sign_in::{forget_sign_in_failures, sign_in_error, SignInError};
pub use keys::{KeyContext, KeyPoolEntry, KeyRotator, PoolPick};
pub use manifest::{AdapterKind, ProviderManifest, ProviderRegistry};
pub use stream_guards::{
    detect_refusal, extract_thinking_and_content, parse_retry_after, RepetitionWatch,
};
