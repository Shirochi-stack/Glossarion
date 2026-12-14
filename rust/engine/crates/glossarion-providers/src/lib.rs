pub mod adapter;
pub mod adapter_apis;
pub mod adapter_authcd;
pub mod adapter_authgem;
pub mod adapter_authgpt;
pub mod adapter_authnd;
pub mod adapter_google_translate_free;
pub mod adapter_search_opera;
pub mod auth;
pub mod catalog;
pub mod google_auth;
pub mod keys;
pub mod local_models;
pub mod manifest;
pub mod paths;
pub mod stream_guards;

pub use adapter::{
    build_adapter, ChatMessage, CompletionRequest, CompletionResponse, ModelEntry, ModelProvider,
    StreamCallback, StreamDelta,
};
pub use adapter_authgem::{authgem_has_session, authgem_login, authgem_logout};
pub use keys::{KeyContext, KeyPoolEntry, KeyRotator, PoolPick};
pub use manifest::{AdapterKind, ProviderManifest, ProviderRegistry};
pub use stream_guards::{
    detect_refusal, extract_thinking_and_content, parse_retry_after, RepetitionWatch,
};
