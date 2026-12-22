//! Built-in API-key providers, ported from Glossarion's `UnifiedClient` routing tables
//! (`src/unified_api_client.py`: `MODEL_PROVIDERS` ~3406-3545, `provider_urls` ~33564-33597 and the
//! per-provider `_send_*` handlers).
//!
//! Providers that speak the OpenAI chat-completions format are plain manifests handled by the
//! OpenAI-compatible adapter; the others name a dedicated adapter. Routing follows Glossarion:
//! `prefix/model` (provider id, alias or route prefix) or a bare model name whose beginning is one of
//! the provider's `model_name_prefixes` (for example `mistral-large-latest` or `grok-4`).

use crate::manifest::{AdapterKind, ProviderManifest};

fn strs(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| (*s).to_string()).collect()
}

/// Small builder so every provider below stays a few readable lines.
struct B(ProviderManifest);

impl B {
    fn new(id: &str, name: &str, base_url: &str) -> Self {
        B(ProviderManifest {
            id: id.into(),
            name: name.into(),
            adapter: AdapterKind::OpenaiCompatible,
            base_url: base_url.into(),
            supports_streaming: true,
            supports_reasoning: true,
            enabled: true,
            builtin: true,
            ..Default::default()
        })
    }
    fn adapter(mut self, adapter: AdapterKind) -> Self {
        self.0.adapter = adapter;
        self
    }
    fn names(mut self, prefixes: &[&str]) -> Self {
        self.0.model_name_prefixes = strs(prefixes);
        self
    }
    fn aliases(mut self, aliases: &[&str]) -> Self {
        self.0.aliases = strs(aliases);
        self
    }
    fn routes(mut self, routes: &[&str]) -> Self {
        self.0.route_prefixes = strs(routes);
        self
    }
    fn keys(mut self, env: &[&str]) -> Self {
        self.0.api_key_env = strs(env);
        self
    }
    fn base_env(mut self, env: &str, suffix: &str) -> Self {
        self.0.base_url_env = env.into();
        self.0.base_url_env_suffix = suffix.into();
        self
    }
    fn base_setting(mut self, key: &str) -> Self {
        self.0.base_url_setting = key.into();
        self
    }
    fn models(mut self, models: &[&str]) -> Self {
        self.0.default_models = strs(models);
        self
    }
    fn no_key(mut self) -> Self {
        self.0.requires_api_key = false;
        self
    }
    fn no_poll(mut self) -> Self {
        self.0.poll_models = false;
        self.0.models_endpoint = String::new();
        self
    }
    fn no_stream(mut self) -> Self {
        self.0.supports_streaming = false;
        self
    }
    fn no_reasoning(mut self) -> Self {
        self.0.supports_reasoning = false;
        self
    }
    fn force_stream(mut self) -> Self {
        self.0.force_stream = true;
        self
    }
    fn default_key(mut self, key: &str) -> Self {
        self.0.default_api_key = key.into();
        self
    }
    fn wrap_model(mut self, prefix: &str, skip_when_starts_with: &str) -> Self {
        self.0.model_wrap_prefix = prefix.into();
        self.0.model_wrap_skip_prefix = skip_when_starts_with.into();
        self
    }
    fn done(self) -> ProviderManifest {
        self.0
    }
}

/// Every API-key provider the Rust app adds on top of the core providers in `manifest.rs`.
pub fn api_provider_manifests() -> Vec<ProviderManifest> {
    vec![
        // ---- Aggregators and OpenAI-compatible clouds -------------------------------------------
        B::new("mistral", "Mistral", "https://api.mistral.ai/v1")
            .names(&[
                "mistral",
                "open-mistral",
                "mixtral",
                "codestral",
                "devstral",
                "pixtral",
                "voxtral",
                "magistral",
                "ministral",
                "labs-leanstral",
            ])
            .keys(&["MISTRAL_API_KEY"])
            .models(&[
                "mistral-large-2512",
                "mistral-large-2411",
                "mistral-medium-2508",
                "mistral-small-2506",
                "magistral-medium-2509",
                "magistral-small-2509",
                "codestral-2508",
                "devstral-medium-2507",
                "ministral-14b-2512",
                "open-mistral-nemo",
                "pixtral-large-2411",
            ])
            .done(),
        B::new("groq", "Groq", "https://api.groq.com/openai/v1")
            .names(&["groq", "llama-groq", "mixtral-groq"])
            .keys(&["GROQ_API_KEY"])
            .base_env("GROQ_API_URL", "")
            .base_setting("groq_base_url")
            .models(&[
                "llama-3.1-8b-instant",
                "llama-3.3-70b-versatile",
                "meta-llama/llama-4-maverick-17b-128e-instruct",
                "meta-llama/llama-4-scout-17b-16e-instruct",
                "moonshotai/kimi-k2-instruct-0905",
                "openai/gpt-oss-120b",
                "openai/gpt-oss-20b",
                "qwen/qwen3-32b",
                "groq/compound",
                "groq/compound-mini",
            ])
            .done(),
        B::new("together", "Together AI", "https://api.together.xyz/v1")
            .names(&[
                "together",
                "llama",
                "alpaca",
                "vicuna",
                "wizardlm",
                "openchat",
                "codellama",
                "opt",
                "galactica",
                "bloom",
            ])
            .keys(&["TOGETHER_API_KEY"])
            .base_env("TOGETHER_API_URL", "")
            .models(&[
                "llama-2-70b-chat",
                "llama-3-70b-instruct",
                "codellama-34b-instruct",
                "vicuna-13b",
                "wizardlm-70b",
                "openchat-3.5",
            ])
            .done(),
        B::new("perplexity", "Perplexity", "https://api.perplexity.ai")
            .names(&["perplexity", "pplx", "sonar"])
            .keys(&["PERPLEXITY_API_KEY", "PPLX_API_KEY"])
            .no_poll()
            .models(&[
                "sonar",
                "sonar-pro",
                "sonar-reasoning",
                "perplexity-70b-online",
                "pplx-70b-online",
            ])
            .done(),
        B::new("xai", "xAI (Grok)", "https://api.x.ai/v1")
            .adapter(AdapterKind::Xai)
            .names(&["grok"])
            .keys(&["XAI_API_KEY"])
            .base_env("XAI_API_URL", "")
            .models(&[
                "grok-4.5",
                "grok-4.3",
                "grok-4.20-beta-0309-reasoning",
                "grok-4.20-beta-0309-non-reasoning",
                "grok-4.20-multi-agent-beta-0309",
                "grok-4-1-fast-reasoning",
                "grok-4-1-fast-non-reasoning",
                "grok-4-0709",
                "grok-4-fast",
                "grok-3",
                "grok-3-mini",
            ])
            .done(),
        B::new("chutes", "Chutes", "https://llm.chutes.ai/v1")
            .names(&["chutes"])
            .keys(&["CHUTES_API_KEY", "CHUTES_API_TOKEN"])
            .base_env("CHUTES_API_URL", "")
            .models(&[
                "openai/gpt-oss-120b",
                "deepseek-ai/DeepSeek-V3.2",
                "deepseek-ai/DeepSeek-V3.2-TEE",
                "deepseek-ai/DeepSeek-V3.1",
                "deepseek-ai/DeepSeek-R1-0528",
                "moonshotai/Kimi-K2-Thinking",
                "moonshotai/Kimi-K2.6-TEE",
                "zai-org/GLM-4.6-TEE",
                "zai-org/GLM-4.7-TEE",
            ])
            .done(),
        B::new("fireworks", "Fireworks AI", "https://api.fireworks.ai/inference/v1")
            .names(&["fireworks"])
            .keys(&["FIREWORKS_API_KEY"])
            .base_env("FIREWORKS_API_URL", "")
            .base_setting("fireworks_base_url")
            // Fireworks wants the full resource name; a bare name is expanded like Glossarion does.
            .wrap_model("accounts/fireworks/models/", "accounts/")
            .done(),
        B::new("electronhub", "ElectronHub", "https://api.electronhub.ai/v1")
            .aliases(&["eh", "electron"])
            .keys(&["ELECTRONHUB_API_KEY", "ELECTRON_HUB_API_KEY"])
            .base_env("ELECTRONHUB_API_URL", "")
            .models(&[
                "claude-sonnet-4-6",
                "claude-sonnet-4-6-thinking",
                "claude-opus-4-6",
                "gpt-5-high",
                "gpt-4o",
                "gemini-2.5-pro",
                "gemini-2.5-flash",
                "grok-4-fast",
                "deepseek-v3.2-exp",
                "glm-4.7",
                "mistral-large",
            ])
            .done(),
        B::new("nanogpt", "NanoGPT", "https://nano-gpt.com/api/v1")
            .aliases(&["nan"])
            .keys(&["NANOGPT_API_KEY", "NANO_GPT_API_KEY"])
            // Glossarion appends /api/v1 to NANOGPT_API_URL (default https://nano-gpt.com).
            .base_env("NANOGPT_API_URL", "/api/v1")
            // NanoGPT drops a long non-streaming request after about 340 s: always stream the chat.
            .force_stream()
            .done(),
        B::new("sambanova", "SambaNova", "https://api.sambanova.ai/v1")
            .aliases(&["sam"])
            .keys(&["SAMBANOVA_API_KEY"])
            .base_env("SAMBANOVA_API_URL", "")
            .done(),
        B::new("poe", "Poe", "https://api.poe.com/v1")
            .names(&["poe"])
            .keys(&["POE_API_KEY"])
            .models(&["GPT-4o", "Claude-Sonnet-4", "Gemini-2.5-Pro", "Grok-4"])
            .done(),
        // ---- OpenCode (Go subscription and Zen free tier) ----------------------------------------
        B::new("opencode", "OpenCode Go", "https://opencode.ai/zen/go/v1")
            .aliases(&["oc"])
            .routes(&["opencode-go"])
            .keys(&["OPENCODE_API_KEY"])
            .base_env("OPENCODE_API_URL", "")
            .no_key()
            // The free tier accepts "Bearer public".
            .default_key("public")
            .models(&[
                "claude-sonnet-5",
                "gpt-5.4",
                "gpt-5.4-mini",
                "gemini-2.5-pro",
                "grok-4",
                "deepseek-v4-pro",
                "deepseek-v4-flash",
                "glm-5.1",
                "kimi-k2.6",
            ])
            .done(),
        B::new("ocz", "OpenCode Zen (free)", "https://opencode.ai/zen/v1")
            .keys(&["OPENCODE_API_KEY"])
            .base_env("OPENCODE_ZEN_API_URL", "")
            .no_key()
            .default_key("public")
            .models(&[
                "deepseek-v4-flash-free",
                "mimo-v2.6-flash-free",
                "mimo-v2.5-free",
                "nemotron-3-ultra-free",
                "nemotron-3.5-lightning-free",
                "ling-3.0-flash-fin-free",
            ])
            .done(),
        // ---- Local OpenAI-compatible servers ----------------------------------------------------
        B::new("lmstudio", "LM Studio (Local)", "http://localhost:1234/v1")
            .no_key()
            .no_reasoning()
            .done(),
        B::new("local", "Local server", "http://127.0.0.1:8080/v1")
            .base_env("GLOSSARION_LOCAL_LLM_URL", "")
            .no_key()
            .no_reasoning()
            .done(),
        // ---- Prefix-only routes (Chinese and other regional providers) ---------------------------
        B::new("yi", "Yi (01.AI)", "https://api.01.ai/v1")
            .names(&["yi"])
            .keys(&["YI_API_KEY"])
            .base_env("YI_API_BASE_URL", "")
            .models(&["yi-34b-chat", "yi-34b-chat-200k", "yi-6b-chat"])
            .done(),
        B::new(
            "qwen",
            "Qwen (DashScope)",
            "https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
        )
        .names(&["qwen"])
        .keys(&["DASHSCOPE_API_KEY", "QWEN_API_KEY"])
        .models(&["qwen-plus", "qwen-turbo", "qwen-72b-chat", "qwen-14b-chat", "qwen-7b-chat"])
        .done(),
        B::new("baichuan", "Baichuan", "https://api.baichuan-ai.com/v1")
            .names(&["baichuan"])
            .keys(&["BAICHUAN_API_KEY"])
            .models(&["baichuan-13b-chat", "baichuan2-13b-chat"])
            .done(),
        B::new("zhipu", "Zhipu GLM", "https://open.bigmodel.cn/api/paas/v4")
            .names(&["glm", "chatglm"])
            .keys(&["ZHIPU_API_KEY", "ZHIPUAI_API_KEY"])
            .models(&[
                "GLM-5.1",
                "GLM-5",
                "GLM-4.7",
                "GLM-4.7-Flash",
                "GLM-4.6",
                "GLM-4.5",
                "GLM-4.5-Flash",
                "chatglm3-6b",
            ])
            .done(),
        B::new("moonshot", "Moonshot (Kimi)", "https://api.moonshot.cn/v1")
            .names(&["moonshot", "kimi"])
            .keys(&["MOONSHOT_API_KEY"])
            .models(&["moonshot-v1-8k", "moonshot-v1-32k", "moonshot-v1-128k"])
            .done(),
        B::new(
            "baidu",
            "Baidu (ERNIE)",
            "https://aip.baidubce.com/rpc/2.0/ai_custom/v1/wenxinworkshop",
        )
        .names(&["ernie"])
        .keys(&["BAIDU_API_KEY", "QIANFAN_API_KEY"])
        .no_poll()
        .done(),
        B::new("tencent", "Tencent Hunyuan", "https://hunyuan.cloud.tencent.com/v1")
            .names(&["hunyuan"])
            .keys(&["HUNYUAN_API_KEY", "TENCENT_API_KEY"])
            .done(),
        B::new("iflytek", "iFlytek Spark", "https://spark-api.xf-yun.com/v1")
            .names(&["spark"])
            .keys(&["SPARK_API_KEY", "IFLYTEK_API_KEY"])
            .done(),
        B::new("bytedance", "ByteDance Doubao", "https://maas-api.vercel.app/v1")
            .names(&["doubao"])
            .keys(&["DOUBAO_API_KEY", "BYTEDANCE_API_KEY"])
            .done(),
        B::new("minimax", "MiniMax", "https://api.minimax.chat/v1")
            .names(&["minimax", "abab"])
            .keys(&["MINIMAX_API_KEY"])
            .done(),
        B::new("sensenova", "SenseNova", "https://api.sensenova.cn/v1")
            .names(&["sensenova", "nova"])
            .keys(&["SENSENOVA_API_KEY"])
            .done(),
        B::new("internlm", "InternLM", "https://api.internlm.org/v1")
            .names(&["intern", "internlm"])
            .keys(&["INTERNLM_API_KEY"])
            .done(),
        B::new("tii", "TII Falcon", "https://api.tii.ae/v1")
            .names(&["falcon"])
            .keys(&["TII_API_KEY"])
            .models(&["falcon-40b-instruct", "falcon-7b-instruct"])
            .done(),
        B::new("microsoft", "Microsoft (Phi, Orca)", "https://api.microsoft.com/v1")
            .names(&["phi", "orca"])
            .keys(&["MICROSOFT_API_KEY"])
            .models(&["phi-3-mini", "phi-3-medium", "orca-2-13b"])
            .done(),
        B::new(
            "databricks",
            "Databricks",
            "https://YOUR-WORKSPACE.databricks.com/serving/endpoints",
        )
        .names(&["dolly"])
        .keys(&["DATABRICKS_API_KEY", "DATABRICKS_TOKEN"])
        // Glossarion builds `<DATABRICKS_API_URL>/serving/endpoints`.
        .base_env("DATABRICKS_API_URL", "/serving/endpoints")
        .no_poll()
        .done(),
        B::new("salesforce", "Salesforce", "https://api.salesforce.com/v1")
            .names(&["codegen"])
            .keys(&["SALESFORCE_API_KEY"])
            .base_env("SALESFORCE_API_URL", "")
            .no_poll()
            .done(),
        // ---- Providers with their own request format -------------------------------------------
        B::new("cohere", "Cohere", "https://api.cohere.ai/v1")
            .adapter(AdapterKind::Cohere)
            .names(&["command", "cohere", "aya"])
            .keys(&["COHERE_API_KEY", "CO_API_KEY"])
            .no_stream()
            .no_reasoning()
            .no_poll()
            .models(&["command-r-plus", "command-r", "command", "command-light", "command-nightly"])
            .done(),
        B::new("ai21", "AI21", "https://api.ai21.com/studio/v1")
            .adapter(AdapterKind::Ai21)
            .names(&["j2", "jurassic", "jamba"])
            .keys(&["AI21_API_KEY"])
            .no_stream()
            .no_reasoning()
            .no_poll()
            .models(&["j2-ultra", "j2-mid", "j2-light", "jamba-instruct"])
            .done(),
        B::new("replicate", "Replicate", "https://api.replicate.com/v1")
            .adapter(AdapterKind::Replicate)
            .names(&["replicate"])
            .keys(&["REPLICATE_API_TOKEN", "REPLICATE_API_KEY"])
            .no_stream()
            .no_reasoning()
            .no_poll()
            .done(),
        B::new("alephalpha", "Aleph Alpha", "https://api.aleph-alpha.com")
            .adapter(AdapterKind::AlephAlpha)
            .names(&["luminous"])
            .keys(&["ALEPH_ALPHA_API_KEY", "AA_TOKEN"])
            .no_stream()
            .no_reasoning()
            .no_poll()
            .models(&["luminous-supreme", "luminous-extended", "luminous-base"])
            .done(),
        B::new("huggingface", "Hugging Face Inference", "https://api-inference.huggingface.co/models")
            .adapter(AdapterKind::HuggingFace)
            .names(&["starcoder"])
            .keys(&["HUGGINGFACE_API_KEY", "HF_TOKEN"])
            .no_stream()
            .no_reasoning()
            .no_poll()
            .done(),
        B::new("azure", "Azure OpenAI", "")
            .adapter(AdapterKind::Azure)
            .names(&["azure"])
            .keys(&["AZURE_OPENAI_API_KEY", "AZURE_API_KEY"])
            .no_stream()
            .no_poll()
            .done(),
        B::new("vertex", "Vertex AI Model Garden", "https://aiplatform.googleapis.com")
            .adapter(AdapterKind::Vertex)
            .routes(&["vertex_ai"])
            .no_key()
            .no_stream()
            .no_poll()
            .models(&[
                "claude-sonnet-4@20250514",
                "claude-opus-4@20250514",
                "claude-3-7-sonnet@20250219",
                "claude-3-5-sonnet@20240620",
                "claude-3-opus@20240229",
                "gemini-2.5-pro",
                "gemini-2.5-flash",
                "gemini-2.5-flash-lite",
                "gemini-2.0-flash",
                "gemini-3.1-pro-preview",
                "gemini-3-flash-preview",
            ])
            .done(),
        // ---- Translation services --------------------------------------------------------------
        B::new("deepl", "DeepL", "https://api.deepl.com/v2")
            .adapter(AdapterKind::DeepL)
            .names(&["deepl"])
            .keys(&["DEEPL_API_KEY"])
            .no_stream()
            .no_reasoning()
            .no_poll()
            .models(&["deepl"])
            .done(),
        B::new(
            "google-translate",
            "Google Translate (Cloud)",
            "https://translation.googleapis.com/language/translate/v2",
        )
        .adapter(AdapterKind::GoogleTranslate)
        .keys(&["GOOGLE_TRANSLATE_API_KEY"])
        .no_key()
        .no_stream()
        .no_reasoning()
        .no_poll()
        .models(&["google-translate"])
        .done(),
        // ---- Managed local models --------------------------------------------------------------
        B::new("ollamapull", "Ollama (managed)", "http://127.0.0.1:11434")
            .adapter(AdapterKind::OllamaPull)
            .no_key()
            .no_poll()
            // suggestions of `model_options` (LOCAL_CHAT_MODEL_TAGS, then LOCAL_VISION_MODEL_TAGS: Vision OCR Keys)
            .models(&[
                "qwen3.5:0.8b", "qwen3.5:2b", "qwen3.5:4b", "qwen3.5:9b", "qwen3:0.6b", "qwen3:1.7b", "qwen3:4b",
                "qwen3:8b", "qwen3:14b", "qwen2.5:0.5b", "qwen2.5:1.5b", "qwen2.5:3b", "qwen2.5:7b", "qwen2.5:14b",
                "qwen2.5-coder:0.5b", "qwen2.5-coder:1.5b", "qwen2.5-coder:3b", "qwen2.5-coder:7b",
                "qwen2.5-coder:14b", "gemma4:e2b", "gemma4:e4b", "gemma4:12b", "gemma3:1b", "gemma3:4b",
                "gemma3:12b", "gemma3n:e2b", "gemma3n:e4b", "llama3.2:1b", "llama3.2:3b", "llama3.1:8b",
                "mistral:7b", "mistral-nemo:12b", "phi4-mini:3.8b", "phi4:14b", "phi3:3.8b", "deepseek-r1:1.5b",
                "deepseek-r1:7b", "deepseek-r1:8b", "deepseek-r1:14b", "granite4.2:3b", "granite4.2:8b",
                "ministral-3:3b", "ministral-3:8b", "ministral-3:14b", "translategemma:4b", "translategemma:12b",
                "cogito:3b", "cogito:8b", "olmo-3:7b", "dolphin3:8b",
                "qwen2.5vl", "llama3.2-vision", "minicpm-v", "llava", "granite3.2-vision",
            ])
            .done(),
        B::new("koboldpull", "KoboldCpp (managed)", "http://127.0.0.1:5011")
            .adapter(AdapterKind::KoboldPull)
            .no_key()
            .no_poll()
            .no_reasoning()
            .done(),
    ]
}

/// Extra routing names for the core providers, from the same `MODEL_PROVIDERS` table.
pub fn decorate_core_manifests(manifests: &mut [ProviderManifest]) {
    for m in manifests.iter_mut() {
        let names: &[&str] = match m.id.as_str() {
            "openai" => &["gpt", "chatgpt", "o1", "o3", "o4", "codex", "inworld-"],
            "anthropic" => &["claude", "sonnet", "opus", "haiku"],
            "gemini" => &["gemini", "veo", "lyria", "gemma", "palm", "bard"],
            "deepseek" => &["deepseek"],
            _ => &[],
        };
        let aliases: &[&str] = match m.id.as_str() {
            "nvidia" => &["nd"],
            _ => &[],
        };
        for n in names {
            if !m.model_name_prefixes.iter().any(|x| x == n) {
                m.model_name_prefixes.push((*n).to_string());
            }
        }
        for a in aliases {
            if !m.aliases.iter().any(|x| x == a) {
                m.aliases.push((*a).to_string());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn ids_are_unique_and_lowercase() {
        let mut seen = HashSet::new();
        for m in api_provider_manifests() {
            assert!(seen.insert(m.id.clone()), "duplicate provider id {}", m.id);
            assert_eq!(m.id, m.id.to_ascii_lowercase());
            assert!(m.builtin);
        }
    }

    #[test]
    fn nanogpt_always_streams() {
        let nano = api_provider_manifests()
            .into_iter()
            .find(|m| m.id == "nanogpt")
            .unwrap();
        assert!(nano.force_stream);
        assert_eq!(nano.base_url_env_suffix, "/api/v1");
    }
}
