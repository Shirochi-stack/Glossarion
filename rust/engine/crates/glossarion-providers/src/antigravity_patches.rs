//! The source patches `antigravity_proxy.py` applies to the downloaded Antigravity proxy
//! (`_patch_runtime_*`, `_patch_cached_runtime`), ported text for text.
//!
//! Each patch edits the proxy's TypeScript in place, is idempotent (a patched file is left as it
//! is) and reports whether the runtime ends up with the patch. Every `*_source` function is a pure
//! text transform so the tests can run it on fixtures; the file wrappers read and write the
//! runtime.
//!
//! Not applied: `proxy_token_storage.patch_antigravity` (the encrypted GLSE1 account file). The
//! Rust app reads the proxy's account file itself to route `antigravityN/` slots, and it cannot
//! decrypt DPAPI / Fernet envelopes yet, so the account file stays the proxy's own JSON.

use anyhow::{anyhow, Result};
use regex::Regex;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

/// `RUNTIME_PATCH_VERSION`: a cached runtime with another value is patched again.
pub const RUNTIME_PATCH_VERSION: &str = "2026-12-13-login-expired-v1";
/// `PROXY_PACKAGE_NAME`.
pub const PROXY_PACKAGE_NAME: &str = "antigravity-proxy";
/// `PROXY_DEFAULT_VERSION`: the version of the pinned proxy revision.
pub const PROXY_DEFAULT_VERSION: &str = "0.7.7";

fn read(path: &Path) -> Option<String> {
    std::fs::read_to_string(path).ok()
}

fn server_ts(runtime: &Path) -> PathBuf {
    runtime.join("src").join("server.ts")
}

fn manager_ts(runtime: &Path) -> PathBuf {
    runtime.join("src").join("auth").join("manager.ts")
}

fn transform_ts(runtime: &Path) -> PathBuf {
    runtime.join("src").join("utils").join("transform.ts")
}

fn errors_ts(runtime: &Path) -> PathBuf {
    runtime.join("src").join("utils").join("errors.ts")
}

fn replace_once(content: &str, needle: &str, replacement: &str) -> String {
    content.replacen(needle, replacement, 1)
}

pub fn parse_semver(value: &str) -> (u32, u32, u32) {
    let mut parts = value
        .trim()
        .trim_start_matches('v')
        .split('.')
        .map(|p| p.chars().take_while(|c| c.is_ascii_digit()).collect::<String>());
    let mut next = || parts.next().and_then(|p| p.parse::<u32>().ok()).unwrap_or(0);
    (next(), next(), next())
}

// ---------------------------------------------------------------------------
// package.json and the client version
// ---------------------------------------------------------------------------

/// `_patch_runtime_package_json` (without the account-file encryption, see the module notes):
/// the package is named `antigravity-proxy` with the release version.
pub fn patch_package_json(runtime: &Path, version: &str) -> Result<()> {
    let path = runtime.join("package.json");
    let raw = std::fs::read_to_string(&path)?;
    let mut data: Value = serde_json::from_str(&raw)?;
    let map = data
        .as_object_mut()
        .ok_or_else(|| anyhow!("The proxy's package.json is not an object"))?;
    map.insert("name".into(), json!(PROXY_PACKAGE_NAME));
    map.insert("version".into(), json!(version));
    let mut text = serde_json::to_string_pretty(&data)?;
    text.push('\n');
    std::fs::write(&path, text)?;
    Ok(())
}

/// `_patch_runtime_antigravity_client_version`: set `ANTIGRAVITY_VERSION` in
/// `src/utils/headers.ts`, never downgrading it.
pub fn patch_client_version(runtime: &Path, version: &str) -> Result<bool> {
    let headers_path = runtime.join("src").join("utils").join("headers.ts");
    let Some(content) = read(&headers_path) else {
        return Ok(false);
    };
    let re = Regex::new(r#"const\s+ANTIGRAVITY_VERSION\s*=\s*["']([^"']+)["'];"#)?;
    let Some(found) = re.captures(&content) else {
        return Ok(false);
    };
    let current = found.get(1).map(|m| m.as_str()).unwrap_or("");
    if parse_semver(current) >= parse_semver(version) {
        return Ok(true);
    }
    let replacement = format!("const ANTIGRAVITY_VERSION = \"{version}\";");
    let updated = re.replacen(&content, 1, regex::NoExpand(&replacement)).to_string();
    std::fs::write(&headers_path, updated)?;
    Ok(true)
}

// ---------------------------------------------------------------------------
// transform.ts: finish reasons
// ---------------------------------------------------------------------------

const FINISH_REASON_SOURCE: &str = "  const finishReason = candidate.finishReason ?? candidate.finish_reason ?? candidate.finishReasonEnum ?? candidate.finish_reason_enum;";
const FINISH_REASON_MARKER: &str = "const finishReasonCode = Number(finishReason);";
const FINISH_REASON_REPLACEMENT: &str = r##"  let openaiFinishReason: string | null = null;
  if (finishReason !== undefined && finishReason !== null) {
    const finishReasonText = String(finishReason);
    const finishReasonUpper = finishReasonText.toUpperCase();
    const finishReasonCode = Number(finishReason);
    if (toolCalls.length > 0 || hasPriorToolCalls) {
      openaiFinishReason = "tool_calls";
    } else if (finishReasonCode === 2 || (finishReasonUpper.includes("MAX") && finishReasonUpper.includes("TOKEN"))) {
      openaiFinishReason = "length";
    } else if (finishReasonCode === 1 || finishReasonUpper === "STOP" || finishReasonUpper.endsWith("_STOP")) {
      openaiFinishReason = "stop";
    } else if (
      finishReasonCode === 3 ||
      finishReasonCode === 4 ||
      finishReasonCode === 6 ||
      finishReasonCode === 7 ||
      finishReasonCode === 8 ||
      finishReasonUpper.includes("SAFETY") ||
      finishReasonUpper.includes("RECITATION") ||
      finishReasonUpper.includes("BLOCK") ||
      finishReasonUpper.includes("PROHIBITED") ||
      finishReasonUpper.includes("SPII")
    ) {
      openaiFinishReason = "content_filter";
    } else if (finishReasonCode === 9 || finishReasonUpper.includes("MALFORMED_FUNCTION_CALL")) {
      openaiFinishReason = "tool_calls";
    } else {
      openaiFinishReason = finishReasonText.toLowerCase();
    }
  }"##;

/// The upstream mapping body shared by both shapes `_patch_runtime_finish_reason_mapping` looks for.
const OLD_MAPPING_BODY: &str = concat!(
    "    if (toolCalls.length > 0 || hasPriorToolCalls) {\n",
    "      openaiFinishReason = \"tool_calls\";\n",
    "    } else if (finishReason === \"STOP\") {\n",
    "      openaiFinishReason = \"stop\";\n",
    "    } else if (finishReason === \"MAX_TOKENS\") {\n",
    "      openaiFinishReason = \"length\";\n",
    "    } else if (finishReason === \"SAFETY\") {\n",
    "      openaiFinishReason = \"content_filter\";\n",
    "    } else if (finishReason === \"MALFORMED_FUNCTION_CALL\") {\n",
    "      openaiFinishReason = \"tool_calls\";\n",
    "    } else {\n",
    "      openaiFinishReason = \"stop\";\n",
    "    }\n",
    "  }",
);

/// `_patch_runtime_finish_reason_mapping`: keep Google finish reasons truthful when converting
/// to OpenAI chunks. Returns the new text and whether both markers are in it.
pub fn finish_reason_mapping_source(content: &str) -> (String, bool) {
    let mut updated = content.to_string();
    if !updated.contains(FINISH_REASON_SOURCE) {
        updated = replace_once(&updated, "  const finishReason = candidate.finishReason;", FINISH_REASON_SOURCE);
    }
    if !updated.contains(FINISH_REASON_MARKER) {
        let plain = format!("  let openaiFinishReason: string | null = null;\n  if (finishReason) {{\n{OLD_MAPPING_BODY}");
        if updated.contains(&plain) {
            updated = replace_once(&updated, &plain, FINISH_REASON_REPLACEMENT);
        } else {
            // Newer fork revisions already wrap the provider finish reason with a prompt-block
            // branch: patch the nested candidate mapping and keep that branch.
            let nested = format!("  }} else if (finishReason) {{\n{OLD_MAPPING_BODY}");
            let nested_replacement = FINISH_REASON_REPLACEMENT.replacen(
                "  let openaiFinishReason: string | null = null;\n  if",
                "  } else if",
                1,
            );
            updated = replace_once(&updated, &nested, &nested_replacement);
        }
    }
    let ok = updated.contains(FINISH_REASON_MARKER) && updated.contains(FINISH_REASON_SOURCE);
    (updated, ok)
}

const PROMPT_BLOCK_MARKER: &str = "const hasPromptBlock = Boolean(promptBlockReasonText)";
const NO_CANDIDATE_MARKER: &str = "provider_block_reason: promptBlockReasonText";
const CANDIDATE_SAFETY_MARKER: &str = "const hasBlockedCandidateSafetyRating";
const OLD_EMPTY_GUARD: &str = "  if (parts.length === 0 && !finishReason && !usage) return null;";
const NEW_EMPTY_GUARD: &str = "  if (parts.length === 0 && !finishReason && !usage && !hasPromptBlock && !hasBlockedCandidateSafetyRating) return null;";
const PROVIDER_METADATA_MARKER: &str = "provider_block_reason: hasPromptBlock";
const MAPPING_MARKERS: [&str; 2] = [
    "if (hasPromptBlock || hasBlockedCandidateSafetyRating) {",
    "if (hasPromptBlock || hasBlockedCandidateSafetyRating || hasCanonicalGooglePolicyBlock) {",
];

/// `_patch_runtime_prompt_block_finish_reason`: map Google's prompt-block metadata and blocked
/// safety ratings to `content_filter`.
pub fn prompt_block_finish_reason_source(content: &str) -> (String, bool) {
    let mut updated = content.to_string();
    if !updated.contains(PROMPT_BLOCK_MARKER) {
        let needle = "  const requestIdActual = requestId || \"chatcmpl-\" + Math.random().toString(36).substring(7);\n";
        let insertion = format!(
            "{needle}{}",
            r##"  const promptFeedback = data.promptFeedback || data.prompt_feedback ||
                         googleData.promptFeedback || googleData.prompt_feedback;
  const promptBlockReason = promptFeedback?.blockReason ?? promptFeedback?.block_reason;
  const promptBlockReasonText = promptBlockReason === undefined || promptBlockReason === null
    ? ""
    : String(promptBlockReason).trim();
  const promptBlockReasonUpper = promptBlockReasonText.toUpperCase();
  const promptBlockReasonCode = Number(promptBlockReason);
  const hasPromptBlock = Boolean(promptBlockReasonText) &&
                         promptBlockReasonCode !== 0 &&
                         !promptBlockReasonUpper.includes("UNSPECIFIED");
  const promptBlockMessage = promptFeedback?.blockReasonMessage ?? promptFeedback?.block_reason_message;
"##
        );
        if updated.contains(needle) {
            updated = replace_once(&updated, needle, &insertion);
        }
    }
    if !updated.contains(NO_CANDIDATE_MARKER) {
        let needle = "  if (!data.candidates || data.candidates.length === 0) {\n";
        let insertion = format!(
            "{needle}{}",
            r##"    if (hasPromptBlock) {
      return {
        id: requestIdActual,
        object: "chat.completion.chunk",
        created: Math.floor(Date.now() / 1000),
        model: model,
        choices: [{
          index: 0,
          delta: {},
          finish_reason: "content_filter"
        }],
        usage: usage,
        provider_finish_reason: null,
        provider_block_reason: promptBlockReasonText,
        provider_block_message: promptBlockMessage
      };
    }
"##
        );
        if updated.contains(needle) {
            updated = replace_once(&updated, needle, &insertion);
        }
    }
    if !updated.contains(CANDIDATE_SAFETY_MARKER) {
        let line = Regex::new(r"(?m)^(  const finishReason = candidate\.[^\n]+;\n)").unwrap();
        if let Some(found) = line.find(&updated) {
            let insertion = format!(
                "{}{}",
                found.as_str(),
                r##"  const candidateSafetyRatings = candidate.safetyRatings || candidate.safety_ratings || [];
  const hasBlockedCandidateSafetyRating = Array.isArray(candidateSafetyRatings) &&
    candidateSafetyRatings.some((rating: any) =>
      rating?.blocked === true || String(rating?.blocked).toLowerCase() === "true"
    );
"##
            );
            updated = format!("{}{}{}", &updated[..found.start()], insertion, &updated[found.end()..]);
        }
    }
    if !updated.contains(NEW_EMPTY_GUARD) && updated.contains(OLD_EMPTY_GUARD) {
        updated = replace_once(&updated, OLD_EMPTY_GUARD, NEW_EMPTY_GUARD);
    }
    if !MAPPING_MARKERS.iter().any(|m| updated.contains(m)) {
        for needle in [
            "  let openaiFinishReason: string | null = null;\n  if (finishReason !== undefined && finishReason !== null) {",
            "  let openaiFinishReason: string | null = null;\n  if (finishReason) {",
        ] {
            if updated.contains(needle) {
                let tail = needle.split_once("\n  if").map(|(_, t)| t).unwrap_or("");
                let replacement = format!(
                    "  let openaiFinishReason: string | null = null;\n  if (hasPromptBlock || hasBlockedCandidateSafetyRating) {{\n    openaiFinishReason = \"content_filter\";\n  }} else if{tail}"
                );
                updated = replace_once(&updated, needle, &replacement);
                break;
            }
        }
    }
    if !updated.contains(PROVIDER_METADATA_MARKER) {
        let needle = "    usage: usage,\n    _signature: extractedSignature,";
        let replacement = r##"    usage: usage,
    provider_finish_reason: finishReason ?? null,
    provider_block_reason: hasPromptBlock
      ? promptBlockReasonText
      : (hasBlockedCandidateSafetyRating ? "SAFETY_RATING_BLOCKED" : null),
    provider_block_message: promptBlockMessage,
    _signature: extractedSignature,"##;
        if updated.contains(needle) {
            updated = replace_once(&updated, needle, replacement);
        }
    }
    let ok = [PROMPT_BLOCK_MARKER, NO_CANDIDATE_MARKER, CANDIDATE_SAFETY_MARKER, NEW_EMPTY_GUARD, PROVIDER_METADATA_MARKER]
        .iter()
        .all(|m| updated.contains(m))
        && MAPPING_MARKERS.iter().any(|m| updated.contains(m));
    (updated, ok)
}

// ---------------------------------------------------------------------------
// server.ts / manager.ts: accounts
// ---------------------------------------------------------------------------

/// `_patch_runtime_account_reset_support` for one file: reset endpoints also clear stale
/// unsupported-model flags.
pub fn account_reset_source(content: &str, is_server: bool) -> (String, bool) {
    let (needle, replacement, marker) = if is_server {
        (
            "acc.modelScores = {};\n            acc.history = [];",
            "acc.modelScores = {};\n            acc.capabilities = {};\n            acc.history = [];",
            "acc.capabilities = {};",
        )
    } else {
        (
            "account.modelScores = {};\n        account.history = [];",
            "account.modelScores = {};\n        account.capabilities = {};\n        account.history = [];",
            "account.capabilities = {};",
        )
    };
    let mut updated = content.to_string();
    if !updated.contains(marker) && updated.contains(needle) {
        updated = replace_once(&updated, needle, replacement);
    }
    let ok = updated.contains(marker);
    (updated, ok)
}

/// `_patch_runtime_forced_account_support`: route `antigravityN/` prefixes to proxy account slots
/// (`X-Antigravity-Account`). `None` when the files do not have the expected shape.
pub fn forced_account_source(manager: &str, server: &str) -> Option<(String, String, bool)> {
    let manager_marker = "export async function getAccountByEmail";
    let mut manager = manager.to_string();
    if !manager.contains(manager_marker) {
        let needle = "export function getAccounts() { return accounts; }\n";
        if !manager.contains(needle) {
            return None;
        }
        let replacement = format!(
            "{needle}\n{}",
            concat!(
                "export async function getAccountByEmail(email: string): Promise<AntigravityAccount | null> {\n",
                "  const normalized = (email || \"\").trim().toLowerCase();\n",
                "  if (!normalized) return null;\n",
                "  const account = accounts.find(a => a.email.toLowerCase() === normalized);\n",
                "  if (!account || !account.refreshToken || account.challenge) return null;\n",
                "  return await ensureAccountReady(account);\n",
                "}\n",
            )
        );
        manager = replace_once(&manager, needle, &replacement);
    }

    let mut server = server.to_string();
    if !server.contains("getAccountByEmail") {
        server = replace_once(&server, "getAccounts, removeAccount", "getAccounts, getAccountByEmail, removeAccount");
    }
    if !server.contains("forcedAccountEmail") {
        let forced = "      const forcedAccountEmail = (req.headers.get(\"x-antigravity-account\") || url.searchParams.get(\"antigravity_account\") || \"\").trim().toLowerCase();";
        let rotation = "      const requestedRotation = req.headers.get(\"x-antigravity-rotation\")?.trim().toLowerCase();";
        let legacy_client = "      const clientId = req.headers.get(\"x-client-id\") || url.searchParams.get(\"client_id\") || \"unknown\";";
        if server.contains(rotation) {
            server = replace_once(&server, rotation, &format!("{forced}\n{rotation}"));
        } else if server.contains(legacy_client) {
            server = replace_once(&server, legacy_client, &format!("{legacy_client}\n{forced}"));
        } else {
            return None;
        }
    }
    if !server.contains("Forced account") {
        let variants = [
            (
                "            let account = await getBestAccount(useCliPool ? \"cli\" : \"sandbox\", openaiBody.model, clientId, triedEmails, true, forceRoundRobin);",
                "                : await getBestAccount(useCliPool ? \"cli\" : \"sandbox\", openaiBody.model, clientId, triedEmails, true, forceRoundRobin);",
            ),
            (
                "            let account = await getBestAccount(useCliPool ? \"cli\" : \"sandbox\", openaiBody.model, clientId, triedEmails, true);",
                "                : await getBestAccount(useCliPool ? \"cli\" : \"sandbox\", openaiBody.model, clientId, triedEmails, true);",
            ),
        ];
        for (old_select, fallback_select) in variants {
            if !server.contains(old_select) {
                continue;
            }
            let new_select = format!(
                "            let account = forcedAccountEmail\n                ? await getAccountByEmail(forcedAccountEmail)\n{fallback_select}\n            if (forcedAccountEmail && account) {{\n                console.log(`[Account] Forced account ${{account.email}} via X-Antigravity-Account`);\n            }}"
            );
            server = replace_once(&server, old_select, &new_select);
            break;
        }
    }
    server = replace_once(
        &server,
        "if (!account && !isSandboxOnlyModel && !isCliOnlyModel) {",
        "if (!account && !forcedAccountEmail && !isSandboxOnlyModel && !isCliOnlyModel) {",
    );
    for suffix in [", forceRoundRobin", ""] {
        let old_fallback = format!(
            "if (!account) {{\n                account = await getBestAccount(useCliPool ? \"cli\" : \"sandbox\", openaiBody.model, clientId, triedEmails, false{suffix});\n            }}"
        );
        if server.contains(&old_fallback) {
            let new_fallback = old_fallback.replace("if (!account)", "if (!account && !forcedAccountEmail)");
            server = replace_once(&server, &old_fallback, &new_fallback);
            break;
        }
    }
    // A forced account cannot rotate to another account, so repeating the same exhausted
    // request only delays the caller.
    server = replace_once(
        &server,
        "while (attempts < MAX_ATTEMPTS) {",
        "while (attempts < (forcedAccountEmail ? 1 : MAX_ATTEMPTS)) {",
    );
    let ok = manager.contains(manager_marker)
        && server.contains("getAccounts, getAccountByEmail, removeAccount")
        && server.contains("forcedAccountEmail")
        && server.contains("Forced account")
        && server.contains("!account && !forcedAccountEmail")
        && server.contains("forcedAccountEmail ? 1 : MAX_ATTEMPTS");
    Some((manager, server, ok))
}

/// `_patch_runtime_selected_account_header`: proxy responses name the account rotation picked.
pub fn selected_account_header_source(server: &str) -> (String, bool) {
    let marker = "\"X-Antigravity-Account\": account.email";
    let mut server = server.to_string();
    let streaming_needle = "                    \"X-Antigravity-Attempts\": attempts.toString()\n";
    let streaming_replacement = "                    \"X-Antigravity-Attempts\": attempts.toString(),\n                    \"X-Antigravity-Account\": account.email\n";
    if !server.contains(marker) && server.contains(streaming_needle) {
        server = replace_once(&server, streaming_needle, streaming_replacement);
    }
    let non_streaming_needle = "                       \"X-Antigravity-Attempts\": attempts.toString()\n";
    let non_streaming_replacement = "                       \"X-Antigravity-Attempts\": attempts.toString(),\n                       \"X-Antigravity-Account\": account.email\n";
    if server.matches(marker).count() < 2 && server.contains(non_streaming_needle) {
        server = replace_once(&server, non_streaming_needle, non_streaming_replacement);
    }
    let ok = server.matches(marker).count() >= 2;
    (server, ok)
}

/// `_patch_runtime_auto_rotation_support`: `antigravity0/` requests bypass sticky selection and
/// rotate round-robin.
pub fn auto_rotation_source(server: &str, manager: &str) -> (String, String, bool) {
    let server_marker = "const forceRoundRobin = requestedRotation === \"round-robin\";";
    let mut server = server.to_string();
    let mut manager = manager.to_string();
    if !server.contains(server_marker) {
        let client_needle = "      const clientId = req.headers.get(\"x-client-id\") || url.searchParams.get(\"client_id\") || \"unknown\";\n";
        let client_replacement = concat!(
            "      const requestedRotation = req.headers.get(\"x-antigravity-rotation\")?.trim().toLowerCase();\n",
            "      const forceRoundRobin = requestedRotation === \"round-robin\";\n",
            "      const clientId = forceRoundRobin\n",
            "        ? undefined\n",
            "        : req.headers.get(\"x-client-id\") || url.searchParams.get(\"client_id\") || \"unknown\";\n",
        );
        if server.contains(client_needle) {
            server = replace_once(&server, client_needle, client_replacement);
        }
        server = replace_once(
            &server,
            "      const userIdent = openaiBody.user || clientId;\n",
            "      const userIdent = openaiBody.user || clientId || \"automatic-rotation\";\n",
        );
        server = server.replace("clientId, triedEmails, true)", "clientId, triedEmails, true, forceRoundRobin)");
        server = server.replace("clientId, triedEmails, false)", "clientId, triedEmails, false, forceRoundRobin)");
    }
    let manager_marker = "export function selectRoundRobinCandidate";
    if !manager.contains(manager_marker) {
        let sticky = "const clientStickyMap = new Map<string, string>();\n";
        if manager.contains(sticky) {
            manager = replace_once(
                &manager,
                sticky,
                &format!("{sticky}const roundRobinLastEmail = new Map<string, string>();\n"),
            );
        }
        let signature = "export async function getBestAccount(pool?: 'cli' | 'sandbox', model?: string, clientId?: string, excludeEmails: string[] = [], skipRescue: boolean = false): Promise<AntigravityAccount | null> {";
        let replacement = r##"export function selectRoundRobinCandidate<T extends { email: string }>(candidates: T[], rotationKey: string): T | null {
  if (candidates.length === 0) return null;

  const lastEmail = roundRobinLastEmail.get(rotationKey);
  const lastIndex = lastEmail ? candidates.findIndex(candidate => candidate.email === lastEmail) : -1;
  const selected = candidates[(lastIndex + 1) % candidates.length];
  roundRobinLastEmail.set(rotationKey, selected.email);
  return selected;
}

export async function getBestAccount(pool?: 'cli' | 'sandbox', model?: string, clientId?: string, excludeEmails: string[] = [], skipRescue: boolean = false, forceRoundRobin: boolean = false): Promise<AntigravityAccount | null> {"##;
        if manager.contains(signature) {
            manager = replace_once(&manager, signature, replacement);
        }
        let selection = "    if (candidates.length === 0) return null;\n    \n    if (clientId && excludeEmails.length === 0) {";
        let selection_replacement = concat!(
            "    if (candidates.length === 0) return null;\n\n",
            "    if (forceRoundRobin) {\n",
            "      const selected = selectRoundRobinCandidate(candidates, `${pool}|${family}`);\n",
            "      return selected ? await ensureAccountReady(selected) : null;\n",
            "    }\n",
            "    \n",
            "    if (clientId && excludeEmails.length === 0) {",
        );
        if manager.contains(selection) {
            manager = replace_once(&manager, selection, selection_replacement);
        }
    }
    let ok = server.contains(server_marker)
        && server.matches("forceRoundRobin)").count() >= 3
        && manager.contains(manager_marker)
        && manager.contains("if (forceRoundRobin)");
    (server, manager, ok)
}

// ---------------------------------------------------------------------------
// Errors: verbose access-denied, no proxy-side timeout, expired sign-ins
// ---------------------------------------------------------------------------

/// `_patch_runtime_verbose_access_denied` (errors.ts part): quota wording in the error text or
/// its details counts as a rate limit, and the parsed error carries its message.
pub fn verbose_errors_source(errors: &str) -> String {
    let mut errors = errors.to_string();
    let quota_needle = concat!(
        "      if (err.status === \"RESOURCE_EXHAUSTED\" || err.message?.includes(\"quota\")) {\n",
        "        isQuotaExhausted = true;\n",
        "        reason = \"quota_exhausted\";\n",
        "        status = 429;\n",
        "      }\n",
    );
    let quota_replacement = concat!(
        "      const combinedErrorText = `${err.status || \"\"} ${err.message || \"\"} ${body || \"\"}`.toLowerCase();\n",
        "      if (\n",
        "        err.status === \"RESOURCE_EXHAUSTED\" ||\n",
        "        combinedErrorText.includes(\"quota\") ||\n",
        "        combinedErrorText.includes(\"rate limit\") ||\n",
        "        combinedErrorText.includes(\"rate_limit\") ||\n",
        "        combinedErrorText.includes(\"resource exhausted\") ||\n",
        "        combinedErrorText.includes(\"too many requests\") ||\n",
        "        combinedErrorText.includes(\"retry after\") ||\n",
        "        combinedErrorText.includes(\"reset after\") ||\n",
        "        combinedErrorText.includes(\"cooldown\")\n",
        "      ) {\n",
        "        isQuotaExhausted = true;\n",
        "        reason = \"quota_exhausted\";\n",
        "        status = 429;\n",
        "      }\n",
    );
    if !errors.contains("combinedErrorText") && errors.contains(quota_needle) {
        errors = replace_once(&errors, quota_needle, quota_replacement);
    }
    let detail_needle = concat!(
        "          if (detail.reason === \"RATE_LIMIT_EXCEEDED\") {\n",
        "            isQuotaExhausted = true;\n",
        "            reason = \"quota_exhausted\";\n",
        "            status = 429;\n",
        "          }\n",
    );
    let detail_replacement = concat!(
        "          const detailText = `${detail.reason || \"\"} ${detail.errorInfo?.reason || \"\"} ${JSON.stringify(detail.metadata || {})}`.toLowerCase();\n",
        "          if (\n",
        "            detail.reason === \"RATE_LIMIT_EXCEEDED\" ||\n",
        "            detail.errorInfo?.reason === \"RATE_LIMIT_EXCEEDED\" ||\n",
        "            detailText.includes(\"rate_limit\") ||\n",
        "            detailText.includes(\"quota\") ||\n",
        "            detailText.includes(\"resource exhausted\") ||\n",
        "            detailText.includes(\"retry after\") ||\n",
        "            detailText.includes(\"reset after\") ||\n",
        "            detailText.includes(\"cooldown\")\n",
        "          ) {\n",
        "            isQuotaExhausted = true;\n",
        "            reason = \"quota_exhausted\";\n",
        "            status = 429;\n",
        "          }\n",
    );
    if !errors.contains("detailText") && errors.contains(detail_needle) {
        errors = replace_once(&errors, detail_needle, detail_replacement);
    }
    replace_once(
        &errors,
        "  return { reason, validationUrl, isQuotaExhausted, isChallengeRequired, isModelUnsupported, status };",
        "  return { reason, validationUrl, isQuotaExhausted, isChallengeRequired, isModelUnsupported, status, message };",
    )
}

/// `_patch_runtime_verbose_access_denied` (server.ts part): the access-denied answer carries
/// Google's status, reason, message, body and the attempts; quota failures answer 429.
pub fn verbose_server_source(server: &str) -> String {
    let mut server = replace_once(
        server,
        "const attemptLogs: Array<{ email: string, status: number, reason: string }> = [];",
        "const attemptLogs: Array<{ email: string, status: number, reason: string, message?: string, body?: string }> = [];",
    );
    server = replace_once(
        &server,
        "attemptLogs.push({ email: account.email, status, reason: parsedError.reason });",
        "attemptLogs.push({ email: account.email, status, reason: parsedError.reason, message: parsedError.message, body: errText.slice(0, 2000) });",
    );
    let response_needle = concat!(
        "                   await updateAccountUsage(account.email, false, openaiBody.model, useCliPool ? \"cli\" : \"sandbox\", clientId, status);\n",
        "                   return new Response(JSON.stringify({ \n",
        "                       error: { message: \"Access denied: \" + parsedError.reason, type: \"access_denied\", code: status.toString() } \n",
        "                   }), { \n",
        "                       status, \n",
        "                       headers: { \"Content-Type\": \"application/json\", \"Access-Control-Allow-Origin\": \"*\", \"X-Antigravity-Attempts\": attempts.toString() } \n",
        "                   });\n",
    );
    let response_replacement = concat!(
        "                   const hasQuotaAttempt = parsedError.isQuotaExhausted || attemptLogs.some(attempt => attempt.status === 429 || attempt.reason === \"quota_exhausted\");\n",
        "                   const accessDeniedStatus = hasQuotaAttempt ? 429 : status;\n",
        "                   await updateAccountUsage(account.email, false, openaiBody.model, useCliPool ? \"cli\" : \"sandbox\", clientId, accessDeniedStatus);\n",
        "                   if (hasQuotaAttempt) {\n",
        "                       markCooldown(account.email, useCliPool ? \"cli\" : \"sandbox\", getFamilyName(openaiBody.model));\n",
        "                   }\n",
        "                   const quotaAttempt = attemptLogs.find(attempt => attempt.status === 429 || attempt.reason === \"quota_exhausted\");\n",
        "                   const quotaMessage = quotaAttempt?.message || quotaAttempt?.body?.slice(0, 1000) || \"\";\n",
        "                   const upstreamMessage = hasQuotaAttempt ? quotaMessage : (parsedError.message || errText.slice(0, 1000));\n",
        "                   const accessDeniedMessage = hasQuotaAttempt\n",
        "                       ? `Quota exhausted: ${upstreamMessage || \"Upstream quota/rate limit reached.\"}`\n",
        "                       : `Access denied: ${parsedError.reason}${upstreamMessage ? ` - ${upstreamMessage}` : \"\"}`;\n",
        "                   const responseAttempts = hasQuotaAttempt ? attemptLogs.filter(attempt => attempt.status === 429 || attempt.reason === \"quota_exhausted\") : attemptLogs;\n",
        "                   return new Response(JSON.stringify({ \n",
        "                       error: {\n",
        "                           message: accessDeniedMessage,\n",
        "                           type: hasQuotaAttempt ? \"rate_limit\" : \"access_denied\",\n",
        "                           code: hasQuotaAttempt ? \"insufficient_quota\" : status.toString(),\n",
        "                           google_status: hasQuotaAttempt ? 429 : status,\n",
        "                           google_reason: hasQuotaAttempt ? \"quota_exhausted\" : parsedError.reason,\n",
        "                           google_message: upstreamMessage,\n",
        "                           attempts: responseAttempts,\n",
        "                           google_body: hasQuotaAttempt ? (quotaAttempt?.body || errText).slice(0, 4000) : errText.slice(0, 4000)\n",
        "                       } \n",
        "                   }), { \n",
        "                       status: accessDeniedStatus, \n",
        "                       headers: { \"Content-Type\": \"application/json\", \"Access-Control-Allow-Origin\": \"*\", \"X-Antigravity-Attempts\": attempts.toString() } \n",
        "                   });\n",
    );
    if !server.contains("accessDeniedMessage") && server.contains(response_needle) {
        server = replace_once(&server, response_needle, response_replacement);
    }
    server = replace_once(
        &server,
        "const accessDeniedStatus = parsedError.isQuotaExhausted ? 429 : status;",
        "const hasQuotaAttempt = parsedError.isQuotaExhausted || attemptLogs.some(attempt => attempt.status === 429 || attempt.reason === \"quota_exhausted\");\n                   const accessDeniedStatus = hasQuotaAttempt ? 429 : status;",
    );
    server = replace_once(
        &server,
        "if (parsedError.isQuotaExhausted) {\n                       markCooldown",
        "if (hasQuotaAttempt) {\n                       markCooldown",
    );
    server = replace_once(
        &server,
        "type: parsedError.isQuotaExhausted ? \"rate_limit\" : \"access_denied\"",
        "type: hasQuotaAttempt ? \"rate_limit\" : \"access_denied\"",
    );
    server = replace_once(
        &server,
        "code: parsedError.isQuotaExhausted ? \"insufficient_quota\" : status.toString()",
        "code: hasQuotaAttempt ? \"insufficient_quota\" : status.toString()",
    );
    server = replace_once(
        &server,
        concat!(
            "                   const upstreamMessage = parsedError.message || errText.slice(0, 1000);\n",
            "                   const accessDeniedMessage = `Access denied: ${parsedError.reason}${upstreamMessage ? ` - ${upstreamMessage}` : \"\"}`;",
        ),
        concat!(
            "                   const quotaAttempt = attemptLogs.find(attempt => attempt.status === 429 || attempt.reason === \"quota_exhausted\");\n",
            "                   const quotaMessage = quotaAttempt?.message || quotaAttempt?.body?.slice(0, 1000) || \"\";\n",
            "                   const upstreamMessage = hasQuotaAttempt ? quotaMessage : (parsedError.message || errText.slice(0, 1000));\n",
            "                   const accessDeniedMessage = hasQuotaAttempt\n",
            "                       ? `Quota exhausted: ${upstreamMessage || \"Upstream quota/rate limit reached.\"}`\n",
            "                       : `Access denied: ${parsedError.reason}${upstreamMessage ? ` - ${upstreamMessage}` : \"\"}`;\n",
            "                   const responseAttempts = hasQuotaAttempt ? attemptLogs.filter(attempt => attempt.status === 429 || attempt.reason === \"quota_exhausted\") : attemptLogs;",
        ),
    );
    server = replace_once(
        &server,
        concat!(
            "                           google_status: status,\n",
            "                           google_reason: parsedError.reason,\n",
            "                           google_message: parsedError.message,\n",
            "                           attempts: attemptLogs,\n",
            "                           google_body: errText.slice(0, 4000)",
        ),
        concat!(
            "                           google_status: hasQuotaAttempt ? 429 : status,\n",
            "                           google_reason: hasQuotaAttempt ? \"quota_exhausted\" : parsedError.reason,\n",
            "                           google_message: upstreamMessage,\n",
            "                           attempts: responseAttempts,\n",
            "                           google_body: hasQuotaAttempt ? (quotaAttempt?.body || errText).slice(0, 4000) : errText.slice(0, 4000)",
        ),
    );
    server = replace_once(
        &server,
        concat!(
            "                   }), { \n",
            "                       status, \n",
            "                       headers: { \"Content-Type\": \"application/json\", \"Access-Control-Allow-Origin\": \"*\", \"X-Antigravity-Attempts\": attempts.toString() } \n",
            "                   });",
        ),
        concat!(
            "                   }), { \n",
            "                       status: accessDeniedStatus, \n",
            "                       headers: { \"Content-Type\": \"application/json\", \"Access-Control-Allow-Origin\": \"*\", \"X-Antigravity-Attempts\": attempts.toString() } \n",
            "                   });",
        ),
    );
    if !server.contains("google_message: parsedError.message,\n                           attempts: attemptLogs,") {
        server = replace_once(
            &server,
            "                           google_message: parsedError.message,\n                           google_body: errText.slice(0, 4000)",
            "                           google_message: parsedError.message,\n                           attempts: attemptLogs,\n                           google_body: errText.slice(0, 4000)",
        );
    }
    server
}

pub fn verbose_access_denied_ok(errors: &str, server: &str) -> bool {
    errors.contains("combinedErrorText")
        && errors.contains("detailText")
        && errors.contains("status, message")
        && server.contains("message?: string, body?: string")
        && server.contains("body: errText.slice(0, 2000)")
        && server.contains("hasQuotaAttempt")
        && server.contains("Quota exhausted:")
        && server.contains("accessDeniedMessage")
        && server.contains("attempts: responseAttempts")
        && server.contains("status: accessDeniedStatus")
        && server.contains("google_body")
        && server.contains("insufficient_quota")
}

const NO_PROXY_TIMEOUT_MARKER: &str = "Glossarion: no proxy-side request timeout";

/// `_patch_runtime_no_request_timeout`: drop the proxy's own upstream timer
/// (`config.models.timeouts`); Glossarion's timeout settings end a slow request by closing the
/// connection, which now aborts the upstream request.
pub fn no_request_timeout_source(server: &str) -> (String, bool) {
    let timer = Regex::new(concat!(
        r"(?P<indent>[ \t]*)const timeoutKey = Object\.keys\(config\.models\.timeouts[^\n]*\n",
        r"[ \t]*const timeoutMs = [^\n]*\n",
        r"[ \t]*const controller = new AbortController\(\);\n",
        r"[ \t]*const timeoutId = setTimeout\(\(\) => controller\.abort\(\), timeoutMs\);\n",
    ))
    .unwrap();
    let catch = Regex::new(concat!(
        r"(?P<indent>[ \t]*)if \(e\.name === 'AbortError'\) \{\n",
        r"[ \t]*console\.error\(`\[Timeout\] Request timed out for \$\{account\.email\} after \$\{timeoutMs\}ms`\);\n",
    ))
    .unwrap();
    let mut server = server.to_string();
    if !server.contains(NO_PROXY_TIMEOUT_MARKER) {
        server = timer
            .replacen(&server, 1, |caps: &regex::Captures| {
                let indent = &caps["indent"];
                format!(
                    "{indent}// {NO_PROXY_TIMEOUT_MARKER} (models.timeouts is ignored). Glossarion's\n\
                     {indent}// own timeout settings end a slow request by closing the connection, which aborts it here.\n\
                     {indent}const controller = new AbortController();\n\
                     {indent}req.signal?.addEventListener(\"abort\", () => controller.abort(), {{ once: true }});\n\
                     {indent}if (req.signal?.aborted) controller.abort();\n\
                     {indent}const timeoutId: ReturnType<typeof setTimeout> | undefined = undefined;\n"
                )
            })
            .to_string();
    }
    if !server.contains("[Cancel] Client closed the request") {
        server = catch
            .replacen(&server, 1, |caps: &regex::Captures| {
                let indent = &caps["indent"];
                format!(
                    "{indent}if (req.signal?.aborted) {{\n\
                     {indent}    console.log(`[Cancel] Client closed the request for ${{account.email}}; not retrying.`);\n\
                     {indent}    return new Response(null, {{ status: 499 }});\n\
                     {indent}}}\n\
                     {indent}if (e.name === 'AbortError') {{\n\
                     {indent}    console.error(`[Abort] Upstream request aborted for ${{account.email}}`);\n"
                )
            })
            .to_string();
    }
    let ok = server.contains(NO_PROXY_TIMEOUT_MARKER)
        && server.contains("[Cancel] Client closed the request")
        && !server.contains("controller.abort(), timeoutMs")
        && !server.contains("config.models.timeouts")
        && !server.contains("${timeoutMs}");
    (server, ok)
}

const REFRESH_EXPIRED_MARKER: &str = "Glossarion: Google refused the refresh token";
const LOGIN_EXPIRED_RESPONSE_MARKER: &str = "type: \"auth_expired\"";

/// `_patch_runtime_login_expired`: a refresh Google rejects is kept on the account as
/// `authError`, a rejected access token is refreshed once, and a request no signed-in account can
/// serve answers 401 `auth_expired`. Best effort (Glossarion also reads these from error text).
pub fn login_expired_source(manager: &str, server: &str) -> (String, String, bool) {
    let mut manager = manager.to_string();
    if !manager.contains(REFRESH_EXPIRED_MARKER) {
        manager = replace_once(
            &manager,
            concat!(
                "      await saveAccounts(accounts);\n",
                "    } catch (e) {\n",
                "      account.healthScore = Math.max(0, account.healthScore - 20);\n",
            ),
            &format!(
                concat!(
                    "      delete (account as any).authError;\n",
                    "      await saveAccounts(accounts);\n",
                    "    }} catch (e) {{\n",
                    "      // {} (expired or revoked), so only a new sign-in helps.\n",
                    "      const authMessage = String((e as any)?.message || e || \"\");\n",
                    "      if (/invalid_grant|expired or revoked/i.test(authMessage)) {{\n",
                    "        console.log(`[Auth] Google sign-in expired or was revoked for ${{account.email}}: sign in again.`);\n",
                    "        (account as any).authError = {{ reason: \"invalid_grant\", message: authMessage.slice(0, 500), detectedAt: Date.now() }};\n",
                    "      }}\n",
                    "      account.healthScore = Math.max(0, account.healthScore - 20);\n",
                ),
                REFRESH_EXPIRED_MARKER
            ),
        );
    }
    if !manager.contains("delete (existing as any).authError") {
        manager = replace_once(
            &manager,
            "  if (existing) Object.assign(existing, account);\n",
            "  if (existing) { delete (existing as any).authError; Object.assign(existing, account); }\n",
        );
    }
    let mut server = server.to_string();
    if !server.contains("const authRetriedEmails") {
        server = replace_once(
            &server,
            "       const triedEmails: string[] = [];\n",
            "       const triedEmails: string[] = [];\n       const authRetriedEmails: string[] = [];\n",
        );
    }
    if !server.contains("authRetriedEmails.push") {
        server = replace_once(
            &server,
            "               aggressive = false;\n",
            concat!(
                "               aggressive = false;\n",
                "\n",
                "               if (status === 401 && !authRetriedEmails.includes(account.email)) {\n",
                "                  // Glossarion: Google rejected the access token before its expiry; refresh it once.\n",
                "                  console.log(`[Auth] Google rejected the access token of ${account.email}, refreshing it...`);\n",
                "                  authRetriedEmails.push(account.email);\n",
                "                  account.accessToken = undefined;\n",
                "                  account.expiresAt = 0;\n",
                "                  attempts--;\n",
                "                  continue;\n",
                "               }\n",
            ),
        );
    }
    if !server.contains(LOGIN_EXPIRED_RESPONSE_MARKER) {
        server = replace_once(
            &server,
            "      const resetTime = getEarliestReset(useCliPool ? \"cli\" : \"sandbox\");\n",
            concat!(
                "      // Glossarion: no signed-in account could serve this request because Google ended its sign-in.\n",
                "      const routedAccounts = getAccounts().filter(a => !forcedAccountEmail || a.email.toLowerCase() === forcedAccountEmail);\n",
                "      const expiredAccounts = routedAccounts.filter(a => (a as any).authError);\n",
                "      if (expiredAccounts.length > 0 && expiredAccounts.length === routedAccounts.length) {\n",
                "          const expiredEmails = expiredAccounts.map(a => a.email);\n",
                "          return new Response(JSON.stringify({\n",
                "            error: {\n",
                "                message: `Google sign-in expired or was revoked for ${expiredEmails.join(\", \")}. Sign in again.`,\n",
                "                type: \"auth_expired\",\n",
                "                code: \"auth_expired\",\n",
                "                accounts: expiredEmails,\n",
                "                google_message: (expiredAccounts[0] as any).authError?.message || \"\",\n",
                "                attempts: attemptLogs\n",
                "            }\n",
                "          }), {\n",
                "            status: 401,\n",
                "            headers: { \"Content-Type\": \"application/json\", \"Access-Control-Allow-Origin\": \"*\", \"X-Antigravity-Attempts\": attempts.toString() }\n",
                "          });\n",
                "      }\n",
                "      const resetTime = getEarliestReset(useCliPool ? \"cli\" : \"sandbox\");\n",
            ),
        );
    }
    let ok = manager.contains(REFRESH_EXPIRED_MARKER)
        && manager.contains("delete (existing as any).authError")
        && server.contains("authRetriedEmails.push")
        && server.contains(LOGIN_EXPIRED_RESPONSE_MARKER);
    (manager, server, ok)
}

// ---------------------------------------------------------------------------
// The runtime as a whole
// ---------------------------------------------------------------------------

/// `_runtime_has_fork_features`: the fork's native model routing is in `transform.ts`.
pub fn runtime_has_fork_features(runtime: &Path) -> bool {
    let Some(content) = read(&transform_ts(runtime)) else {
        return false;
    };
    [
        "GEMINI_37_FLASH_ALIASES",
        "GEMINI_37_FLASH_WIRE_MODEL",
        "gemini-3.7-flash-high",
        "GEMINI_31_PRO_HIGH_WIRE_MODEL",
        "GEMINI_35_FLASH_ALIASES",
        "gemini35FlashWireModel",
    ]
    .iter()
    .all(|m| content.contains(m))
}

fn write_if_changed(path: &Path, before: &str, after: &str) -> Result<()> {
    if before != after {
        std::fs::write(path, after)?;
    }
    Ok(())
}

/// Apply every `_patch_runtime_*` after the package/client-version step, in Python's order.
/// `Err` names the patch that could not be applied (Python raises the same messages for a
/// fresh download). The login-expired patch is best effort: `Ok(false)` when it did not take.
pub fn apply_behaviour_patches(runtime: &Path) -> Result<bool> {
    let transform_path = transform_ts(runtime);
    let server_path = server_ts(runtime);
    let manager_path = manager_ts(runtime);
    let errors_path = errors_ts(runtime);

    let transform = read(&transform_path).ok_or_else(|| anyhow!("the proxy has no src/utils/transform.ts"))?;
    let (patched, ok) = finish_reason_mapping_source(&transform);
    write_if_changed(&transform_path, &transform, &patched)?;
    if !ok {
        return Err(anyhow!("Downloaded proxy archive could not be patched for finish reason mapping"));
    }
    let (patched2, ok) = prompt_block_finish_reason_source(&patched);
    write_if_changed(&transform_path, &patched, &patched2)?;
    if !ok {
        return Err(anyhow!("Downloaded proxy archive could not be patched for prompt block finish reasons"));
    }

    let server = read(&server_path).ok_or_else(|| anyhow!("Downloaded proxy archive could not be patched for account reset"))?;
    let manager = read(&manager_path).ok_or_else(|| anyhow!("Downloaded proxy archive could not be patched for account reset"))?;
    let (s1, ok_s) = account_reset_source(&server, true);
    let (m1, ok_m) = account_reset_source(&manager, false);
    write_if_changed(&server_path, &server, &s1)?;
    write_if_changed(&manager_path, &manager, &m1)?;
    if !(ok_s && ok_m) {
        return Err(anyhow!("Downloaded proxy archive could not be patched for account reset"));
    }

    let Some((m2, s2, ok)) = forced_account_source(&m1, &s1) else {
        return Err(anyhow!("Downloaded proxy archive could not be patched for forced account routing"));
    };
    write_if_changed(&manager_path, &m1, &m2)?;
    write_if_changed(&server_path, &s1, &s2)?;
    if !ok {
        return Err(anyhow!("Downloaded proxy archive could not be patched for forced account routing"));
    }

    let (s3, ok) = selected_account_header_source(&s2);
    write_if_changed(&server_path, &s2, &s3)?;
    if !ok {
        return Err(anyhow!("Downloaded proxy archive could not expose selected account headers"));
    }

    let (s4, m3, ok) = auto_rotation_source(&s3, &m2);
    write_if_changed(&server_path, &s3, &s4)?;
    write_if_changed(&manager_path, &m2, &m3)?;
    if !ok {
        return Err(anyhow!("Downloaded proxy archive could not enable automatic account rotation"));
    }

    let errors = read(&errors_path).ok_or_else(|| anyhow!("Downloaded proxy archive could not be patched for verbose access-denied errors"))?;
    let e1 = verbose_errors_source(&errors);
    let s5 = verbose_server_source(&s4);
    write_if_changed(&errors_path, &errors, &e1)?;
    write_if_changed(&server_path, &s4, &s5)?;
    if !verbose_access_denied_ok(&e1, &s5) {
        return Err(anyhow!("Downloaded proxy archive could not be patched for verbose access-denied errors"));
    }

    let (s6, ok) = no_request_timeout_source(&s5);
    write_if_changed(&server_path, &s5, &s6)?;
    if !ok {
        return Err(anyhow!("Downloaded proxy archive could not be patched to drop its own request timeout"));
    }

    let (m4, s7, ok) = login_expired_source(&m3, &s6);
    write_if_changed(&manager_path, &m3, &m4)?;
    write_if_changed(&server_path, &s6, &s7)?;
    Ok(ok)
}

/// `.glossarion-runtime.json` as `_write_runtime_metadata` writes it.
pub fn runtime_metadata(tag: &str, version: &str, client_version: &str, source: &str) -> Value {
    json!({
        "tag": tag,
        "version": version,
        "client_version": client_version,
        "patch_version": RUNTIME_PATCH_VERSION,
        "source": source,
        "updated_at": chrono::Utc::now().timestamp(),
    })
}

pub fn metadata_path(runtime: &Path) -> PathBuf {
    runtime.join(".glossarion-runtime.json")
}

pub fn read_metadata(runtime: &Path) -> Option<Value> {
    serde_json::from_str(&read(&metadata_path(runtime))?).ok()
}

pub fn write_metadata(runtime: &Path, metadata: &Value) -> Result<()> {
    let mut text = serde_json::to_string_pretty(metadata)?;
    text.push('\n');
    std::fs::write(metadata_path(runtime), text)?;
    Ok(())
}

/// Whether a cached runtime needs `_patch_cached_runtime`: its patch version or client version
/// differs from this build's.
pub fn cached_runtime_needs_patch(runtime: &Path, client_version: &str) -> bool {
    match read_metadata(runtime) {
        Some(meta) => {
            meta.get("patch_version").and_then(Value::as_str) != Some(RUNTIME_PATCH_VERSION)
                || meta.get("client_version").and_then(Value::as_str) != Some(client_version)
        }
        None => true,
    }
}

/// `_patch_cached_runtime`: patch a runtime downloaded earlier in place. `Ok(false)` when it is
/// not the fork or a patch did not take (Python then keeps using it unpatched).
pub fn patch_cached_runtime(runtime: &Path, default_version: &str, client_version: &str) -> Result<bool> {
    if !runtime_has_fork_features(runtime) {
        return Ok(false);
    }
    let mut metadata = read_metadata(runtime).unwrap_or_else(|| json!({}));
    let version = metadata
        .get("version")
        .and_then(Value::as_str)
        .filter(|v| !v.is_empty())
        .unwrap_or(default_version)
        .to_string();
    patch_package_json(runtime, &version)?;
    if !patch_client_version(runtime, client_version)? {
        return Ok(false);
    }
    match apply_behaviour_patches(runtime) {
        Ok(login_expired) => {
            if !login_expired {
                tracing::debug!("Antigravity: proxy runtime not patched to report expired Google sign-ins");
            }
        }
        Err(error) => {
            tracing::debug!("Could not patch cached Antigravity proxy runtime: {error}");
            return Ok(false);
        }
    }
    if let Some(map) = metadata.as_object_mut() {
        map.insert("version".into(), json!(version));
        map.insert("client_version".into(), json!(client_version));
        map.insert("patch_version".into(), json!(RUNTIME_PATCH_VERSION));
        map.insert("updated_at".into(), json!(chrono::Utc::now().timestamp()));
    }
    write_metadata(runtime, &metadata)?;
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    const OLD_TRANSFORM: &str = concat!(
        "export function toOpenAIChunk(data: any, googleData: any, requestId: string, model: string) {\n",
        "  const requestIdActual = requestId || \"chatcmpl-\" + Math.random().toString(36).substring(7);\n",
        "  if (!data.candidates || data.candidates.length === 0) {\n",
        "    return null;\n",
        "  }\n",
        "  const candidate = data.candidates[0];\n",
        "  const finishReason = candidate.finishReason;\n",
        "  if (parts.length === 0 && !finishReason && !usage) return null;\n",
        "  let openaiFinishReason: string | null = null;\n",
        "  if (finishReason) {\n",
        "    if (toolCalls.length > 0 || hasPriorToolCalls) {\n",
        "      openaiFinishReason = \"tool_calls\";\n",
        "    } else if (finishReason === \"STOP\") {\n",
        "      openaiFinishReason = \"stop\";\n",
        "    } else if (finishReason === \"MAX_TOKENS\") {\n",
        "      openaiFinishReason = \"length\";\n",
        "    } else if (finishReason === \"SAFETY\") {\n",
        "      openaiFinishReason = \"content_filter\";\n",
        "    } else if (finishReason === \"MALFORMED_FUNCTION_CALL\") {\n",
        "      openaiFinishReason = \"tool_calls\";\n",
        "    } else {\n",
        "      openaiFinishReason = \"stop\";\n",
        "    }\n",
        "  }\n",
        "  return {\n",
        "    usage: usage,\n",
        "    _signature: extractedSignature,\n",
        "  };\n",
        "}\n",
    );

    #[test]
    fn finish_reasons_and_prompt_blocks_are_patched_once() {
        let (once, ok) = finish_reason_mapping_source(OLD_TRANSFORM);
        assert!(ok);
        assert!(once.contains(FINISH_REASON_SOURCE));
        assert!(once.contains("openaiFinishReason = \"length\";"));
        let (twice, ok) = finish_reason_mapping_source(&once);
        assert!(ok);
        assert_eq!(once, twice);

        let (blocked, ok) = prompt_block_finish_reason_source(&once);
        assert!(ok, "{blocked}");
        assert!(blocked.contains("provider_block_reason: promptBlockReasonText"));
        assert!(blocked.contains(NEW_EMPTY_GUARD));
        assert!(blocked.contains("if (hasPromptBlock || hasBlockedCandidateSafetyRating) {\n    openaiFinishReason = \"content_filter\";\n  } else if (finishReason !== undefined && finishReason !== null) {"));
        // The safety-rating lines follow the (patched) finishReason line.
        let at = blocked.find(FINISH_REASON_SOURCE).unwrap();
        assert!(blocked[at..].contains("const candidateSafetyRatings"));
        let (again, ok) = prompt_block_finish_reason_source(&blocked);
        assert!(ok);
        assert_eq!(blocked, again);
    }

    #[test]
    fn nested_mapping_keeps_the_prompt_block_branch() {
        let nested = OLD_TRANSFORM.replace(
            "  let openaiFinishReason: string | null = null;\n  if (finishReason) {\n",
            "  let openaiFinishReason: string | null = null;\n  if (hasPromptBlock) {\n    openaiFinishReason = \"content_filter\";\n  } else if (finishReason) {\n",
        );
        let (patched, ok) = finish_reason_mapping_source(&nested);
        assert!(ok);
        assert!(patched.contains("  if (hasPromptBlock) {\n    openaiFinishReason = \"content_filter\";\n  } else if (finishReason !== undefined && finishReason !== null) {"));
    }

    const SERVER: &str = concat!(
        "import { getAccounts, removeAccount } from \"./auth/manager\";\n",
        "      const clientId = req.headers.get(\"x-client-id\") || url.searchParams.get(\"client_id\") || \"unknown\";\n",
        "      const userIdent = openaiBody.user || clientId;\n",
        "       const triedEmails: string[] = [];\n",
        "       const attemptLogs: Array<{ email: string, status: number, reason: string }> = [];\n",
        "         while (attempts < MAX_ATTEMPTS) {\n",
        "            let account = await getBestAccount(useCliPool ? \"cli\" : \"sandbox\", openaiBody.model, clientId, triedEmails, true);\n",
        "            const rescue = await getBestAccount(useCliPool ? \"cli\" : \"sandbox\", openaiBody.model, clientId, triedEmails, true);\n",
        "            if (!account && !isSandboxOnlyModel && !isCliOnlyModel) {\n",
        "            }\n",
        "            if (!account) {\n",
        "                account = await getBestAccount(useCliPool ? \"cli\" : \"sandbox\", openaiBody.model, clientId, triedEmails, false);\n",
        "            }\n",
        "            const timeoutKey = Object.keys(config.models.timeouts).find(k => model.includes(k));\n",
        "            const timeoutMs = config.models.timeouts[timeoutKey] || 30000;\n",
        "            const controller = new AbortController();\n",
        "            const timeoutId = setTimeout(() => controller.abort(), timeoutMs);\n",
        "            try {\n",
        "            } catch (e) {\n",
        "              if (e.name === 'AbortError') {\n",
        "                  console.error(`[Timeout] Request timed out for ${account.email} after ${timeoutMs}ms`);\n",
        "              }\n",
        "            }\n",
        "               aggressive = false;\n",
        "               attemptLogs.push({ email: account.email, status, reason: parsedError.reason });\n",
        "            acc.modelScores = {};\n            acc.history = [];\n",
        "                headers: {\n",
        "                    \"X-Antigravity-Attempts\": attempts.toString()\n",
        "                }\n",
        "                   headers: {\n",
        "                       \"X-Antigravity-Attempts\": attempts.toString()\n",
        "                   }\n",
        "                   await updateAccountUsage(account.email, false, openaiBody.model, useCliPool ? \"cli\" : \"sandbox\", clientId, status);\n",
        "                   return new Response(JSON.stringify({ \n",
        "                       error: { message: \"Access denied: \" + parsedError.reason, type: \"access_denied\", code: status.toString() } \n",
        "                   }), { \n",
        "                       status, \n",
        "                       headers: { \"Content-Type\": \"application/json\", \"Access-Control-Allow-Origin\": \"*\", \"X-Antigravity-Attempts\": attempts.toString() } \n",
        "                   });\n",
        "      const resetTime = getEarliestReset(useCliPool ? \"cli\" : \"sandbox\");\n",
    );

    const MANAGER: &str = concat!(
        "const clientStickyMap = new Map<string, string>();\n",
        "export function getAccounts() { return accounts; }\n",
        "export async function getBestAccount(pool?: 'cli' | 'sandbox', model?: string, clientId?: string, excludeEmails: string[] = [], skipRescue: boolean = false): Promise<AntigravityAccount | null> {\n",
        "    if (candidates.length === 0) return null;\n",
        "    \n",
        "    if (clientId && excludeEmails.length === 0) {\n",
        "    }\n",
        "}\n",
        "        account.modelScores = {};\n        account.history = [];\n",
        "      await saveAccounts(accounts);\n",
        "    } catch (e) {\n",
        "      account.healthScore = Math.max(0, account.healthScore - 20);\n",
        "    }\n",
        "  if (existing) Object.assign(existing, account);\n",
    );

    const ERRORS: &str = concat!(
        "      if (err.status === \"RESOURCE_EXHAUSTED\" || err.message?.includes(\"quota\")) {\n",
        "        isQuotaExhausted = true;\n",
        "        reason = \"quota_exhausted\";\n",
        "        status = 429;\n",
        "      }\n",
        "          if (detail.reason === \"RATE_LIMIT_EXCEEDED\") {\n",
        "            isQuotaExhausted = true;\n",
        "            reason = \"quota_exhausted\";\n",
        "            status = 429;\n",
        "          }\n",
        "  return { reason, validationUrl, isQuotaExhausted, isChallengeRequired, isModelUnsupported, status };\n",
    );

    #[test]
    fn a_whole_runtime_is_patched_and_stays_patched() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        std::fs::create_dir_all(root.join("src").join("utils")).unwrap();
        std::fs::create_dir_all(root.join("src").join("auth")).unwrap();
        std::fs::write(transform_ts(root), OLD_TRANSFORM).unwrap();
        std::fs::write(server_ts(root), SERVER).unwrap();
        std::fs::write(manager_ts(root), MANAGER).unwrap();
        std::fs::write(errors_ts(root), ERRORS).unwrap();
        assert!(apply_behaviour_patches(root).unwrap());
        let server = std::fs::read_to_string(server_ts(root)).unwrap();
        let manager = std::fs::read_to_string(manager_ts(root)).unwrap();
        assert!(server.contains("? await getAccountByEmail(forcedAccountEmail)"));
        assert!(server.contains("while (attempts < (forcedAccountEmail ? 1 : MAX_ATTEMPTS)) {"));
        assert!(server.contains("const forceRoundRobin = requestedRotation === \"round-robin\";"));
        assert_eq!(server.matches("\"X-Antigravity-Account\": account.email").count(), 2);
        assert!(server.contains(NO_PROXY_TIMEOUT_MARKER));
        assert!(!server.contains("config.models.timeouts"));
        assert!(server.contains("type: \"auth_expired\""));
        assert!(manager.contains("export function selectRoundRobinCandidate"));
        assert!(manager.contains(REFRESH_EXPIRED_MARKER));
        let errors = std::fs::read_to_string(errors_ts(root)).unwrap();
        assert!(errors.contains("status, message };"));
        // Byte for byte what antigravity_proxy.py's _patch_runtime_* produce on the same files
        // (golden files written by running the Python patches on these fixtures).
        let golden = |text: &str| text.replace("\r\n", "\n");
        assert_eq!(server, golden(include_str!("testdata/antigravity/server.ts.golden")));
        assert_eq!(manager, golden(include_str!("testdata/antigravity/manager.ts.golden")));
        assert_eq!(errors, golden(include_str!("testdata/antigravity/errors.ts.golden")));
        assert_eq!(
            std::fs::read_to_string(transform_ts(root)).unwrap(),
            golden(include_str!("testdata/antigravity/transform.ts.golden"))
        );
        // A second pass changes nothing.
        assert!(apply_behaviour_patches(root).unwrap());
        assert_eq!(std::fs::read_to_string(server_ts(root)).unwrap(), server);
        assert_eq!(std::fs::read_to_string(manager_ts(root)).unwrap(), manager);
    }

    #[test]
    fn cached_runtimes_are_repatched_when_the_patch_version_changes() {
        let dir = tempfile::tempdir().unwrap();
        assert!(cached_runtime_needs_patch(dir.path(), "2.23.1"));
        write_metadata(dir.path(), &runtime_metadata("main-abc", "0.7.7", "2.23.1", "url")).unwrap();
        assert!(!cached_runtime_needs_patch(dir.path(), "2.23.1"));
        assert!(cached_runtime_needs_patch(dir.path(), "2.30.0"));
        // Not the fork: never relabelled.
        assert!(!patch_cached_runtime(dir.path(), "0.7.7", "2.23.1").unwrap());
    }

    #[test]
    fn package_json_gets_the_proxy_name_and_version() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("package.json"), "{\"name\": \"x\", \"scripts\": {}}").unwrap();
        patch_package_json(dir.path(), "0.7.7").unwrap();
        let data: Value = serde_json::from_str(&std::fs::read_to_string(dir.path().join("package.json")).unwrap()).unwrap();
        assert_eq!(data["name"], PROXY_PACKAGE_NAME);
        assert_eq!(data["version"], "0.7.7");
        assert!(data.get("scripts").is_some());
    }

    #[test]
    fn client_version_is_never_downgraded() {
        let dir = tempfile::tempdir().unwrap();
        let utils = dir.path().join("src").join("utils");
        std::fs::create_dir_all(&utils).unwrap();
        let file = utils.join("headers.ts");
        std::fs::write(&file, "const ANTIGRAVITY_VERSION = \"2.30.0\";\n").unwrap();
        assert!(patch_client_version(dir.path(), "2.23.1").unwrap());
        assert!(std::fs::read_to_string(&file).unwrap().contains("2.30.0"));
        std::fs::write(&file, "const ANTIGRAVITY_VERSION = \"2.1.0\";\n").unwrap();
        assert!(patch_client_version(dir.path(), "2.23.1").unwrap());
        assert!(std::fs::read_to_string(&file).unwrap().contains("\"2.23.1\""));
    }
}
