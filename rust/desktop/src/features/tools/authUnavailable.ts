/** Sign-in routes the Rust app registers but cannot serve, with the reason shown on their disabled
 * buttons. Mirrors `adapter_autharena::UNSUPPORTED_MESSAGE` in the engine. */
export const AUTHARENA_UNAVAILABLE =
  "AuthArena (arena.ai) is not available in the Rust app: it runs LMArenaBridge (a Python server) inside Glossarion's Python worker, with a Qt WebEngine browser that holds the arena.ai login and mints its reCAPTCHA tokens. The Rust app ships neither. Use the Python app for this route.";

export function authUnavailableReason(adapter: string): string | undefined {
  return adapter === "autharena" ? AUTHARENA_UNAVAILABLE : undefined;
}