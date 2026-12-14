//! Glossarion Rust (experimental): the features that have no other home in the engine.
//!
//! - [`share`] and [`send`]: "Share file via link" uploads (Litterbox, Gofile, pixeldrain, Send, transfer.it).
//! - [`drive`]: Google Drive sign-in and library sync.
//! - [`tts`]: text-to-speech for the EPUB reader's read-aloud.
//! - [`discord`]: the Discord bot.
//!
//! The crate holds no settings and no state: `glossarion-server` reads and stores them.

pub mod discord;
pub mod drive;
pub mod send;
pub mod share;
pub mod tts;

use std::time::Duration;

/// The HTTP client the extras use: rustls, a generic user agent and a long timeout for uploads.
pub fn http_client() -> reqwest::Client {
    reqwest::Client::builder()
        .user_agent("Glossarion-Rust")
        .connect_timeout(Duration::from_secs(20))
        .timeout(Duration::from_secs(60 * 30))
        .build()
        .unwrap_or_default()
}
