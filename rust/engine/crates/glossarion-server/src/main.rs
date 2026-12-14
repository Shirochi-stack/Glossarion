use anyhow::Result;
use std::net::SocketAddr;
use std::path::PathBuf;
use tracing_subscriber::EnvFilter;

#[tokio::main]
async fn main() -> Result<()> {
    // PDF imports run in a worker process (this binary started again; it exits here in a worker).
    glossarion_server::run_pdf_worker_if_requested();
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();

    let mut host = String::from("127.0.0.1");
    let mut port: Option<u16> = None;
    let mut bind_override = std::env::var("GLOSSARION_BIND").ok();
    let mut data_dir: Option<PathBuf> = std::env::var("GLOSSARION_DATA_DIR")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from);
    let mut token = std::env::var("GLOSSARION_TOKEN").unwrap_or_default();

    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--bind" if i + 1 < args.len() => {
                bind_override = Some(args[i + 1].clone());
                i += 2;
            }
            "--host" if i + 1 < args.len() => {
                host = args[i + 1].clone();
                i += 2;
            }
            "--port" if i + 1 < args.len() => {
                port = args[i + 1].parse().ok();
                i += 2;
            }
            "--token" if i + 1 < args.len() => {
                token = args[i + 1].clone();
                i += 2;
            }
            "--data-dir" if i + 1 < args.len() => {
                data_dir = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            _ => i += 1,
        }
    }

    let bind: SocketAddr = if let Some(b) = bind_override {
        b.parse()?
    } else {
        format!("{host}:{}", port.unwrap_or(8765)).parse()?
    };

    // No relative fallback and never Python Glossarion's ~/.glossarion: the platform data dir.
    let data_dir = match data_dir {
        Some(dir) => dir,
        None => glossarion_providers::paths::default_data_dir().ok_or_else(|| {
            anyhow::anyhow!("No data folder: pass --data-dir or set GLOSSARION_DATA_DIR")
        })?,
    };
    // An empty token would leave every route open: make a random one and print it.
    if token.trim().is_empty() {
        token = random_token();
        eprintln!("No --token / GLOSSARION_TOKEN given; generated session token: {token}");
    }
    tracing::info!("Data folder: {}", data_dir.display());

    let (addr, handle) = glossarion_server::start_server(&data_dir, bind, token.clone()).await?;
    println!(
        "{}",
        serde_json::json!({
            "event": "ready",
            "port": addr.port(),
            "token": token,
            "engine": "glossarion-rust",
        })
    );
    tracing::info!("Glossarion Rust engine listening on http://{addr}");
    handle.await??;
    Ok(())
}

/// 32 random bytes, hex encoded.
fn random_token() -> String {
    let bytes: [u8; 32] = rand::random();
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}