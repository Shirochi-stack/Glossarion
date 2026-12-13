use anyhow::Result;
use std::net::SocketAddr;
use std::path::PathBuf;
use tracing_subscriber::EnvFilter;

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();

    let mut host = String::from("127.0.0.1");
    let mut port: Option<u16> = None;
    let mut bind_override = std::env::var("GLOSSARION_BIND").ok();
    let mut data_dir = std::env::var("GLOSSARION_DATA_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from(".glossarion"));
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
                data_dir = PathBuf::from(&args[i + 1]);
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
