// A stand-in for the installed Glossarion exe: understands --package-install like runtime_packages.main
// (progress lines on stderr with GLOSSARION_PACKAGE_PROGRESS=1, the result in --package-out).
use std::io::Write;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let exe_dir = std::env::current_exe().unwrap().parent().unwrap().to_path_buf();
    let _ = std::fs::write(exe_dir.join("fake_args.txt"), args.join("\n"));
    let value_of = |flag: &str| args.iter().position(|a| a == flag).and_then(|i| args.get(i + 1)).cloned();
    if let Some(start) = args.iter().position(|a| a == "--package-install") {
        let ids: Vec<&String> = args[start + 1..].iter().take_while(|a| !a.starts_with("--")).collect();
        let out = value_of("--package-out");
        if ids.iter().any(|i| i.as_str() == "huggingface") {
            if let Some(o) = out {
                std::fs::write(o, "{\"error\": \"Manga translation could not be installed.\"}").unwrap();
            }
            std::process::exit(1);
        }
        if std::env::var("FAKE_SLOW").is_ok() {
            std::thread::sleep(std::time::Duration::from_secs(30));
        }
        let manifest = value_of("--package-manifest").unwrap_or_default();
        let manifest_ok = std::fs::read_to_string(&manifest).map(|t| t.contains("schema_version")).unwrap_or(false);
        if std::env::var("GLOSSARION_PACKAGE_PROGRESS").is_ok() {
            let mut err = std::io::stderr();
            for (i, id) in ids.iter().enumerate() {
                for done in [0u64, 500, 1000] {
                    let _ = writeln!(err, "GLOSSARION_PROGRESS {{\"package_id\":\"{id}\",\"phase\":\"download\",\"filename\":\"{id}-1.0-py3-none-any.whl\",\"done_bytes\":{done},\"total_bytes\":1000,\"file_done\":{done},\"file_total\":1000,\"bytes_per_sec\":250.0,\"index\":{},\"count\":{}}}", i + 1, ids.len());
                }
                let _ = writeln!(err, "GLOSSARION_PROGRESS {{\"package_id\":\"{id}\",\"phase\":\"done\"}}");
            }
            let _ = writeln!(err, "some other line");
        }
        if let Some(o) = out {
            let list: Vec<String> = ids.iter().map(|i| format!("\"{i}\"")).collect();
            std::fs::write(o, format!("{{\"installed\": [{}], \"restart_required\": false, \"manifest_ok\": {manifest_ok}}}", list.join(","))).unwrap();
        }
        return;
    }
    if let Some(start) = args.iter().position(|a| a == "--package-remove") {
        let ids: Vec<&String> = args[start + 1..].iter().take_while(|a| !a.starts_with("--")).collect();
        if let Some(o) = value_of("--package-out") {
            let list: Vec<String> = ids.iter().map(|i| format!("\"{i}\"")).collect();
            std::fs::write(o, format!("{{\"removed\": [{}]}}", list.join(","))).unwrap();
        }
        return;
    }
    // started as the app: just exit
}
