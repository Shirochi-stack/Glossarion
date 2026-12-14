//! Build step: gzip `src/taxonomy.json` into OUT_DIR (taxonomy.rs embeds the compressed bytes).

use std::io::Write;

fn main() {
    println!("cargo:rerun-if-changed=src/taxonomy.json");
    let json = std::fs::read("src/taxonomy.json").expect("read src/taxonomy.json");
    let mut gz = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::best());
    gz.write_all(&json).expect("compress the taxonomy");
    let out = std::path::PathBuf::from(std::env::var_os("OUT_DIR").expect("OUT_DIR")).join("taxonomy.json.gz");
    std::fs::write(out, gz.finish().expect("finish the taxonomy gzip")).expect("write taxonomy.json.gz");
}