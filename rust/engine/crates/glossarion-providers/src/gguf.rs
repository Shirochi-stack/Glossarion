//! GGUF files: the vocabulary of a model (Glossarion's `ollamapull._gguf_tokens`, for the token ban)
//! and split GGUF files (`model-00001-of-00003.gguf` ...) merged into one, the way `src/gguf_shards.py`
//! (and llama.cpp's `llama-gguf-split`) does it.
//!
//! A shard is a complete GGUF file: the first carries every metadata key plus `split.no` /
//! `split.count` / `split.tensors.count`, the others only the `split.*` keys; each lists its own
//! tensors with offsets into its own data section. Merging keeps the first shard's metadata without
//! the `split.*` keys, lists every tensor in shard order with new offsets and copies the tensor data.

use anyhow::{anyhow, bail, Result};
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

pub const MAGIC: &[u8; 4] = b"GGUF";
pub const DEFAULT_ALIGNMENT: u64 = 32;
pub const SPLIT_KEYS: [&str; 3] = ["split.no", "split.count", "split.tensors.count"];
const STRING: u32 = 8;
const ARRAY: u32 = 9;
const COPY_CHUNK: usize = 8 * 1024 * 1024;

fn scalar_size(kind: u32) -> Option<u64> {
    match kind {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4 | 5 | 6 => Some(4),
        10 | 11 | 12 => Some(8),
        _ => None,
    }
}

/// A metadata value the merge needs (integers; everything else is kept as raw bytes only).
#[derive(Debug, Clone, PartialEq)]
pub enum KvValue {
    Int(i128),
    Other,
}

#[derive(Debug, Clone)]
pub struct Tensor {
    pub name: String,
    /// the tensor info without its offset: name, dims, type
    pub info: Vec<u8>,
    /// into its file's data section
    pub offset: u64,
    /// bytes up to the next tensor (or the end of the data), padding included
    pub size: u64,
}

#[derive(Debug, Clone)]
pub struct Layout {
    pub path: PathBuf,
    pub version: u32,
    /// (key, raw bytes of the whole entry, value)
    pub kvs: Vec<(String, Vec<u8>, KvValue)>,
    pub tensors: Vec<Tensor>,
    pub alignment: u64,
    pub data_start: u64,
}

impl Layout {
    pub fn int(&self, key: &str) -> Option<i128> {
        self.kvs.iter().find(|(k, _, _)| k == key).and_then(|(_, _, v)| match v {
            KvValue::Int(n) => Some(*n),
            KvValue::Other => None,
        })
    }
}

struct Reader<R: Read + Seek> {
    inner: R,
    name: String,
}

impl<R: Read + Seek> Reader<R> {
    fn take(&mut self, n: u64) -> Result<Vec<u8>> {
        let mut buf = vec![0u8; n as usize];
        self.inner
            .read_exact(&mut buf)
            .map_err(|_| anyhow!("{}: the GGUF file ends early", self.name))?;
        Ok(buf)
    }

    fn u32(&mut self) -> Result<u32> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn u64(&mut self) -> Result<u64> {
        let b = self.take(8)?;
        let mut a = [0u8; 8];
        a.copy_from_slice(&b);
        Ok(u64::from_le_bytes(a))
    }

    fn string(&mut self) -> Result<Vec<u8>> {
        let len = self.u64()?;
        if len > 1 << 30 {
            bail!("{}: a GGUF string is impossibly long", self.name);
        }
        self.take(len)
    }

    fn skip(&mut self, n: u64) -> Result<()> {
        self.inner.seek(SeekFrom::Current(n as i64))?;
        Ok(())
    }

    fn pos(&mut self) -> Result<u64> {
        Ok(self.inner.stream_position()?)
    }

    fn scalar(&mut self, kind: u32) -> Result<KvValue> {
        let size = scalar_size(kind).ok_or_else(|| anyhow!("{}: unknown GGUF value type {kind}", self.name))?;
        let b = self.take(size)?;
        Ok(match kind {
            0 => KvValue::Int(b[0] as i128),
            1 => KvValue::Int(b[0] as i8 as i128),
            2 => KvValue::Int(u16::from_le_bytes([b[0], b[1]]) as i128),
            3 => KvValue::Int(i16::from_le_bytes([b[0], b[1]]) as i128),
            4 => KvValue::Int(u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as i128),
            5 => KvValue::Int(i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as i128),
            10 | 11 => {
                let mut a = [0u8; 8];
                a.copy_from_slice(&b);
                if kind == 10 {
                    KvValue::Int(u64::from_le_bytes(a) as i128)
                } else {
                    KvValue::Int(i64::from_le_bytes(a) as i128)
                }
            }
            _ => KvValue::Other,
        })
    }

    /// Read (or skip) one value of `kind`.
    fn value(&mut self, kind: u32) -> Result<KvValue> {
        match kind {
            STRING => {
                self.string()?;
                Ok(KvValue::Other)
            }
            ARRAY => {
                let item = self.u32()?;
                let count = self.u64()?;
                if let Some(size) = scalar_size(item) {
                    self.skip(size * count)?;
                } else {
                    for _ in 0..count {
                        self.value(item)?;
                    }
                }
                Ok(KvValue::Other)
            }
            k => self.scalar(k),
        }
    }
}

fn pad(n: u64, alignment: u64) -> u64 {
    n.div_ceil(alignment) * alignment
}

fn file_name(path: &Path) -> String {
    path.file_name().and_then(|n| n.to_str()).unwrap_or("model").to_string()
}

/// The metadata and tensor list of a GGUF file (the tensor data is not read).
pub fn read_layout(path: &Path) -> Result<Layout> {
    let name = file_name(path);
    let file = File::open(path)?;
    let total = file.metadata()?.len();
    let mut r = Reader { inner: BufReader::new(file), name: name.clone() };
    if r.take(4)? != MAGIC {
        bail!("{name} is not a GGUF file");
    }
    let version = r.u32()?;
    if version < 2 {
        bail!("{name}: GGUF version {version} is too old");
    }
    let tensor_count = r.u64()?;
    let kv_count = r.u64()?;
    let mut kvs = Vec::new();
    for _ in 0..kv_count {
        let start = r.pos()?;
        let key = String::from_utf8_lossy(&r.string()?).into_owned();
        let kind = r.u32()?;
        let value = r.value(kind)?;
        let end = r.pos()?;
        r.inner.seek(SeekFrom::Start(start))?;
        let raw = r.take(end - start)?;
        kvs.push((key, raw, value));
    }
    let alignment = kvs
        .iter()
        .find(|(k, _, _)| k == "general.alignment")
        .and_then(|(_, _, v)| match v {
            KvValue::Int(n) if *n > 0 => Some(*n as u64),
            _ => None,
        })
        .unwrap_or(DEFAULT_ALIGNMENT);
    let mut tensors = Vec::new();
    for _ in 0..tensor_count {
        let start = r.pos()?;
        let tname = String::from_utf8_lossy(&r.string()?).into_owned();
        let dims = r.u32()?;
        r.skip(8 * dims as u64 + 4)?;
        let info_end = r.pos()?;
        let offset = r.u64()?;
        r.inner.seek(SeekFrom::Start(start))?;
        let info = r.take(info_end - start)?;
        r.skip(8)?;
        tensors.push(Tensor { name: tname, info, offset, size: 0 });
    }
    let data_start = pad(r.pos()?, alignment);
    let data_size = total.saturating_sub(data_start);
    let mut order: Vec<usize> = (0..tensors.len()).collect();
    order.sort_by_key(|&i| tensors[i].offset);
    for (pos, &i) in order.iter().enumerate() {
        let end = order.get(pos + 1).map(|&j| tensors[j].offset).unwrap_or(data_size);
        if end < tensors[i].offset {
            bail!("{name}: tensor {} lies past the end of the file", tensors[i].name);
        }
        tensors[i].size = end - tensors[i].offset;
    }
    Ok(Layout { path: path.to_path_buf(), version, kvs, tensors, alignment, data_start })
}

/// `tokenizer.ggml.tokens` of a GGUF file (read from the header; the tensors are not touched).
pub fn tokens(path: &Path) -> Result<Vec<String>> {
    let name = file_name(path);
    let mut r = Reader { inner: BufReader::new(File::open(path)?), name: name.clone() };
    if r.take(4)? != MAGIC {
        bail!("{} is not a GGUF model file.", path.display());
    }
    r.u32()?;
    r.u64()?;
    let kv_count = r.u64()?;
    for _ in 0..kv_count {
        let key = r.string()?;
        let kind = r.u32()?;
        if key == b"tokenizer.ggml.tokens" && kind == ARRAY {
            r.u32()?;
            let count = r.u64()?;
            let mut out = Vec::with_capacity(count.min(1 << 20) as usize);
            for _ in 0..count {
                out.push(String::from_utf8_lossy(&r.string()?).into_owned());
            }
            return Ok(out);
        }
        r.value(kind)?;
    }
    bail!("{} has no vocabulary.", path.display())
}

/// Write a GGUF file: `kvs` raw entries, `tensors` as (tensor, source path, source data start).
fn write_file(
    out: &Path,
    version: u32,
    kvs: &[Vec<u8>],
    tensors: &[(Tensor, PathBuf, u64)],
    alignment: u64,
    cancel: &dyn Fn() -> bool,
) -> Result<()> {
    let mut header: Vec<u8> = Vec::new();
    header.extend_from_slice(MAGIC);
    header.extend_from_slice(&version.to_le_bytes());
    header.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    header.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
    for raw in kvs {
        header.extend_from_slice(raw);
    }
    let mut offset = 0u64;
    for (t, _, _) in tensors {
        header.extend_from_slice(&t.info);
        header.extend_from_slice(&offset.to_le_bytes());
        offset += pad(t.size, alignment);
    }
    let padded = pad(header.len() as u64, alignment) as usize;
    header.resize(padded, 0);
    let tmp = out.with_file_name(format!("{}.partial", file_name(out)));
    let result = (|| -> Result<()> {
        let mut dst = std::io::BufWriter::new(File::create(&tmp)?);
        dst.write_all(&header)?;
        let mut buf = vec![0u8; COPY_CHUNK];
        let mut open: Option<(PathBuf, File)> = None;
        for (t, src, start) in tensors {
            if open.as_ref().map(|(p, _)| p != src).unwrap_or(true) {
                open = Some((src.clone(), File::open(src)?));
            }
            let fh = &mut open.as_mut().unwrap().1;
            fh.seek(SeekFrom::Start(start + t.offset))?;
            let mut left = t.size;
            while left > 0 {
                if cancel() {
                    bail!("Merging the split GGUF was stopped");
                }
                let n = (left as usize).min(COPY_CHUNK);
                let got = fh.read(&mut buf[..n])?;
                if got == 0 {
                    bail!("{} ends inside tensor {}", file_name(src), t.name);
                }
                dst.write_all(&buf[..got])?;
                left -= got as u64;
            }
            let fill = (pad(t.size, alignment) - t.size) as usize;
            dst.write_all(&vec![0u8; fill])?;
        }
        dst.flush()?;
        Ok(())
    })();
    match result {
        Ok(()) => {
            std::fs::rename(&tmp, out)?;
            Ok(())
        }
        Err(e) => {
            let _ = std::fs::remove_file(&tmp);
            Err(e)
        }
    }
}

/// Merge the shards (in order, first shard first) into `out`.
pub fn merge(shards: &[PathBuf], out: &Path, cancel: &dyn Fn() -> bool) -> Result<PathBuf> {
    if shards.is_empty() {
        bail!("No GGUF parts to merge");
    }
    let layouts: Vec<Layout> = shards.iter().map(|p| read_layout(p)).collect::<Result<_>>()?;
    let first = &layouts[0];
    if let Some(count) = first.int("split.count") {
        if count != layouts.len() as i128 {
            bail!("The model has {count} parts; {} were given", layouts.len());
        }
    }
    for (index, layout) in layouts.iter().enumerate() {
        if let Some(number) = layout.int("split.no") {
            if number != index as i128 {
                bail!(
                    "{} is part {}, expected part {}",
                    file_name(&layout.path),
                    number + 1,
                    index + 1
                );
            }
        }
        if layout.alignment != first.alignment {
            bail!("The parts use different alignments");
        }
    }
    let kvs: Vec<Vec<u8>> = first
        .kvs
        .iter()
        .filter(|(k, _, _)| !SPLIT_KEYS.contains(&k.as_str()))
        .map(|(_, raw, _)| raw.clone())
        .collect();
    let tensors: Vec<(Tensor, PathBuf, u64)> = layouts
        .iter()
        .flat_map(|l| l.tensors.iter().map(move |t| (t.clone(), l.path.clone(), l.data_start)))
        .collect();
    if let Some(expected) = first.int("split.tensors.count") {
        if expected != tensors.len() as i128 {
            bail!("The parts hold {} tensors; the first part says {expected}", tensors.len());
        }
    }
    write_file(out, first.version, &kvs, &tensors, first.alignment, cancel)?;
    Ok(out.to_path_buf())
}

fn kv_raw(key: &str, kind: u32, value: &[u8]) -> Vec<u8> {
    let mut raw = (key.len() as u64).to_le_bytes().to_vec();
    raw.extend_from_slice(key.as_bytes());
    raw.extend_from_slice(&kind.to_le_bytes());
    raw.extend_from_slice(value);
    raw
}

/// Split a GGUF file into `parts` shards named like Hugging Face's (`<name>-00001-of-0000N.gguf`).
pub fn split(path: &Path, parts: usize, out_dir: &Path) -> Result<Vec<PathBuf>> {
    let layout = read_layout(path)?;
    let base = path.file_stem().and_then(|s| s.to_str()).unwrap_or("model").to_string();
    let n = layout.tensors.len();
    let mut outputs = Vec::new();
    for number in 0..parts {
        let chunk: Vec<(Tensor, PathBuf, u64)> = layout.tensors[number * n / parts..(number + 1) * n / parts]
            .iter()
            .map(|t| (t.clone(), path.to_path_buf(), layout.data_start))
            .collect();
        let mut kvs: Vec<Vec<u8>> = if number == 0 {
            layout
                .kvs
                .iter()
                .filter(|(k, _, _)| !SPLIT_KEYS.contains(&k.as_str()))
                .map(|(_, raw, _)| raw.clone())
                .collect()
        } else {
            Vec::new()
        };
        kvs.push(kv_raw("split.no", 2, &(number as u16).to_le_bytes()));
        kvs.push(kv_raw("split.count", 2, &(parts as u16).to_le_bytes()));
        kvs.push(kv_raw("split.tensors.count", 5, &(n as i32).to_le_bytes()));
        let out = out_dir.join(format!("{base}-{:05}-of-{parts:05}.gguf", number + 1));
        write_file(&out, layout.version, &kvs, &chunk, layout.alignment, &|| false)?;
        outputs.push(out);
    }
    Ok(outputs)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A small GGUF file: a name, a token list and `tensors` tensors of `size` bytes each.
    pub(crate) fn sample(path: &Path, tokens: &[&str], tensors: usize, size: usize) {
        let mut kvs: Vec<Vec<u8>> = Vec::new();
        let name = b"test-model";
        let mut v = (name.len() as u64).to_le_bytes().to_vec();
        v.extend_from_slice(name);
        kvs.push(kv_raw("general.name", STRING, &v));
        let mut arr = STRING.to_le_bytes().to_vec();
        arr.extend_from_slice(&(tokens.len() as u64).to_le_bytes());
        for t in tokens {
            arr.extend_from_slice(&(t.len() as u64).to_le_bytes());
            arr.extend_from_slice(t.as_bytes());
        }
        kvs.push(kv_raw("tokenizer.ggml.tokens", ARRAY, &arr));
        let mut header = MAGIC.to_vec();
        header.extend_from_slice(&3u32.to_le_bytes());
        header.extend_from_slice(&(tensors as u64).to_le_bytes());
        header.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
        for raw in &kvs {
            header.extend_from_slice(raw);
        }
        let mut offset = 0u64;
        for i in 0..tensors {
            let tname = format!("t{i}");
            header.extend_from_slice(&(tname.len() as u64).to_le_bytes());
            header.extend_from_slice(tname.as_bytes());
            header.extend_from_slice(&1u32.to_le_bytes());
            header.extend_from_slice(&(size as u64).to_le_bytes());
            header.extend_from_slice(&0u32.to_le_bytes());
            header.extend_from_slice(&offset.to_le_bytes());
            offset += pad(size as u64, DEFAULT_ALIGNMENT);
        }
        header.resize(pad(header.len() as u64, DEFAULT_ALIGNMENT) as usize, 0);
        for i in 0..tensors {
            let mut data = vec![(i + 1) as u8; size];
            data.resize(pad(size as u64, DEFAULT_ALIGNMENT) as usize, 0);
            header.extend_from_slice(&data);
        }
        std::fs::write(path, header).unwrap();
    }

    #[test]
    fn reads_the_vocabulary_from_the_header() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("m.gguf");
        sample(&p, &["a", "Ġthe", "中"], 2, 10);
        assert_eq!(tokens(&p).unwrap(), vec!["a", "Ġthe", "中"]);
        std::fs::write(dir.path().join("x.gguf"), b"nope").unwrap();
        assert!(tokens(&dir.path().join("x.gguf")).is_err());
    }

    #[test]
    fn split_then_merge_gives_the_same_file() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("model.gguf");
        sample(&p, &["x", "y"], 5, 40);
        let parts_dir = dir.path().join("parts");
        std::fs::create_dir_all(&parts_dir).unwrap();
        let parts = split(&p, 3, &parts_dir).unwrap();
        assert_eq!(parts.len(), 3);
        assert!(parts[0].to_string_lossy().ends_with("model-00001-of-00003.gguf"));
        let first = read_layout(&parts[0]).unwrap();
        assert_eq!(first.int("split.count"), Some(3));
        let merged = dir.path().join("merged.gguf");
        merge(&parts, &merged, &|| false).unwrap();
        assert_eq!(std::fs::read(&merged).unwrap(), std::fs::read(&p).unwrap());
        let wrong = vec![parts[1].clone(), parts[0].clone(), parts[2].clone()];
        assert!(merge(&wrong, &dir.path().join("bad.gguf"), &|| false).is_err());
        assert!(merge(&parts, &dir.path().join("stop.gguf"), &|| true).is_err());
        assert!(!dir.path().join("stop.gguf.partial").exists());
    }
}
