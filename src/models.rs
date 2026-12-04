//! The on-disk model store: a directory of `*.gguf` files.
//!
//! A model's name is the GGUF file stem (`qwen2.5-7b-instruct-q4_k_m.gguf` →
//! `qwen2.5-7b-instruct-q4_k_m`). A trailing `:latest` on a lookup is ignored,
//! so Ollama clients that append it still resolve.

use std::fs;
use std::hash::{Hash, Hasher};
use std::io;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

/// A single installed model.
#[derive(Debug, Clone)]
pub struct Entry {
    pub name: String,
    pub path: PathBuf,
    pub size: u64,
    pub modified: SystemTime,
}

/// A directory of GGUF models.
#[derive(Debug, Clone)]
pub struct ModelStore {
    dir: PathBuf,
}

impl ModelStore {
    /// Open (creating if needed) the store at `dir`.
    pub fn new(dir: impl Into<PathBuf>) -> io::Result<Self> {
        let dir = dir.into();
        fs::create_dir_all(&dir)?;
        Ok(Self { dir })
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// The file path a model of the given name would live at.
    pub fn path_for(&self, name: &str) -> PathBuf {
        self.dir.join(format!("{}.gguf", sanitize(name)))
    }

    /// Every installed model, sorted by name.
    pub fn list(&self) -> Vec<Entry> {
        let mut out = Vec::new();
        let Ok(rd) = fs::read_dir(&self.dir) else {
            return out;
        };
        for ent in rd.flatten() {
            let path = ent.path();
            if path.extension().and_then(|e| e.to_str()) != Some("gguf") {
                continue;
            }
            let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
                continue;
            };
            let meta = match ent.metadata() {
                Ok(m) => m,
                Err(_) => continue,
            };
            out.push(Entry {
                name: stem.to_string(),
                path: path.clone(),
                size: meta.len(),
                modified: meta.modified().unwrap_or(SystemTime::UNIX_EPOCH),
            });
        }
        out.sort_by(|a, b| a.name.cmp(&b.name));
        out
    }

    /// Resolve a model name (with or without a `:tag` suffix) to its entry.
    ///
    /// Matches the raw base name (so a file placed in the store by hand resolves
    /// by its exact stem) or the sanitized base name (so a name that `pull`
    /// rewrote on disk — e.g. a space or `/` became `_` — still resolves by the
    /// name the caller asked to pull).
    pub fn resolve(&self, name: &str) -> Option<Entry> {
        let base = strip_tag(name);
        let sanitized = sanitize(name);
        self.list()
            .into_iter()
            .find(|e| e.name == base || e.name == sanitized)
    }

    /// Delete a model. Returns `false` if it was not installed.
    pub fn remove(&self, name: &str) -> io::Result<bool> {
        match self.resolve(name) {
            Some(e) => {
                fs::remove_file(e.path)?;
                Ok(true)
            }
            None => Ok(false),
        }
    }
}

/// Drop a trailing `:tag` (e.g. `:latest`) from a lookup name.
fn strip_tag(name: &str) -> &str {
    name.split(':').next().unwrap_or(name)
}

/// Make a model name safe to use as a filename.
fn sanitize(name: &str) -> String {
    strip_tag(name)
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_') {
                c
            } else {
                '_'
            }
        })
        .collect()
}

/// A synthetic, content-independent `sha256:`-shaped id so Ollama clients that
/// display a digest have something stable. It is NOT a hash of the file bytes
/// (hashing multi-GB weights on every listing would be wasteful); it is derived
/// from the name and size and is only an identifier.
pub fn synthetic_digest(name: &str, size: u64) -> String {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    name.hash(&mut h);
    size.hash(&mut h);
    let a = h.finish();
    let mut h2 = std::collections::hash_map::DefaultHasher::new();
    a.hash(&mut h2);
    size.hash(&mut h2);
    let b = h2.finish();
    format!("sha256:{a:016x}{b:016x}{a:016x}{b:016x}")
}

/// Best-effort parse of the parameter size (e.g. `7.6B`, `70B`) from a model
/// name. Returns an empty string if none is found.
pub fn parse_parameter_size(name: &str) -> String {
    let bytes = name.as_bytes();
    for (i, &c) in bytes.iter().enumerate() {
        if c == b'b' || c == b'B' {
            // Walk back over digits and an optional single '.'.
            let mut start = i;
            let mut seen_dot = false;
            while start > 0 {
                let p = bytes[start - 1];
                if p.is_ascii_digit() {
                    start -= 1;
                } else if p == b'.' && !seen_dot {
                    seen_dot = true;
                    start -= 1;
                } else {
                    break;
                }
            }
            if start < i && bytes[start].is_ascii_digit() {
                return format!("{}B", &name[start..i]);
            }
        }
    }
    String::new()
}

/// Best-effort parse of the quantization level (e.g. `Q4_K_M`, `F16`) from a
/// model name. Returns an empty string if none is found.
pub fn parse_quant(name: &str) -> String {
    let upper = name.to_ascii_uppercase();
    for tok in upper.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_')) {
        if (tok.starts_with('Q') && tok.len() >= 2 && tok.as_bytes()[1].is_ascii_digit())
            || tok == "F16"
            || tok == "F32"
            || tok == "BF16"
        {
            return tok.to_string();
        }
    }
    String::new()
}
