//! Runtime configuration for the Ogre server.

use std::path::PathBuf;
use std::time::Duration;

/// Where Ogre keeps its GGUF models by default: `$OGRE_MODELS`, else
/// `~/.ogre/models`, else `./models` if no home directory is known.
pub fn default_models_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("OGRE_MODELS") {
        return PathBuf::from(dir);
    }
    match std::env::var_os("HOME") {
        Some(home) => PathBuf::from(home).join(".ogre").join("models"),
        None => PathBuf::from("models"),
    }
}

/// Fully-resolved server configuration.
#[derive(Debug, Clone)]
pub struct Config {
    /// Address to bind. Defaults to loopback so an unauthenticated model
    /// server is never exposed to the network by accident.
    pub host: String,
    /// Port to bind. Defaults to 11435 — deliberately NOT Ollama's 11434, so
    /// Ogre never collides with a co-installed Ollama.
    pub port: u16,
    /// Directory holding the `*.gguf` models.
    pub models_dir: PathBuf,
    /// The `llama-server` (llama.cpp) binary that performs inference.
    pub llama_server: String,
    /// Context window passed to `llama-server` on launch (`-c`).
    pub ctx_size: u32,
    /// How long an idle model stays loaded before it is unloaded.
    pub keep_alive: Duration,
}
