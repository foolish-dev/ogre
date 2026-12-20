//! Ogre: a lean, Ollama-compatible local LLM server in Rust.
//!
//! Ogre distills Ollama down to its essence — a model store, a downloader,
//! an on-demand inference backend, and an Ollama-compatible HTTP API — and
//! drives [llama.cpp](https://github.com/ggml-org/llama.cpp)'s `llama-server`
//! for inference rather than reimplementing GGML.

pub mod api;
pub mod backend;
pub mod config;
pub mod launch;
pub mod models;
pub mod pull;
pub mod server;
pub mod tui;
