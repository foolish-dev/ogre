//! A small HTTP client for a running `ogre serve`, used by the TUI.
//!
//! Everything goes through the public Ollama-compatible API, so the TUI works
//! against any ogre server, local or not, and never touches the model store
//! directly.

use std::time::Duration;

use anyhow::{bail, Context, Result};
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

/// Polling calls (`/api/tags`, `/api/ps`) give up quickly so a dead server
/// shows as offline instead of freezing the refresh loop.
const POLL_TIMEOUT: Duration = Duration::from_secs(3);

/// One installed model, as `/api/tags` reports it.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Model {
    pub name: String,
    pub size: u64,
    #[serde(default)]
    pub details: Details,
}

/// The parts of a model's `details` the TUI shows.
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
pub struct Details {
    #[serde(default)]
    pub parameter_size: String,
    #[serde(default)]
    pub quantization_level: String,
}

/// One `/api/pull` progress line.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Progress {
    pub status: String,
    #[serde(default)]
    pub total: Option<u64>,
    #[serde(default)]
    pub completed: Option<u64>,
}

/// One chat turn, in `/api/chat`'s message shape.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

impl ChatMessage {
    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: "user".into(),
            content: content.into(),
        }
    }

    pub fn assistant(content: impl Into<String>) -> Self {
        Self {
            role: "assistant".into(),
            content: content.into(),
        }
    }
}

#[derive(Clone)]
pub struct Client {
    base: String,
    http: reqwest::Client,
}

impl Client {
    pub fn new(host: &str, port: u16) -> Self {
        Self {
            base: format!("http://{host}:{port}"),
            http: reqwest::Client::new(),
        }
    }

    /// The server's base URL, e.g. `http://127.0.0.1:11435`.
    pub fn base(&self) -> &str {
        &self.base
    }

    /// Installed models (`GET /api/tags`).
    pub async fn tags(&self) -> Result<Vec<Model>> {
        #[derive(Deserialize)]
        struct Tags {
            models: Vec<Model>,
        }
        let resp = self
            .http
            .get(format!("{}/api/tags", self.base))
            .timeout(POLL_TIMEOUT)
            .send()
            .await?;
        Ok(checked(resp).await?.json::<Tags>().await?.models)
    }

    /// Names of the models currently loaded (`GET /api/ps`).
    pub async fn ps(&self) -> Result<Vec<String>> {
        #[derive(Deserialize)]
        struct Ps {
            models: Vec<Loaded>,
        }
        #[derive(Deserialize)]
        struct Loaded {
            name: String,
        }
        let resp = self
            .http
            .get(format!("{}/api/ps", self.base))
            .timeout(POLL_TIMEOUT)
            .send()
            .await?;
        let ps = checked(resp).await?.json::<Ps>().await?;
        Ok(ps.models.into_iter().map(|m| m.name).collect())
    }

    /// Remove an installed model (`DELETE /api/delete`).
    pub async fn delete(&self, name: &str) -> Result<()> {
        let resp = self
            .http
            .delete(format!("{}/api/delete", self.base))
            .json(&json!({ "model": name }))
            .send()
            .await?;
        checked(resp).await?;
        Ok(())
    }

    /// Pull a GGUF from Hugging Face (`POST /api/pull`), reporting each
    /// progress line. The server reports failure as an `error: …` status.
    pub async fn pull(
        &self,
        repo: &str,
        file: &str,
        name: Option<&str>,
        mut on_progress: impl FnMut(Progress),
    ) -> Result<()> {
        let mut body = json!({ "repo": repo, "file": file, "stream": true });
        if let Some(name) = name {
            body["name"] = json!(name);
        }
        let resp = self
            .http
            .post(format!("{}/api/pull", self.base))
            .json(&body)
            .send()
            .await?;
        let mut outcome = None;
        ndjson(checked(resp).await?, |v| {
            let p: Progress = serde_json::from_value(v).context("bad pull progress line")?;
            if let Some(e) = p.status.strip_prefix("error: ") {
                outcome = Some(Err(anyhow::anyhow!(e.to_string())));
                return Ok(true);
            }
            if p.status == "success" {
                outcome = Some(Ok(()));
                return Ok(true);
            }
            on_progress(p);
            Ok(false)
        })
        .await?;
        outcome.unwrap_or_else(|| bail!("the server closed the pull before it finished"))
    }

    /// Stream a chat reply (`POST /api/chat`), handing over each token.
    pub async fn chat(
        &self,
        model: &str,
        messages: &[ChatMessage],
        mut on_token: impl FnMut(&str),
    ) -> Result<()> {
        let resp = self
            .http
            .post(format!("{}/api/chat", self.base))
            .json(&json!({ "model": model, "messages": messages, "stream": true }))
            .send()
            .await?;
        ndjson(checked(resp).await?, |v| {
            if let Some(e) = v["error"].as_str() {
                bail!("{e}");
            }
            if let Some(token) = v["message"]["content"].as_str() {
                if !token.is_empty() {
                    on_token(token);
                }
            }
            Ok(v["done"].as_bool() == Some(true))
        })
        .await
    }
}

/// Turn a non-2xx response into an error carrying the server's `error` text.
async fn checked(resp: reqwest::Response) -> Result<reqwest::Response> {
    let status = resp.status();
    if status.is_success() {
        return Ok(resp);
    }
    let body = resp.text().await.unwrap_or_default();
    let msg = serde_json::from_str::<Value>(&body)
        .ok()
        .and_then(|v| v["error"].as_str().map(str::to_string))
        .unwrap_or(body);
    bail!("HTTP {status}: {msg}")
}

/// Feed each JSON line of a streamed body to `f` until it returns `true` or
/// the body ends. Blank and unparsable lines are skipped.
async fn ndjson(resp: reqwest::Response, mut f: impl FnMut(Value) -> Result<bool>) -> Result<()> {
    let mut lines = LineBuf::default();
    let mut stream = resp.bytes_stream();
    while let Some(chunk) = stream.next().await {
        for v in lines.push(&chunk?) {
            if f(v)? {
                return Ok(());
            }
        }
    }
    Ok(())
}

/// Splits a byte stream into JSON values at newlines, holding partial lines
/// across chunk boundaries.
#[derive(Default)]
pub(crate) struct LineBuf {
    buf: Vec<u8>,
}

impl LineBuf {
    pub(crate) fn push(&mut self, chunk: &[u8]) -> Vec<Value> {
        self.buf.extend_from_slice(chunk);
        let mut out = Vec::new();
        while let Some(pos) = self.buf.iter().position(|&b| b == b'\n') {
            let line: Vec<u8> = self.buf.drain(..=pos).collect();
            if let Ok(v) = serde_json::from_slice::<Value>(&line) {
                out.push(v);
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linebuf_joins_split_lines_and_skips_junk() {
        let mut lb = LineBuf::default();
        assert!(lb.push(b"{\"a\":").is_empty());
        let got = lb.push(b"1}\n\nnot json\n{\"b\":2}\n{\"c\"");
        assert_eq!(got, vec![json!({"a": 1}), json!({"b": 2})]);
        assert_eq!(lb.push(b":3}\n"), vec![json!({"c": 3})]);
    }
}
