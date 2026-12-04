//! The inference backend: on-demand `llama-server` (llama.cpp) processes.
//!
//! Each model is served by its own `llama-server` instance bound to a free
//! loopback port. Instances are spawned on first use, reused afterwards, and
//! reaped once idle for longer than `keep_alive`. Alembic translates the
//! Ollama API to llama.cpp's OpenAI-compatible endpoints.

use std::collections::HashMap;
use std::path::Path;
use std::process::Stdio;
use std::time::{Duration, Instant};

use anyhow::{anyhow, Context, Result};
use serde_json::{json, Value};
use tokio::net::TcpListener;
use tokio::process::{Child, Command};
use tokio::sync::Mutex;

use crate::api::{Message, Options};

/// A loaded model's running `llama-server`.
struct Running {
    child: Child,
    port: u16,
    last_used: Instant,
}

/// The result of one (non-streaming) completion.
pub struct Completion {
    pub content: String,
    pub prompt_tokens: Option<u64>,
    pub eval_tokens: Option<u64>,
    pub elapsed: Duration,
}

/// Manages `llama-server` subprocesses and forwards inference to them.
pub struct LlamaBackend {
    bin: String,
    ctx_size: u32,
    http: reqwest::Client,
    running: Mutex<HashMap<String, Running>>,
}

impl LlamaBackend {
    pub fn new(bin: impl Into<String>, ctx_size: u32) -> Self {
        Self {
            bin: bin.into(),
            ctx_size,
            http: reqwest::Client::new(),
            running: Mutex::new(HashMap::new()),
        }
    }

    /// Ask the OS for a free loopback TCP port.
    async fn free_port() -> Result<u16> {
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        Ok(listener.local_addr()?.port())
    }

    /// Ensure a `llama-server` for `name` (backed by `model_path`) is running,
    /// returning its port. Spawns one and waits for health on first use.
    async fn ensure(&self, name: &str, model_path: &Path) -> Result<u16> {
        let mut map = self.running.lock().await;
        if let Some(r) = map.get_mut(name) {
            r.last_used = Instant::now();
            return Ok(r.port);
        }

        let port = Self::free_port().await?;
        let mut child = Command::new(&self.bin)
            .arg("-m")
            .arg(model_path)
            .arg("--host")
            .arg("127.0.0.1")
            .arg("--port")
            .arg(port.to_string())
            .arg("-c")
            .arg(self.ctx_size.to_string())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .spawn()
            .with_context(|| {
                format!(
                    "failed to launch '{}' (is llama.cpp installed and on PATH?)",
                    self.bin
                )
            })?;

        let health = format!("http://127.0.0.1:{port}/health");
        let deadline = Instant::now() + Duration::from_secs(180);
        loop {
            if let Some(status) = child.try_wait()? {
                return Err(anyhow!("llama-server exited during startup: {status}"));
            }
            if let Ok(resp) = self.http.get(&health).send().await {
                if resp.status().is_success() {
                    break;
                }
            }
            if Instant::now() > deadline {
                let _ = child.kill().await;
                return Err(anyhow!("llama-server did not become healthy within 180s"));
            }
            tokio::time::sleep(Duration::from_millis(250)).await;
        }

        map.insert(
            name.to_string(),
            Running {
                child,
                port,
                last_used: Instant::now(),
            },
        );
        Ok(port)
    }

    /// Run a chat completion via `/v1/chat/completions`.
    pub async fn chat(
        &self,
        name: &str,
        model_path: &Path,
        messages: &[Message],
        opt: &Options,
        format: &Option<Value>,
    ) -> Result<Completion> {
        let port = self.ensure(name, model_path).await?;
        let mut body = json!({ "messages": messages, "stream": false });
        apply_options(&mut body, opt);
        apply_format(&mut body, format);
        let url = format!("http://127.0.0.1:{port}/v1/chat/completions");
        let start = Instant::now();
        let v: Value = self
            .http
            .post(&url)
            .json(&body)
            .send()
            .await?
            .error_for_status()?
            .json()
            .await?;
        Ok(Completion {
            content: v["choices"][0]["message"]["content"]
                .as_str()
                .unwrap_or("")
                .to_string(),
            prompt_tokens: v["usage"]["prompt_tokens"].as_u64(),
            eval_tokens: v["usage"]["completion_tokens"].as_u64(),
            elapsed: start.elapsed(),
        })
    }

    /// Run a raw completion via `/v1/completions`.
    pub async fn generate(
        &self,
        name: &str,
        model_path: &Path,
        prompt: &str,
        opt: &Options,
        format: &Option<Value>,
    ) -> Result<Completion> {
        let port = self.ensure(name, model_path).await?;
        let mut body = json!({ "prompt": prompt, "stream": false });
        apply_options(&mut body, opt);
        apply_format(&mut body, format);
        let url = format!("http://127.0.0.1:{port}/v1/completions");
        let start = Instant::now();
        let v: Value = self
            .http
            .post(&url)
            .json(&body)
            .send()
            .await?
            .error_for_status()?
            .json()
            .await?;
        Ok(Completion {
            content: v["choices"][0]["text"].as_str().unwrap_or("").to_string(),
            prompt_tokens: v["usage"]["prompt_tokens"].as_u64(),
            eval_tokens: v["usage"]["completion_tokens"].as_u64(),
            elapsed: start.elapsed(),
        })
    }

    /// Names of currently-loaded models.
    pub async fn loaded(&self) -> Vec<String> {
        let map = self.running.lock().await;
        let mut names: Vec<String> = map.keys().cloned().collect();
        names.sort();
        names
    }

    /// Unload any model idle for longer than `ttl`.
    pub async fn reap_idle(&self, ttl: Duration) {
        let mut map = self.running.lock().await;
        let now = Instant::now();
        let stale: Vec<String> = map
            .iter()
            .filter(|(_, r)| now.duration_since(r.last_used) > ttl)
            .map(|(k, _)| k.clone())
            .collect();
        for name in stale {
            if let Some(mut r) = map.remove(&name) {
                let _ = r.child.start_kill();
                tracing::info!(model = %name, "unloaded idle model");
            }
        }
    }
}

/// Map Ollama `options` onto the llama.cpp request body.
fn apply_options(body: &mut Value, opt: &Options) {
    let obj = body.as_object_mut().expect("body is a JSON object");
    if let Some(t) = opt.temperature {
        obj.insert("temperature".into(), json!(t));
    }
    if let Some(p) = opt.top_p {
        obj.insert("top_p".into(), json!(p));
    }
    if let Some(k) = opt.top_k {
        obj.insert("top_k".into(), json!(k));
    }
    if let Some(s) = opt.seed {
        obj.insert("seed".into(), json!(s));
    }
    if let Some(n) = opt.num_predict {
        obj.insert("max_tokens".into(), json!(n));
    }
    if let Some(stop) = &opt.stop {
        obj.insert("stop".into(), json!(stop));
    }
}

/// Translate Ollama's `format` ("json" or a JSON schema) to an OpenAI
/// `response_format`.
fn apply_format(body: &mut Value, format: &Option<Value>) {
    let Some(format) = format else { return };
    let obj = body.as_object_mut().expect("body is a JSON object");
    if format == "json" {
        obj.insert("response_format".into(), json!({ "type": "json_object" }));
    } else if format.is_object() {
        obj.insert(
            "response_format".into(),
            json!({ "type": "json_schema", "json_schema": { "name": "response", "schema": format } }),
        );
    }
}
