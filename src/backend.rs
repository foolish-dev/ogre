//! The inference backend: on-demand `llama-server` (llama.cpp) processes.
//!
//! Each model is served by its own `llama-server` instance bound to a free
//! loopback port. Instances are spawned on first use, reused afterwards, and
//! reaped once idle for longer than `keep_alive`. Ogre translates the Ollama
//! API to llama.cpp's OpenAI-compatible endpoints.
//!
//! Concurrency model: a short-lived global lock maps a model name to its own
//! [`Slot`]. All (re)spawning serializes on the per-slot lock, so loading one
//! model never blocks requests to another model or `/api/ps`. Each in-flight
//! request holds a [`Lease`] that increments the slot's active count; the
//! reaper never unloads a model while its active count is non-zero, so a long
//! generation can never be killed out from under itself.

use std::collections::HashMap;
use std::path::Path;
use std::process::Stdio;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::sync::Mutex as StdMutex;
use std::time::{Duration, Instant};

use anyhow::{anyhow, Context, Result};
use futures_util::StreamExt;
use serde_json::{json, Value};
use tokio::net::TcpListener;
use tokio::process::{Child, Command};
use tokio::sync::Mutex;

use crate::api::{Message, Options};

/// A running `llama-server` process for one model.
struct Instance {
    child: Child,
    port: u16,
}

/// Per-model state. One of these exists per model name ever requested.
struct Slot {
    /// Guards (re)spawn/unload of this model's server. Held only briefly.
    inst: Mutex<Option<Instance>>,
    /// Number of in-flight requests. The reaper never unloads while > 0.
    active: AtomicUsize,
    /// When a request last started or finished on this model.
    last_used: StdMutex<Instant>,
}

impl Slot {
    fn new() -> Self {
        Self {
            inst: Mutex::new(None),
            active: AtomicUsize::new(0),
            last_used: StdMutex::new(Instant::now()),
        }
    }

    fn touch(&self) {
        *self.last_used.lock().unwrap() = Instant::now();
    }

    fn idle(&self) -> Duration {
        self.last_used.lock().unwrap().elapsed()
    }
}

/// An in-flight request's claim on a loaded model. While it lives, the reaper
/// will not unload the model. On drop it releases the claim and refreshes the
/// idle timer.
struct Lease {
    slot: Arc<Slot>,
    port: u16,
}

impl Drop for Lease {
    fn drop(&mut self) {
        self.slot.active.fetch_sub(1, Ordering::SeqCst);
        self.slot.touch();
    }
}

/// A `llama-server` response being relayed as-is. Keeps the model leased (so
/// the reaper cannot unload it mid-response) until the body stream is dropped.
pub struct Proxied {
    _lease: Lease,
    response: reqwest::Response,
}

impl Proxied {
    /// Upstream status code.
    pub fn status(&self) -> reqwest::StatusCode {
        self.response.status()
    }

    /// Upstream `Content-Type`, if any (`text/event-stream` when streaming).
    pub fn content_type(&self) -> Option<String> {
        self.response
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .map(str::to_owned)
    }

    /// The response body as a byte stream; the lease lives as long as it does.
    pub fn into_stream(
        self,
    ) -> impl futures_util::Stream<Item = Result<axum::body::Bytes, reqwest::Error>> + Send {
        let Proxied { _lease, response } = self;
        async_stream::stream! {
            let _lease = _lease;
            let mut s = response.bytes_stream();
            while let Some(chunk) = s.next().await {
                yield chunk;
            }
        }
    }
}

/// One item in an inference stream: either a content delta or the final marker
/// carrying token counts and elapsed time.
#[derive(Debug, Clone, PartialEq)]
pub enum StreamItem {
    Delta(String),
    Done {
        prompt_tokens: Option<u64>,
        eval_tokens: Option<u64>,
        elapsed: Duration,
    },
}

/// A receiver of stream items; `Err` carries a backend error message.
pub type InferStream = tokio::sync::mpsc::Receiver<Result<StreamItem, String>>;

/// Per-model overrides read from a `<model>.json` sidecar next to its GGUF.
/// Only `ctx_size` is honoured today; unknown fields are ignored.
#[derive(serde::Deserialize)]
struct ModelOverride {
    ctx_size: Option<u32>,
}

/// Manages `llama-server` subprocesses and forwards inference to them.
pub struct LlamaBackend {
    bin: String,
    ctx_size: u32,
    http: reqwest::Client,
    slots: Mutex<HashMap<String, Arc<Slot>>>,
}

impl LlamaBackend {
    pub fn new(bin: impl Into<String>, ctx_size: u32) -> Self {
        Self {
            bin: bin.into(),
            ctx_size,
            http: reqwest::Client::new(),
            slots: Mutex::new(HashMap::new()),
        }
    }

    /// Ask the OS for a free loopback TCP port.
    async fn free_port() -> Result<u16> {
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        Ok(listener.local_addr()?.port())
    }

    /// Get or create the slot for a model name (brief global lock only).
    async fn slot_for(&self, name: &str) -> Arc<Slot> {
        let mut slots = self.slots.lock().await;
        slots
            .entry(name.to_string())
            .or_insert_with(|| Arc::new(Slot::new()))
            .clone()
    }

    /// Ensure a healthy `llama-server` for `name` is running and return a lease
    /// on it. Only the per-model slot is locked while (re)spawning, so other
    /// models and `/api/ps` are never blocked by a cold start.
    async fn acquire(&self, name: &str, model_path: &Path) -> Result<Lease> {
        let slot = self.slot_for(name).await;
        let mut guard = slot.inst.lock().await;

        // Drop a server that has exited since we last used it, so we respawn.
        if let Some(inst) = guard.as_mut() {
            if matches!(inst.child.try_wait(), Ok(Some(_))) {
                *guard = None;
            }
        }

        let port = match guard.as_ref() {
            Some(inst) => inst.port,
            None => {
                let inst = self.spawn(model_path, self.ctx_for(model_path)).await?;
                let port = inst.port;
                *guard = Some(inst);
                port
            }
        };

        // Claim the model BEFORE releasing the slot lock, so the reaper (which
        // takes the same lock) can never unload it between here and the call.
        slot.active.fetch_add(1, Ordering::SeqCst);
        slot.touch();
        drop(guard);
        Ok(Lease { slot, port })
    }

    /// Spawn a `llama-server` and wait for it to become healthy. Retries on a
    /// new port if the process exits immediately (usually a lost port race);
    /// a health-check timeout is fatal and not retried.
    async fn spawn(&self, model_path: &Path, ctx: u32) -> Result<Instance> {
        let mut last_err: Option<anyhow::Error> = None;
        for _ in 0..3 {
            let port = Self::free_port().await?;
            let mut child = Command::new(&self.bin)
                .arg("-m")
                .arg(model_path)
                .arg("--host")
                .arg("127.0.0.1")
                .arg("--port")
                .arg(port.to_string())
                .arg("-c")
                .arg(ctx.to_string())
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
                match child.try_wait() {
                    Ok(Some(status)) => {
                        // Exited during startup — often a lost port race. Retry.
                        last_err = Some(anyhow!("llama-server exited during startup: {status}"));
                        break;
                    }
                    Ok(None) => {}
                    Err(e) => return Err(e.into()),
                }
                if let Ok(resp) = self.http.get(&health).send().await {
                    if resp.status().is_success() {
                        return Ok(Instance { child, port });
                    }
                }
                if Instant::now() > deadline {
                    let _ = child.start_kill();
                    return Err(anyhow!("llama-server did not become healthy within 180s"));
                }
                tokio::time::sleep(Duration::from_millis(250)).await;
            }
        }
        Err(last_err.unwrap_or_else(|| anyhow!("llama-server failed to start")))
    }

    /// The global `-c` context size `llama-server` is started with by default.
    pub fn ctx_size(&self) -> u32 {
        self.ctx_size
    }

    /// The context size for one model: the `ctx_size` in a `<model>.json`
    /// sidecar next to its GGUF if present and valid, else the global default.
    /// This lets a model too large to run at the global `OGRE_CTX` (e.g. a 36 GB
    /// model that OOMs at 262144) be pinned to a smaller window without lowering
    /// the window every other model — and teleia — relies on.
    pub fn ctx_for(&self, model_path: &Path) -> u32 {
        std::fs::read_to_string(model_path.with_extension("json"))
            .ok()
            .and_then(|s| serde_json::from_str::<ModelOverride>(&s).ok())
            .and_then(|o| o.ctx_size)
            .unwrap_or(self.ctx_size)
    }

    /// Forward an OpenAI-compatible request body verbatim to the model's
    /// `llama-server` at `path` (e.g. `/v1/chat/completions`). Unlike the
    /// Ollama routes nothing is translated, so `tools`, `tool_choice` and
    /// streamed `tool_calls` pass straight through to llama.cpp, which handles
    /// them with its default Jinja chat templates. The returned [`Proxied`]
    /// holds the model's lease until its body has been fully consumed.
    pub async fn proxy(
        &self,
        name: &str,
        model_path: &Path,
        path: &str,
        body: &Value,
    ) -> Result<Proxied> {
        let lease = self.acquire(name, model_path).await?;
        let url = format!("http://127.0.0.1:{}{path}", lease.port);
        let response = self
            .http
            .post(&url)
            .json(body)
            .send()
            .await
            .with_context(|| format!("forwarding to llama-server at {url}"))?;
        Ok(Proxied {
            _lease: lease,
            response,
        })
    }

    /// Stream a chat completion from `/v1/chat/completions`.
    pub async fn chat_stream(
        &self,
        name: &str,
        model_path: &Path,
        messages: &[Message],
        opt: &Options,
        format: &Option<Value>,
    ) -> Result<InferStream> {
        let lease = self.acquire(name, model_path).await?;
        let mut body = json!({ "messages": messages, "stream": true, "stream_options": { "include_usage": true } });
        apply_options(&mut body, opt);
        apply_format(&mut body, format);
        let url = format!("http://127.0.0.1:{}/v1/chat/completions", lease.port);
        Ok(self.open_stream(lease, url, body, true))
    }

    /// Stream a raw completion from `/v1/completions`.
    pub async fn generate_stream(
        &self,
        name: &str,
        model_path: &Path,
        prompt: &str,
        opt: &Options,
        format: &Option<Value>,
    ) -> Result<InferStream> {
        let lease = self.acquire(name, model_path).await?;
        let mut body = json!({ "prompt": prompt, "stream": true, "stream_options": { "include_usage": true } });
        apply_options(&mut body, opt);
        apply_format(&mut body, format);
        let url = format!("http://127.0.0.1:{}/v1/completions", lease.port);
        Ok(self.open_stream(lease, url, body, false))
    }

    /// Drive the SSE request on a background task and forward decoded items over
    /// a channel. The `lease` is held for the whole stream, so the model stays
    /// loaded and unreapable until the response ends (or the client hangs up,
    /// which drops the receiver and ends the task).
    fn open_stream(&self, lease: Lease, url: String, body: Value, chat: bool) -> InferStream {
        let http = self.http.clone();
        let (tx, rx) = tokio::sync::mpsc::channel(32);
        tokio::spawn(async move {
            let _lease = lease;
            let start = Instant::now();
            let resp = match http.post(&url).json(&body).send().await {
                Ok(r) => match r.error_for_status() {
                    Ok(r) => r,
                    Err(e) => {
                        let _ = tx.send(Err(e.to_string())).await;
                        return;
                    }
                },
                Err(e) => {
                    let _ = tx.send(Err(e.to_string())).await;
                    return;
                }
            };

            let mut stream = resp.bytes_stream();
            let mut buf: Vec<u8> = Vec::new();
            let mut prompt_tokens = None;
            let mut eval_tokens = None;
            while let Some(chunk) = stream.next().await {
                let bytes = match chunk {
                    Ok(b) => b,
                    Err(e) => {
                        let _ = tx.send(Err(e.to_string())).await;
                        return;
                    }
                };
                buf.extend_from_slice(&bytes);
                // Emit every complete line; keep the trailing partial in `buf`.
                while let Some(pos) = buf.iter().position(|&b| b == b'\n') {
                    let line: Vec<u8> = buf.drain(..=pos).collect();
                    let line = String::from_utf8_lossy(&line);
                    let Some(payload) = line.trim().strip_prefix("data:") else {
                        continue;
                    };
                    let Some(ev) = parse_sse_payload(payload.trim(), chat) else {
                        continue;
                    };
                    prompt_tokens = ev.prompt_tokens.or(prompt_tokens);
                    eval_tokens = ev.eval_tokens.or(eval_tokens);
                    if let Some(content) = ev.content {
                        if !content.is_empty()
                            && tx.send(Ok(StreamItem::Delta(content))).await.is_err()
                        {
                            return; // receiver gone (client disconnected)
                        }
                    }
                }
            }
            let _ = tx
                .send(Ok(StreamItem::Done {
                    prompt_tokens,
                    eval_tokens,
                    elapsed: start.elapsed(),
                }))
                .await;
        });
        rx
    }

    /// Names of currently-loaded models.
    pub async fn loaded(&self) -> Vec<String> {
        let slots = self.slots.lock().await;
        let mut names = Vec::new();
        for (name, slot) in slots.iter() {
            // A slot locked right now is mid-spawn or in use → treat as loaded.
            match slot.inst.try_lock() {
                Ok(guard) => {
                    if guard.is_some() {
                        names.push(name.clone());
                    }
                }
                Err(_) => names.push(name.clone()),
            }
        }
        names.sort();
        names
    }

    /// Unload any model that is idle (no in-flight requests) and has not been
    /// used within `ttl`.
    pub async fn reap_idle(&self, ttl: Duration) {
        let entries: Vec<(String, Arc<Slot>)> = {
            let slots = self.slots.lock().await;
            slots.iter().map(|(k, v)| (k.clone(), v.clone())).collect()
        };
        for (name, slot) in entries {
            if !should_reap(slot.active.load(Ordering::SeqCst), slot.idle(), ttl) {
                continue;
            }
            // `try_lock`, never `lock().await`: a slot we cannot lock is being
            // (re)spawned or is otherwise busy, so it must not be reaped — and
            // blocking here would stall the whole reap pass behind an
            // in-progress model load (up to the 180s health-wait).
            let Ok(mut guard) = slot.inst.try_lock() else {
                continue;
            };
            // Re-check under the slot lock so we never race a just-started
            // request (which claims `active` while holding this same lock).
            if !should_reap(slot.active.load(Ordering::SeqCst), slot.idle(), ttl) {
                continue;
            }
            if let Some(mut inst) = guard.take() {
                let _ = inst.child.start_kill();
                tracing::info!(model = %name, "unloaded idle model");
            }
        }
    }

    /// Kill and reap every running `llama-server`. Call on shutdown so children
    /// are not orphaned when the process exits (e.g. on SIGTERM from systemd,
    /// where destructors/`kill_on_drop` would not run).
    pub async fn shutdown(&self) {
        let slots: Vec<Arc<Slot>> = {
            let slots = self.slots.lock().await;
            slots.values().cloned().collect()
        };
        for slot in slots {
            if let Some(mut inst) = slot.inst.lock().await.take() {
                let _ = inst.child.start_kill();
                let _ = inst.child.wait().await;
            }
        }
    }
}

/// A model may be unloaded only when it has no in-flight requests and has been
/// idle longer than `ttl`.
fn should_reap(active: usize, idle: Duration, ttl: Duration) -> bool {
    active == 0 && idle > ttl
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

/// One decoded SSE `data:` payload from llama.cpp's OpenAI stream.
struct SsePayload {
    content: Option<String>,
    prompt_tokens: Option<u64>,
    eval_tokens: Option<u64>,
}

/// Parse an SSE `data:` payload (the text after `data:`) into a [`SsePayload`].
/// Returns `None` for the `[DONE]` sentinel or anything that is not JSON.
/// `chat` selects the chat delta shape (`choices[0].delta.content`) vs. the
/// completion shape (`choices[0].text`).
fn parse_sse_payload(payload: &str, chat: bool) -> Option<SsePayload> {
    if payload == "[DONE]" {
        return None;
    }
    let v: Value = serde_json::from_str(payload).ok()?;
    let content = if chat {
        v["choices"][0]["delta"]["content"].as_str()
    } else {
        v["choices"][0]["text"].as_str()
    }
    .map(str::to_string);
    Some(SsePayload {
        content,
        prompt_tokens: v["usage"]["prompt_tokens"].as_u64(),
        eval_tokens: v["usage"]["completion_tokens"].as_u64(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Insert a fake loaded model backed by an arbitrary child process (a real,
    /// killable stand-in for `llama-server`), with a chosen idle age.
    async fn insert_fake(be: &LlamaBackend, name: &str, child: Child, port: u16, idle: Duration) {
        let slot = Arc::new(Slot::new());
        *slot.inst.lock().await = Some(Instance { child, port });
        *slot.last_used.lock().unwrap() = Instant::now() - idle;
        be.slots.lock().await.insert(name.to_string(), slot);
    }

    async fn set_active(be: &LlamaBackend, name: &str, n: usize) {
        if let Some(slot) = be.slots.lock().await.get(name) {
            slot.active.store(n, Ordering::SeqCst);
        }
    }

    async fn is_loaded(be: &LlamaBackend, name: &str) -> bool {
        match be.slots.lock().await.get(name) {
            Some(slot) => slot.inst.lock().await.is_some(),
            None => false,
        }
    }

    fn stand_in_child() -> Child {
        Command::new("sleep")
            .arg("30")
            .kill_on_drop(true)
            .spawn()
            .expect("spawn sleep")
    }

    #[test]
    fn ctx_for_honours_sidecar_else_global() {
        let be = LlamaBackend::new("llama-server", 262144);
        let dir = tempfile::tempdir().unwrap();
        let gguf = dir.path().join("model.gguf");

        // No sidecar -> the global default.
        assert_eq!(be.ctx_for(&gguf), 262144);

        // A sidecar with ctx_size -> that value.
        std::fs::write(dir.path().join("model.json"), r#"{"ctx_size": 32768}"#).unwrap();
        assert_eq!(be.ctx_for(&gguf), 32768);

        // A sidecar without ctx_size, or malformed, falls back to the global.
        std::fs::write(dir.path().join("model.json"), r#"{"other": 1}"#).unwrap();
        assert_eq!(be.ctx_for(&gguf), 262144);
        std::fs::write(dir.path().join("model.json"), "not json").unwrap();
        assert_eq!(be.ctx_for(&gguf), 262144);
    }

    #[test]
    fn sse_chat_delta_and_usage() {
        let d = parse_sse_payload(r#"{"choices":[{"delta":{"content":"Hel"}}]}"#, true).unwrap();
        assert_eq!(d.content.as_deref(), Some("Hel"));
        let u = parse_sse_payload(
            r#"{"choices":[],"usage":{"prompt_tokens":7,"completion_tokens":3}}"#,
            true,
        )
        .unwrap();
        assert_eq!(u.prompt_tokens, Some(7));
        assert_eq!(u.eval_tokens, Some(3));
    }

    #[test]
    fn sse_completion_text_and_sentinels() {
        let d = parse_sse_payload(r#"{"choices":[{"text":"wo"}]}"#, false).unwrap();
        assert_eq!(d.content.as_deref(), Some("wo"));
        assert!(parse_sse_payload("[DONE]", true).is_none());
        assert!(parse_sse_payload("not json", true).is_none());
    }

    #[test]
    fn reap_only_when_idle_and_inactive() {
        let ttl = Duration::from_secs(300);
        assert!(should_reap(0, Duration::from_secs(600), ttl));
        assert!(!should_reap(1, Duration::from_secs(600), ttl)); // in-flight
        assert!(!should_reap(0, Duration::from_secs(10), ttl)); // recently used
    }

    #[tokio::test]
    async fn reaper_never_unloads_a_model_with_an_in_flight_request() {
        let be = LlamaBackend::new("unused", 4096);
        // "busy": idle 10 min but serving one request.
        insert_fake(&be, "busy", stand_in_child(), 1, Duration::from_secs(600)).await;
        set_active(&be, "busy", 1).await;
        // "idle": idle 10 min, nothing in flight.
        insert_fake(&be, "idle", stand_in_child(), 2, Duration::from_secs(600)).await;

        be.reap_idle(Duration::from_secs(300)).await;

        assert!(
            is_loaded(&be, "busy").await,
            "a model with an in-flight request must not be unloaded mid-generation"
        );
        assert!(
            !is_loaded(&be, "idle").await,
            "an idle model past keep-alive should be unloaded"
        );
    }

    #[tokio::test]
    async fn reaper_skips_a_slot_that_is_locked() {
        let be = LlamaBackend::new("unused", 4096);
        insert_fake(
            &be,
            "loading",
            stand_in_child(),
            9,
            Duration::from_secs(600),
        )
        .await;
        let slot = be.slots.lock().await.get("loading").unwrap().clone();
        // Simulate an in-progress (re)spawn: the slot's inst lock is held.
        let held = slot.inst.lock().await;
        // Must return promptly via try_lock, not block on the held lock.
        tokio::time::timeout(
            Duration::from_secs(5),
            be.reap_idle(Duration::from_secs(300)),
        )
        .await
        .expect("reaper must not block on a locked slot");
        drop(held);
        assert!(
            is_loaded(&be, "loading").await,
            "a locked (busy/loading) slot must be skipped by the reaper"
        );
    }

    #[tokio::test]
    async fn shutdown_kills_all_backends() {
        let be = LlamaBackend::new("unused", 4096);
        insert_fake(&be, "a", stand_in_child(), 1, Duration::from_secs(1)).await;
        insert_fake(&be, "b", stand_in_child(), 2, Duration::from_secs(1)).await;
        be.shutdown().await;
        assert!(!is_loaded(&be, "a").await);
        assert!(!is_loaded(&be, "b").await);
    }

    #[tokio::test]
    async fn reaper_keeps_recently_used_models() {
        let be = LlamaBackend::new("unused", 4096);
        insert_fake(&be, "fresh", stand_in_child(), 3, Duration::from_secs(5)).await;
        be.reap_idle(Duration::from_secs(300)).await;
        assert!(is_loaded(&be, "fresh").await);
    }
}
