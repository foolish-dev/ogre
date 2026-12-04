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
                let inst = self.spawn(model_path).await?;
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
    async fn spawn(&self, model_path: &Path) -> Result<Instance> {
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

    /// Run a chat completion via `/v1/chat/completions`.
    pub async fn chat(
        &self,
        name: &str,
        model_path: &Path,
        messages: &[Message],
        opt: &Options,
        format: &Option<Value>,
    ) -> Result<Completion> {
        let lease = self.acquire(name, model_path).await?;
        let mut body = json!({ "messages": messages, "stream": false });
        apply_options(&mut body, opt);
        apply_format(&mut body, format);
        let url = format!("http://127.0.0.1:{}/v1/chat/completions", lease.port);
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
        let lease = self.acquire(name, model_path).await?;
        let mut body = json!({ "prompt": prompt, "stream": false });
        apply_options(&mut body, opt);
        apply_format(&mut body, format);
        let url = format!("http://127.0.0.1:{}/v1/completions", lease.port);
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
    async fn reaper_keeps_recently_used_models() {
        let be = LlamaBackend::new("unused", 4096);
        insert_fake(&be, "fresh", stand_in_child(), 3, Duration::from_secs(5)).await;
        be.reap_idle(Duration::from_secs(300)).await;
        assert!(is_loaded(&be, "fresh").await);
    }
}
