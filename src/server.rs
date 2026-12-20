//! The Ollama-compatible HTTP API (axum).

use std::path::Path;
use std::sync::Arc;
use std::time::SystemTime;

use axum::body::{Body, Bytes};
use axum::extract::{FromRequest, Request, State};
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use serde::de::DeserializeOwned;
use serde::Serialize;
use serde_json::json;
use tokio::sync::mpsc;

use crate::api::*;
use crate::backend::{LlamaBackend, StreamItem};
use crate::models::{self, ModelStore};
use crate::pull;

/// Shared state for every request handler.
#[derive(Clone)]
pub struct AppState {
    pub store: Arc<ModelStore>,
    pub backend: Arc<LlamaBackend>,
    pub http: reqwest::Client,
    pub version: &'static str,
}

/// Build the router. Factored out so tests can drive it in-process.
pub fn app(state: AppState) -> Router {
    Router::new()
        .route("/", get(root))
        .route("/api/version", get(version))
        .route("/api/tags", get(tags))
        .route("/api/show", post(show))
        .route("/api/ps", get(ps))
        .route("/api/generate", post(generate))
        .route("/api/chat", post(chat))
        .route("/api/pull", post(pull_model))
        .route("/api/delete", delete(delete_model))
        .route("/v1/chat/completions", post(openai_chat))
        .route("/v1/messages", post(anthropic_messages))
        .route("/v1/messages/count_tokens", post(anthropic_count_tokens))
        .with_state(state)
}

/// An error rendered as Ollama's `{ "error": "..." }` with a status code.
pub struct AppError {
    status: StatusCode,
    message: String,
}

impl AppError {
    fn new(status: StatusCode, message: impl Into<String>) -> Self {
        Self {
            status,
            message: message.into(),
        }
    }
}

impl IntoResponse for AppError {
    fn into_response(self) -> Response {
        (self.status, Json(json!({ "error": self.message }))).into_response()
    }
}

impl From<anyhow::Error> for AppError {
    fn from(e: anyhow::Error) -> Self {
        AppError::new(StatusCode::INTERNAL_SERVER_ERROR, e.to_string())
    }
}

/// A JSON body extractor that, like Ollama, does not require a
/// `Content-Type: application/json` header (axum's `Json` rejects requests
/// without it, which breaks a bare `curl -d '{...}'`). Malformed JSON is
/// reported as Ollama's `{ "error": ... }` with 400.
pub struct AnyJson<T>(pub T);

impl<S, T> FromRequest<S> for AnyJson<T>
where
    S: Send + Sync,
    T: DeserializeOwned,
{
    type Rejection = AppError;

    async fn from_request(req: Request, state: &S) -> Result<Self, Self::Rejection> {
        let bytes = Bytes::from_request(req, state)
            .await
            .map_err(|e| AppError::new(StatusCode::BAD_REQUEST, e.to_string()))?;
        serde_json::from_slice(&bytes)
            .map(AnyJson)
            .map_err(|e| AppError::new(StatusCode::BAD_REQUEST, format!("invalid JSON body: {e}")))
    }
}

/// OpenAI-compatible `POST /v1/chat/completions`, relayed verbatim to the
/// model's `llama-server` (only `model` is rewritten to the resolved name), so
/// tool calling and streaming behave exactly as llama.cpp implements them.
/// Errors use OpenAI's `{ "error": { "message", "type" } }` shape.
async fn openai_chat(State(st): State<AppState>, body: Bytes) -> Response {
    relay(&st, &body, "/v1/chat/completions", openai_error).await
}

/// Anthropic-compatible `POST /v1/messages` (what Claude Code speaks),
/// relayed verbatim to llama-server's own Messages endpoint the same way.
/// Errors use Anthropic's `{ "type": "error", "error": { "type", "message" } }`.
async fn anthropic_messages(State(st): State<AppState>, body: Bytes) -> Response {
    relay(&st, &body, "/v1/messages", anthropic_error).await
}

/// Anthropic-compatible `POST /v1/messages/count_tokens`, relayed likewise.
async fn anthropic_count_tokens(State(st): State<AppState>, body: Bytes) -> Response {
    relay(&st, &body, "/v1/messages/count_tokens", anthropic_error).await
}

fn openai_error(status: StatusCode, msg: String) -> Response {
    (
        status,
        Json(json!({ "error": { "message": msg, "type": "invalid_request_error" } })),
    )
        .into_response()
}

fn anthropic_error(status: StatusCode, msg: String) -> Response {
    let kind = match status {
        StatusCode::NOT_FOUND => "not_found_error",
        StatusCode::BAD_REQUEST => "invalid_request_error",
        _ => "api_error",
    };
    (
        status,
        Json(json!({ "type": "error", "error": { "type": kind, "message": msg } })),
    )
        .into_response()
}

/// Relay a JSON request naming a `model` to that model's `llama-server` at
/// `path`, rewriting only `model` to the resolved name, and stream the reply
/// back with its status and content type. `err` renders ogre's own errors in
/// the caller's API shape.
async fn relay(
    st: &AppState,
    body: &[u8],
    path: &str,
    err: fn(StatusCode, String) -> Response,
) -> Response {
    let mut req: serde_json::Value = match serde_json::from_slice(body) {
        Ok(v) => v,
        Err(e) => return err(StatusCode::BAD_REQUEST, format!("invalid JSON body: {e}")),
    };
    let Some(model) = req.get("model").and_then(|m| m.as_str()).map(str::to_owned) else {
        return err(StatusCode::BAD_REQUEST, "missing \"model\"".into());
    };
    let Some(entry) = st.store.resolve(&model) else {
        return err(StatusCode::NOT_FOUND, format!("model '{model}' not found"));
    };
    req["model"] = json!(entry.name);
    let proxied = match st.backend.proxy(&entry.name, &entry.path, path, &req).await {
        Ok(p) => p,
        Err(e) => return err(StatusCode::BAD_GATEWAY, format!("{e:#}")),
    };
    let status = StatusCode::from_u16(proxied.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
    let mut resp = Response::builder().status(status);
    if let Some(ct) = proxied.content_type() {
        resp = resp.header(header::CONTENT_TYPE, ct);
    }
    resp.body(Body::from_stream(proxied.into_stream()))
        .unwrap_or_else(|e| err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))
}

async fn root() -> &'static str {
    "Ogre is running"
}

async fn version(State(st): State<AppState>) -> Response {
    Json(json!({ "version": st.version })).into_response()
}

async fn tags(State(st): State<AppState>) -> Response {
    let models = st
        .store
        .list()
        .into_iter()
        .map(|e| ModelInfo {
            details: ModelDetails {
                parent_model: String::new(),
                format: "gguf".into(),
                family: String::new(),
                families: Vec::new(),
                parameter_size: models::parse_parameter_size(&e.name),
                quantization_level: models::parse_quant(&e.name),
            },
            digest: models::synthetic_digest(&e.name, e.size),
            modified_at: rfc3339(e.modified),
            size: e.size,
            name: e.name.clone(),
            model: e.name,
        })
        .collect();
    Json(TagsResponse { models }).into_response()
}

async fn show(
    State(st): State<AppState>,
    AnyJson(req): AnyJson<ShowRequest>,
) -> Result<Response, AppError> {
    let entry = st.store.resolve(&req.model).ok_or_else(|| {
        AppError::new(
            StatusCode::NOT_FOUND,
            format!("model '{}' not found", req.model),
        )
    })?;
    Ok(Json(json!({
        "details": {
            "parent_model": "",
            "format": "gguf",
            "family": "",
            "families": [],
            "parameter_size": models::parse_parameter_size(&entry.name),
            "quantization_level": models::parse_quant(&entry.name),
        },
        "model_info": {},
        // The context this model's llama-server is started with (`-c`), in
        // Ollama's `PARAMETER` form so clients can size their prompt budget.
        // Honours a per-model `<model>.json` sidecar, else the global OGRE_CTX.
        "parameters": format!("num_ctx {}", st.backend.ctx_for(&entry.path)),
        "size": entry.size,
        "modified_at": rfc3339(entry.modified),
    }))
    .into_response())
}

async fn ps(State(st): State<AppState>) -> Response {
    let models = st
        .backend
        .loaded()
        .await
        .into_iter()
        .map(|name| PsModel {
            model: name.clone(),
            name,
        })
        .collect();
    Json(PsResponse { models }).into_response()
}

async fn generate(
    State(st): State<AppState>,
    AnyJson(req): AnyJson<GenerateRequest>,
) -> Result<Response, AppError> {
    let entry = st.store.resolve(&req.model).ok_or_else(|| {
        AppError::new(
            StatusCode::NOT_FOUND,
            format!("model '{}' not found", req.model),
        )
    })?;
    let prompt = match &req.system {
        Some(s) if !s.is_empty() => format!("{s}\n\n{}", req.prompt),
        _ => req.prompt.clone(),
    };
    let rx = st
        .backend
        .generate_stream(&entry.name, &entry.path, &prompt, &req.options, &req.format)
        .await?;
    let model = req.model;

    if !req.stream {
        let (content, pt, et, dur) = collect_stream(rx).await?;
        return Ok(Json(GenerateResponse {
            model,
            created_at: now_rfc3339(),
            response: content,
            done: true,
            done_reason: Some("stop".into()),
            total_duration: Some(dur),
            prompt_eval_count: pt,
            eval_count: et,
            eval_duration: Some(dur),
        })
        .into_response());
    }

    let created = now_rfc3339();
    let body = async_stream::stream! {
        let mut rx = rx;
        while let Some(item) = rx.recv().await {
            let line = match item {
                Ok(StreamItem::Delta(content)) => to_line(&GenerateResponse {
                    model: model.clone(),
                    created_at: created.clone(),
                    response: content,
                    done: false,
                    done_reason: None,
                    total_duration: None,
                    prompt_eval_count: None,
                    eval_count: None,
                    eval_duration: None,
                }),
                Ok(StreamItem::Done { prompt_tokens, eval_tokens, elapsed }) => {
                    let dur = ns_dur(elapsed);
                    to_line(&GenerateResponse {
                        model: model.clone(),
                        created_at: created.clone(),
                        response: String::new(),
                        done: true,
                        done_reason: Some("stop".into()),
                        total_duration: Some(dur),
                        prompt_eval_count: prompt_tokens,
                        eval_count: eval_tokens,
                        eval_duration: Some(dur),
                    })
                }
                Err(e) => to_line(&json!({ "error": e })),
            };
            yield Ok::<_, std::io::Error>(Bytes::from(line));
        }
    };
    Ok(ndjson_stream(body))
}

async fn chat(
    State(st): State<AppState>,
    AnyJson(req): AnyJson<ChatRequest>,
) -> Result<Response, AppError> {
    let entry = st.store.resolve(&req.model).ok_or_else(|| {
        AppError::new(
            StatusCode::NOT_FOUND,
            format!("model '{}' not found", req.model),
        )
    })?;
    let rx = st
        .backend
        .chat_stream(
            &entry.name,
            &entry.path,
            &req.messages,
            &req.options,
            &req.format,
        )
        .await?;
    let model = req.model;

    if !req.stream {
        let (content, pt, et, dur) = collect_stream(rx).await?;
        return Ok(Json(ChatResponse {
            model,
            created_at: now_rfc3339(),
            message: Message {
                role: "assistant".into(),
                content,
            },
            done: true,
            done_reason: Some("stop".into()),
            total_duration: Some(dur),
            prompt_eval_count: pt,
            eval_count: et,
            eval_duration: Some(dur),
        })
        .into_response());
    }

    let created = now_rfc3339();
    let body = async_stream::stream! {
        let mut rx = rx;
        while let Some(item) = rx.recv().await {
            let line = match item {
                Ok(StreamItem::Delta(content)) => to_line(&ChatResponse {
                    model: model.clone(),
                    created_at: created.clone(),
                    message: Message { role: "assistant".into(), content },
                    done: false,
                    done_reason: None,
                    total_duration: None,
                    prompt_eval_count: None,
                    eval_count: None,
                    eval_duration: None,
                }),
                Ok(StreamItem::Done { prompt_tokens, eval_tokens, elapsed }) => {
                    let dur = ns_dur(elapsed);
                    to_line(&ChatResponse {
                        model: model.clone(),
                        created_at: created.clone(),
                        message: Message { role: "assistant".into(), content: String::new() },
                        done: true,
                        done_reason: Some("stop".into()),
                        total_duration: Some(dur),
                        prompt_eval_count: prompt_tokens,
                        eval_count: eval_tokens,
                        eval_duration: Some(dur),
                    })
                }
                Err(e) => to_line(&json!({ "error": e })),
            };
            yield Ok::<_, std::io::Error>(Bytes::from(line));
        }
    };
    Ok(ndjson_stream(body))
}

/// Drain an inference stream to a single buffered result (content, prompt
/// tokens, eval tokens, total nanoseconds) for a non-streaming response.
async fn collect_stream(
    mut rx: crate::backend::InferStream,
) -> Result<(String, Option<u64>, Option<u64>, u64), AppError> {
    let mut content = String::new();
    let (mut pt, mut et, mut dur) = (None, None, 0u64);
    while let Some(item) = rx.recv().await {
        match item.map_err(|e| AppError::new(StatusCode::INTERNAL_SERVER_ERROR, e))? {
            StreamItem::Delta(d) => content.push_str(&d),
            StreamItem::Done {
                prompt_tokens,
                eval_tokens,
                elapsed,
            } => {
                pt = prompt_tokens;
                et = eval_tokens;
                dur = ns_dur(elapsed);
            }
        }
    }
    Ok((content, pt, et, dur))
}

async fn pull_model(
    State(st): State<AppState>,
    AnyJson(req): AnyJson<PullRequest>,
) -> Result<Response, AppError> {
    let name = req.name.clone().unwrap_or_else(|| file_stem(&req.file));
    let dest = st.store.path_for(&name);
    let url = pull::hf_url(&req.repo, &req.file, &req.revision);

    if !req.stream {
        pull::download(&st.http, &url, &dest, |_, _| {})
            .await
            .map_err(|e| AppError::new(StatusCode::BAD_GATEWAY, e.to_string()))?;
        return Ok(Json(json!({ "status": "success" })).into_response());
    }

    let (tx, mut rx) = mpsc::unbounded_channel::<PullProgress>();
    let client = st.http.clone();
    let file = req.file.clone();
    tokio::spawn(async move {
        let _ = tx.send(PullProgress {
            status: "pulling manifest".into(),
            total: None,
            completed: None,
        });
        let mut last: u64 = 0;
        let result = pull::download(&client, &url, &dest, |total, completed| {
            let done = matches!(total, Some(t) if completed >= t);
            if !done && completed.saturating_sub(last) < 8 * 1024 * 1024 {
                return;
            }
            last = completed;
            let _ = tx.send(PullProgress {
                status: format!("downloading {file}"),
                total,
                completed: Some(completed),
            });
        })
        .await;
        let final_msg = match result {
            Ok(()) => PullProgress {
                status: "success".into(),
                total: None,
                completed: None,
            },
            Err(e) => PullProgress {
                status: format!("error: {e}"),
                total: None,
                completed: None,
            },
        };
        let _ = tx.send(final_msg);
    });

    let stream = async_stream::stream! {
        while let Some(p) = rx.recv().await {
            yield Ok::<_, std::io::Error>(Bytes::from(to_line(&p)));
        }
    };
    Ok((
        [(header::CONTENT_TYPE, "application/x-ndjson")],
        Body::from_stream(stream),
    )
        .into_response())
}

async fn delete_model(
    State(st): State<AppState>,
    AnyJson(req): AnyJson<DeleteRequest>,
) -> Result<Response, AppError> {
    match st.store.remove(&req.model) {
        Ok(true) => Ok(StatusCode::OK.into_response()),
        Ok(false) => Err(AppError::new(
            StatusCode::NOT_FOUND,
            format!("model '{}' not found", req.model),
        )),
        Err(e) => Err(AppError::new(
            StatusCode::INTERNAL_SERVER_ERROR,
            e.to_string(),
        )),
    }
}

// --- helpers ---

fn ns_dur(d: std::time::Duration) -> u64 {
    d.as_nanos().min(u64::MAX as u128) as u64
}

fn now_rfc3339() -> String {
    chrono::Utc::now().to_rfc3339()
}

fn rfc3339(t: SystemTime) -> String {
    chrono::DateTime::<chrono::Utc>::from(t).to_rfc3339()
}

fn file_stem(file: &str) -> String {
    Path::new(file)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or(file)
        .to_string()
}

fn to_line<T: Serialize>(v: &T) -> String {
    let mut s = serde_json::to_string(v).unwrap_or_else(|_| "{}".into());
    s.push('\n');
    s
}

/// Wrap a byte stream as an `application/x-ndjson` streaming response.
fn ndjson_stream<S>(stream: S) -> Response
where
    S: futures_util::Stream<Item = Result<Bytes, std::io::Error>> + Send + 'static,
{
    (
        [(header::CONTENT_TYPE, "application/x-ndjson")],
        Body::from_stream(stream),
    )
        .into_response()
}
