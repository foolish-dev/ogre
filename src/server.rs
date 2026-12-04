//! The Ollama-compatible HTTP API (axum).

use std::path::Path;
use std::sync::Arc;
use std::time::SystemTime;

use axum::body::{Body, Bytes};
use axum::extract::State;
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use serde::Serialize;
use serde_json::json;
use tokio::sync::mpsc;

use crate::api::*;
use crate::backend::{Completion, LlamaBackend};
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
        .route("/api/ps", get(ps))
        .route("/api/generate", post(generate))
        .route("/api/chat", post(chat))
        .route("/api/pull", post(pull_model))
        .route("/api/delete", delete(delete_model))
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

async fn root() -> &'static str {
    "Alembic is running"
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
    Json(req): Json<GenerateRequest>,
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
    let c = st
        .backend
        .generate(&entry.name, &entry.path, &prompt, &req.options, &req.format)
        .await?;
    let created = now_rfc3339();
    let final_obj = GenerateResponse {
        model: req.model.clone(),
        created_at: created.clone(),
        response: if req.stream {
            String::new()
        } else {
            c.content.clone()
        },
        done: true,
        done_reason: Some("stop".into()),
        total_duration: Some(ns(&c)),
        prompt_eval_count: c.prompt_tokens,
        eval_count: c.eval_tokens,
        eval_duration: Some(ns(&c)),
    };
    if req.stream {
        let chunk = GenerateResponse {
            model: req.model,
            created_at: created,
            response: c.content,
            done: false,
            done_reason: None,
            total_duration: None,
            prompt_eval_count: None,
            eval_count: None,
            eval_duration: None,
        };
        Ok(ndjson(vec![to_line(&chunk), to_line(&final_obj)]))
    } else {
        Ok(Json(final_obj).into_response())
    }
}

async fn chat(
    State(st): State<AppState>,
    Json(req): Json<ChatRequest>,
) -> Result<Response, AppError> {
    let entry = st.store.resolve(&req.model).ok_or_else(|| {
        AppError::new(
            StatusCode::NOT_FOUND,
            format!("model '{}' not found", req.model),
        )
    })?;
    let c = st
        .backend
        .chat(
            &entry.name,
            &entry.path,
            &req.messages,
            &req.options,
            &req.format,
        )
        .await?;
    let created = now_rfc3339();
    let final_obj = ChatResponse {
        model: req.model.clone(),
        created_at: created.clone(),
        message: Message {
            role: "assistant".into(),
            content: if req.stream {
                String::new()
            } else {
                c.content.clone()
            },
        },
        done: true,
        done_reason: Some("stop".into()),
        total_duration: Some(ns(&c)),
        prompt_eval_count: c.prompt_tokens,
        eval_count: c.eval_tokens,
        eval_duration: Some(ns(&c)),
    };
    if req.stream {
        let chunk = ChatResponse {
            model: req.model,
            created_at: created,
            message: Message {
                role: "assistant".into(),
                content: c.content,
            },
            done: false,
            done_reason: None,
            total_duration: None,
            prompt_eval_count: None,
            eval_count: None,
            eval_duration: None,
        };
        Ok(ndjson(vec![to_line(&chunk), to_line(&final_obj)]))
    } else {
        Ok(Json(final_obj).into_response())
    }
}

async fn pull_model(
    State(st): State<AppState>,
    Json(req): Json<PullRequest>,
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
    Json(req): Json<DeleteRequest>,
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

fn ns(c: &Completion) -> u64 {
    c.elapsed.as_nanos().min(u64::MAX as u128) as u64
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

fn ndjson(lines: Vec<String>) -> Response {
    let stream = futures_util::stream::iter(
        lines
            .into_iter()
            .map(|l| Ok::<_, std::io::Error>(Bytes::from(l))),
    );
    (
        [(header::CONTENT_TYPE, "application/x-ndjson")],
        Body::from_stream(stream),
    )
        .into_response()
}
