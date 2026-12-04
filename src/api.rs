//! Request/response types for the Ollama-compatible HTTP API.
//!
//! Field names mirror the upstream Ollama API so that existing Ollama clients
//! work unchanged. Fields Ogre does not act on (e.g. `template`, `raw`,
//! `images`, `think`, `tools`) are accepted and ignored rather than rejected.

use serde::{Deserialize, Serialize};
use serde_json::Value;

fn default_true() -> bool {
    true
}

/// Sampling options (`options` object in Ollama requests). All optional.
#[derive(Debug, Default, Clone, Deserialize)]
pub struct Options {
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<i32>,
    pub seed: Option<i64>,
    /// Max tokens to generate (Ollama's `num_predict` → llama `max_tokens`).
    pub num_predict: Option<i32>,
    pub stop: Option<Vec<String>>,
    /// Context window; applied at model-load time, not per request (see README).
    pub num_ctx: Option<u32>,
}

/// `POST /api/generate` request.
#[derive(Debug, Deserialize)]
pub struct GenerateRequest {
    pub model: String,
    #[serde(default)]
    pub prompt: String,
    #[serde(default)]
    pub system: Option<String>,
    #[serde(default = "default_true")]
    pub stream: bool,
    #[serde(default)]
    pub options: Options,
    #[serde(default)]
    pub format: Option<Value>,
}

/// A chat message. `role` is one of `system`/`user`/`assistant`/`tool`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Message {
    pub role: String,
    #[serde(default)]
    pub content: String,
}

/// `POST /api/chat` request.
#[derive(Debug, Deserialize)]
pub struct ChatRequest {
    pub model: String,
    #[serde(default)]
    pub messages: Vec<Message>,
    #[serde(default = "default_true")]
    pub stream: bool,
    #[serde(default)]
    pub options: Options,
    #[serde(default)]
    pub format: Option<Value>,
}

/// `POST /api/generate` response (one streamed chunk or the single final object).
#[derive(Debug, Serialize)]
pub struct GenerateResponse {
    pub model: String,
    pub created_at: String,
    pub response: String,
    pub done: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub done_reason: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_duration: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_eval_count: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub eval_count: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub eval_duration: Option<u64>,
}

/// `POST /api/chat` response (one streamed chunk or the single final object).
#[derive(Debug, Serialize)]
pub struct ChatResponse {
    pub model: String,
    pub created_at: String,
    pub message: Message,
    pub done: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub done_reason: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_duration: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_eval_count: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub eval_count: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub eval_duration: Option<u64>,
}

/// `GET /api/tags` response.
#[derive(Debug, Serialize)]
pub struct TagsResponse {
    pub models: Vec<ModelInfo>,
}

/// One entry in `/api/tags` or `/api/ps`.
#[derive(Debug, Serialize)]
pub struct ModelInfo {
    pub name: String,
    pub model: String,
    pub modified_at: String,
    pub size: u64,
    pub digest: String,
    pub details: ModelDetails,
}

/// The `details` sub-object of a model entry.
#[derive(Debug, Serialize)]
pub struct ModelDetails {
    pub parent_model: String,
    pub format: String,
    pub family: String,
    pub families: Vec<String>,
    pub parameter_size: String,
    pub quantization_level: String,
}

/// `GET /api/ps` response (currently-loaded models).
#[derive(Debug, Serialize)]
pub struct PsResponse {
    pub models: Vec<PsModel>,
}

#[derive(Debug, Serialize)]
pub struct PsModel {
    pub name: String,
    pub model: String,
}

/// `POST /api/pull` request.
///
/// This diverges from Ollama's registry-oriented `model` field: Ogre pulls
/// GGUF files directly from Hugging Face, so it takes an explicit `repo` and
/// `file`.
#[derive(Debug, Deserialize)]
pub struct PullRequest {
    pub repo: String,
    pub file: String,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default = "default_revision")]
    pub revision: String,
    #[serde(default = "default_true")]
    pub stream: bool,
}

fn default_revision() -> String {
    "main".to_string()
}

/// One `POST /api/pull` progress object.
#[derive(Debug, Serialize)]
pub struct PullProgress {
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub completed: Option<u64>,
}

/// `DELETE /api/delete` request.
#[derive(Debug, Deserialize)]
pub struct DeleteRequest {
    /// Accept either `model` (Ollama's field) or `name`.
    #[serde(alias = "name")]
    pub model: String,
}

/// `POST /api/show` request.
#[derive(Debug, Deserialize)]
pub struct ShowRequest {
    #[serde(alias = "name")]
    pub model: String,
}
