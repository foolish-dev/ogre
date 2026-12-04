//! In-process tests for the HTTP API (via tower's oneshot; no network port).

use std::fs;
use std::sync::Arc;

use axum::body::{to_bytes, Body};
use axum::http::{Request, StatusCode};
use ogre::backend::LlamaBackend;
use ogre::models::ModelStore;
use ogre::server::{app, AppState};
use serde_json::{json, Value};
use tower::ServiceExt;

fn state_with_models(files: &[(&str, usize)]) -> (AppState, tempfile::TempDir) {
    let tmp = tempfile::tempdir().unwrap();
    for (name, size) in files {
        fs::write(tmp.path().join(name), vec![0u8; *size]).unwrap();
    }
    let store = ModelStore::new(tmp.path()).unwrap();
    let state = AppState {
        store: Arc::new(store),
        // A bogus binary is fine: these tests never reach inference.
        backend: Arc::new(LlamaBackend::new("ogre-no-such-llama-server", 4096)),
        http: reqwest::Client::new(),
        version: "9.9.9",
    };
    (state, tmp)
}

async fn call(
    state: AppState,
    method: &str,
    uri: &str,
    body: Option<Value>,
) -> (StatusCode, Value) {
    let req = Request::builder().method(method).uri(uri);
    let req = match body {
        Some(b) => req
            .header("content-type", "application/json")
            .body(Body::from(b.to_string()))
            .unwrap(),
        None => req.body(Body::empty()).unwrap(),
    };
    let resp = app(state).oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = to_bytes(resp.into_body(), 1 << 20).await.unwrap();
    let val: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    (status, val)
}

#[tokio::test]
async fn root_banner() {
    let (state, _tmp) = state_with_models(&[]);
    let resp = app(state)
        .oneshot(Request::builder().uri("/").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let bytes = to_bytes(resp.into_body(), 1 << 20).await.unwrap();
    assert_eq!(&bytes[..], b"Ogre is running");
}

#[tokio::test]
async fn version_reports() {
    let (state, _tmp) = state_with_models(&[]);
    let (status, body) = call(state, "GET", "/api/version", None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["version"], "9.9.9");
}

#[tokio::test]
async fn tags_lists_installed_models() {
    let (state, _tmp) = state_with_models(&[("qwen2.5-7b-instruct-q4_k_m.gguf", 123)]);
    let (status, body) = call(state, "GET", "/api/tags", None).await;
    assert_eq!(status, StatusCode::OK);
    let models = body["models"].as_array().unwrap();
    assert_eq!(models.len(), 1);
    let m = &models[0];
    assert_eq!(m["name"], "qwen2.5-7b-instruct-q4_k_m");
    assert_eq!(m["size"], 123);
    assert_eq!(m["details"]["format"], "gguf");
    assert_eq!(m["details"]["quantization_level"], "Q4_K_M");
    assert_eq!(m["details"]["parameter_size"], "7B");
    assert!(m["digest"].as_str().unwrap().starts_with("sha256:"));
}

#[tokio::test]
async fn ps_empty_when_nothing_loaded() {
    let (state, _tmp) = state_with_models(&[]);
    let (status, body) = call(state, "GET", "/api/ps", None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["models"].as_array().unwrap().len(), 0);
}

#[tokio::test]
async fn show_returns_details_or_404() {
    let (state, _tmp) = state_with_models(&[("llama-3.2-3b-instruct-q4_k_m.gguf", 55)]);
    let (status, body) = call(
        state.clone(),
        "POST",
        "/api/show",
        Some(json!({ "model": "llama-3.2-3b-instruct-q4_k_m" })),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["details"]["quantization_level"], "Q4_K_M");
    assert_eq!(body["details"]["parameter_size"], "3B");
    assert_eq!(body["size"], 55);

    let (status, _) = call(state, "POST", "/api/show", Some(json!({ "name": "ghost" }))).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn generate_unknown_model_404() {
    let (state, _tmp) = state_with_models(&[]);
    let (status, body) = call(
        state,
        "POST",
        "/api/generate",
        Some(json!({ "model": "ghost", "prompt": "hi" })),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert!(body["error"].as_str().unwrap().contains("not found"));
}

#[tokio::test]
async fn chat_unknown_model_404() {
    let (state, _tmp) = state_with_models(&[]);
    let (status, _) = call(
        state,
        "POST",
        "/api/chat",
        Some(json!({ "model": "ghost", "messages": [{"role":"user","content":"hi"}] })),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn delete_roundtrip() {
    let (state, _tmp) = state_with_models(&[("tmp-model.gguf", 10)]);
    // Present → 200.
    let (status, _) = call(
        state.clone(),
        "DELETE",
        "/api/delete",
        Some(json!({ "model": "tmp-model" })),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    // Gone → 404 (and accepts the `name` alias).
    let (status, _) = call(
        state,
        "DELETE",
        "/api/delete",
        Some(json!({ "name": "tmp-model" })),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn accepts_json_without_content_type_header() {
    // Ollama accepts a bare `curl -d '{...}'` (no Content-Type); so must we.
    let (state, _tmp) = state_with_models(&[("bare-model.gguf", 9)]);
    let req = Request::builder()
        .method("POST")
        .uri("/api/show")
        .body(Body::from(r#"{"model":"bare-model"}"#))
        .unwrap();
    let resp = app(state.clone()).oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    // Malformed JSON → Ollama-style 400 { "error": ... }.
    let req = Request::builder()
        .method("POST")
        .uri("/api/show")
        .body(Body::from("{not json"))
        .unwrap();
    let resp = app(state).oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    let bytes = to_bytes(resp.into_body(), 1 << 20).await.unwrap();
    let v: Value = serde_json::from_slice(&bytes).unwrap();
    assert!(v["error"].as_str().unwrap().contains("invalid JSON"));
}
