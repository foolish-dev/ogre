//! The TUI's HTTP client against a real ogre server on an ephemeral port.

use std::fs;
use std::sync::Arc;

use axum::routing::post;
use axum::Router;
use ogre::backend::LlamaBackend;
use ogre::models::ModelStore;
use ogre::server::{app, AppState};
use ogre::tui::client::{ChatMessage, Client};

/// Serve `router` on 127.0.0.1:<random> and return a client for it.
async fn spawn(router: Router) -> Client {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
    Client::new("127.0.0.1", port)
}

async fn ogre_with(files: &[&str], llama: &str) -> (Client, tempfile::TempDir) {
    let tmp = tempfile::tempdir().unwrap();
    for name in files {
        fs::write(tmp.path().join(name), vec![0u8; 8]).unwrap();
    }
    let state = AppState {
        store: Arc::new(ModelStore::new(tmp.path()).unwrap()),
        backend: Arc::new(LlamaBackend::new(llama, 4096)),
        http: reqwest::Client::new(),
        version: "9.9.9",
    };
    (spawn(app(state)).await, tmp)
}

#[tokio::test]
async fn tags_ps_and_delete() {
    let (client, _tmp) = ogre_with(&["Qwen2.5-7B-Q4_K_M.gguf"], "ogre-no-such-llama-server").await;
    let models = client.tags().await.unwrap();
    assert_eq!(models.len(), 1);
    assert_eq!(models[0].name, "Qwen2.5-7B-Q4_K_M");
    assert_eq!(models[0].details.quantization_level, "Q4_K_M");
    assert!(client.ps().await.unwrap().is_empty());

    client.delete("Qwen2.5-7B-Q4_K_M").await.unwrap();
    assert!(client.tags().await.unwrap().is_empty());
    let err = client.delete("Qwen2.5-7B-Q4_K_M").await.unwrap_err();
    assert!(err.to_string().contains("not found"), "{err}");
}

#[tokio::test]
async fn chat_streams_to_done() {
    let fake = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/fake-llama-server"
    );
    let (client, _tmp) = ogre_with(&["m.gguf"], fake).await;
    // The fake backend echoes the request without content, so this proves the
    // stream is read through to `done` and the model shows as loaded after.
    let mut tokens = Vec::new();
    client
        .chat("m", &[ChatMessage::user("hi")], |t| {
            tokens.push(t.to_string())
        })
        .await
        .unwrap();
    assert_eq!(client.ps().await.unwrap(), vec!["m".to_string()]);
}

#[tokio::test]
async fn chat_with_unknown_model_errors() {
    let (client, _tmp) = ogre_with(&[], "ogre-no-such-llama-server").await;
    let err = client
        .chat("nope", &[ChatMessage::user("hi")], |_| {})
        .await
        .unwrap_err();
    assert!(err.to_string().contains("404"), "{err}");
}

/// A stand-in `/api/pull` that streams fixed NDJSON lines, so pull handling is
/// tested without downloading from Hugging Face.
async fn pull_stub(lines: &'static str) -> Client {
    spawn(Router::new().route("/api/pull", post(move || async move { lines }))).await
}

#[tokio::test]
async fn pull_reports_progress_then_success() {
    let client = pull_stub(concat!(
        "{\"status\":\"pulling manifest\"}\n",
        "{\"status\":\"downloading f.gguf\",\"total\":100,\"completed\":50}\n",
        "{\"status\":\"success\"}\n",
    ))
    .await;
    let mut seen = Vec::new();
    client
        .pull("o/r", "f.gguf", None, |p| seen.push(p.completed))
        .await
        .unwrap();
    assert_eq!(seen, vec![None, Some(50)]);
}

#[tokio::test]
async fn pull_surfaces_server_errors_and_truncation() {
    let client = pull_stub("{\"status\":\"error: 404 from hf\"}\n").await;
    let err = client
        .pull("o/r", "f.gguf", None, |_| {})
        .await
        .unwrap_err();
    assert_eq!(err.to_string(), "404 from hf");

    let client = pull_stub("{\"status\":\"pulling manifest\"}\n").await;
    let err = client
        .pull("o/r", "f.gguf", None, |_| {})
        .await
        .unwrap_err();
    assert!(err.to_string().contains("before it finished"), "{err}");
}

#[tokio::test]
async fn unreachable_server_is_an_error_not_a_hang() {
    // Bind then drop, so nothing listens on the port.
    let port = {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        l.local_addr().unwrap().port()
    };
    let client = Client::new("127.0.0.1", port);
    assert!(client.tags().await.is_err());
    assert!(client.ps().await.is_err());
}
