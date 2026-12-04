//! Downloading GGUF models from Hugging Face.

use std::path::Path;

use anyhow::{anyhow, Context, Result};
use futures_util::StreamExt;
use tokio::io::AsyncWriteExt;

/// Build the Hugging Face `resolve` URL for a GGUF file.
///
/// `repo` is `owner/name` (e.g. `bartowski/Qwen2.5-7B-Instruct-GGUF`), `file`
/// is the GGUF filename, `revision` is a branch/tag/commit (usually `main`).
pub fn hf_url(repo: &str, file: &str, revision: &str) -> String {
    format!("https://huggingface.co/{repo}/resolve/{revision}/{file}")
}

/// Download `url` to `dest` (atomically, via a `.part` sidecar), invoking
/// `on_progress(total, completed)` as bytes arrive. `total` is `None` when the
/// server sends no `Content-Length`.
pub async fn download<F>(
    client: &reqwest::Client,
    url: &str,
    dest: &Path,
    mut on_progress: F,
) -> Result<()>
where
    F: FnMut(Option<u64>, u64),
{
    let resp = client
        .get(url)
        .send()
        .await
        .with_context(|| format!("requesting {url}"))?;
    if !resp.status().is_success() {
        return Err(anyhow!("download failed: HTTP {} for {url}", resp.status()));
    }
    let total = resp.content_length();
    let part = dest.with_extension("gguf.part");

    // Stream to a `.part` sidecar; on any failure remove it so a flaky pull
    // never leaves a partial file behind.
    let outcome = async {
        let mut file = tokio::fs::File::create(&part)
            .await
            .with_context(|| format!("creating {}", part.display()))?;
        let mut completed: u64 = 0;
        let mut stream = resp.bytes_stream();
        while let Some(chunk) = stream.next().await {
            let chunk = chunk.context("reading download stream")?;
            file.write_all(&chunk).await.context("writing model file")?;
            completed += chunk.len() as u64;
            on_progress(total, completed);
        }
        file.flush().await?;
        drop(file);
        tokio::fs::rename(&part, dest)
            .await
            .with_context(|| format!("finalizing {}", dest.display()))?;
        Ok::<(), anyhow::Error>(())
    }
    .await;

    if outcome.is_err() {
        let _ = tokio::fs::remove_file(&part).await;
    }
    outcome
}
