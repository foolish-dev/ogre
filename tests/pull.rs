//! Tests for Hugging Face URL construction.

use alembic::pull::hf_url;

#[test]
fn builds_resolve_url() {
    assert_eq!(
        hf_url("bartowski/Qwen2.5-7B-Instruct-GGUF", "Qwen2.5-7B-Instruct-Q4_K_M.gguf", "main"),
        "https://huggingface.co/bartowski/Qwen2.5-7B-Instruct-GGUF/resolve/main/Qwen2.5-7B-Instruct-Q4_K_M.gguf"
    );
}

#[test]
fn honors_revision() {
    assert_eq!(
        hf_url("owner/repo", "model.gguf", "abc123"),
        "https://huggingface.co/owner/repo/resolve/abc123/model.gguf"
    );
}
