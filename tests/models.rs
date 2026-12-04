//! Tests for the on-disk model store and name parsing.

use std::fs;

use ogre::models::{self, ModelStore};

fn touch(dir: &std::path::Path, name: &str, bytes: usize) {
    fs::write(dir.join(name), vec![0u8; bytes]).unwrap();
}

#[test]
fn lists_only_gguf_sorted() {
    let tmp = tempfile::tempdir().unwrap();
    touch(tmp.path(), "bravo.gguf", 10);
    touch(tmp.path(), "alpha.gguf", 20);
    touch(tmp.path(), "notes.txt", 5);
    let store = ModelStore::new(tmp.path()).unwrap();
    let names: Vec<_> = store.list().into_iter().map(|e| e.name).collect();
    assert_eq!(names, vec!["alpha", "bravo"]);
}

#[test]
fn resolve_ignores_latest_tag() {
    let tmp = tempfile::tempdir().unwrap();
    touch(tmp.path(), "qwen2.5-7b-instruct-q4_k_m.gguf", 42);
    let store = ModelStore::new(tmp.path()).unwrap();
    let e = store
        .resolve("qwen2.5-7b-instruct-q4_k_m:latest")
        .expect("resolves with :latest stripped");
    assert_eq!(e.size, 42);
    assert!(store.resolve("does-not-exist").is_none());
}

#[test]
fn resolve_matches_sanitized_name() {
    let tmp = tempfile::tempdir().unwrap();
    // `pull --name "my model"` stores it sanitized as my_model.gguf.
    touch(tmp.path(), "my_model.gguf", 7);
    let store = ModelStore::new(tmp.path()).unwrap();
    assert!(
        store.resolve("my model").is_some(),
        "sanitized name resolves"
    );
    assert!(store.resolve("my_model").is_some(), "exact stem resolves");
    assert!(
        store.resolve("my model:latest").is_some(),
        "sanitized name with a tag resolves"
    );
}

#[test]
fn remove_reports_presence() {
    let tmp = tempfile::tempdir().unwrap();
    touch(tmp.path(), "gone.gguf", 1);
    let store = ModelStore::new(tmp.path()).unwrap();
    assert!(store.remove("gone").unwrap());
    assert!(!store.remove("gone").unwrap());
}

#[test]
fn parses_param_size_and_quant() {
    assert_eq!(models::parse_quant("Qwen2.5-7B-Instruct-Q4_K_M"), "Q4_K_M");
    assert_eq!(
        models::parse_parameter_size("Qwen2.5-7B-Instruct-Q4_K_M"),
        "7B"
    );
    assert_eq!(models::parse_parameter_size("llama-3.2-3b-instruct"), "3B");
    assert_eq!(models::parse_quant("model-f16"), "F16");
    assert_eq!(models::parse_parameter_size("nomic-embed-text"), "");
    assert_eq!(models::parse_quant("plain-model"), "");
}

#[test]
fn synthetic_digest_is_stable_and_shaped() {
    let a = models::synthetic_digest("m", 100);
    let b = models::synthetic_digest("m", 100);
    let c = models::synthetic_digest("m", 101);
    assert_eq!(a, b);
    assert_ne!(a, c);
    assert!(a.starts_with("sha256:"));
    assert_eq!(a.len(), "sha256:".len() + 64);
}
