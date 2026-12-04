# Alembic

Alembic is a lean, **Ollama-compatible local LLM server written in Rust**. It
distills [Ollama](https://github.com/ollama/ollama) down to its essence — a
model store, a Hugging Face downloader, an on-demand inference backend, and an
Ollama-compatible HTTP API — and drives
[llama.cpp](https://github.com/ggml-org/llama.cpp)'s `llama-server` for
inference rather than reimplementing GGML.

It is an independent Rust project, not a fork of Ollama's Go. The API surface is
designed so existing Ollama clients work unchanged; see [Credits](#credits).

> **Not Ollama.** Alembic defaults to `127.0.0.1:11435` — deliberately **not**
> Ollama's `11434` — so it never collides with a co-installed Ollama.

## How it works

```
client ──Ollama API──▶ alembic ──spawns & proxies──▶ llama-server (llama.cpp)
         /api/chat               OpenAI /v1 API         one process per model
```

Alembic owns model management and the Ollama API; the actual token generation is
done by `llama-server`, which Alembic launches on demand (one loopback process
per model), reuses, and unloads once idle.

## Requirements

- Rust (stable) to build.
- **llama.cpp** providing a `llama-server` binary on `PATH` (e.g.
  `pacman -S llama.cpp`, `brew install llama.cpp`, or a local build). Point at a
  specific binary with `--llama-server` / `ALEMBIC_LLAMA_SERVER`.

## Build

```bash
cargo build --release   # target/release/alembic
```

## Use

```bash
# Pull a GGUF from Hugging Face into the model store
alembic pull bartowski/Qwen2.5-7B-Instruct-GGUF Qwen2.5-7B-Instruct-Q4_K_M.gguf

# List / remove
alembic list
alembic rm qwen2.5-7b-instruct-q4_k_m

# Serve the Ollama-compatible API
alembic serve            # 127.0.0.1:11435
```

Models live in `$ALEMBIC_MODELS` (default `~/.alembic/models`); a model's name
is its GGUF file stem.

### HTTP API

```bash
BASE=http://127.0.0.1:11435

curl $BASE/api/tags
curl $BASE/api/version

curl $BASE/api/chat -d '{
  "model": "qwen2.5-7b-instruct-q4_k_m",
  "messages": [{"role":"user","content":"Say hi in one word."}],
  "stream": false
}'

curl $BASE/api/generate -d '{
  "model": "qwen2.5-7b-instruct-q4_k_m",
  "prompt": "The capital of France is",
  "stream": false
}'
```

Implemented endpoints: `GET /`, `GET /api/version`, `GET /api/tags`,
`GET /api/ps`, `POST /api/generate`, `POST /api/chat`, `POST /api/pull`,
`DELETE /api/delete`.

### Differences from Ollama (by design)

This is a distillation, not a clone. Deliberate simplifications:

- **Inference is non-streamed internally.** With `"stream": true` (the default),
  Alembic returns the full content in one chunk followed by the final `done`
  chunk — accumulating clients work; you just don't get token-by-token output.
- **`/api/pull` is Hugging-Face-native.** It takes explicit `repo` and `file`
  fields (not Ollama's registry `model` name), since Alembic pulls GGUF files
  straight from Hugging Face.
- **`options.num_ctx`** is set when a model loads (`--ctx-size` /
  `ALEMBIC_CTX`), not per request.
- Not implemented: registry push, embeddings, `create`/`copy`/`show`, and the
  model Modelfile system.

> **Security.** The API runs inference with no authentication and can spawn
> processes and download files. Keep it bound to loopback. Binding a routable
> address (`ALEMBIC_HOST=0.0.0.0`) exposes it to the network — do that only
> behind your own auth/firewall.

## Configuration

| Flag | Env | Default |
| --- | --- | --- |
| `--host` | `ALEMBIC_HOST` | `127.0.0.1` |
| `--port` | `ALEMBIC_PORT` | `11435` |
| `--models-dir` | `ALEMBIC_MODELS` | `~/.alembic/models` |
| `--llama-server` | `ALEMBIC_LLAMA_SERVER` | `llama-server` |
| `--ctx-size` | `ALEMBIC_CTX` | `4096` |
| `--keep-alive` (serve) | — | `300` (seconds) |

## Credits

Alembic's HTTP API is modeled on [Ollama](https://github.com/ollama/ollama)
© Ollama, used under the MIT License, and inference is performed by
[llama.cpp](https://github.com/ggml-org/llama.cpp). Alembic contains none of
their source — it is an independent Rust implementation. See
[LICENSE](LICENSE).

## License

MIT — see [LICENSE](LICENSE).
