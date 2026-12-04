<p align="center">
  <img src="assets/banner.png" alt="Ogre — Ollama-compatible local LLM server in Rust, powered by llama.cpp" width="820">
</p>

# Ogre

Ogre is a lean, **Ollama-compatible local LLM server written in Rust**. It
distills [Ollama](https://github.com/ollama/ollama) down to its essence — a
model store, a Hugging Face downloader, an on-demand inference backend, and an
Ollama-compatible HTTP API — and drives
[llama.cpp](https://github.com/ggml-org/llama.cpp)'s `llama-server` for
inference rather than reimplementing GGML.

It is an independent Rust project, not a fork of Ollama's Go. The API surface is
designed so existing Ollama clients work unchanged; see [Credits](#credits).

> **Not Ollama.** Ogre defaults to `127.0.0.1:11435` — deliberately **not**
> Ollama's `11434` — so it never collides with a co-installed Ollama.

## How it works

```
client ──Ollama API──▶ ogre ──spawns & proxies──▶ llama-server (llama.cpp)
         /api/chat               OpenAI /v1 API         one process per model
```

Ogre owns model management and the Ollama API; the actual token generation is
done by `llama-server`, which Ogre launches on demand (one loopback process
per model), reuses, and unloads once idle.

## Requirements

- Rust (stable) to build.
- **llama.cpp** providing a `llama-server` binary on `PATH` (e.g.
  `pacman -S llama.cpp`, `brew install llama.cpp`, or a local build). Point at a
  specific binary with `--llama-server` / `OGRE_LLAMA_SERVER`.

## Build

```bash
cargo build --release   # target/release/ogre
```

## Use

```bash
# Pull a GGUF from Hugging Face into the model store
ogre pull bartowski/Qwen2.5-7B-Instruct-GGUF Qwen2.5-7B-Instruct-Q4_K_M.gguf

# List / remove
ogre list
ogre rm qwen2.5-7b-instruct-q4_k_m

# Serve the Ollama-compatible API
ogre serve            # 127.0.0.1:11435
```

Models live in `$OGRE_MODELS` (default `~/.ogre/models`); a model's name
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

Streaming works token-by-token: with `"stream": true` (the default), chat and
generate proxy llama.cpp's SSE stream as Ollama-style NDJSON chunks.

Implemented endpoints: `GET /`, `GET /api/version`, `GET /api/tags`,
`POST /api/show`, `GET /api/ps`, `POST /api/generate`, `POST /api/chat`,
`POST /api/pull`, `DELETE /api/delete`.

Interactive chat from the CLI (talks to a running server):

```bash
ogre run qwen2.5-7b-instruct-q4_k_m
```

### Differences from Ollama (by design)

This is a distillation, not a clone. Deliberate simplifications:

- **`/api/pull` is Hugging-Face-native.** It takes explicit `repo` and `file`
  fields (not Ollama's registry `model` name), since Ogre pulls GGUF files
  straight from Hugging Face.
- **`options.num_ctx`** is set when a model loads (`--ctx-size` /
  `OGRE_CTX`), not per request.
- **`/api/show`** reports the details Ogre can infer from the GGUF (size,
  quantization, parameter size); it does not synthesize a Modelfile/template.
- Not implemented: registry push, embeddings, `create`/`copy`, and the model
  Modelfile system.

> **Security.** The API runs inference with no authentication and can spawn
> processes and download files. Keep it bound to loopback. Binding a routable
> address (`OGRE_HOST=0.0.0.0`) exposes it to the network — do that only
> behind your own auth/firewall.

## Configuration

| Flag | Env | Default |
| --- | --- | --- |
| `--host` | `OGRE_HOST` | `127.0.0.1` |
| `--port` | `OGRE_PORT` | `11435` |
| `--models-dir` | `OGRE_MODELS` | `~/.ogre/models` |
| `--llama-server` | `OGRE_LLAMA_SERVER` | `llama-server` |
| `--ctx-size` | `OGRE_CTX` | `4096` |
| `--keep-alive` (serve) | — | `300` (seconds) |

## Credits

Ogre's HTTP API is modeled on [Ollama](https://github.com/ollama/ollama)
© Ollama, used under the MIT License, and inference is performed by
[llama.cpp](https://github.com/ggml-org/llama.cpp). Ogre contains none of
their source — it is an independent Rust implementation. See
[LICENSE](LICENSE).

## License

MIT — see [LICENSE](LICENSE).
