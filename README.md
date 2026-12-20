<p align="center">
  <img src="assets/banner.png" alt="Ogre — Ollama-compatible local LLM server in Rust, powered by llama.cpp" width="820">
</p>

# Ogre

A lean, Ollama-compatible local LLM server in Rust, powered by llama.cpp.

[![ci](https://github.com/foolish-dev/ogre/actions/workflows/ci.yml/badge.svg)](https://github.com/foolish-dev/ogre/actions/workflows/ci.yml)
[![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Ogre distills [Ollama](https://github.com/ollama/ollama) down to its essence — a
model store, a Hugging Face downloader, an on-demand inference backend, and an
Ollama-compatible HTTP API — and drives
[llama.cpp](https://github.com/ggml-org/llama.cpp)'s `llama-server` for
inference rather than reimplementing GGML.

It is an independent Rust project, not a fork of Ollama's Go. The API surface is
shaped so existing Ollama clients work unchanged; see [Credits](#credits).

> **Not Ollama.** Ogre defaults to `127.0.0.1:11435` — deliberately **not**
> Ollama's `11434` — so it never collides with a co-installed Ollama.

## How it works

```
client ──Ollama API──▶ ogre ──spawns & proxies──▶ llama-server (llama.cpp)
         /api/chat               OpenAI /v1 API         one process per model
```

Ogre owns model management and the Ollama API; token generation is done by
`llama-server`, which Ogre launches on demand (one loopback process per model),
reuses, and unloads once idle.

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

# Open the dashboard (in another terminal)
ogre

# Start a coding agent on a model
ogre launch teleia qwen2.5-7b-instruct-q4_k_m
ogre launch claude qwen2.5-7b-instruct-q4_k_m -- --continue
```

| Subcommand | Purpose |
| --- | --- |
| *(none)* / `tui` | Open the terminal dashboard for a running server. |
| `serve` | Start the HTTP server. |
| `pull <repo> <file> [--name N] [--revision R]` | Download a GGUF from Hugging Face. `--revision` defaults to `main`. |
| `list` | List installed models. |
| `rm <name>` | Remove an installed model. |
| `run <model>` | Chat interactively with a model on a running server. |
| `launch <teleia\|claude> <model> [-- args]` | Start a coding agent on a model, aimed at a running server; `args` go to the agent. |

`launch teleia` runs `teleia --model <name> --base-url http://<host>:<port>/v1
--no-pull` (the OpenAI relay). `launch claude` runs [Claude Code](https://claude.com/claude-code)
against the Anthropic relay: `ANTHROPIC_BASE_URL` is the server, every model tier
(`ANTHROPIC_MODEL`, the small/fast model, the Opus/Sonnet/Haiku aliases and the
subagent model) is the chosen model, `ANTHROPIC_AUTH_TOKEN` is a placeholder and
`ANTHROPIC_API_KEY` is blanked so a real key is never sent to the local server.
Claude Code's system prompt is long, so expect a slow first turn on CPU.

Models live in `$OGRE_MODELS` (default `~/.ogre/models`); a model's name is its
GGUF file stem.

### TUI

`ogre` with no subcommand (or `ogre tui`) opens a [ratatui](https://ratatui.rs)
dashboard for a running `ogre serve`. It talks only to the HTTP API, so it works
against any ogre server `--host`/`--port` point it at.

| Tab | What it does | Keys |
| --- | --- | --- |
| **1 Models** | Installed models with size, quant and params; loaded ones marked. | `↑↓`/`jk` select · `enter` chat · `t` teleia · `c` claude · `p` pull · `d` delete · `r` refresh |
| **2 Running** | Models with a live `llama-server` (from `/api/ps`). | `r` refresh |
| **3 Chat** | Streaming chat with the selected model, kept as a conversation. | `enter` send · `esc` stop · `pgup`/`pgdn` scroll · `ctrl-l` new |

`t` hands the terminal to [teleia](https://github.com/foolish-dev/teleia), the
coding agent, on the selected model, and `c` to Claude Code — each exactly as
`ogre launch` starts it. Quit the agent to come back to the dashboard. The agent
must be on `PATH`.

`p` takes `<hf-repo> <file.gguf> [local-name]` and shows the download as a
progress bar. `tab`/`shift-tab` switch tabs everywhere; `q` quits outside Chat,
`ctrl-c` anywhere. Both lists re-poll every two seconds, and the header shows
whether the server is reachable.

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

With `"stream": true` (the default), chat and generate proxy llama.cpp's SSE
stream as Ollama-style NDJSON chunks.

Implemented endpoints: `GET /`, `GET /api/version`, `GET /api/tags`,
`POST /api/show`, `GET /api/ps`, `POST /api/generate`, `POST /api/chat`,
`POST /api/pull`, `DELETE /api/delete`, the OpenAI-compatible
`POST /v1/chat/completions`, and the Anthropic-compatible `POST /v1/messages`
and `POST /v1/messages/count_tokens`.

`/v1/chat/completions` is relayed verbatim to the model's `llama-server` (only
`model` is rewritten to the store name), so tool calling (`tools`,
`tool_choice`, streamed `tool_calls`) and SSE streaming work exactly as in
llama.cpp. OpenAI-API agents such as teleia can point their base URL at
`http://127.0.0.1:11435/v1`. Errors use OpenAI's `{"error": {"message", "type"}}`
shape. The Ollama-style `/api/chat` does not support tools.

`/v1/messages` and `/v1/messages/count_tokens` are relayed the same way to
llama-server's own Anthropic Messages endpoints, so Anthropic-API clients such
as Claude Code can set `ANTHROPIC_BASE_URL=http://127.0.0.1:11435` (see
`ogre launch claude`). Errors use Anthropic's
`{"type": "error", "error": {"type", "message"}}` shape.

### Differences from Ollama (by design)

This is a distillation, not a clone. Deliberate simplifications:

- **`/api/pull` is Hugging-Face-native.** It takes explicit `repo` and `file`
  fields (not Ollama's registry `model` name); Ogre pulls GGUF files straight
  from `huggingface.co/<repo>/resolve/<revision>/<file>`.
- **`options.num_ctx`** is set when a model loads (`--ctx-size` / `OGRE_CTX`),
  not per request.
- **`/api/show`** reports the details Ogre can infer from the GGUF (size,
  quantization, parameter size) plus `parameters: "num_ctx <OGRE_CTX>"`; it
  does not synthesize a Modelfile/template.
- Not implemented: registry push, embeddings, `create`/`copy`, and the Modelfile
  system.

## Security

The API runs inference with no authentication and can spawn processes and
download files. Keep it bound to loopback. Binding a routable address
(`OGRE_HOST=0.0.0.0`) exposes it to the network — do that only behind your own
auth/firewall.

## Configuration

| Flag | Env | Default |
| --- | --- | --- |
| `--models-dir` | `OGRE_MODELS` | `~/.ogre/models` |
| `--llama-server` | `OGRE_LLAMA_SERVER` | `llama-server` |
| `--ctx-size` | `OGRE_CTX` | `4096` |
| `--host` (serve / run / tui) | `OGRE_HOST` | `127.0.0.1` |
| `--port` (serve / run / tui) | `OGRE_PORT` | `11435` |
| `--keep-alive` (serve) | — | `300` (seconds) |

`--models-dir`, `--llama-server` and `--ctx-size` are global flags. When no home
directory is known, the model store falls back to `./models`.

### Per-model context

A single large model may need a smaller window than the global `OGRE_CTX` the
rest of your models (and clients) rely on. Drop a `<model>.json` sidecar next to
its GGUF in the model store to pin it:

```json
// ~/.ogre/models/hf.co_FoolDev_Legion-35B-A3B-MONK.json
{ "ctx_size": 32768 }
```

Its `llama-server` then loads with that `-c` instead of `OGRE_CTX`, and
`/api/show` reports the per-model `num_ctx`. Unknown fields are ignored; a
missing or malformed sidecar falls back to the global default.

## Development

CI (`.github/workflows/ci.yml`) runs on stable Rust:

```bash
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo test --locked
```

## Credits

Ogre's HTTP API is modeled on [Ollama](https://github.com/ollama/ollama)
© Ollama, used under the MIT License, and inference is performed by
[llama.cpp](https://github.com/ggml-org/llama.cpp). Ogre contains none of their
source — it is an independent Rust implementation.

## License

MIT — see [LICENSE](LICENSE).
