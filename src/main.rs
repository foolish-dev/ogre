//! Ogre command-line entry point.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use futures_util::StreamExt;
use ogre::backend::LlamaBackend;
use ogre::config::{default_models_dir, Config};
use ogre::launch::{self, Agent};
use ogre::models::{self, ModelStore};
use ogre::pull;
use ogre::server::{app, AppState};
use serde_json::{json, Value};

const VERSION: &str = env!("CARGO_PKG_VERSION");

#[derive(Parser)]
#[command(
    name = "ogre",
    version,
    about = "A lean, Ollama-compatible local LLM server in Rust, powered by llama.cpp"
)]
struct Cli {
    /// Model directory (default: $OGRE_MODELS, else ~/.ogre/models).
    #[arg(long, env = "OGRE_MODELS", global = true)]
    models_dir: Option<PathBuf>,
    /// The llama.cpp server binary used for inference.
    #[arg(
        long,
        env = "OGRE_LLAMA_SERVER",
        default_value = "llama-server",
        global = true
    )]
    llama_server: String,
    /// Context window passed to llama-server on load.
    #[arg(long, env = "OGRE_CTX", default_value_t = 4096, global = true)]
    ctx_size: u32,
    /// With no subcommand, ogre opens the TUI dashboard (same as `ogre tui`).
    #[command(subcommand)]
    cmd: Option<Cmd>,
}

#[derive(Subcommand)]
enum Cmd {
    /// Start the HTTP server.
    Serve {
        /// Address to bind (loopback by default — do not expose this
        /// unauthenticated server without your own auth/firewall).
        #[arg(long, env = "OGRE_HOST", default_value = "127.0.0.1")]
        host: String,
        /// Port to bind (NOT 11434, to avoid colliding with Ollama).
        #[arg(long, env = "OGRE_PORT", default_value_t = 11435)]
        port: u16,
        /// Idle seconds before a loaded model is unloaded.
        #[arg(long, default_value_t = 300)]
        keep_alive: u64,
    },
    /// Download a GGUF model from Hugging Face.
    Pull {
        /// Hugging Face repo, e.g. bartowski/Qwen2.5-7B-Instruct-GGUF.
        repo: String,
        /// GGUF filename within the repo.
        file: String,
        /// Local name for the model (default: the file's stem).
        #[arg(long)]
        name: Option<String>,
        /// Branch, tag, or commit to pull from.
        #[arg(long, default_value = "main")]
        revision: String,
    },
    /// List installed models.
    List,
    /// Remove an installed model.
    Rm {
        /// Model name to remove.
        name: String,
    },
    /// Open the terminal dashboard: models, pulls, loaded models and chat
    /// (talks to a running `ogre serve`). The default with no subcommand.
    Tui {
        /// Host of the running server.
        #[arg(long, env = "OGRE_HOST", default_value = "127.0.0.1")]
        host: String,
        /// Port of the running server.
        #[arg(long, env = "OGRE_PORT", default_value_t = 11435)]
        port: u16,
    },
    /// Start a coding agent on a model, pointed at a running `ogre serve`:
    /// teleia over the OpenAI `/v1` relay, Claude Code over the Anthropic
    /// `/v1/messages` relay. Arguments after `--` go to the agent.
    Launch {
        /// The agent to start.
        #[arg(value_enum)]
        agent: Agent,
        /// Model name to run it on.
        model: String,
        /// Host of the running server.
        #[arg(long, env = "OGRE_HOST", default_value = "127.0.0.1")]
        host: String,
        /// Port of the running server.
        #[arg(long, env = "OGRE_PORT", default_value_t = 11435)]
        port: u16,
        /// Extra arguments for the agent (after `--`).
        #[arg(last = true)]
        args: Vec<String>,
    },
    /// Chat with a model interactively (talks to a running `ogre serve`).
    Run {
        /// Model name to chat with.
        model: String,
        /// Host of the running server.
        #[arg(long, env = "OGRE_HOST", default_value = "127.0.0.1")]
        host: String,
        /// Port of the running server.
        #[arg(long, env = "OGRE_PORT", default_value_t = 11435)]
        port: u16,
    },
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    let models_dir = cli.models_dir.clone().unwrap_or_else(default_models_dir);
    let store = ModelStore::new(&models_dir)
        .with_context(|| format!("opening model store at {}", models_dir.display()))?;

    // Bare `ogre` opens the TUI, reading the same env vars `ogre tui` does.
    let cmd = cli.cmd.unwrap_or_else(|| Cmd::Tui {
        host: std::env::var("OGRE_HOST").unwrap_or_else(|_| "127.0.0.1".into()),
        port: std::env::var("OGRE_PORT")
            .ok()
            .and_then(|p| p.parse().ok())
            .unwrap_or(11435),
    });

    match cmd {
        Cmd::Serve {
            host,
            port,
            keep_alive,
        } => {
            let config = Config {
                host,
                port,
                models_dir,
                llama_server: cli.llama_server,
                ctx_size: cli.ctx_size,
                keep_alive: Duration::from_secs(keep_alive),
            };
            serve(config, store).await
        }
        Cmd::Pull {
            repo,
            file,
            name,
            revision,
        } => pull_cli(&store, &repo, &file, name, &revision).await,
        Cmd::List => {
            list_cli(&store);
            Ok(())
        }
        Cmd::Rm { name } => {
            if store.remove(&name)? {
                println!("removed {name}");
            } else {
                println!("no such model: {name}");
            }
            Ok(())
        }
        Cmd::Tui { host, port } => ogre::tui::run(&host, port).await,
        Cmd::Run { model, host, port } => run_cli(&host, port, &model).await,
        Cmd::Launch {
            agent,
            model,
            host,
            port,
            args,
        } => launch_cli(agent, &host, port, &model, &args, &store),
    }
}

/// Interactive chat REPL. Streams `/api/chat` from a running server and prints
/// tokens as they arrive, keeping the conversation history.
async fn run_cli(host: &str, port: u16, model: &str) -> Result<()> {
    let base = format!("http://{host}:{port}");
    let client = reqwest::Client::new();
    println!("chatting with '{model}' via {base}");
    println!("type a message and press Enter; Ctrl-D to quit.");

    let mut messages: Vec<Value> = Vec::new();
    let stdin = std::io::stdin();
    loop {
        print!(">>> ");
        std::io::stdout().flush().ok();
        let mut line = String::new();
        if stdin.read_line(&mut line)? == 0 {
            println!();
            break; // EOF
        }
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        messages.push(json!({ "role": "user", "content": line }));

        let resp = client
            .post(format!("{base}/api/chat"))
            .json(&json!({ "model": model, "messages": messages, "stream": true }))
            .send()
            .await;
        let resp = match resp {
            Ok(r) => r,
            Err(e) => {
                eprintln!("error: {e} (is `ogre serve` running?)");
                messages.pop();
                continue;
            }
        };
        if !resp.status().is_success() {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            eprintln!("error: HTTP {status}: {body}");
            messages.pop();
            continue;
        }

        let mut assistant = String::new();
        let mut stream = resp.bytes_stream();
        let mut buf: Vec<u8> = Vec::new();
        'read: while let Some(chunk) = stream.next().await {
            buf.extend_from_slice(&chunk?);
            while let Some(pos) = buf.iter().position(|&b| b == b'\n') {
                let raw: Vec<u8> = buf.drain(..=pos).collect();
                let text = String::from_utf8_lossy(&raw);
                let text = text.trim();
                if text.is_empty() {
                    continue;
                }
                let Ok(v) = serde_json::from_str::<Value>(text) else {
                    continue;
                };
                if let Some(c) = v["message"]["content"].as_str() {
                    print!("{c}");
                    std::io::stdout().flush().ok();
                    assistant.push_str(c);
                }
                if let Some(e) = v["error"].as_str() {
                    eprintln!("\nerror: {e}");
                }
                if v["done"].as_bool() == Some(true) {
                    break 'read;
                }
            }
        }
        println!();
        messages.push(json!({ "role": "assistant", "content": assistant }));
    }
    Ok(())
}

/// `ogre launch`: check the model is installed, then run the agent on it and
/// exit with its status.
fn launch_cli(
    agent: Agent,
    host: &str,
    port: u16,
    model: &str,
    args: &[String],
    store: &ModelStore,
) -> Result<()> {
    let Some(entry) = store.resolve(model) else {
        anyhow::bail!("model '{model}' not found (see `ogre list`)");
    };
    let base = format!("http://{host}:{port}");
    let program = agent.program();
    let status = launch::command(agent, &base, &entry.name, args)
        .status()
        .map_err(|e| match e.kind() {
            std::io::ErrorKind::NotFound => anyhow::anyhow!("{program} is not on PATH"),
            _ => anyhow::anyhow!("couldn't start {program}: {e}"),
        })?;
    std::process::exit(status.code().unwrap_or(1));
}

async fn serve(config: Config, store: ModelStore) -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "ogre=info".into()),
        )
        .init();

    let backend = Arc::new(LlamaBackend::new(
        config.llama_server.clone(),
        config.ctx_size,
    ));

    // Reap idle models.
    let reaper = backend.clone();
    let ttl = config.keep_alive;
    tokio::spawn(async move {
        loop {
            tokio::time::sleep(Duration::from_secs(30)).await;
            reaper.reap_idle(ttl).await;
        }
    });

    let state = AppState {
        store: Arc::new(store),
        backend: backend.clone(),
        http: reqwest::Client::new(),
        version: VERSION,
    };

    let addr = format!("{}:{}", config.host, config.port);
    let listener = tokio::net::TcpListener::bind(&addr)
        .await
        .with_context(|| format!("binding {addr}"))?;
    tracing::info!(%addr, models = %config.models_dir.display(), "ogre listening");

    axum::serve(listener, app(state))
        .with_graceful_shutdown(shutdown_signal())
        .await
        .context("server error")?;

    // Explicitly kill every spawned llama-server. Relying on kill_on_drop is
    // not enough: a signal-triggered exit may not run destructors, and SIGTERM
    // (how systemd stops the service) would otherwise orphan the children.
    tracing::info!("shutting down; stopping model backends");
    backend.shutdown().await;
    Ok(())
}

/// Resolve when the process is asked to stop: Ctrl-C (SIGINT) or SIGTERM.
async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut sig) => {
                sig.recv().await;
            }
            Err(_) => std::future::pending::<()>().await,
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {}
        _ = terminate => {}
    }
}

async fn pull_cli(
    store: &ModelStore,
    repo: &str,
    file: &str,
    name: Option<String>,
    revision: &str,
) -> Result<()> {
    let name = name.unwrap_or_else(|| {
        Path::new(file)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or(file)
            .to_string()
    });
    let dest = store.path_for(&name);
    let url = pull::hf_url(repo, file, revision);
    println!("pulling {url}\n     -> {}", dest.display());

    let client = reqwest::Client::new();
    let mut last_pct: u64 = u64::MAX;
    pull::download(&client, &url, &dest, |total, completed| {
        if let Some(pct) = total.and_then(|t| completed.saturating_mul(100).checked_div(t)) {
            if pct != last_pct {
                last_pct = pct;
                eprint!("\r{pct:3}%  {:.1} MiB", completed as f64 / 1_048_576.0);
                let _ = std::io::stderr().flush();
            }
        }
    })
    .await?;
    eprintln!("\rdone. stored as '{name}'");
    Ok(())
}

fn list_cli(store: &ModelStore) {
    let entries = store.list();
    if entries.is_empty() {
        println!("no models installed (dir: {})", store.dir().display());
        return;
    }
    println!("{:<40} {:>10}  {:<10}", "NAME", "SIZE", "QUANT");
    for e in entries {
        let size = format!("{:.1} GiB", e.size as f64 / 1_073_741_824.0);
        println!(
            "{:<40} {:>10}  {:<10}",
            e.name,
            size,
            models::parse_quant(&e.name)
        );
    }
}
