//! Alembic command-line entry point.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use alembic::backend::LlamaBackend;
use alembic::config::{default_models_dir, Config};
use alembic::models::{self, ModelStore};
use alembic::pull;
use alembic::server::{app, AppState};
use anyhow::{Context, Result};
use clap::{Parser, Subcommand};

const VERSION: &str = env!("CARGO_PKG_VERSION");

#[derive(Parser)]
#[command(
    name = "alembic",
    version,
    about = "A lean, Ollama-compatible local LLM server in Rust, powered by llama.cpp"
)]
struct Cli {
    /// Model directory (default: $ALEMBIC_MODELS, else ~/.alembic/models).
    #[arg(long, env = "ALEMBIC_MODELS", global = true)]
    models_dir: Option<PathBuf>,
    /// The llama.cpp server binary used for inference.
    #[arg(
        long,
        env = "ALEMBIC_LLAMA_SERVER",
        default_value = "llama-server",
        global = true
    )]
    llama_server: String,
    /// Context window passed to llama-server on load.
    #[arg(long, env = "ALEMBIC_CTX", default_value_t = 4096, global = true)]
    ctx_size: u32,
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Start the HTTP server.
    Serve {
        /// Address to bind (loopback by default — do not expose this
        /// unauthenticated server without your own auth/firewall).
        #[arg(long, env = "ALEMBIC_HOST", default_value = "127.0.0.1")]
        host: String,
        /// Port to bind (NOT 11434, to avoid colliding with Ollama).
        #[arg(long, env = "ALEMBIC_PORT", default_value_t = 11435)]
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
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    let models_dir = cli.models_dir.clone().unwrap_or_else(default_models_dir);
    let store = ModelStore::new(&models_dir)
        .with_context(|| format!("opening model store at {}", models_dir.display()))?;

    match cli.cmd {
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
    }
}

async fn serve(config: Config, store: ModelStore) -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "alembic=info".into()),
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
        backend,
        http: reqwest::Client::new(),
        version: VERSION,
    };

    let addr = format!("{}:{}", config.host, config.port);
    let listener = tokio::net::TcpListener::bind(&addr)
        .await
        .with_context(|| format!("binding {addr}"))?;
    tracing::info!(%addr, models = %config.models_dir.display(), "alembic listening");

    axum::serve(listener, app(state))
        .with_graceful_shutdown(shutdown_signal())
        .await
        .context("server error")?;
    Ok(())
}

async fn shutdown_signal() {
    let _ = tokio::signal::ctrl_c().await;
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
