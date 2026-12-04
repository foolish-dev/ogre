//! `ogre tui`: a ratatui dashboard for a running `ogre serve`.
//!
//! Models (list, pull with progress, delete), Running (loaded models) and
//! Chat (streaming). It speaks only the HTTP API, through [`client`].

pub mod app;
pub mod client;
pub mod ui;

use std::io::IsTerminal;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{bail, Result};
use ratatui::crossterm::event::{self, Event, KeyEventKind};
use ratatui::crossterm::terminal::{enable_raw_mode, EnterAlternateScreen};
use ratatui::crossterm::ExecutableCommand;
use ratatui::DefaultTerminal;
use tokio::sync::{mpsc, Notify};
use tokio::task::JoinHandle;

use app::{Action, App, Msg};
use client::Client;

/// How often the key reader checks whether it is paused.
const READER_TICK: Duration = Duration::from_millis(50);

/// How often the Models/Running lists re-poll the server.
const POLL_EVERY: Duration = Duration::from_secs(2);

/// Open the dashboard against the server at `host:port`.
pub async fn run(host: &str, port: u16) -> Result<()> {
    if !std::io::stdout().is_terminal() {
        bail!("the ogre TUI needs a terminal; see `ogre --help` for the scriptable commands");
    }
    let client = Client::new(host, port);
    let mut terminal = ratatui::init();
    let result = event_loop(&mut terminal, client).await;
    ratatui::restore();
    result
}

async fn event_loop(terminal: &mut DefaultTerminal, client: Client) -> Result<()> {
    let (msg_tx, mut msg_rx) = mpsc::unbounded_channel::<Msg>();

    // crossterm's reader blocks, so it lives on its own thread. `paused`
    // stops it touching stdin while a child program (teleia) owns the tty.
    let (ev_tx, mut ev_rx) = mpsc::unbounded_channel::<Event>();
    let paused = Arc::new(AtomicBool::new(false));
    let reader_paused = paused.clone();
    std::thread::spawn(move || loop {
        if reader_paused.load(Ordering::SeqCst) {
            std::thread::sleep(READER_TICK);
            continue;
        }
        match event::poll(READER_TICK) {
            Ok(true) if !reader_paused.load(Ordering::SeqCst) => {
                let Ok(ev) = event::read() else { break };
                if ev_tx.send(ev).is_err() {
                    break;
                }
            }
            Ok(_) => {}
            Err(_) => break,
        }
    });

    // One poller, so refreshes never pile up behind a slow server.
    let refresh = Arc::new(Notify::new());
    let poller = tokio::spawn(poll(client.clone(), msg_tx.clone(), refresh.clone()));

    let mut app = App::new(client.base());
    let mut chat: Option<JoinHandle<()>> = None;
    loop {
        terminal.draw(|f| ui::render(f, &app))?;
        let action = tokio::select! {
            Some(ev) = ev_rx.recv() => match ev {
                Event::Key(key) if key.kind == KeyEventKind::Press => app.on_key(key),
                _ => None, // resize etc.: just redraw
            },
            Some(msg) = msg_rx.recv() => app.on_msg(msg),
        };
        let Some(action) = action else { continue };
        match action {
            Action::Quit => break,
            Action::Refresh => refresh.notify_one(),
            Action::Pull { repo, file, name } => {
                let (client, tx) = (client.clone(), msg_tx.clone());
                tokio::spawn(async move {
                    let progress_tx = tx.clone();
                    let result = client
                        .pull(&repo, &file, name.as_deref(), |p| {
                            let _ = progress_tx.send(Msg::PullProgress(p));
                        })
                        .await;
                    let label = name.unwrap_or(file);
                    let _ = tx.send(Msg::PullDone(
                        result.map(|()| label).map_err(|e| format!("{e:#}")),
                    ));
                });
            }
            Action::Delete(name) => {
                let (client, tx) = (client.clone(), msg_tx.clone());
                tokio::spawn(async move {
                    let result = client.delete(&name).await;
                    let _ = tx.send(Msg::Deleted(
                        result.map(|()| name).map_err(|e| format!("{e:#}")),
                    ));
                });
            }
            Action::Chat {
                id,
                model,
                messages,
            } => {
                let (client, tx) = (client.clone(), msg_tx.clone());
                chat = Some(tokio::spawn(async move {
                    let token_tx = tx.clone();
                    let result = client
                        .chat(&model, &messages, |t| {
                            let _ = token_tx.send(Msg::Token(id, t.to_string()));
                        })
                        .await;
                    let _ = tx.send(Msg::ChatDone(id, result.map_err(|e| format!("{e:#}"))));
                }));
            }
            Action::Teleia(model) => {
                paused.store(true, Ordering::SeqCst);
                // Let the reader leave its current poll before teleia starts.
                tokio::time::sleep(READER_TICK * 2).await;
                ratatui::restore();
                let status = teleia_command(client.base(), &model)
                    .status()
                    .await
                    .map_err(|e| match e.kind() {
                        std::io::ErrorKind::NotFound => "teleia is not on PATH".to_string(),
                        _ => e.to_string(),
                    });
                enable_raw_mode()?;
                std::io::stdout().execute(EnterAlternateScreen)?;
                terminal.clear()?;
                paused.store(false, Ordering::SeqCst);
                app.teleia_finished(status);
                refresh.notify_one();
            }
            Action::CancelChat => {
                if let Some(task) = chat.take() {
                    task.abort();
                }
            }
        }
    }

    poller.abort();
    if let Some(task) = chat {
        task.abort();
    }
    Ok(())
}

/// `teleia` on `model`, aimed at this ogre server's OpenAI-compatible relay.
/// `--no-pull` because teleia's pull pre-flight is Ollama-only.
fn teleia_command(base: &str, model: &str) -> tokio::process::Command {
    let mut cmd = tokio::process::Command::new("teleia");
    cmd.args([
        "--model",
        model,
        "--base-url",
        &format!("{base}/v1"),
        "--no-pull",
    ]);
    cmd
}

/// Fetch models and loaded models now, then every [`POLL_EVERY`] or whenever
/// `refresh` fires.
async fn poll(client: Client, tx: mpsc::UnboundedSender<Msg>, refresh: Arc<Notify>) {
    loop {
        let (models, loaded) = tokio::join!(client.tags(), client.ps());
        let sent = tx.send(Msg::Models(models.map_err(|e| e.to_string())));
        if sent.is_err()
            || tx
                .send(Msg::Loaded(loaded.map_err(|e| e.to_string())))
                .is_err()
        {
            return;
        }
        tokio::select! {
            () = tokio::time::sleep(POLL_EVERY) => {}
            () = refresh.notified() => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn teleia_targets_this_servers_v1_relay() {
        let cmd = teleia_command("http://127.0.0.1:11435", "qwen-7b");
        let cmd = cmd.as_std();
        assert_eq!(cmd.get_program(), "teleia");
        let args: Vec<_> = cmd.get_args().map(|a| a.to_str().unwrap()).collect();
        assert_eq!(
            args,
            [
                "--model",
                "qwen-7b",
                "--base-url",
                "http://127.0.0.1:11435/v1",
                "--no-pull"
            ]
        );
    }
}
