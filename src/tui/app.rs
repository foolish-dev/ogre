//! TUI state. Pure: keys and server messages go in, [`Action`]s for the run
//! loop come out, so every behaviour here is testable without a terminal.

use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyModifiers};

use super::client::{ChatMessage, Model, Progress};
use crate::launch::Agent;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tab {
    Models,
    Running,
    Chat,
}

impl Tab {
    pub const ALL: [Tab; 3] = [Tab::Models, Tab::Running, Tab::Chat];

    pub fn index(self) -> usize {
        Self::ALL.iter().position(|&t| t == self).unwrap_or(0)
    }

    fn step(self, by: isize) -> Tab {
        let n = Self::ALL.len() as isize;
        Self::ALL[(self.index() as isize + by).rem_euclid(n) as usize]
    }
}

/// A modal prompt over the current tab.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Mode {
    Normal,
    /// Typing `repo file [name]` for a pull.
    PullPrompt,
    /// Waiting for `y` to delete this model.
    ConfirmDelete(String),
}

/// Work the run loop does on the app's behalf.
#[derive(Debug, Clone, PartialEq)]
pub enum Action {
    Refresh,
    Pull {
        repo: String,
        file: String,
        name: Option<String>,
    },
    Delete(String),
    /// Stream a reply; tokens come back tagged with `id`.
    Chat {
        id: u64,
        model: String,
        messages: Vec<ChatMessage>,
    },
    CancelChat,
    /// Hand the terminal to an agent (teleia, Claude Code) on this model,
    /// then come back.
    Launch(Agent, String),
    Quit,
}

/// Results the run loop feeds back.
#[derive(Debug, Clone, PartialEq)]
pub enum Msg {
    Models(Result<Vec<Model>, String>),
    Loaded(Result<Vec<String>, String>),
    PullProgress(Progress),
    PullDone(Result<String, String>),
    Deleted(Result<String, String>),
    Token(u64, String),
    ChatDone(u64, Result<(), String>),
}

/// The download currently running (one at a time).
#[derive(Debug, Clone, PartialEq)]
pub struct PullState {
    pub label: String,
    pub total: Option<u64>,
    pub completed: u64,
}

#[derive(Debug)]
pub struct App {
    pub base: String,
    pub tab: Tab,
    pub mode: Mode,
    /// `None` until the first poll answers.
    pub online: Option<bool>,
    pub models: Vec<Model>,
    pub selected: usize,
    pub loaded: Vec<String>,
    pub pull: Option<PullState>,
    pub pull_input: String,
    pub chat_model: Option<String>,
    pub transcript: Vec<ChatMessage>,
    pub chat_input: String,
    /// The id of the reply being streamed, if any.
    pub streaming: Option<u64>,
    next_chat_id: u64,
    /// Lines scrolled up from the bottom of the transcript.
    pub scroll: u16,
    /// Footer message and whether it is an error.
    pub status: Option<(String, bool)>,
}

impl App {
    pub fn new(base: impl Into<String>) -> Self {
        Self {
            base: base.into(),
            tab: Tab::Models,
            mode: Mode::Normal,
            online: None,
            models: Vec::new(),
            selected: 0,
            loaded: Vec::new(),
            pull: None,
            pull_input: String::new(),
            chat_model: None,
            transcript: Vec::new(),
            chat_input: String::new(),
            streaming: None,
            next_chat_id: 0,
            scroll: 0,
            status: None,
        }
    }

    fn info(&mut self, msg: impl Into<String>) {
        self.status = Some((msg.into(), false));
    }

    fn error(&mut self, msg: impl Into<String>) {
        self.status = Some((msg.into(), true));
    }

    pub fn on_key(&mut self, key: KeyEvent) -> Option<Action> {
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        if ctrl && key.code == KeyCode::Char('c') {
            return Some(Action::Quit);
        }
        match self.mode.clone() {
            Mode::PullPrompt => self.pull_prompt_key(key),
            Mode::ConfirmDelete(name) => {
                self.mode = Mode::Normal;
                if key.code == KeyCode::Char('y') {
                    self.info(format!("deleting {name}…"));
                    Some(Action::Delete(name))
                } else {
                    self.info("delete cancelled");
                    None
                }
            }
            Mode::Normal => match key.code {
                KeyCode::Tab => {
                    self.tab = self.tab.step(1);
                    None
                }
                KeyCode::BackTab => {
                    self.tab = self.tab.step(-1);
                    None
                }
                _ if self.tab == Tab::Chat => self.chat_key(key),
                _ => self.browse_key(key),
            },
        }
    }

    /// Keys on the Models and Running tabs.
    fn browse_key(&mut self, key: KeyEvent) -> Option<Action> {
        match key.code {
            KeyCode::Char('q') => return Some(Action::Quit),
            KeyCode::Char('1') => self.tab = Tab::Models,
            KeyCode::Char('2') => self.tab = Tab::Running,
            KeyCode::Char('3') => self.tab = Tab::Chat,
            KeyCode::Char('r') => return Some(Action::Refresh),
            KeyCode::Down | KeyCode::Char('j') if self.tab == Tab::Models => {
                if self.selected + 1 < self.models.len() {
                    self.selected += 1;
                }
            }
            KeyCode::Up | KeyCode::Char('k') if self.tab == Tab::Models => {
                self.selected = self.selected.saturating_sub(1);
            }
            KeyCode::Char('p') if self.tab == Tab::Models => {
                if self.pull.is_some() {
                    self.error("a pull is already running");
                } else {
                    self.mode = Mode::PullPrompt;
                }
            }
            KeyCode::Char(k @ ('t' | 'c')) if self.tab == Tab::Models => {
                let agent = if k == 't' {
                    Agent::Teleia
                } else {
                    Agent::Claude
                };
                if let Some(m) = self.models.get(self.selected) {
                    return Some(Action::Launch(agent, m.name.clone()));
                }
            }
            KeyCode::Char('d') if self.tab == Tab::Models => {
                if let Some(m) = self.models.get(self.selected) {
                    self.mode = Mode::ConfirmDelete(m.name.clone());
                }
            }
            KeyCode::Enter if self.tab == Tab::Models => {
                if let Some(m) = self.models.get(self.selected) {
                    let name = m.name.clone();
                    if self.chat_model.as_deref() != Some(name.as_str()) {
                        if self.streaming.is_some() {
                            self.error("wait for the reply, or esc in Chat to stop it");
                            return None;
                        }
                        self.transcript.clear();
                        self.scroll = 0;
                        self.chat_model = Some(name);
                    }
                    self.tab = Tab::Chat;
                }
            }
            _ => {}
        }
        None
    }

    fn pull_prompt_key(&mut self, key: KeyEvent) -> Option<Action> {
        match key.code {
            KeyCode::Esc => {
                self.mode = Mode::Normal;
                None
            }
            KeyCode::Backspace => {
                self.pull_input.pop();
                None
            }
            KeyCode::Char(c) => {
                self.pull_input.push(c);
                None
            }
            KeyCode::Enter => {
                let parts: Vec<&str> = self.pull_input.split_whitespace().collect();
                let (repo, file, name) = match parts.as_slice() {
                    [repo, file] => (*repo, *file, None),
                    [repo, file, name] => (*repo, *file, Some((*name).to_string())),
                    _ => {
                        self.error("type: <hf-repo> <file.gguf> [local-name]");
                        return None;
                    }
                };
                let action = Action::Pull {
                    repo: repo.to_string(),
                    file: file.to_string(),
                    name,
                };
                self.pull = Some(PullState {
                    label: file.to_string(),
                    total: None,
                    completed: 0,
                });
                self.pull_input.clear();
                self.mode = Mode::Normal;
                self.info("pull started");
                Some(action)
            }
            _ => None,
        }
    }

    fn chat_key(&mut self, key: KeyEvent) -> Option<Action> {
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        match key.code {
            KeyCode::Esc if self.streaming.is_some() => {
                self.streaming = None;
                self.drop_empty_reply();
                self.info("reply stopped");
                return Some(Action::CancelChat);
            }
            KeyCode::Char('l') if ctrl => {
                if self.streaming.is_none() {
                    self.transcript.clear();
                    self.scroll = 0;
                    self.info("new conversation");
                }
            }
            KeyCode::PageUp => self.scroll = self.scroll.saturating_add(5),
            KeyCode::PageDown => self.scroll = self.scroll.saturating_sub(5),
            KeyCode::Backspace => {
                self.chat_input.pop();
            }
            KeyCode::Char(c) if !ctrl => self.chat_input.push(c),
            KeyCode::Enter => return self.send(),
            _ => {}
        }
        None
    }

    fn send(&mut self) -> Option<Action> {
        let Some(model) = self.chat_model.clone() else {
            self.error("pick a model first: Models tab, enter");
            return None;
        };
        if self.streaming.is_some() || self.chat_input.trim().is_empty() {
            return None;
        }
        let text = std::mem::take(&mut self.chat_input);
        self.transcript.push(ChatMessage::user(text.trim()));
        let messages = self.transcript.clone();
        self.transcript.push(ChatMessage::assistant(""));
        self.next_chat_id += 1;
        self.streaming = Some(self.next_chat_id);
        self.scroll = 0;
        self.status = None;
        Some(Action::Chat {
            id: self.next_chat_id,
            model,
            messages,
        })
    }

    /// After a stop or failure, an assistant turn with no text is noise.
    fn drop_empty_reply(&mut self) {
        if self
            .transcript
            .last()
            .is_some_and(|m| m.role == "assistant" && m.content.is_empty())
        {
            self.transcript.pop();
        }
    }

    /// Back from an agent: say how it went.
    pub fn launch_finished(
        &mut self,
        agent: Agent,
        result: Result<std::process::ExitStatus, String>,
    ) {
        let name = agent.program();
        match result {
            Ok(s) if s.success() => self.info(format!("back from {name}")),
            Ok(s) => self.error(format!("{name} exited with {s}")),
            Err(e) => self.error(format!("couldn't start {name}: {e}")),
        }
    }

    pub fn on_msg(&mut self, msg: Msg) -> Option<Action> {
        match msg {
            Msg::Models(Ok(models)) => {
                self.online = Some(true);
                self.models = models;
                self.selected = self.selected.min(self.models.len().saturating_sub(1));
            }
            Msg::Models(Err(_)) | Msg::Loaded(Err(_)) => self.online = Some(false),
            Msg::Loaded(Ok(loaded)) => self.loaded = loaded,
            Msg::PullProgress(p) => {
                if let Some(pull) = &mut self.pull {
                    pull.total = p.total.or(pull.total);
                    pull.completed = p.completed.unwrap_or(pull.completed);
                }
            }
            Msg::PullDone(result) => {
                self.pull = None;
                match result {
                    Ok(name) => {
                        self.info(format!("pulled {name}"));
                        return Some(Action::Refresh);
                    }
                    Err(e) => self.error(format!("pull failed: {e}")),
                }
            }
            Msg::Deleted(result) => match result {
                Ok(name) => {
                    self.info(format!("deleted {name}"));
                    return Some(Action::Refresh);
                }
                Err(e) => self.error(format!("delete failed: {e}")),
            },
            Msg::Token(id, token) if self.streaming == Some(id) => {
                if let Some(last) = self.transcript.last_mut() {
                    last.content.push_str(&token);
                }
            }
            Msg::ChatDone(id, result) if self.streaming == Some(id) => {
                self.streaming = None;
                if result.is_ok() && self.transcript.last().is_some_and(|m| m.content.is_empty()) {
                    self.drop_empty_reply();
                    self.error("the model returned an empty reply");
                }
                if let Err(e) = result {
                    self.error(format!("chat failed: {e}"));
                    self.drop_empty_reply();
                    // Nothing came back: hand the message back for a retry.
                    if self.transcript.last().is_some_and(|m| m.role == "user") {
                        if let Some(m) = self.transcript.pop() {
                            self.chat_input = m.content;
                        }
                    }
                }
            }
            // A token or finish from a reply that was stopped.
            Msg::Token(..) | Msg::ChatDone(..) => {}
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tui::client::Details;

    fn key(code: KeyCode) -> KeyEvent {
        KeyEvent::new(code, KeyModifiers::NONE)
    }

    fn typed(app: &mut App, s: &str) {
        for c in s.chars() {
            app.on_key(key(KeyCode::Char(c)));
        }
    }

    fn model(name: &str) -> Model {
        Model {
            name: name.into(),
            size: 1,
            details: Details::default(),
        }
    }

    fn with_models(names: &[&str]) -> App {
        let mut app = App::new("http://x");
        app.on_msg(Msg::Models(Ok(names.iter().map(|n| model(n)).collect())));
        app
    }

    #[test]
    fn tabs_cycle_both_ways() {
        let mut app = App::new("http://x");
        app.on_key(key(KeyCode::Tab));
        assert_eq!(app.tab, Tab::Running);
        app.on_key(key(KeyCode::BackTab));
        app.on_key(key(KeyCode::BackTab));
        assert_eq!(app.tab, Tab::Chat);
    }

    #[test]
    fn q_quits_outside_chat_but_types_inside() {
        let mut app = App::new("http://x");
        assert_eq!(app.on_key(key(KeyCode::Char('q'))), Some(Action::Quit));
        app.tab = Tab::Chat;
        assert_eq!(app.on_key(key(KeyCode::Char('q'))), None);
        assert_eq!(app.chat_input, "q");
        let ctrl_c = KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL);
        assert_eq!(app.on_key(ctrl_c), Some(Action::Quit));
    }

    #[test]
    fn selection_moves_and_clamps_on_refresh() {
        let mut app = with_models(&["a", "b", "c"]);
        app.on_key(key(KeyCode::Down));
        app.on_key(key(KeyCode::Char('j')));
        app.on_key(key(KeyCode::Down));
        assert_eq!(app.selected, 2);
        app.on_msg(Msg::Models(Ok(vec![model("a")])));
        assert_eq!(app.selected, 0);
    }

    #[test]
    fn pull_prompt_parses_repo_file_and_name() {
        let mut app = with_models(&[]);
        app.on_key(key(KeyCode::Char('p')));
        assert_eq!(app.mode, Mode::PullPrompt);
        typed(&mut app, "org/repo-GGUF m.gguf mine");
        let action = app.on_key(key(KeyCode::Enter));
        assert_eq!(
            action,
            Some(Action::Pull {
                repo: "org/repo-GGUF".into(),
                file: "m.gguf".into(),
                name: Some("mine".into())
            })
        );
        assert_eq!(app.mode, Mode::Normal);
        assert!(app.pull.is_some());
        // A second pull is refused while the first runs.
        app.on_key(key(KeyCode::Char('p')));
        assert_eq!(app.mode, Mode::Normal);
    }

    #[test]
    fn pull_prompt_rejects_a_bare_repo() {
        let mut app = with_models(&[]);
        app.on_key(key(KeyCode::Char('p')));
        typed(&mut app, "org/repo");
        assert_eq!(app.on_key(key(KeyCode::Enter)), None);
        assert_eq!(app.mode, Mode::PullPrompt);
        assert!(app.status.as_ref().is_some_and(|(_, err)| *err));
    }

    #[test]
    fn pull_progress_then_done_refreshes() {
        let mut app = with_models(&[]);
        app.on_key(key(KeyCode::Char('p')));
        typed(&mut app, "o/r f.gguf");
        app.on_key(key(KeyCode::Enter));
        app.on_msg(Msg::PullProgress(Progress {
            status: "downloading".into(),
            total: Some(100),
            completed: Some(40),
        }));
        let pull = app.pull.clone().unwrap();
        assert_eq!((pull.total, pull.completed), (Some(100), 40));
        assert_eq!(
            app.on_msg(Msg::PullDone(Ok("f".into()))),
            Some(Action::Refresh)
        );
        assert!(app.pull.is_none());
    }

    #[test]
    fn t_launches_teleia_on_the_selection() {
        let mut app = with_models(&["a", "b"]);
        app.on_key(key(KeyCode::Down));
        assert_eq!(
            app.on_key(key(KeyCode::Char('t'))),
            Some(Action::Launch(Agent::Teleia, "b".into()))
        );
        // Not from Chat, where `t` is just a letter.
        app.tab = Tab::Chat;
        assert_eq!(app.on_key(key(KeyCode::Char('t'))), None);
        assert_eq!(app.chat_input, "t");
    }

    #[test]
    fn c_launches_claude_on_the_selection() {
        let mut app = with_models(&["a", "b"]);
        assert_eq!(
            app.on_key(key(KeyCode::Char('c'))),
            Some(Action::Launch(Agent::Claude, "a".into()))
        );
        // Ctrl-C still quits rather than launching.
        let ctrl_c = KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL);
        assert_eq!(app.on_key(ctrl_c), Some(Action::Quit));
    }

    #[test]
    fn delete_needs_confirmation() {
        let mut app = with_models(&["a", "b"]);
        app.on_key(key(KeyCode::Down));
        app.on_key(key(KeyCode::Char('d')));
        assert_eq!(app.mode, Mode::ConfirmDelete("b".into()));
        assert_eq!(app.on_key(key(KeyCode::Char('n'))), None);
        app.on_key(key(KeyCode::Char('d')));
        assert_eq!(
            app.on_key(key(KeyCode::Char('y'))),
            Some(Action::Delete("b".into()))
        );
    }

    #[test]
    fn chat_streams_into_the_last_turn() {
        let mut app = with_models(&["m"]);
        app.on_key(key(KeyCode::Enter));
        assert_eq!((app.tab, app.chat_model.as_deref()), (Tab::Chat, Some("m")));
        typed(&mut app, "hi");
        let Some(Action::Chat {
            id,
            model,
            messages,
        }) = app.on_key(key(KeyCode::Enter))
        else {
            panic!("expected a chat action");
        };
        assert_eq!(model, "m");
        assert_eq!(messages, vec![ChatMessage::user("hi")]);
        app.on_msg(Msg::Token(id, "hel".into()));
        app.on_msg(Msg::Token(id, "lo".into()));
        app.on_msg(Msg::ChatDone(id, Ok(())));
        assert_eq!(app.transcript.last().unwrap().content, "hello");
        assert!(app.streaming.is_none());
    }

    #[test]
    fn failed_chat_hands_the_message_back() {
        let mut app = with_models(&["m"]);
        app.on_key(key(KeyCode::Enter));
        typed(&mut app, "hi");
        let Some(Action::Chat { id, .. }) = app.on_key(key(KeyCode::Enter)) else {
            panic!("expected a chat action");
        };
        app.on_msg(Msg::ChatDone(id, Err("down".into())));
        assert!(app.transcript.is_empty());
        assert_eq!(app.chat_input, "hi");
    }

    #[test]
    fn empty_reply_is_reported_not_kept() {
        let mut app = with_models(&["m"]);
        app.on_key(key(KeyCode::Enter));
        typed(&mut app, "hi");
        let Some(Action::Chat { id, .. }) = app.on_key(key(KeyCode::Enter)) else {
            panic!("expected a chat action");
        };
        app.on_msg(Msg::ChatDone(id, Ok(())));
        assert_eq!(app.transcript, vec![ChatMessage::user("hi")]);
        assert!(app.status.as_ref().is_some_and(|(_, err)| *err));
    }

    #[test]
    fn stopped_reply_ignores_late_tokens() {
        let mut app = with_models(&["m"]);
        app.on_key(key(KeyCode::Enter));
        typed(&mut app, "hi");
        let Some(Action::Chat { id, .. }) = app.on_key(key(KeyCode::Enter)) else {
            panic!("expected a chat action");
        };
        assert_eq!(app.on_key(key(KeyCode::Esc)), Some(Action::CancelChat));
        app.on_msg(Msg::Token(id, "late".into()));
        assert_eq!(app.transcript, vec![ChatMessage::user("hi")]);
    }

    #[test]
    fn switching_models_starts_a_fresh_conversation() {
        let mut app = with_models(&["a", "b"]);
        app.on_key(key(KeyCode::Enter));
        app.transcript.push(ChatMessage::user("old"));
        app.tab = Tab::Models;
        app.on_key(key(KeyCode::Down));
        app.on_key(key(KeyCode::Enter));
        assert_eq!(app.chat_model.as_deref(), Some("b"));
        assert!(app.transcript.is_empty());
    }
}
