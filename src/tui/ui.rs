//! Drawing. Reads [`App`] and never mutates it.

use ratatui::layout::{Constraint, Flex, Layout, Rect};
use ratatui::style::{Color, Modifier, Style, Stylize};
use ratatui::text::{Line, Span, Text};
use ratatui::widgets::{
    Block, Clear, Gauge, List, ListItem, Paragraph, Row, Table, TableState, Tabs, Wrap,
};
use ratatui::Frame;

use super::app::{App, Mode, Tab};

const ACCENT: Color = Color::Rgb(214, 31, 53);
const BONE: Color = Color::Rgb(236, 230, 218);
const MUTED: Color = Color::Rgb(141, 138, 147);

pub fn render(f: &mut Frame, app: &App) {
    let [header, body, footer] = Layout::vertical([
        Constraint::Length(3),
        Constraint::Min(3),
        Constraint::Length(1),
    ])
    .areas(f.area());

    render_header(f, app, header);
    match app.tab {
        Tab::Models => render_models(f, app, body),
        Tab::Running => render_running(f, app, body),
        Tab::Chat => render_chat(f, app, body),
    }
    render_footer(f, app, footer);

    match &app.mode {
        Mode::PullPrompt => render_pull_prompt(f, app),
        Mode::ConfirmDelete(name) => render_confirm(f, name),
        Mode::Normal => {}
    }
}

fn block(title: &str) -> Block<'static> {
    Block::bordered()
        .border_style(Style::new().fg(MUTED))
        .title(Span::styled(format!(" {title} "), Style::new().fg(BONE)))
}

fn render_header(f: &mut Frame, app: &App, area: Rect) {
    let (dot, state) = match app.online {
        Some(true) => (Span::styled("● ", Style::new().fg(Color::Green)), "online"),
        Some(false) => (Span::styled("● ", Style::new().fg(ACCENT)), "offline"),
        None => (Span::styled("○ ", Style::new().fg(MUTED)), "connecting"),
    };
    let server = Line::from(vec![
        dot,
        Span::styled(format!("{} {state} ", app.base), Style::new().fg(MUTED)),
    ])
    .right_aligned();
    let titles = Tab::ALL.iter().enumerate().map(|(i, t)| {
        let name = match t {
            Tab::Models => "Models",
            Tab::Running => "Running",
            Tab::Chat => "Chat",
        };
        format!("{} {name}", i + 1)
    });
    let tabs = Tabs::new(titles)
        .select(app.tab.index())
        .style(Style::new().fg(MUTED))
        .highlight_style(Style::new().fg(ACCENT).add_modifier(Modifier::BOLD))
        .divider("│")
        .block(
            Block::bordered()
                .border_style(Style::new().fg(ACCENT))
                .title(Span::styled(" ogre ", Style::new().fg(ACCENT).bold()))
                .title(server),
        );
    f.render_widget(tabs, area);
}

fn human_size(bytes: u64) -> String {
    const GIB: f64 = 1_073_741_824.0;
    const MIB: f64 = 1_048_576.0;
    let b = bytes as f64;
    if b >= GIB {
        format!("{:.1} GiB", b / GIB)
    } else if b >= MIB {
        format!("{:.0} MiB", b / MIB)
    } else {
        format!("{:.0} KiB", b / 1024.0)
    }
}

fn render_models(f: &mut Frame, app: &App, area: Rect) {
    let [list_area, pull_area] = Layout::vertical([
        Constraint::Min(3),
        Constraint::Length(if app.pull.is_some() { 3 } else { 0 }),
    ])
    .areas(area);

    if app.models.is_empty() {
        let msg = if app.online == Some(false) {
            "can't reach the server — start it with `ogre serve`"
        } else {
            "no models installed — press p to pull a GGUF from Hugging Face"
        };
        f.render_widget(
            Paragraph::new(msg).fg(MUTED).block(block("models")),
            list_area,
        );
    } else {
        let rows = app.models.iter().map(|m| {
            let loaded = app.loaded.contains(&m.name);
            Row::new(vec![
                Span::styled(m.name.clone(), Style::new().fg(BONE)),
                Span::raw(human_size(m.size)),
                Span::raw(m.details.quantization_level.clone()),
                Span::raw(m.details.parameter_size.clone()),
                if loaded {
                    Span::styled("loaded", Style::new().fg(Color::Green))
                } else {
                    Span::raw("")
                },
            ])
            .style(Style::new().fg(MUTED))
        });
        let table = Table::new(
            rows,
            [
                Constraint::Fill(1),
                Constraint::Length(10),
                Constraint::Length(10),
                Constraint::Length(8),
                Constraint::Length(7),
            ],
        )
        .header(Row::new(["NAME", "SIZE", "QUANT", "PARAMS", ""]).style(Style::new().fg(ACCENT)))
        .row_highlight_style(Style::new().add_modifier(Modifier::REVERSED))
        .highlight_symbol("▶ ")
        .block(block(&format!("models ({})", app.models.len())));
        let mut state = TableState::default().with_selected(Some(app.selected));
        f.render_stateful_widget(table, list_area, &mut state);
    }

    if let Some(pull) = &app.pull {
        let (ratio, label) = match pull.total {
            Some(total) if total > 0 => {
                let r = (pull.completed as f64 / total as f64).clamp(0.0, 1.0);
                (
                    r,
                    format!(
                        "{}  {:.0}%  {} / {}",
                        pull.label,
                        r * 100.0,
                        human_size(pull.completed),
                        human_size(total)
                    ),
                )
            }
            _ => (0.0, format!("{}  starting…", pull.label)),
        };
        let gauge = Gauge::default()
            .ratio(ratio)
            .label(label)
            .gauge_style(Style::new().fg(ACCENT))
            .block(block("pulling"));
        f.render_widget(gauge, pull_area);
    }
}

fn render_running(f: &mut Frame, app: &App, area: Rect) {
    if app.loaded.is_empty() {
        let msg = if app.online == Some(false) {
            "can't reach the server — start it with `ogre serve`"
        } else {
            "nothing loaded — a model loads on its first request and unloads after keep-alive"
        };
        f.render_widget(
            Paragraph::new(msg)
                .fg(MUTED)
                .wrap(Wrap { trim: true })
                .block(block("running")),
            area,
        );
        return;
    }
    let items = app.loaded.iter().map(|name| {
        ListItem::new(Line::from(vec![
            "● ".fg(Color::Green),
            name.clone().fg(BONE),
        ]))
    });
    f.render_widget(
        List::new(items).block(block(&format!("running ({})", app.loaded.len()))),
        area,
    );
}

fn render_chat(f: &mut Frame, app: &App, area: Rect) {
    let [log_area, input_area] =
        Layout::vertical([Constraint::Min(3), Constraint::Length(3)]).areas(area);

    let title = match &app.chat_model {
        Some(m) => format!("chat · {m}"),
        None => "chat".to_string(),
    };
    let mut lines: Vec<Line> = Vec::new();
    if app.chat_model.is_none() {
        lines.push(Line::from(
            "pick a model on the Models tab and press enter".fg(MUTED),
        ));
    }
    for (i, m) in app.transcript.iter().enumerate() {
        let user = m.role == "user";
        let who = if user { "you  › " } else { "ogre › " };
        let style = if user {
            Style::new().fg(BONE).bold()
        } else {
            Style::new().fg(BONE)
        };
        let last = i + 1 == app.transcript.len();
        let mut content = m.content.clone();
        if !user && last && app.streaming.is_some() {
            content.push('▌');
            if m.content.is_empty() {
                content = "… (the first reply also loads the model)".to_string();
            }
        }
        for (j, text) in content.split('\n').enumerate() {
            let prefix = if j == 0 { who } else { "       " };
            lines.push(Line::from(vec![
                Span::styled(prefix, Style::new().fg(if user { ACCENT } else { MUTED })),
                Span::styled(text.to_string(), style),
            ]));
        }
        lines.push(Line::raw(""));
    }

    let para = Paragraph::new(Text::from(lines))
        .wrap(Wrap { trim: false })
        .block(block(&title));
    let inner_height = log_area.height.saturating_sub(2);
    let total = para.line_count(log_area.width.saturating_sub(2)) as u16;
    let bottom = total.saturating_sub(inner_height);
    let offset = bottom.saturating_sub(app.scroll);
    f.render_widget(para.scroll((offset, 0)), log_area);

    let hint = if app.streaming.is_some() {
        "replying… esc to stop"
    } else {
        "message"
    };
    let input = Paragraph::new(app.chat_input.as_str())
        .fg(BONE)
        .block(block(hint).border_style(Style::new().fg(ACCENT)));
    f.render_widget(input, input_area);
    if app.mode == Mode::Normal {
        let width = input_area.width.saturating_sub(2);
        let x = (app.chat_input.chars().count() as u16).min(width.saturating_sub(1));
        f.set_cursor_position((input_area.x + 1 + x, input_area.y + 1));
    }
}

fn render_footer(f: &mut Frame, app: &App, area: Rect) {
    let keys = match (&app.mode, app.tab) {
        (Mode::PullPrompt, _) => "enter pull · esc cancel",
        (Mode::ConfirmDelete(_), _) => "y delete · any other key cancels",
        (_, Tab::Models) => {
            "↑↓ select · enter chat · t teleia · c claude · p pull · d delete · r refresh · tab · q quit"
        }
        (_, Tab::Running) => "r refresh · tab · q quit",
        (_, Tab::Chat) => {
            "enter send · esc stop · pgup/pgdn scroll · ctrl-l new · tab · ctrl-c quit"
        }
    };
    let mut spans = vec![Span::styled(keys, Style::new().fg(MUTED))];
    if let Some((msg, err)) = &app.status {
        spans.push(Span::raw("  "));
        spans.push(Span::styled(
            msg.clone(),
            Style::new().fg(if *err { ACCENT } else { BONE }),
        ));
    }
    f.render_widget(Paragraph::new(Line::from(spans)), area);
}

fn popup(area: Rect, width: u16, height: u16) -> Rect {
    let [v] = Layout::vertical([Constraint::Length(height)])
        .flex(Flex::Center)
        .areas(area);
    let [h] = Layout::horizontal([Constraint::Length(width)])
        .flex(Flex::Center)
        .areas(v);
    h
}

fn render_pull_prompt(f: &mut Frame, app: &App) {
    let area = popup(f.area(), f.area().width.min(76), 6);
    f.render_widget(Clear, area);
    let text = Text::from(vec![
        Line::from("<hf-repo> <file.gguf> [local-name]".fg(MUTED)),
        Line::from(
            "e.g. bartowski/Qwen2.5-7B-Instruct-GGUF Qwen2.5-7B-Instruct-Q4_K_M.gguf".fg(MUTED),
        ),
        Line::raw(""),
        Line::from(vec!["› ".fg(ACCENT), app.pull_input.clone().fg(BONE)]),
    ]);
    f.render_widget(
        Paragraph::new(text)
            .wrap(Wrap { trim: false })
            .block(block("pull from Hugging Face").border_style(Style::new().fg(ACCENT))),
        area,
    );
    let x = (2 + app.pull_input.chars().count() as u16).min(area.width.saturating_sub(3));
    f.set_cursor_position((area.x + 1 + x, area.y + 4));
}

fn render_confirm(f: &mut Frame, name: &str) {
    let area = popup(f.area(), f.area().width.min(60), 3);
    f.render_widget(Clear, area);
    f.render_widget(
        Paragraph::new(Line::from(vec![
            "delete ".fg(BONE),
            name.to_string().fg(ACCENT).bold(),
            "?  y / n".fg(BONE),
        ]))
        .block(block("confirm").border_style(Style::new().fg(ACCENT))),
        area,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tui::app::Msg;
    use crate::tui::client::{ChatMessage, Details, Model};
    use ratatui::backend::TestBackend;
    use ratatui::Terminal;

    fn screen(app: &App) -> String {
        let mut term = Terminal::new(TestBackend::new(90, 20)).unwrap();
        term.draw(|f| render(f, app)).unwrap();
        let buf = term.backend().buffer();
        (0..buf.area.height)
            .map(|y| {
                (0..buf.area.width)
                    .map(|x| buf[(x, y)].symbol())
                    .collect::<String>()
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    #[test]
    fn every_tab_and_prompt_renders() {
        let mut app = App::new("http://127.0.0.1:11435");
        app.on_msg(Msg::Models(Ok(vec![Model {
            name: "qwen-7b-q4_k_m".into(),
            size: 4 * 1_073_741_824,
            details: Details {
                parameter_size: "7B".into(),
                quantization_level: "Q4_K_M".into(),
            },
        }])));
        app.on_msg(Msg::Loaded(Ok(vec!["qwen-7b-q4_k_m".into()])));
        let s = screen(&app);
        assert!(s.contains("qwen-7b-q4_k_m") && s.contains("4.0 GiB") && s.contains("online"));

        app.tab = Tab::Running;
        assert!(screen(&app).contains("running (1)"));

        app.tab = Tab::Chat;
        app.chat_model = Some("qwen-7b-q4_k_m".into());
        app.transcript = vec![
            ChatMessage::user("hello"),
            ChatMessage::assistant("line one\nline two"),
        ];
        let s = screen(&app);
        assert!(s.contains("you  › hello") && s.contains("line two"));

        app.tab = Tab::Models;
        app.mode = Mode::PullPrompt;
        assert!(screen(&app).contains("pull from Hugging Face"));
        app.mode = Mode::ConfirmDelete("qwen-7b-q4_k_m".into());
        assert!(screen(&app).contains("y / n"));
    }

    #[test]
    fn tiny_terminal_does_not_panic() {
        let app = App::new("http://x");
        let mut term = Terminal::new(TestBackend::new(10, 4)).unwrap();
        term.draw(|f| render(f, &app)).unwrap();
    }
}
