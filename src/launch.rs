//! Coding agents ogre can start on one of its models: `ogre launch <agent>`
//! and the dashboard's `t` / `c` keys.
//!
//! Each agent is pointed at the API it speaks on this server — teleia at the
//! OpenAI-compatible `/v1` relay, Claude Code at the Anthropic-compatible
//! `/v1/messages` relay — so nothing about the agent's own config changes.

use std::process::Command;

/// An agent ogre knows how to launch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum Agent {
    /// teleia, over the OpenAI-compatible `/v1` relay.
    Teleia,
    /// Claude Code, over the Anthropic-compatible `/v1/messages` relay.
    Claude,
}

impl Agent {
    /// The program run, and the name shown to the user.
    pub fn program(self) -> &'static str {
        match self {
            Agent::Teleia => "teleia",
            Agent::Claude => "claude",
        }
    }
}

/// `agent` on `model`, aimed at the ogre server at `base`
/// (`http://host:port`), with `extra` passed through to the agent.
pub fn command(agent: Agent, base: &str, model: &str, extra: &[String]) -> Command {
    let mut cmd = Command::new(agent.program());
    match agent {
        // `--no-pull` because teleia's pull pre-flight is Ollama-only.
        Agent::Teleia => {
            cmd.args([
                "--model",
                model,
                "--base-url",
                &format!("{base}/v1"),
                "--no-pull",
            ]);
        }
        // Claude Code reads its endpoint and models from the environment. The
        // token is a placeholder (ogre has no auth); ANTHROPIC_API_KEY is
        // blanked so a real key in the user's shell is never sent here and
        // does not override the token. The small/fast and every tier alias
        // map to the same local model, so background calls stay on ogre too.
        Agent::Claude => {
            cmd.env("ANTHROPIC_BASE_URL", base)
                .env("ANTHROPIC_AUTH_TOKEN", "ogre")
                .env("ANTHROPIC_API_KEY", "")
                .env("ANTHROPIC_MODEL", model)
                .env("ANTHROPIC_SMALL_FAST_MODEL", model)
                .env("ANTHROPIC_DEFAULT_OPUS_MODEL", model)
                .env("ANTHROPIC_DEFAULT_SONNET_MODEL", model)
                .env("ANTHROPIC_DEFAULT_HAIKU_MODEL", model)
                .env("CLAUDE_CODE_SUBAGENT_MODEL", model)
                .env("CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC", "1");
        }
    }
    cmd.args(extra);
    cmd
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::OsStr;

    fn args(cmd: &Command) -> Vec<&str> {
        cmd.get_args().map(|a| a.to_str().unwrap()).collect()
    }

    fn env<'a>(cmd: &'a Command, key: &str) -> Option<&'a OsStr> {
        cmd.get_envs().find(|(k, _)| *k == key).and_then(|(_, v)| v)
    }

    #[test]
    fn teleia_targets_this_servers_v1_relay() {
        let cmd = command(Agent::Teleia, "http://127.0.0.1:11435", "qwen-7b", &[]);
        assert_eq!(cmd.get_program(), "teleia");
        assert_eq!(
            args(&cmd),
            [
                "--model",
                "qwen-7b",
                "--base-url",
                "http://127.0.0.1:11435/v1",
                "--no-pull"
            ]
        );
    }

    #[test]
    fn claude_targets_this_server_with_every_tier_on_the_model() {
        let cmd = command(
            Agent::Claude,
            "http://127.0.0.1:11435",
            "qwen-7b",
            &["-p".into(), "hi".into()],
        );
        assert_eq!(cmd.get_program(), "claude");
        assert_eq!(args(&cmd), ["-p", "hi"]);
        assert_eq!(
            env(&cmd, "ANTHROPIC_BASE_URL"),
            Some(OsStr::new("http://127.0.0.1:11435"))
        );
        assert_eq!(env(&cmd, "ANTHROPIC_API_KEY"), Some(OsStr::new("")));
        for k in [
            "ANTHROPIC_MODEL",
            "ANTHROPIC_SMALL_FAST_MODEL",
            "ANTHROPIC_DEFAULT_OPUS_MODEL",
            "ANTHROPIC_DEFAULT_SONNET_MODEL",
            "ANTHROPIC_DEFAULT_HAIKU_MODEL",
            "CLAUDE_CODE_SUBAGENT_MODEL",
        ] {
            assert_eq!(env(&cmd, k), Some(OsStr::new("qwen-7b")), "{k}");
        }
    }

    #[test]
    fn extra_args_follow_teleias_own() {
        let cmd = command(Agent::Teleia, "http://h:1", "m", &["--resume".into()]);
        assert_eq!(args(&cmd).last(), Some(&"--resume"));
    }
}
