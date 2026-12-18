use std::fmt::Write as _;
use std::io::{self, IsTerminal, Write as _};
use std::sync::Arc;
use std::thread;
use std::time::Instant;

use tokio::runtime::Handle;
use tokio::sync::{Mutex, mpsc};
use tokio_util::sync::CancellationToken;

use crate::error::{Error, Result};
use crate::security::policy::{PolicyDecision, SessionScope, Tier};
use crate::tools::fs::truncate_utf8;

const MAX_INTENT_DISPLAY_BYTES: usize = 512;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConfirmDecision {
    AllowOnce,
    AllowSession(SessionScope),
    Deny,
}

#[derive(Debug, Clone)]
pub struct ConfirmRequest {
    pub tool: String,
    pub summary: String,
    pub intent: Option<String>,
    pub decision: PolicyDecision,
}

pub trait Confirmer: Send + Sync {
    /// Invoked off the Tokio async worker thread (inside `spawn_blocking`). Implementations may
    /// wait on I/O and should return `Err(Error::Cancelled)` promptly when `cancel` fires.
    fn confirm(&self, req: &ConfirmRequest, cancel: &CancellationToken) -> Result<ConfirmDecision>;

    /// Name of the host macOS terminal app if answering the prompt requires focusing that terminal
    /// (allowing the runtime to restore focus back to the explicitly approved app before re-checking
    /// focus TOCTOU). Non-terminal confirmers and in-process test confirmers return `None`.
    fn host_app(&self) -> Option<&str> {
        None
    }
}

type StampedLine = (Instant, String);

/// Shared, lazily-spawned detached OS thread reading lines from stdin into an async channel.
/// Unlike `tokio::io::stdin()`, a detached OS thread never blocks Tokio runtime shutdown after
/// `Ctrl+C` or the kill-switch, and sharing one reader avoids losing buffered lines between the
/// chat REPL and interactive confirmation prompts.
#[derive(Clone, Default)]
pub struct StdinReader {
    rx: Arc<Mutex<Option<mpsc::Receiver<StampedLine>>>>,
}

impl StdinReader {
    pub fn new() -> Self {
        Self::default()
    }

    async fn read_stamped(&self) -> Result<Option<(Instant, String)>> {
        let mut guard = self.rx.lock().await;
        if guard.is_none() {
            // Bound to 1 line so a piped input stream cannot grow memory without bound and
            // type-ahead cannot accumulate ahead of confirmation prompts.
            let (tx, rx) = mpsc::channel(1);
            thread::Builder::new()
                .name("argocu-stdin".into())
                .spawn(move || {
                    let stdin = io::stdin();
                    let mut line = String::new();
                    loop {
                        line.clear();
                        match stdin.read_line(&mut line) {
                            Ok(0) | Err(_) => break,
                            Ok(_) => {
                                let read_at = Instant::now();
                                if tx.blocking_send((read_at, line.clone())).is_err() {
                                    break;
                                }
                            }
                        }
                    }
                })?;
            *guard = Some(rx);
        }
        let rx = guard.as_mut().expect("stdin receiver initialized");
        Ok(rx.recv().await)
    }

    pub async fn read_line(&self) -> Result<Option<String>> {
        Ok(self.read_stamped().await?.map(|(_, line)| line))
    }

    /// Discards any lines already buffered in the channel and returns a monotonic cutoff timestamp
    /// so lines parked in `blocking_send` prior to the prompt are also ignored.
    pub async fn drain_pending(&self) -> Instant {
        let cutoff = Instant::now();
        let mut guard = self.rx.lock().await;
        if let Some(rx) = guard.as_mut() {
            while rx.try_recv().is_ok() {}
        }
        cutoff
    }

    /// Reads the first line recorded at or after `cutoff`, aborting promptly when `cancel` fires.
    pub async fn read_line_since(
        &self,
        cutoff: Instant,
        cancel: &CancellationToken,
    ) -> Result<Option<String>> {
        loop {
            let next = tokio::select! {
                biased;
                () = cancel.cancelled() => return Err(Error::Cancelled),
                res = self.read_stamped() => res?,
            };
            let Some((read_at, line)) = next else {
                return Ok(None);
            };
            if read_at >= cutoff {
                return Ok(Some(line));
            }
        }
    }
}

/// Interactive terminal prompt; fails closed (denies) when stdin/stderr is not a TTY, flushes
/// kernel TTY type-ahead and pre-prompt buffered lines, drops the `stderr` lock before waiting on
/// stdin, escapes terminal control characters, and aborts immediately when `cancel` fires.
pub struct StdinConfirmer {
    stdin: StdinReader,
    host_app: Option<String>,
}

impl StdinConfirmer {
    pub fn new(stdin: StdinReader) -> Self {
        Self {
            stdin,
            host_app: detect_host_terminal_app(),
        }
    }
}

fn detect_host_terminal_app() -> Option<String> {
    if !cfg!(target_os = "macos") {
        return None;
    }
    let term_program = std::env::var("TERM_PROGRAM")
        .or_else(|_| std::env::var("LC_TERMINAL"))
        .ok()?;
    let app = match term_program.as_str() {
        "Apple_Terminal" => "Terminal",
        "iTerm.app" | "iTerm2" => "iTerm2",
        "WezTerm" => "WezTerm",
        "ghostty" => "Ghostty",
        "WarpTerminal" => "Warp",
        "vscode" => "Visual Studio Code",
        "Alacritty" => "Alacritty",
        _ => return None,
    };
    Some(app.to_string())
}

impl Confirmer for StdinConfirmer {
    fn host_app(&self) -> Option<&str> {
        self.host_app.as_deref()
    }

    fn confirm(&self, req: &ConfirmRequest, cancel: &CancellationToken) -> Result<ConfirmDecision> {
        if cancel.is_cancelled() {
            return Err(Error::Cancelled);
        }
        if !io::stdin().is_terminal() || !io::stderr().is_terminal() {
            let _ = writeln!(
                io::stderr(),
                "[argocu] denied '{}' because stdin/stderr is not interactive",
                strip_unsafe_terminal_chars(&req.tool, false)
            );
            return Ok(ConfirmDecision::Deny);
        }

        if req.decision.tier == Tier::Auto {
            return Ok(ConfirmDecision::AllowOnce);
        }
        let session_scope = req.decision.offered_session_scope().cloned();

        // Flush kernel TTY input buffer before recording the cutoff so unread type-ahead (including
        // before `argocu-stdin` is spawned lazily) cannot auto-answer this prompt.
        // SAFETY: `STDIN_FILENO` is confirmed to be a TTY above; `TCIFLUSH` only discards unread input.
        unsafe {
            let _ = libc::tcflush(libc::STDIN_FILENO, libc::TCIFLUSH);
        }
        let handle = Handle::current();
        let prompt_cutoff = handle.block_on(self.stdin.drain_pending());

        let tool_safe = sanitize_terminal_inline(&req.tool);
        let reason_safe = sanitize_terminal_inline(&req.decision.reason);
        {
            let mut stderr = io::stderr().lock();
            writeln!(stderr)?;
            writeln!(
                stderr,
                "[argocu confirm | {}] tool: {tool_safe}",
                req.decision.tier.label()
            )?;
            writeln!(
                stderr,
                "  action: {}",
                sanitize_terminal_multiline(&req.summary, "    ")
            )?;
            if let Some(intent) = &req.intent {
                let (head, clipped) = truncate_utf8(intent, MAX_INTENT_DISPLAY_BYTES);
                let suffix = if clipped { "..." } else { "" };
                writeln!(
                    stderr,
                    "  model intent (untrusted): {}{suffix}",
                    sanitize_terminal_inline(head)
                )?;
            }
            writeln!(stderr, "  reason: {reason_safe}")?;
            // Repeat compact header after potentially long Tier 2 payloads so newline padding cannot
            // scroll the tool and reason out of view above `Approve?`.
            writeln!(
                stderr,
                "  [argocu confirm | {}] tool: {tool_safe} — {reason_safe}",
                req.decision.tier.label()
            )?;
            stderr.flush()?;
        }

        loop {
            {
                let mut stderr = io::stderr().lock();
                if let Some(scope) = &session_scope {
                    write!(
                        stderr,
                        "  Approve? [y]es / [s]ession ({}) / [N]o: ",
                        sanitize_terminal_inline(&scope.to_string())
                    )?;
                } else {
                    write!(stderr, "  Approve? [y]es / [N]o: ")?;
                }
                stderr.flush()?;
            }

            let Some(line) = handle.block_on(self.stdin.read_line_since(prompt_cutoff, cancel))?
            else {
                return Ok(ConfirmDecision::Deny);
            };
            if cancel.is_cancelled() {
                return Err(Error::Cancelled);
            }
            match line.trim().to_ascii_lowercase().as_str() {
                "y" | "yes" => return Ok(ConfirmDecision::AllowOnce),
                "s" | "session" => {
                    if let Some(scope) = &session_scope {
                        return Ok(ConfirmDecision::AllowSession(scope.clone()));
                    }
                }
                "" | "n" | "no" => return Ok(ConfirmDecision::Deny),
                _ => {
                    let mut stderr = io::stderr().lock();
                    writeln!(stderr, "  please enter y, n, or s (when available)")?;
                    stderr.flush()?;
                }
            }
        }
    }
}

/// Strips/escapes ASCII/C1 control characters and Unicode BiDi override/isolate marks so untrusted
/// strings cannot spoof prior terminal lines, inject ANSI/OSC sequences, or reverse rendered text.
pub fn sanitize_terminal_inline(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        if is_unsafe_terminal_char(ch) {
            let _ = write!(&mut out, "\\u{{{:04x}}}", ch as u32);
        } else {
            out.push(ch);
        }
    }
    out
}

/// Like `sanitize_terminal_inline`, but preserves `\n` as `\n<indent>` so multi-line scripts and
/// replies remain inspectable without allowing forged unindented lines, ANSI/OSC/CR, or BiDi tricks.
pub fn sanitize_terminal_multiline(s: &str, indent: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        if ch == '\n' {
            out.push('\n');
            out.push_str(indent);
        } else if ch == '\t' {
            out.push_str("    ");
        } else if is_unsafe_terminal_char(ch) {
            let _ = write!(&mut out, "\\u{{{:04x}}}", ch as u32);
        } else {
            out.push(ch);
        }
    }
    out
}

/// Strips ASCII/C1 control characters and Unicode BiDi override/isolate marks for non-TTY output
/// so piped or redirected logs cannot carry ANSI/OSC/CR/BiDi sequences into a later viewer.
/// Set `preserve_whitespace` to keep `\n` and `\t` intact for multi-line replies and structured text.
pub fn strip_unsafe_terminal_chars(s: &str, preserve_whitespace: bool) -> String {
    s.chars()
        .filter(|&ch| {
            (preserve_whitespace && matches!(ch, '\n' | '\t')) || !is_unsafe_terminal_char(ch)
        })
        .collect()
}

fn is_unsafe_terminal_char(ch: char) -> bool {
    ch.is_control()
        || matches!(
            ch,
            '\u{061C}' | '\u{200E}'..='\u{200F}' | '\u{202A}'..='\u{202E}' | '\u{2066}'..='\u{2069}'
        )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn escapes_ansi_osc_cr_and_bidi_in_terminal_strings() {
        let evil = "harmless\r\x1b]52;c;YQ==\x07\x1b[2K\u{202E}  Approve? [y]es\nline2";
        let inline = sanitize_terminal_inline(evil);
        assert!(!inline.contains('\x1b'));
        assert!(!inline.contains('\x07'));
        assert!(!inline.contains('\r'));
        assert!(!inline.contains('\n'));
        assert!(!inline.contains('\u{202E}'));

        let multi = sanitize_terminal_multiline(evil, "    ");
        assert!(!multi.contains('\x1b'));
        assert!(!multi.contains('\r'));
        assert!(!multi.contains('\u{202E}'));
        assert!(multi.ends_with("\n    line2"));
    }

    #[tokio::test]
    async fn drain_pending_discards_queued_and_stale_typeahead_without_losing_eof() {
        let (tx, rx) = mpsc::channel(2);
        let stale = Instant::now();
        tx.send((stale, "yes\n".to_string())).await.unwrap();
        let reader = StdinReader {
            rx: Arc::new(Mutex::new(Some(rx))),
        };
        let cutoff = reader.drain_pending().await;
        // Simulate a line already read before `cutoff` that was parked in `blocking_send`.
        tx.send((stale, "yes-parked\n".to_string())).await.unwrap();
        tx.send((Instant::now(), "no\n".to_string())).await.unwrap();
        let cancel = CancellationToken::new();
        assert_eq!(
            reader
                .read_line_since(cutoff, &cancel)
                .await
                .unwrap()
                .as_deref(),
            Some("no\n")
        );
        drop(tx);
        let cutoff2 = reader.drain_pending().await;
        assert_eq!(
            reader.read_line_since(cutoff2, &cancel).await.unwrap(),
            None
        );
    }
}
