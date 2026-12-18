use std::ffi::OsStr;
use std::path::Path;
use std::process::Stdio;
use std::sync::Arc;
use std::sync::atomic::{AtomicI32, Ordering};
use std::time::{Duration, Instant};

use serde::Deserialize;
use serde_json::{Map, Value, json};
use tokio::io::{AsyncRead, AsyncReadExt};
use tokio::process::Command;
use tokio_util::sync::CancellationToken;

use crate::error::{Error, Result};
use crate::ollama::ToolSpec;
use crate::tools::fs::obj;

const ALLOWED_ENV: &[&str] = &["PATH", "HOME", "LANG", "LC_ALL", "TERM", "TMPDIR", "USER"];
const MAX_PIPE_DRAIN_AFTER_EXIT: Duration = Duration::from_secs(2);

pub fn tool_spec() -> ToolSpec {
    ToolSpec {
        name: "run_command",
        description: "Run an executable directly with explicit argv (no implicit shell). Environment variables are cleared except a minimal safe set.",
        parameters: json!({
            "type": "object",
            "properties": {
                "program": { "type": "string", "description": "Executable name or path." },
                "args": { "type": "array", "items": { "type": "string" }, "description": "Command arguments." },
                "cwd": { "type": "string", "description": "Optional working directory." }
            },
            "required": ["program"]
        }),
    }
}

#[derive(Deserialize)]
pub struct RunCommandArgs {
    pub program: String,
    #[serde(default)]
    pub args: Vec<String>,
    #[serde(default)]
    pub cwd: Option<String>,
}

/// Ensures the spawned child process group is killed and `active_pgid` is cleared even if the
/// `run_command` future is dropped early or unwinds on panic.
struct PgidGuard {
    pgid: i32,
    active: Arc<AtomicI32>,
    armed: bool,
}

impl PgidGuard {
    fn register(pgid: i32, active: &Arc<AtomicI32>) -> Self {
        if pgid > 0 {
            active.store(pgid, Ordering::SeqCst);
        }
        Self {
            pgid,
            active: Arc::clone(active),
            armed: pgid > 0,
        }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for PgidGuard {
    fn drop(&mut self) {
        if self.armed {
            kill_process_group(self.pgid);
        }
        if self.pgid > 0 {
            let _ = self
                .active
                .compare_exchange(self.pgid, 0, Ordering::SeqCst, Ordering::SeqCst);
        }
    }
}

/// Executes `program` directly without invoking a shell, isolated in its own process group so
/// timeouts, `Ctrl+C`, dropped futures, and the macOS kill-switch terminate the entire child tree.
pub async fn run_command(
    program: &str,
    args: &[String],
    cwd: &Path,
    timeout: Duration,
    max_output_bytes: usize,
    cancel: &CancellationToken,
    active_pgid: &Arc<AtomicI32>,
) -> Result<Map<String, Value>> {
    run_command_with_env(
        program,
        args,
        cwd,
        timeout,
        max_output_bytes,
        &[],
        cancel,
        active_pgid,
    )
    .await
}

/// Like [`run_command`], adding explicit environment overrides on top of the minimal allowlist
/// (e.g. `GIT_CEILING_DIRECTORIES` for auto-approved `git`).
#[allow(clippy::too_many_arguments)]
pub async fn run_command_with_env(
    program: &str,
    args: &[String],
    cwd: &Path,
    timeout: Duration,
    max_output_bytes: usize,
    extra_env: &[(&str, &OsStr)],
    cancel: &CancellationToken,
    active_pgid: &Arc<AtomicI32>,
) -> Result<Map<String, Value>> {
    if program.trim().is_empty() {
        return Err(Error::InvalidArgs {
            tool: "run_command".into(),
            message: "program cannot be empty".into(),
        });
    }

    let mut cmd = Command::new(program);
    cmd.args(args)
        .current_dir(cwd)
        .env_clear()
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);

    for key in ALLOWED_ENV {
        if let Some(val) = std::env::var_os(key) {
            cmd.env(key, val);
        }
    }
    for (key, val) in extra_env {
        cmd.env(key, val);
    }

    // SAFETY: `setsid` is async-signal-safe and places the child in a fresh process group whose
    // PGID equals its PID so `killpg` can terminate grandchildren too.
    unsafe {
        cmd.pre_exec(|| {
            if libc::setsid() == -1 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        });
    }

    let started = Instant::now();
    let mut child = cmd.spawn().map_err(|source| Error::IoPath {
        path: program.into(),
        source,
    })?;
    let pgid = child
        .id()
        .and_then(|id| i32::try_from(id).ok())
        .unwrap_or(0);
    let mut pgid_guard = PgidGuard::register(pgid, active_pgid);

    let stdout = child.stdout.take().expect("stdout piped");
    let stderr = child.stderr.take().expect("stderr piped");
    let stdout_task = tokio::spawn(read_bounded(stdout, max_output_bytes));
    let stderr_task = tokio::spawn(read_bounded(stderr, max_output_bytes));

    let (status, mut timed_out) = tokio::select! {
        biased;
        () = cancel.cancelled() => {
            stdout_task.abort();
            stderr_task.abort();
            kill_process_group(pgid);
            let _ = tokio::time::timeout(Duration::from_millis(500), child.wait()).await;
            return Err(Error::Cancelled);
        }
        res = tokio::time::timeout(timeout, child.wait()) => {
            match res {
                Ok(status) => (Some(status?), false),
                Err(_) => {
                    kill_process_group(pgid);
                    let _ = tokio::time::timeout(Duration::from_millis(500), child.wait()).await;
                    (None, true)
                }
            }
        }
    };

    // Bound pipe draining so a backgrounded grandchild holding stdout/stderr open cannot hang past
    // `timeout` or ignore cancellation.
    let remaining = timeout.saturating_sub(started.elapsed());
    let drain_budget = remaining
        .min(MAX_PIPE_DRAIN_AFTER_EXIT)
        .max(Duration::from_millis(100));
    let drain_abort_out = stdout_task.abort_handle();
    let drain_abort_err = stderr_task.abort_handle();
    let drain_fut = async { tokio::join!(stdout_task, stderr_task) };

    let (out_bytes, out_trunc, err_bytes, err_trunc) = tokio::select! {
        biased;
        () = cancel.cancelled() => {
            drain_abort_out.abort();
            drain_abort_err.abort();
            return Err(Error::Cancelled);
        }
        drained = tokio::time::timeout(drain_budget, drain_fut) => {
            match drained {
                Ok((out_res, err_res)) => {
                    let (ob, ot) = out_res.unwrap_or_else(|_| Ok((Vec::new(), false)))?;
                    let (eb, et) = err_res.unwrap_or_else(|_| Ok((Vec::new(), false)))?;
                    (ob, ot, eb, et)
                }
                Err(_) => {
                    drain_abort_out.abort();
                    drain_abort_err.abort();
                    kill_process_group(pgid);
                    timed_out = true;
                    (Vec::new(), true, Vec::new(), true)
                }
            }
        }
    };

    if !timed_out {
        pgid_guard.disarm();
    }

    Ok(obj(json!({
        "exit_code": status.and_then(|s| s.code()),
        "timed_out": timed_out,
        "stdout": String::from_utf8_lossy(&out_bytes),
        "stderr": String::from_utf8_lossy(&err_bytes),
        "stdout_truncated": out_trunc,
        "stderr_truncated": err_trunc,
    })))
}

pub fn kill_process_group(pgid: i32) {
    if pgid > 0 {
        // SAFETY: `pgid` was returned from spawning a child that called `setsid()`.
        unsafe {
            libc::killpg(pgid, libc::SIGKILL);
        }
    }
}

async fn read_bounded<R: AsyncRead + Unpin>(
    mut reader: R,
    limit: usize,
) -> std::io::Result<(Vec<u8>, bool)> {
    let mut buf = Vec::new();
    let mut chunk = [0u8; 4096];
    let mut truncated = false;
    loop {
        let n = reader.read(&mut chunk).await?;
        if n == 0 {
            break;
        }
        if buf.len() < limit {
            let take = n.min(limit - buf.len());
            buf.extend_from_slice(&chunk[..take]);
            if take < n {
                truncated = true;
            }
        } else {
            truncated = true;
        }
    }
    Ok((buf, truncated))
}
