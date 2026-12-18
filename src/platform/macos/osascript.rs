use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::AtomicI32;
use std::time::Duration;

use tokio_util::sync::CancellationToken;

use crate::error::{Error, Result};
use crate::platform::ExecContext;
use crate::tools::shell;

const FRONTMOST_TIMEOUT: Duration = Duration::from_secs(3);
const FRONTMOST_MAX_BYTES: usize = 4096;

/// Executes an AppleScript via `/usr/bin/osascript` using `shell::run_command` so it inherits
/// timeout, `setsid`/`active_pgid` tracking, `CancellationToken` abort, minimal env, and bounded
/// output. Extra arguments follow `--` so scripts consume them via `on run argv`.
pub async fn run_script(script: &str, args: &[String], ctx: &ExecContext) -> Result<String> {
    if script.trim().is_empty() {
        return Err(Error::InvalidArgs {
            tool: "run_applescript".into(),
            message: "script cannot be empty".into(),
        });
    }
    let mut argv = Vec::with_capacity(args.len() + 3);
    argv.push("-e".to_string());
    argv.push(script.to_string());
    argv.push("--".to_string());
    argv.extend(args.iter().cloned());

    let res = shell::run_command(
        "/usr/bin/osascript",
        &argv,
        Path::new("/"),
        ctx.timeout,
        ctx.max_output_bytes,
        &ctx.cancel,
        &ctx.active_pgid,
    )
    .await?;

    if res["timed_out"].as_bool() == Some(true) {
        return Err(Error::Platform("osascript timed out".into()));
    }
    let code = res["exit_code"].as_i64().unwrap_or(-1);
    if code != 0 {
        let stderr = res["stderr"].as_str().unwrap_or("").trim();
        return Err(Error::Platform(format!(
            "osascript failed (exit {code}): {stderr}"
        )));
    }
    Ok(res["stdout"].as_str().unwrap_or("").trim().to_string())
}

pub async fn frontmost_app_name(cancel: &CancellationToken) -> Result<String> {
    let ctx = ExecContext {
        timeout: FRONTMOST_TIMEOUT,
        max_output_bytes: FRONTMOST_MAX_BYTES,
        cancel: cancel.clone(),
        active_pgid: Arc::new(AtomicI32::new(0)),
    };
    let name = run_script(
        "tell application \"System Events\" to get name of first application process whose frontmost is true",
        &[],
        &ctx,
    )
    .await?;
    if name.is_empty() {
        return Err(Error::Platform("frontmost app name was empty".into()));
    }
    Ok(name)
}

pub async fn open_app(app_name: &str, ctx: &ExecContext) -> Result<String> {
    let trimmed = app_name.trim();
    if trimmed.is_empty() {
        return Err(Error::InvalidArgs {
            tool: "open_app".into(),
            message: "app_name cannot be empty".into(),
        });
    }
    let argv = vec!["-a".to_string(), trimmed.to_string()];
    let res = shell::run_command(
        "/usr/bin/open",
        &argv,
        Path::new("/"),
        ctx.timeout,
        ctx.max_output_bytes,
        &ctx.cancel,
        &ctx.active_pgid,
    )
    .await?;

    if res["timed_out"].as_bool() == Some(true) {
        return Err(Error::Platform(format!("open -a '{trimmed}' timed out")));
    }
    let code = res["exit_code"].as_i64().unwrap_or(-1);
    if code != 0 {
        let stderr = res["stderr"].as_str().unwrap_or("").trim();
        return Err(Error::Platform(format!(
            "open -a '{trimmed}' failed (exit {code}): {stderr}"
        )));
    }
    Ok(format!("opened '{trimmed}'"))
}
