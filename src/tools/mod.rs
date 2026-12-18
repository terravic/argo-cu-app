pub mod backup;
#[cfg(feature = "data-duckdb")]
pub mod data;
pub mod desktop;
pub mod fs;
pub mod shell;

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::AtomicI32;
use std::time::{Duration, Instant};

use serde::Deserialize;
use serde_json::{Map, Value, json};
use tokio_util::sync::CancellationToken;
use tracing::info;

use crate::config::Config;
use crate::error::{Error, Result};
use crate::ollama::{ImageData, ModelCapabilities, ToolCall, ToolResult, ToolSpec};
use crate::platform::{ExecContext, Platform};
use crate::security::confirm::{ConfirmDecision, ConfirmRequest, Confirmer};
use crate::security::policy::{
    Policy, PolicyDecision, SessionScope, Tier, canonicalize_for_policy, hardened_git_args,
    is_sensitive_app,
};
use crate::tools::desktop::{DesktopAction, is_desktop_tool};
use crate::tools::fs::{obj, truncate_utf8};
use crate::vision::{CaptureRegion, encode_jpeg};

const SESSION_PREVIEW_BYTES: usize = 4096;
const MAX_WINDOW_TITLE_BYTES: usize = 256;

pub fn active_tool_specs(caps: &ModelCapabilities, desktop_enabled: bool) -> Vec<ToolSpec> {
    let mut specs = fs::tool_specs();
    specs.push(shell::tool_spec());
    #[cfg(feature = "data-duckdb")]
    specs.push(data::tool_spec());
    if desktop_enabled {
        specs.extend(desktop::tool_specs(caps.vision));
    }
    specs
}

pub struct ToolRuntime {
    config: Config,
    platform: Arc<dyn Platform>,
    active_region: Option<CaptureRegion>,
    active_pgid: Arc<AtomicI32>,
}

impl ToolRuntime {
    pub fn new(config: Config, platform: Arc<dyn Platform>, active_pgid: Arc<AtomicI32>) -> Self {
        Self {
            config,
            platform,
            active_region: None,
            active_pgid,
        }
    }

    pub async fn dispatch(
        &mut self,
        call: &ToolCall,
        policy: &mut Policy,
        confirmer: &Arc<dyn Confirmer>,
        caps: &ModelCapabilities,
        cancel: &CancellationToken,
    ) -> Result<ToolResult> {
        let started = Instant::now();
        let outcome = self
            .dispatch_inner(call, policy, confirmer, caps, cancel)
            .await;
        let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
        let logged_tool = known_tool_name(&call.name);
        match outcome {
            Ok(result) => {
                info!(
                    tool = logged_tool,
                    elapsed_ms = format_args!("{elapsed_ms:.2}"),
                    "tool finished"
                );
                Ok(result)
            }
            Err(Error::Cancelled) => Err(Error::Cancelled),
            Err(err) => {
                info!(
                    tool = logged_tool,
                    elapsed_ms = format_args!("{elapsed_ms:.2}"),
                    error_kind = err.kind(),
                    "tool returned error"
                );
                Ok(ToolResult {
                    name: call.name.clone(),
                    response: obj(json!({ "error": err.to_string() })),
                    image: None,
                })
            }
        }
    }

    async fn dispatch_inner(
        &mut self,
        call: &ToolCall,
        policy: &mut Policy,
        confirmer: &Arc<dyn Confirmer>,
        caps: &ModelCapabilities,
        cancel: &CancellationToken,
    ) -> Result<ToolResult> {
        let name = call.name.as_str();
        match name {
            "list_dir" => {
                let args: fs::ListDirArgs = parse_args(name, &call.arguments)?;
                let target = resolve_opt(args.path.as_deref(), &self.config.cwd)?;
                let decision = policy.classify_read_recursive(&target);
                if !authorize_async(
                    policy,
                    confirmer,
                    name,
                    format!("list {}", target.display()),
                    None,
                    decision,
                    cancel,
                )
                .await?
                {
                    return Ok(denied(name));
                }
                let max_depth = args.max_depth;
                let resp = spawn_blocking(move || fs::list_dir(&target, max_depth)).await?;
                Ok(ok_result(name, resp))
            }
            "search_files" => {
                let args: fs::SearchFilesArgs = parse_args(name, &call.arguments)?;
                let target = resolve_opt(args.path.as_deref(), &self.config.cwd)?;
                let decision = policy.classify_read_recursive(&target);
                if !authorize_async(
                    policy,
                    confirmer,
                    name,
                    format!("search {:?} in {}", args.pattern, target.display()),
                    None,
                    decision,
                    cancel,
                )
                .await?
                {
                    return Ok(denied(name));
                }
                let pattern = args.pattern;
                let max_matches = args.max_matches;
                let max_file_bytes = self.config.max_file_bytes;
                let max_output_bytes = self.config.max_output_bytes;
                let search_cancel = cancel.clone();
                let resp = spawn_blocking(move || {
                    fs::search_files(
                        &target,
                        &pattern,
                        max_matches,
                        max_file_bytes,
                        max_output_bytes,
                        &search_cancel,
                    )
                })
                .await?;
                Ok(ok_result(name, resp))
            }
            "read_file" => {
                let args: fs::ReadFileArgs = parse_args(name, &call.arguments)?;
                let target = canonicalize_for_policy(Path::new(&args.path), &self.config.cwd)?;
                let decision = policy.classify_read(&target);
                if !authorize_async(
                    policy,
                    confirmer,
                    name,
                    format!("read {}", target.display()),
                    None,
                    decision,
                    cancel,
                )
                .await?
                {
                    return Ok(denied(name));
                }
                let max_read_bytes = self.config.max_file_bytes;
                let max_output_bytes = self.config.max_output_bytes;
                let resp = spawn_blocking(move || {
                    fs::read_file(
                        &target,
                        args.offset_line,
                        args.limit_lines,
                        max_read_bytes,
                        max_output_bytes,
                    )
                })
                .await?;
                Ok(ok_result(name, resp))
            }
            "write_file" => {
                let args: fs::WriteFileArgs = parse_args(name, &call.arguments)?;
                let target = canonicalize_for_policy(Path::new(&args.path), &self.config.cwd)?;
                let is_sensitive = policy.is_sensitive(&target);
                let decision = policy.classify_write(&target);
                let full_preview = decision.tier == Tier::Confirm;
                let summary =
                    format_write_summary(&target, &args.content, full_preview, is_sensitive);
                if !authorize_async(policy, confirmer, name, summary, None, decision, cancel)
                    .await?
                {
                    return Ok(denied(name));
                }
                let backup_dir = (!is_sensitive).then(|| self.config.backup_dir.clone());
                let max_bytes = self.config.max_file_bytes;
                let resp = spawn_blocking(move || {
                    fs::write_file(&target, &args.content, backup_dir.as_deref(), max_bytes)
                })
                .await?;
                Ok(ok_result(name, resp))
            }
            "edit_file" => {
                let args: fs::EditFileArgs = parse_args(name, &call.arguments)?;
                let target = canonicalize_for_policy(Path::new(&args.path), &self.config.cwd)?;
                let is_sensitive = policy.is_sensitive(&target);
                let decision = policy.classify_write(&target);
                let full_preview = decision.tier == Tier::Confirm;
                let summary = format_edit_summary(
                    &target,
                    &args.old_text,
                    &args.new_text,
                    full_preview,
                    is_sensitive,
                );
                if !authorize_async(policy, confirmer, name, summary, None, decision, cancel)
                    .await?
                {
                    return Ok(denied(name));
                }
                let backup_dir = (!is_sensitive).then(|| self.config.backup_dir.clone());
                let max_bytes = self.config.max_file_bytes;
                let resp = spawn_blocking(move || {
                    fs::edit_file(
                        &target,
                        &args.old_text,
                        &args.new_text,
                        backup_dir.as_deref(),
                        max_bytes,
                    )
                })
                .await?;
                Ok(ok_result(name, resp))
            }
            "run_command" => {
                let args: shell::RunCommandArgs = parse_args(name, &call.arguments)?;
                let cwd = resolve_opt(args.cwd.as_deref(), &self.config.cwd)?;
                let decision = policy.classify_command(&args.program, &args.args, &cwd);
                let is_auto = decision.tier == Tier::Auto;
                let git_ceiling = (is_auto && args.program == "git")
                    .then(|| {
                        policy
                            .containing_workspace(&cwd)
                            .and_then(|ws| ws.parent().map(Path::to_path_buf))
                    })
                    .flatten();
                let formatted_argv: Vec<String> = std::iter::once(&args.program)
                    .chain(args.args.iter())
                    .map(|a| format!("{a:?}"))
                    .collect();
                let summary = format!("{} (cwd: {})", formatted_argv.join(" "), cwd.display());
                if !authorize_async(policy, confirmer, name, summary, None, decision, cancel)
                    .await?
                {
                    return Ok(denied(name));
                }
                let exec_args = if is_auto && args.program == "git" {
                    hardened_git_args(&args.args, &cwd)
                } else {
                    args.args
                };
                let mut extra_env = Vec::new();
                if let Some(ceiling) = &git_ceiling {
                    extra_env.push(("GIT_CEILING_DIRECTORIES", ceiling.as_os_str()));
                }
                let resp = shell::run_command_with_env(
                    &args.program,
                    &exec_args,
                    &cwd,
                    self.config.shell_timeout,
                    self.config.max_output_bytes,
                    &extra_env,
                    cancel,
                    &self.active_pgid,
                )
                .await?;
                Ok(ok_result(name, resp))
            }
            #[cfg(feature = "data-duckdb")]
            "query_data" => {
                let args: data::QueryDataArgs = parse_args(name, &call.arguments)?;
                let mut bindings = Vec::with_capacity(args.files.len());
                let mut paths = Vec::with_capacity(args.files.len());
                for f in args.files {
                    let canon = canonicalize_for_policy(Path::new(&f.path), &self.config.cwd)?;
                    paths.push(canon.clone());
                    bindings.push((f.alias, canon));
                }
                let decision = policy.classify_data_query(&paths);
                let file_list: Vec<String> =
                    paths.iter().map(|p| p.display().to_string()).collect();
                if !authorize_async(
                    policy,
                    confirmer,
                    name,
                    format!("query_data over [{}]\n{}", file_list.join(", "), args.sql),
                    None,
                    decision,
                    cancel,
                )
                .await?
                {
                    return Ok(denied(name));
                }

                let (tx, rx) = tokio::sync::oneshot::channel();
                let watch_cancel = cancel.clone();
                let watch_timeout = self.config.shell_timeout;
                let watchdog = tokio::spawn(async move {
                    let Ok(handle) = rx.await else {
                        return;
                    };
                    tokio::select! {
                        biased;
                        () = watch_cancel.cancelled() => handle.interrupt(),
                        () = tokio::time::sleep(watch_timeout) => handle.interrupt(),
                    }
                });

                let sql = args.sql;
                let limit = args.limit;
                let max_output_bytes = self.config.max_output_bytes;
                let resp = spawn_blocking(move || {
                    data::query_data(&bindings, &sql, limit, max_output_bytes, Some(tx))
                })
                .await;
                watchdog.abort();
                if cancel.is_cancelled() {
                    return Err(Error::Cancelled);
                }
                Ok(ok_result(name, resp?))
            }
            other if is_desktop_tool(other) => {
                self.dispatch_desktop(other, &call.arguments, policy, confirmer, caps, cancel)
                    .await
            }
            _ => Err(Error::InvalidArgs {
                tool: "<unknown>".into(),
                message: "unknown or disabled tool".into(),
            }),
        }
    }

    async fn dispatch_desktop(
        &mut self,
        name: &str,
        args: &Map<String, Value>,
        policy: &mut Policy,
        confirmer: &Arc<dyn Confirmer>,
        caps: &ModelCapabilities,
        cancel: &CancellationToken,
    ) -> Result<ToolResult> {
        if !self.config.desktop {
            return Err(Error::Platform(
                "desktop tools are disabled (run on macOS without --no-desktop)".into(),
            ));
        }
        let action = desktop::parse_action(name, args)?;
        if action.requires_vision() && !caps.vision {
            return Err(Error::InvalidArgs {
                tool: name.into(),
                message: "selected model does not support vision; screenshot/coordinate tools are disabled".into(),
            });
        }

        let needs_frontmost = !matches!(
            name,
            "take_screenshot" | "list_windows" | "wait" | "run_applescript" | "open_app"
        );
        let points = pointer_points(&action);
        let pinned_window_id = self.active_region.and_then(|r| r.window_id);

        let mut pre_prompt_frontmost: Option<String> = None;
        let (mut target_app, mut decision) = match &action {
            DesktopAction::TakeScreenshot {
                window_id: Some(id),
                ..
            } => match self.find_window_owner(*id).await {
                Some(owner) => {
                    let dec = policy.classify_desktop(name, Some(&owner), None);
                    (Some(owner), dec)
                }
                None => (
                    None,
                    PolicyDecision::confirm(
                        format!("screenshot targets unknown or unavailable window {id}"),
                        None,
                    ),
                ),
            },
            DesktopAction::OpenApp { app_name, .. } => {
                let dec = policy.classify_desktop(name, Some(app_name), None);
                (Some(app_name.clone()), dec)
            }
            _ if !needs_frontmost => (None, policy.classify_desktop(name, None, None)),
            _ => {
                let frontmost = self.query_frontmost_app(cancel).await?;
                pre_prompt_frontmost = frontmost.clone();
                let key_slice = match &action {
                    DesktopAction::Hotkey { keys, .. } => Some(keys.as_slice()),
                    DesktopAction::KeyDown { key, .. } => Some(std::slice::from_ref(key)),
                    _ => None,
                };
                if let Some(id) = pinned_window_id
                    && !points.is_empty()
                {
                    // Resolve the pinned window's actual owner so pinning a background/sensitive
                    // window while a `ControlApp`-approved app is frontmost cannot bypass HITL.
                    match self.find_window_owner(id).await {
                        None => (
                            None,
                            PolicyDecision::confirm(
                                format!(
                                    "pinned window {id} is missing or unavailable (per-action approval required)"
                                ),
                                None,
                            ),
                        ),
                        Some(owner)
                            if frontmost
                                .as_deref()
                                .is_none_or(|f| !f.eq_ignore_ascii_case(&owner)) =>
                        {
                            let dec = PolicyDecision::confirm(
                                format!(
                                    "pinned window {id} belongs to '{owner}' (frontmost is {:?}); per-action approval required",
                                    frontmost.as_deref().unwrap_or("unknown")
                                ),
                                None,
                            );
                            (Some(owner), dec)
                        }
                        Some(owner) => {
                            let dec = policy.classify_desktop(name, Some(&owner), key_slice);
                            (Some(owner), dec)
                        }
                    }
                } else {
                    let dec = policy.classify_desktop(name, frontmost.as_deref(), key_slice);
                    (frontmost, dec)
                }
            }
        };

        // Run topmost-window hit-testing for pointer actions (whether or not already
        // session-approved) whenever a capture region is active, so events landing on an
        // overlapping or background window (including nameless overlays) cannot be mislabeled as
        // the frontmost app or offered a misleading `ControlApp` session scope.
        if needs_frontmost
            && !points.is_empty()
            && let Some(region) = self.active_region
            && let PointerHitCheck::Mismatch {
                actual_owner,
                reason,
            } = self
                .check_pointer_targets(target_app.as_deref(), &region, &points)
                .await
        {
            if matches!(name, "move" | "scroll")
                && actual_owner
                    .as_deref()
                    .is_some_and(|owner| !is_sensitive_app(owner))
            {
                target_app = actual_owner;
                decision = policy.classify_desktop(name, target_app.as_deref(), None);
            } else {
                let host_frontmost = confirmer.host_app().is_some_and(|host| {
                    pre_prompt_frontmost
                        .as_deref()
                        .is_some_and(|f| f.eq_ignore_ascii_case(host))
                });
                let optional_scope = if pinned_window_id.is_none()
                    && host_frontmost
                    && !matches!(name, "move" | "scroll")
                {
                    actual_owner
                        .as_deref()
                        .filter(|owner| !is_sensitive_app(owner))
                        .map(|owner| SessionScope::ControlApp(owner.to_string()))
                } else {
                    None
                };
                target_app = actual_owner;
                let suffix = if optional_scope.is_some() {
                    "host terminal is frontmost; confirm before interacting"
                } else {
                    "per-action approval required"
                };
                decision = PolicyDecision::confirm(format!("{reason} ({suffix})"), optional_scope);
            }
        }

        let intent = Some(action.intent().to_string()).filter(|s| !s.is_empty());
        let is_targetable_action = matches!(
            action,
            DesktopAction::TakeScreenshot { .. }
                | DesktopAction::Click { .. }
                | DesktopAction::DoubleClick { .. }
                | DesktopAction::TripleClick { .. }
                | DesktopAction::RightClick { .. }
                | DesktopAction::MiddleClick { .. }
                | DesktopAction::MouseDown { .. }
                | DesktopAction::MouseUp { .. }
                | DesktopAction::Move { .. }
                | DesktopAction::Scroll { .. }
                | DesktopAction::DragAndDrop { .. }
        );
        let summary = if is_targetable_action {
            let label = target_app.as_deref().unwrap_or("unknown");
            format!("{} [target app: {label}]", action.summary())
        } else {
            action.summary()
        };
        let (was_prompted, pending_scope) =
            match request_authorization(policy, confirmer, name, summary, intent, decision, cancel)
                .await?
            {
                AuthOutcome::AlreadyApproved => (false, None),
                AuthOutcome::Allowed { granted_scope } => (true, granted_scope),
                AuthOutcome::Denied => return Ok(denied(name)),
            };

        // Guard against focus TOCTOU before recording any newly granted session scope: compare
        // `current_app` against the pre-prompt `frontmost` app (not the pinned window's owner, so
        // explicitly approved clicks on a pinned background window still succeed when focus is
        // unchanged), and re-verify pointer targets did not shift beneath the cursor. When the user
        // had to focus the host terminal to answer an interactive prompt, re-activate the approved
        // app and re-check `frontmost_app` before deciding.
        if was_prompted && needs_frontmost {
            let mut current_app = self.query_frontmost_app(cancel).await?;
            let flipped_to_host = match (&pre_prompt_frontmost, &current_app, confirmer.host_app())
            {
                (Some(expected), Some(actual), Some(host)) => {
                    !expected.eq_ignore_ascii_case(actual)
                        && actual.eq_ignore_ascii_case(host)
                        && !expected.eq_ignore_ascii_case(host)
                }
                _ => false,
            };
            if flipped_to_host
                && target_app.is_some()
                && let Some(expected) = pre_prompt_frontmost.as_deref()
            {
                let restore_action = DesktopAction::OpenApp {
                    app_name: expected.to_string(),
                    intent: "restore focus to approved app".into(),
                };
                let platform = Arc::clone(&self.platform);
                let ctx = self.exec_context(cancel);
                match spawn_blocking(move || platform.execute(&restore_action, None, &ctx)).await {
                    Ok(_) => {
                        for _ in 0..5 {
                            current_app = self.query_frontmost_app(cancel).await?;
                            if current_app
                                .as_deref()
                                .is_some_and(|a| a.eq_ignore_ascii_case(expected))
                            {
                                break;
                            }
                            tokio::select! {
                                biased;
                                () = cancel.cancelled() => return Err(Error::Cancelled),
                                () = tokio::time::sleep(Duration::from_millis(100)) => {}
                            }
                        }
                    }
                    Err(Error::Cancelled) => return Err(Error::Cancelled),
                    Err(_) => {}
                }
            }
            let changed = match (&pre_prompt_frontmost, &current_app) {
                (Some(expected), Some(actual)) => !expected.eq_ignore_ascii_case(actual),
                (None, Some(_)) | (Some(_), None) => true,
                (None, None) => false,
            };
            if changed {
                return Err(Error::Policy(format!(
                    "frontmost app changed during confirmation (was {:?}, now {:?}); aborting '{}' to avoid sending input to the wrong window",
                    pre_prompt_frontmost.as_deref().unwrap_or("unknown"),
                    current_app.as_deref().unwrap_or("unknown"),
                    name
                )));
            }
            if !points.is_empty()
                && let Some(region) = self.active_region
            {
                let hit = self
                    .check_pointer_targets(target_app.as_deref(), &region, &points)
                    .await;
                let drifted = match (&target_app, hit) {
                    (Some(_), PointerHitCheck::MatchesExpected) => false,
                    (Some(_), PointerHitCheck::Mismatch { .. }) => true,
                    (
                        None,
                        PointerHitCheck::Mismatch {
                            actual_owner: None, ..
                        },
                    ) => false,
                    (
                        None,
                        PointerHitCheck::Mismatch {
                            actual_owner: Some(_),
                            ..
                        },
                    ) => true,
                    (None, PointerHitCheck::MatchesExpected) => false,
                };
                if drifted {
                    return Err(Error::Policy(format!(
                        "target window changed during confirmation; aborting '{name}'"
                    )));
                }
            }
        }
        if let Some(scope) = pending_scope {
            policy.record_session_approval(scope);
        }

        match &action {
            DesktopAction::TakeScreenshot { window_id, .. } => {
                let (img, region, w, h, byte_len) = self.capture_encoded(*window_id).await?;
                self.active_region = Some(region);
                Ok(ToolResult {
                    name: name.into(),
                    response: obj(json!({
                        "status": "ok",
                        "image_width": w,
                        "image_height": h,
                        "bytes": byte_len,
                        "region": region,
                    })),
                    image: Some(img),
                })
            }
            DesktopAction::ListWindows { .. } => {
                let platform = Arc::clone(&self.platform);
                let mut windows = spawn_blocking(move || platform.list_windows()).await?;
                // `platform.list_windows()` retains tiny and nameless/titleless on-screen windows
                // for occlusion hit-testing; omit them here to keep the model's window list concise.
                windows.retain(|w| {
                    (trimmed_non_empty(&w.app_name).is_some()
                        || trimmed_non_empty(&w.title).is_some())
                        && w.bounds.width_pt >= 16.0
                        && w.bounds.height_pt >= 16.0
                });
                let mut kept = Vec::new();
                let mut total_bytes = 0usize;
                let mut truncated = false;
                for mut w in windows {
                    if trimmed_non_empty(&w.app_name).is_none() || is_sensitive_app(&w.app_name) {
                        w.title = "[redacted]".into();
                    } else {
                        let (head, clipped) = truncate_utf8(&w.title, MAX_WINDOW_TITLE_BYTES);
                        if clipped {
                            w.title = format!("{head}...");
                        }
                    }
                    let entry_bytes = serde_json::to_vec(&w)
                        .map_or(self.config.max_output_bytes + 1, |v| v.len());
                    if total_bytes.saturating_add(entry_bytes) > self.config.max_output_bytes {
                        truncated = true;
                        break;
                    }
                    total_bytes += entry_bytes;
                    kept.push(w);
                }
                let mut resp = obj(json!({ "windows": kept }));
                if truncated {
                    resp.insert("truncated".into(), json!(true));
                }
                Ok(ok_result(name, resp))
            }
            DesktopAction::Wait { seconds, .. } => {
                tokio::select! {
                    biased;
                    () = cancel.cancelled() => return Err(Error::Cancelled),
                    () = tokio::time::sleep(Duration::from_secs(*seconds)) => {}
                }
                let mut resp = obj(json!({ "status": format!("waited {seconds}s") }));
                let image = if caps.vision {
                    self.capture_followup(&mut resp).await
                } else {
                    None
                };
                Ok(ToolResult {
                    name: name.into(),
                    response: resp,
                    image,
                })
            }
            _ => {
                let is_open_app = matches!(action, DesktopAction::OpenApp { .. });
                let captures_after = action.captures_after();
                let platform = Arc::clone(&self.platform);
                let region = self.active_region;
                let ctx = self.exec_context(cancel);
                let note = spawn_blocking(move || platform.execute(&action, region.as_ref(), &ctx))
                    .await?;
                if is_open_app {
                    // Unpin any previously targeted window so follow-up capture reflects the newly
                    // opened/focused app on the main display.
                    self.active_region = None;
                }
                let mut resp = obj(json!({ "status": note }));
                let image = if captures_after && caps.vision {
                    self.capture_followup(&mut resp).await
                } else {
                    None
                };
                Ok(ToolResult {
                    name: name.into(),
                    response: resp,
                    image,
                })
            }
        }
    }

    fn exec_context(&self, cancel: &CancellationToken) -> ExecContext {
        ExecContext {
            timeout: self.config.shell_timeout,
            max_output_bytes: self.config.max_output_bytes,
            cancel: cancel.clone(),
            active_pgid: Arc::clone(&self.active_pgid),
        }
    }

    async fn query_frontmost_app(&self, cancel: &CancellationToken) -> Result<Option<String>> {
        if cancel.is_cancelled() {
            return Err(Error::Cancelled);
        }
        let platform = Arc::clone(&self.platform);
        let c = cancel.clone();
        let app = tokio::task::spawn_blocking(move || platform.frontmost_app(&c))
            .await
            .map_err(|e| Error::Platform(format!("frontmost_app task panicked: {e}")))?;
        if cancel.is_cancelled() {
            return Err(Error::Cancelled);
        }
        Ok(app.and_then(|a| trimmed_non_empty(&a).map(str::to_string)))
    }

    async fn find_window_owner(&self, window_id: u32) -> Option<String> {
        let platform = Arc::clone(&self.platform);
        let windows = spawn_blocking(move || platform.list_windows()).await.ok()?;
        windows
            .into_iter()
            .find(|w| w.window_id == window_id)
            .and_then(|w| trimmed_non_empty(&w.app_name).map(str::to_string))
    }

    async fn check_pointer_targets(
        &self,
        expected_app: Option<&str>,
        region: &CaptureRegion,
        points: &[(i64, i64)],
    ) -> PointerHitCheck {
        let platform = Arc::clone(&self.platform);
        let Ok(windows) = spawn_blocking(move || platform.list_windows()).await else {
            return PointerHitCheck::Mismatch {
                actual_owner: None,
                reason: "unable to inspect windows for pointer hit-test".into(),
            };
        };
        let expected = expected_app.and_then(trimmed_non_empty);
        if let Some(pinned_id) = region.window_id {
            let pinned_ok = match expected {
                Some(app) => windows.iter().any(|w| {
                    w.window_id == pinned_id
                        && w.on_screen
                        && trimmed_non_empty(&w.app_name)
                            .is_some_and(|a| a.eq_ignore_ascii_case(app))
                }),
                None => false,
            };
            if !pinned_ok {
                let actual = windows
                    .iter()
                    .find(|w| w.window_id == pinned_id)
                    .and_then(|w| trimmed_non_empty(&w.app_name).map(str::to_string));
                return PointerHitCheck::Mismatch {
                    actual_owner: actual,
                    reason: format!("pinned window {pinned_id} is unavailable or changed owner"),
                };
            }
        }
        // `windows` is ordered front-to-back on macOS; verify the topmost window containing each
        // point belongs to `expected` (preventing clicks through onto overlapping or nameless windows).
        for &(x, y) in points {
            let pt = region.denormalize(x, y);
            let topmost = windows.iter().find(|w| {
                let b = &w.bounds;
                w.on_screen
                    && pt.x_pt >= b.origin_x_pt
                    && pt.x_pt <= b.origin_x_pt + b.width_pt
                    && pt.y_pt >= b.origin_y_pt
                    && pt.y_pt <= b.origin_y_pt + b.height_pt
            });
            match (expected, topmost.map(|w| trimmed_non_empty(&w.app_name))) {
                (Some(app), Some(Some(owner))) if owner.eq_ignore_ascii_case(app) => {}
                (Some(app), Some(Some(owner))) => {
                    return PointerHitCheck::Mismatch {
                        actual_owner: Some(owner.to_string()),
                        reason: format!(
                            "pointer target hits '{owner}' instead of expected '{app}'"
                        ),
                    };
                }
                (Some(app), Some(None)) => {
                    return PointerHitCheck::Mismatch {
                        actual_owner: None,
                        reason: format!(
                            "pointer target hits an unidentified window instead of expected '{app}'"
                        ),
                    };
                }
                (Some(app), None) => {
                    return PointerHitCheck::Mismatch {
                        actual_owner: None,
                        reason: format!(
                            "pointer target does not hit a topmost visible '{app}' window"
                        ),
                    };
                }
                (None, Some(Some(owner))) => {
                    return PointerHitCheck::Mismatch {
                        actual_owner: Some(owner.to_string()),
                        reason: format!("pointer target hits '{owner}'"),
                    };
                }
                (None, _) => {
                    return PointerHitCheck::Mismatch {
                        actual_owner: None,
                        reason: "pointer target does not hit an identified window".into(),
                    };
                }
            }
        }
        PointerHitCheck::MatchesExpected
    }

    /// Captures a follow-up screenshot without discarding an already-succeeded action's status.
    /// If a pinned window belongs to a sensitive app, disappeared, or fails to capture, clears
    /// `active_region` and falls back to the main display (which excludes sensitive windows).
    async fn capture_followup(&mut self, resp: &mut Map<String, Value>) -> Option<ImageData> {
        let mut pinned_window = self.active_region.and_then(|r| r.window_id);
        if let Some(id) = pinned_window {
            match self.find_window_owner(id).await {
                Some(owner) if is_sensitive_app(&owner) => {
                    self.active_region = None;
                    pinned_window = None;
                    resp.insert(
                        "warning".into(),
                        json!(format!(
                            "unpinned sensitive window {id} ('{owner}') for follow-up capture; fell back to main display"
                        )),
                    );
                }
                None => {
                    self.active_region = None;
                    pinned_window = None;
                    resp.insert(
                        "warning".into(),
                        json!(format!(
                            "pinned window {id} is no longer available; fell back to main display"
                        )),
                    );
                }
                Some(_) => {}
            }
        }
        let first = self.capture_encoded(pinned_window).await;
        let captured = match first {
            Ok(data) => Ok(data),
            Err(err) if pinned_window.is_some() => {
                self.active_region = None;
                resp.insert(
                    "warning".into(),
                    json!(format!(
                        "pinned window capture failed ({err}); fell back to main display"
                    )),
                );
                self.capture_encoded(None).await
            }
            Err(err) => Err(err),
        };

        match captured {
            Ok((img, region, w, h, byte_len)) => {
                self.active_region = Some(region);
                resp.insert("image_width".into(), json!(w));
                resp.insert("image_height".into(), json!(h));
                resp.insert("bytes".into(), json!(byte_len));
                if let Ok(val) = serde_json::to_value(region) {
                    resp.insert("region".into(), val);
                }
                Some(img)
            }
            Err(err) => {
                resp.insert("screenshot_error".into(), json!(err.to_string()));
                None
            }
        }
    }

    async fn capture_encoded(
        &self,
        window_id: Option<u32>,
    ) -> Result<(ImageData, CaptureRegion, u32, u32, usize)> {
        let platform = Arc::clone(&self.platform);
        let max_edge = self.config.max_image_edge;
        let quality = self.config.jpeg_quality;
        let encoded = spawn_blocking(move || {
            let raw = platform.capture(window_id, max_edge)?;
            encode_jpeg(&raw, max_edge, quality)
        })
        .await?;
        let source = match encoded.region.window_id {
            Some(id) => format!("window:{id}"),
            None => format!("display:{}", encoded.region.display_id),
        };
        let img = ImageData {
            mime_type: encoded.mime_type,
            base64: encoded.base64,
            source,
        };
        Ok((
            img,
            encoded.region,
            encoded.width,
            encoded.height,
            encoded.byte_len,
        ))
    }
}

enum PointerHitCheck {
    MatchesExpected,
    Mismatch {
        actual_owner: Option<String>,
        reason: String,
    },
}

enum AuthOutcome {
    AlreadyApproved,
    Allowed { granted_scope: Option<SessionScope> },
    Denied,
}

async fn authorize_async(
    policy: &mut Policy,
    confirmer: &Arc<dyn Confirmer>,
    tool: &str,
    summary: String,
    intent: Option<String>,
    decision: PolicyDecision,
    cancel: &CancellationToken,
) -> Result<bool> {
    match request_authorization(policy, confirmer, tool, summary, intent, decision, cancel).await? {
        AuthOutcome::AlreadyApproved => Ok(true),
        AuthOutcome::Allowed { granted_scope } => {
            if let Some(scope) = granted_scope {
                policy.record_session_approval(scope);
            }
            Ok(true)
        }
        AuthOutcome::Denied => Ok(false),
    }
}

async fn request_authorization(
    policy: &Policy,
    confirmer: &Arc<dyn Confirmer>,
    tool: &str,
    summary: String,
    intent: Option<String>,
    decision: PolicyDecision,
    cancel: &CancellationToken,
) -> Result<AuthOutcome> {
    if cancel.is_cancelled() {
        return Err(Error::Cancelled);
    }
    if policy.is_approved(&decision) {
        return Ok(AuthOutcome::AlreadyApproved);
    }
    let offered_scope = decision.offered_session_scope().cloned();
    let req = ConfirmRequest {
        tool: tool.to_string(),
        summary,
        intent,
        decision,
    };
    let confirmer = Arc::clone(confirmer);
    let c = cancel.clone();
    let reply = tokio::task::spawn_blocking(move || confirmer.confirm(&req, &c))
        .await
        .map_err(|e| Error::Platform(format!("confirmation task panicked: {e}")))??;
    if cancel.is_cancelled() {
        return Err(Error::Cancelled);
    }
    match reply {
        ConfirmDecision::AllowOnce => Ok(AuthOutcome::Allowed {
            granted_scope: None,
        }),
        ConfirmDecision::AllowSession(scope) => {
            if offered_scope.as_ref() == Some(&scope) {
                Ok(AuthOutcome::Allowed {
                    granted_scope: Some(scope),
                })
            } else {
                Err(Error::Policy(
                    "confirmer returned an unoffered session scope".into(),
                ))
            }
        }
        ConfirmDecision::Deny => Ok(AuthOutcome::Denied),
    }
}

fn format_preview(text: &str, full: bool) -> String {
    if full {
        return text.to_string();
    }
    let (head, clipped) = truncate_utf8(text, SESSION_PREVIEW_BYTES);
    if clipped {
        format!(
            "{head}\n...[truncated: showing {} of {} bytes]",
            head.len(),
            text.len()
        )
    } else {
        head.to_string()
    }
}

fn format_write_summary(target: &Path, content: &str, full: bool, is_sensitive: bool) -> String {
    let note = if is_sensitive {
        " (no backup will be stored for sensitive path)"
    } else {
        ""
    };
    format!(
        "write {} bytes to {}{note}\n{}",
        content.len(),
        target.display(),
        format_preview(content, full)
    )
}

fn format_edit_summary(
    target: &Path,
    old_text: &str,
    new_text: &str,
    full: bool,
    is_sensitive: bool,
) -> String {
    let note = if is_sensitive {
        " (no backup will be stored for sensitive path)"
    } else {
        ""
    };
    format!(
        "edit {}{note}\n--- old ({} bytes) ---\n{}\n+++ new ({} bytes) +++\n{}",
        target.display(),
        old_text.len(),
        format_preview(old_text, full),
        new_text.len(),
        format_preview(new_text, full)
    )
}

fn pointer_points(action: &DesktopAction) -> Vec<(i64, i64)> {
    match action {
        DesktopAction::Click { x, y, .. }
        | DesktopAction::DoubleClick { x, y, .. }
        | DesktopAction::TripleClick { x, y, .. }
        | DesktopAction::RightClick { x, y, .. }
        | DesktopAction::MiddleClick { x, y, .. }
        | DesktopAction::MouseDown { x, y, .. }
        | DesktopAction::MouseUp { x, y, .. }
        | DesktopAction::Move { x, y, .. }
        | DesktopAction::Scroll { x, y, .. } => vec![(*x, *y)],
        DesktopAction::DragAndDrop {
            start_x,
            start_y,
            end_x,
            end_y,
            ..
        } => vec![(*start_x, *start_y), (*end_x, *end_y)],
        _ => Vec::new(),
    }
}

fn resolve_opt(path: Option<&str>, cwd: &Path) -> Result<std::path::PathBuf> {
    match path {
        Some(p) if !p.trim().is_empty() => canonicalize_for_policy(Path::new(p), cwd),
        _ => Ok(cwd.to_path_buf()),
    }
}

fn parse_args<T: for<'de> Deserialize<'de>>(tool: &str, args: &Map<String, Value>) -> Result<T> {
    serde_json::from_value(Value::Object(args.clone())).map_err(|e| Error::InvalidArgs {
        tool: tool.into(),
        message: e.to_string(),
    })
}

fn trimmed_non_empty(s: &str) -> Option<&str> {
    let trimmed = s.trim();
    (!trimmed.is_empty()).then_some(trimmed)
}

fn known_tool_name(name: &str) -> &str {
    match name {
        "list_dir" | "search_files" | "read_file" | "write_file" | "edit_file" | "run_command"
        | "query_data" => name,
        other if is_desktop_tool(other) => other,
        _ => "<unknown>",
    }
}

fn ok_result(name: &str, response: Map<String, Value>) -> ToolResult {
    ToolResult {
        name: name.into(),
        response,
        image: None,
    }
}

fn denied(name: &str) -> ToolResult {
    ToolResult {
        name: name.into(),
        response: obj(json!({
            "denied": true,
            "reason": "user denied action"
        })),
        image: None,
    }
}

async fn spawn_blocking<F, T>(f: F) -> Result<T>
where
    F: FnOnce() -> Result<T> + Send + 'static,
    T: Send + 'static,
{
    tokio::task::spawn_blocking(f)
        .await
        .map_err(|e| Error::Platform(format!("blocking tool task panicked: {e}")))?
}
