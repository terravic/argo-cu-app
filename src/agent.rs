use std::sync::Arc;
use std::sync::atomic::AtomicI32;
use std::time::Instant;

use serde_json::json;
use tokio_util::sync::CancellationToken;
use tracing::info;

use crate::config::Config;
use crate::error::{Error, Result};
use crate::ollama::{Message, ModelCapabilities, OllamaClient, ToolResult, ToolSpec};
use crate::platform::Platform;
use crate::prompt::SYSTEM_PROMPT;
use crate::security::confirm::Confirmer;
use crate::security::policy::Policy;
use crate::security::sanitize::generate_nonce;
use crate::tools::fs::obj;
use crate::tools::{ToolRuntime, active_tool_specs};

/// Releases any held OS keys/mouse buttons on every exit path of `run_prompt` (normal completion,
/// `MaxTurns`, HTTP error, cancellation, or unwind).
struct ReleaseInputsGuard(Arc<dyn Platform>);

impl Drop for ReleaseInputsGuard {
    fn drop(&mut self) {
        self.0.release_all_inputs();
    }
}

pub struct Agent {
    config: Config,
    model: String,
    capabilities: ModelCapabilities,
    tools: Vec<ToolSpec>,
    client: OllamaClient,
    platform: Arc<dyn Platform>,
    runtime: ToolRuntime,
    policy: Policy,
    confirmer: Arc<dyn Confirmer>,
    history: Vec<Message>,
    nonce: String,
}

impl Agent {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        config: Config,
        model: String,
        capabilities: ModelCapabilities,
        client: OllamaClient,
        platform: Arc<dyn Platform>,
        confirmer: Arc<dyn Confirmer>,
        policy: Policy,
        active_pgid: Arc<AtomicI32>,
    ) -> Result<Self> {
        if !capabilities.tools {
            return Err(Error::ModelLacksTools { model });
        }
        let tools = active_tool_specs(&capabilities, config.desktop);
        let runtime = ToolRuntime::new(config.clone(), Arc::clone(&platform), active_pgid);
        let nonce = generate_nonce()?;
        Ok(Self {
            config,
            model,
            capabilities,
            tools,
            client,
            platform,
            runtime,
            policy,
            confirmer,
            history: Vec::new(),
            nonce,
        })
    }

    pub fn model(&self) -> &str {
        &self.model
    }

    pub fn capabilities(&self) -> &ModelCapabilities {
        &self.capabilities
    }

    pub fn effective_num_ctx(&self) -> u32 {
        match self.capabilities.context_length {
            Some(max_ctx) if max_ctx > 0 => self.config.num_ctx.min(max_ctx),
            _ => self.config.num_ctx,
        }
    }

    pub fn active_tools(&self) -> &[ToolSpec] {
        &self.tools
    }

    pub fn clear_history(&mut self) {
        self.history.clear();
        if let Ok(fresh) = generate_nonce() {
            self.nonce = fresh;
        }
    }

    pub fn switch_model(&mut self, model: String, capabilities: ModelCapabilities) -> Result<()> {
        if !capabilities.tools {
            return Err(Error::ModelLacksTools { model });
        }
        self.tools = active_tool_specs(&capabilities, self.config.desktop);
        self.model = model;
        self.capabilities = capabilities;
        Ok(())
    }

    pub async fn run_prompt(
        &mut self,
        user_prompt: &str,
        cancel: &CancellationToken,
    ) -> Result<String> {
        let _release_guard = ReleaseInputsGuard(Arc::clone(&self.platform));
        if let Ok(fresh) = generate_nonce() {
            self.nonce = fresh;
        }
        let before_user = self.history.len();
        let mut any_tool_executed = false;
        self.history.push(Message::User {
            text: user_prompt.to_string(),
            images: Vec::new(),
        });
        let num_ctx = self.effective_num_ctx();
        let max_images = if self.capabilities.vision {
            self.config.max_images_in_context
        } else {
            0
        };

        for turn_idx in 0..self.config.max_turns {
            if cancel.is_cancelled() {
                if !any_tool_executed {
                    self.history.truncate(before_user);
                }
                return Err(Error::Cancelled);
            }

            let llm_start = Instant::now();
            let turn = match self
                .client
                .chat(
                    &self.model,
                    SYSTEM_PROMPT,
                    &self.history,
                    &self.tools,
                    num_ctx,
                    max_images,
                    &self.nonce,
                    cancel,
                )
                .await
            {
                Ok(t) => t,
                Err(err) => {
                    if !any_tool_executed {
                        self.history.truncate(before_user);
                    }
                    return Err(err);
                }
            };
            info!(
                turn = turn_idx + 1,
                model = %self.model,
                llm_ms = format_args!("{:.1}", llm_start.elapsed().as_secs_f64() * 1000.0),
                tool_calls = turn.tool_calls.len(),
                "model turn completed"
            );

            let before_assistant = self.history.len();
            self.history.push(Message::Assistant {
                text: turn.text.clone(),
                tool_calls: turn.tool_calls.clone(),
            });

            if turn.tool_calls.is_empty() {
                return Ok(turn.text);
            }

            let mut results = Vec::with_capacity(turn.tool_calls.len());
            for (idx, call) in turn.tool_calls.iter().enumerate() {
                if cancel.is_cancelled() {
                    self.finish_interrupted_batch(
                        before_user,
                        before_assistant,
                        any_tool_executed,
                        &turn.tool_calls[idx..],
                        results,
                        "cancelled before execution",
                    );
                    return Err(Error::Cancelled);
                }
                match self
                    .runtime
                    .dispatch(
                        call,
                        &mut self.policy,
                        &self.confirmer,
                        &self.capabilities,
                        cancel,
                    )
                    .await
                {
                    Ok(r) => {
                        any_tool_executed = true;
                        results.push(r);
                    }
                    Err(err) => {
                        let reason = if matches!(err, Error::Cancelled) {
                            "cancelled before completion"
                        } else {
                            "aborted due to error"
                        };
                        self.finish_interrupted_batch(
                            before_user,
                            before_assistant,
                            any_tool_executed,
                            &turn.tool_calls[idx..],
                            results,
                            reason,
                        );
                        return Err(err);
                    }
                }
            }
            self.history.push(Message::ToolResults(results));
            self.evict_stale_images();
        }

        if !any_tool_executed {
            self.history.truncate(before_user);
        }
        Err(Error::MaxTurns(self.config.max_turns))
    }

    fn finish_interrupted_batch(
        &mut self,
        before_user: usize,
        before_assistant: usize,
        any_tool_executed: bool,
        remaining: &[crate::ollama::ToolCall],
        mut completed: Vec<ToolResult>,
        reason: &str,
    ) {
        if completed.is_empty() {
            let cut = if any_tool_executed {
                before_assistant
            } else {
                before_user
            };
            self.history.truncate(cut);
            return;
        }
        for call in remaining {
            completed.push(ToolResult {
                name: call.name.clone(),
                response: obj(json!({ "error": reason })),
                image: None,
            });
        }
        self.history.push(Message::ToolResults(completed));
        self.evict_stale_images();
    }

    /// Clears `base64` payloads from images older than `config.max_images_in_context` so long
    /// sessions do not accumulate unbounded screenshots in memory while keeping `ImageData`
    /// markers intact (so `build_wire_messages` still emits `[prior screenshot omitted]` and
    /// vision -> text -> vision switches retain the newest `max_images_in_context` frames).
    fn evict_stale_images(&mut self) {
        let mut keep = self.config.max_images_in_context;
        for msg in self.history.iter_mut().rev() {
            match msg {
                Message::User { images, .. } => {
                    for img in images.iter_mut().rev() {
                        if keep > 0 {
                            keep -= 1;
                        } else if !img.base64.is_empty() {
                            img.base64.clear();
                            img.base64.shrink_to_fit();
                        }
                    }
                }
                Message::ToolResults(results) => {
                    for res in results.iter_mut().rev() {
                        if let Some(img) = res.image.as_mut() {
                            if keep > 0 {
                                keep -= 1;
                            } else if !img.base64.is_empty() {
                                img.base64.clear();
                                img.base64.shrink_to_fit();
                            }
                        }
                    }
                }
                Message::Assistant { .. } => {}
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use url::Url;

    use super::*;
    use crate::ollama::ImageData;
    use crate::platform::{ExecContext, PermissionStatus};
    use crate::security::confirm::{ConfirmDecision, ConfirmRequest};
    use crate::tools::desktop::DesktopAction;
    use crate::vision::RawFrame;

    struct NoopPlatform;
    impl Platform for NoopPlatform {
        fn capture(&self, _: Option<u32>, _: u32) -> Result<RawFrame> {
            Err(Error::Platform("noop".into()))
        }
        fn list_windows(&self) -> Result<Vec<crate::platform::WindowInfo>> {
            Ok(vec![])
        }
        fn frontmost_app(&self, _: &CancellationToken) -> Option<String> {
            None
        }
        fn execute(
            &self,
            _: &DesktopAction,
            _: Option<&crate::vision::CaptureRegion>,
            _: &ExecContext,
        ) -> Result<String> {
            Ok(String::new())
        }
        fn release_all_inputs(&self) {}
        fn check_permissions(&self) -> PermissionStatus {
            PermissionStatus::default()
        }
        fn start_killswitch(&self, _: CancellationToken, _: Arc<AtomicI32>) -> Result<()> {
            Ok(())
        }
    }

    struct DenyConfirmer;
    impl Confirmer for DenyConfirmer {
        fn confirm(&self, _: &ConfirmRequest, _: &CancellationToken) -> Result<ConfirmDecision> {
            Ok(ConfirmDecision::Deny)
        }
    }

    #[test]
    fn evict_stale_images_clears_old_base64_and_keeps_newest() {
        let cfg = Config {
            ollama_url: Url::parse("http://127.0.0.1:1/").unwrap(),
            model: Some("m".into()),
            num_ctx: 4096,
            max_images_in_context: 1,
            max_image_edge: 1280,
            jpeg_quality: 80,
            desktop: false,
            cwd: "/tmp".into(),
            workspaces: vec!["/tmp".into()],
            backup_dir: "/tmp/b".into(),
            max_turns: 4,
            shell_timeout: Duration::from_secs(5),
            max_file_bytes: 1024,
            max_output_bytes: 1024,
        };
        let client = OllamaClient::new(cfg.ollama_url.clone()).unwrap();
        let caps = ModelCapabilities {
            tools: true,
            vision: true,
            thinking: false,
            context_length: Some(4096),
        };
        let mut agent = Agent::new(
            cfg,
            "m".into(),
            caps,
            client,
            Arc::new(NoopPlatform),
            Arc::new(DenyConfirmer),
            Policy::new(vec![], None),
            Arc::new(AtomicI32::new(0)),
        )
        .unwrap();

        for i in 0..3 {
            agent.history.push(Message::ToolResults(vec![ToolResult {
                name: "take_screenshot".into(),
                response: obj(json!({ "i": i })),
                image: Some(ImageData {
                    mime_type: "image/jpeg",
                    base64: format!("payload-{i}-{}", "A".repeat(256)),
                    source: "display:1".into(),
                }),
            }]));
            agent.evict_stale_images();
        }

        let lengths: Vec<usize> = agent
            .history
            .iter()
            .filter_map(|m| match m {
                Message::ToolResults(rs) => rs[0].image.as_ref().map(|img| img.base64.len()),
                _ => None,
            })
            .collect();
        assert_eq!(lengths.len(), 3);
        assert_eq!(lengths[0], 0);
        assert_eq!(lengths[1], 0);
        assert!(lengths[2] > 256);
    }
}
