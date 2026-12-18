pub mod capture;
pub mod input;
pub mod killswitch;
pub mod osascript;

use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::{Arc, Once};

use objc2_core_graphics::{
    CGPreflightListenEventAccess, CGPreflightPostEventAccess, CGPreflightScreenCaptureAccess,
};
use tokio::runtime::Handle;
use tokio_util::sync::CancellationToken;

use crate::error::{Error, Result};
use crate::platform::{ExecContext, PermissionStatus, Platform, WindowInfo};
use crate::tools::desktop::DesktopAction;
use crate::tools::shell::kill_process_group;
use crate::vision::{CaptureRegion, RawFrame};

static PANIC_HOOK_ONCE: Once = Once::new();

pub struct MacPlatform {
    input: Arc<input::InputController>,
}

impl MacPlatform {
    pub fn new() -> Self {
        Self {
            input: Arc::new(input::InputController::new()),
        }
    }
}

impl Default for MacPlatform {
    fn default() -> Self {
        Self::new()
    }
}

impl Platform for MacPlatform {
    fn capture(&self, window_id: Option<u32>, max_long_edge: u32) -> Result<RawFrame> {
        capture::capture_frame(window_id, max_long_edge)
    }

    fn list_windows(&self) -> Result<Vec<WindowInfo>> {
        capture::list_windows()
    }

    fn frontmost_app(&self, cancel: &CancellationToken) -> Option<String> {
        match Handle::current().block_on(osascript::frontmost_app_name(cancel)) {
            Ok(name) => Some(name),
            Err(Error::Cancelled) => None,
            Err(err) => {
                tracing::warn!(
                    error_kind = err.kind(),
                    "frontmost_app lookup failed; check macOS Automation permission for System Events"
                );
                None
            }
        }
    }

    fn execute(
        &self,
        action: &DesktopAction,
        region: Option<&CaptureRegion>,
        ctx: &ExecContext,
    ) -> Result<String> {
        match action {
            DesktopAction::RunAppleScript { script, args, .. } => {
                Handle::current().block_on(osascript::run_script(script, args, ctx))
            }
            DesktopAction::OpenApp { app_name, .. } => {
                Handle::current().block_on(osascript::open_app(app_name, ctx))
            }
            other => self.input.execute(other, region),
        }
    }

    fn release_all_inputs(&self) {
        self.input.release_if_dirty();
    }

    fn check_permissions(&self) -> PermissionStatus {
        PermissionStatus {
            screen_recording: CGPreflightScreenCaptureAccess(),
            accessibility_post: CGPreflightPostEventAccess(),
            input_monitoring: CGPreflightListenEventAccess(),
        }
    }

    /// Installs the global panic hook once (when starting an interactive session, not during
    /// `models`/`doctor`) so unwinding releases held OS inputs and terminates `active_pgid`.
    fn install_panic_hook(&self, active_pgid: Arc<AtomicI32>) {
        let panic_input = Arc::clone(&self.input);
        PANIC_HOOK_ONCE.call_once(move || {
            let prev_hook = std::panic::take_hook();
            std::panic::set_hook(Box::new(move |info| {
                panic_input.release_all_force();
                let pgid = active_pgid.swap(0, Ordering::SeqCst);
                kill_process_group(pgid);
                prev_hook(info);
            }));
        });
    }

    fn start_killswitch(
        &self,
        cancel: CancellationToken,
        active_pgid: Arc<AtomicI32>,
    ) -> Result<()> {
        killswitch::spawn(cancel, active_pgid, Arc::clone(&self.input))
    }
}
