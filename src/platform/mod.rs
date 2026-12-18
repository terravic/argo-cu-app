use std::sync::Arc;
use std::sync::atomic::AtomicI32;
use std::time::Duration;

use serde::Serialize;
use tokio_util::sync::CancellationToken;

#[cfg(not(target_os = "macos"))]
use crate::error::Error;
use crate::error::Result;
use crate::tools::desktop::DesktopAction;
use crate::vision::{CaptureRegion, RawFrame};

#[cfg(target_os = "macos")]
pub mod macos;

#[derive(Debug, Clone, Serialize)]
pub struct WindowInfo {
    pub window_id: u32,
    pub app_name: String,
    pub title: String,
    pub bounds: CaptureRegion,
    pub on_screen: bool,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct PermissionStatus {
    pub screen_recording: bool,
    pub accessibility_post: bool,
    pub input_monitoring: bool,
}

/// Execution budget and cancellation handles forwarded to blocking platform actions (such as
/// `osascript` and `open -a`).
#[derive(Clone)]
pub struct ExecContext {
    pub timeout: Duration,
    pub max_output_bytes: usize,
    pub cancel: CancellationToken,
    pub active_pgid: Arc<AtomicI32>,
}

/// Thin OS boundary isolating macOS frameworks so core orchestration, policy, and vision logic
/// compile and pass automated tests on Linux as well as Apple Silicon macOS.
///
/// Methods may block and are called from `tokio::task::spawn_blocking` inside an active Tokio
/// runtime.
pub trait Platform: Send + Sync {
    fn capture(&self, window_id: Option<u32>, max_long_edge: u32) -> Result<RawFrame>;
    fn list_windows(&self) -> Result<Vec<WindowInfo>>;
    fn frontmost_app(&self, cancel: &CancellationToken) -> Option<String>;
    fn execute(
        &self,
        action: &DesktopAction,
        region: Option<&CaptureRegion>,
        ctx: &ExecContext,
    ) -> Result<String>;
    fn release_all_inputs(&self);
    fn check_permissions(&self) -> PermissionStatus;
    fn install_panic_hook(&self, _active_pgid: Arc<AtomicI32>) {}
    fn start_killswitch(
        &self,
        cancel: CancellationToken,
        active_pgid: Arc<AtomicI32>,
    ) -> Result<()>;
}

pub fn default_platform() -> Arc<dyn Platform> {
    #[cfg(target_os = "macos")]
    {
        Arc::new(macos::MacPlatform::new())
    }
    #[cfg(not(target_os = "macos"))]
    {
        Arc::new(UnsupportedPlatform)
    }
}

#[cfg(not(target_os = "macos"))]
pub struct UnsupportedPlatform;

#[cfg(not(target_os = "macos"))]
impl Platform for UnsupportedPlatform {
    fn capture(&self, _window_id: Option<u32>, _max_long_edge: u32) -> Result<RawFrame> {
        Err(Error::Platform(
            "screen capture is only supported on macOS (run with --no-desktop on Linux)".into(),
        ))
    }

    fn list_windows(&self) -> Result<Vec<WindowInfo>> {
        Err(Error::Platform(
            "window listing is only supported on macOS".into(),
        ))
    }

    fn frontmost_app(&self, _cancel: &CancellationToken) -> Option<String> {
        None
    }

    fn execute(
        &self,
        _action: &DesktopAction,
        _region: Option<&CaptureRegion>,
        _ctx: &ExecContext,
    ) -> Result<String> {
        Err(Error::Platform(
            "desktop input is only supported on macOS (run with --no-desktop on Linux)".into(),
        ))
    }

    fn release_all_inputs(&self) {}

    fn check_permissions(&self) -> PermissionStatus {
        PermissionStatus::default()
    }

    fn start_killswitch(
        &self,
        _cancel: CancellationToken,
        _active_pgid: Arc<AtomicI32>,
    ) -> Result<()> {
        Ok(())
    }
}
