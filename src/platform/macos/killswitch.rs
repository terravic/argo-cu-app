use std::ffi::c_void;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr::NonNull;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};
use std::sync::mpsc;
use std::thread;

use objc2_core_foundation::{CFMachPort, CFRetained, CFRunLoop, kCFRunLoopCommonModes};
use objc2_core_graphics::{
    CGEvent, CGEventField, CGEventFlags, CGEventTapLocation, CGEventTapOptions,
    CGEventTapPlacement, CGEventTapProxy, CGEventType,
};
use tokio_util::sync::CancellationToken;

use crate::error::{Error, Result};
use crate::platform::macos::input::InputController;
use crate::tools::shell::kill_process_group;

const KEY_ESCAPE: i64 = 0x35;
const KILLSWITCH_MSG: &[u8] =
    b"\n[argocu] KILL-SWITCH (Cmd+Shift+Escape) triggered: halted run and released held inputs.\n";

struct TapContext {
    cancel: CancellationToken,
    triggered: AtomicBool,
    active_pgid: Arc<AtomicI32>,
    input: Arc<InputController>,
    tap: Option<CFRetained<CFMachPort>>,
}

/// Runs a global `CGEventTap` (`Cmd + Shift + Escape`) on a dedicated OS thread with its own
/// `CFRunLoop` so the kill-switch fires even if the Tokio executor is busy or stalled.
pub fn spawn(
    cancel: CancellationToken,
    active_pgid: Arc<AtomicI32>,
    input: Arc<InputController>,
) -> Result<()> {
    let (tx, rx) = mpsc::sync_channel::<Result<()>>(1);
    thread::Builder::new()
        .name("argocu-killswitch".into())
        .spawn(move || {
            let ctx = Box::into_raw(Box::new(TapContext {
                cancel,
                triggered: AtomicBool::new(false),
                active_pgid,
                input,
                tap: None,
            }));

            let mask = 1u64 << (CGEventType::KeyDown.0 as u64);
            // SAFETY: `ctx` remains allocated until the tap is disabled, removed from the run loop,
            // and invalidated below.
            let tap = unsafe {
                CGEvent::tap_create(
                    CGEventTapLocation::SessionEventTap,
                    CGEventTapPlacement::HeadInsertEventTap,
                    CGEventTapOptions::ListenOnly,
                    mask,
                    Some(tap_callback),
                    ctx.cast::<c_void>(),
                )
            };

            let Some(tap) = tap else {
                // SAFETY: `tap_create` failed so no callback was registered.
                unsafe { drop(Box::from_raw(ctx)) };
                let _ = tx.send(Err(Error::Platform(
                    "failed to register Cmd+Shift+Escape kill-switch; grant Input Monitoring permission in System Settings".into(),
                )));
                return;
            };

            // SAFETY: single-writer initialization before enabling/attaching the tap.
            unsafe {
                (*ctx).tap = Some(tap.clone());
            }

            let Some(source) = CFMachPort::new_run_loop_source(None, Some(&tap), 0) else {
                CGEvent::tap_enable(&tap, false);
                tap.invalidate();
                unsafe { drop(Box::from_raw(ctx)) };
                let _ = tx.send(Err(Error::Platform(
                    "failed to create CFRunLoopSource for kill-switch".into(),
                )));
                return;
            };

            let Some(run_loop) = CFRunLoop::current() else {
                CGEvent::tap_enable(&tap, false);
                tap.invalidate();
                unsafe { drop(Box::from_raw(ctx)) };
                let _ = tx.send(Err(Error::Platform(
                    "failed to obtain CFRunLoop for kill-switch thread".into(),
                )));
                return;
            };

            // SAFETY: `kCFRunLoopCommonModes` is a valid static CoreFoundation mode constant.
            let mode = unsafe { kCFRunLoopCommonModes };
            run_loop.add_source(Some(&source), mode);
            CGEvent::tap_enable(&tap, true);
            let _ = tx.send(Ok(()));

            CFRunLoop::run();

            CGEvent::tap_enable(&tap, false);
            run_loop.remove_source(Some(&source), mode);
            tap.invalidate();
            // SAFETY: tap is disabled, detached from the run loop, and invalidated; no further
            // callbacks can execute with `ctx`.
            unsafe { drop(Box::from_raw(ctx)) };
        })
        .map_err(|e| Error::Platform(format!("failed to spawn kill-switch thread: {e}")))?;

    rx.recv()
        .map_err(|_| Error::Platform("kill-switch thread exited before initialization".into()))?
}

unsafe extern "C-unwind" fn tap_callback(
    _proxy: CGEventTapProxy,
    event_type: CGEventType,
    event: NonNull<CGEvent>,
    user_info: *mut c_void,
) -> *mut CGEvent {
    let event_ptr = event.as_ptr();
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if user_info.is_null() {
            return;
        }
        // SAFETY: `user_info` points to the `Box<TapContext>` kept alive while the tap is valid.
        let ctx = unsafe { &*(user_info.cast::<TapContext>()) };

        if event_type == CGEventType::TapDisabledByTimeout {
            if let Some(tap) = &ctx.tap {
                CGEvent::tap_enable(tap, true);
            }
            return;
        }

        if event_type == CGEventType::KeyDown {
            // SAFETY: `event` is a valid `CGEvent` pointer for the duration of the callback.
            let ev_ref = unsafe { event.as_ref() };
            let keycode =
                CGEvent::integer_value_field(Some(ev_ref), CGEventField::KeyboardEventKeycode);
            let flags = CGEvent::flags(Some(ev_ref));
            let cmd_shift = flags.contains(CGEventFlags::MaskCommand)
                && flags.contains(CGEventFlags::MaskShift);

            if keycode == KEY_ESCAPE && cmd_shift && !ctx.triggered.swap(true, Ordering::SeqCst) {
                ctx.cancel.cancel();
                ctx.input.release_all_force();
                let pgid = ctx.active_pgid.swap(0, Ordering::SeqCst);
                kill_process_group(pgid);
                // Use raw `libc::write` instead of `eprintln!` so the event-tap thread never
                // blocks on Rust's stderr mutex or panics on EPIPE across C frames.
                // SAFETY: `KILLSWITCH_MSG` is a valid static byte slice.
                unsafe {
                    let _ = libc::write(
                        libc::STDERR_FILENO,
                        KILLSWITCH_MSG.as_ptr().cast::<c_void>(),
                        KILLSWITCH_MSG.len(),
                    );
                }
            }
        }
    }));

    event_ptr
}
