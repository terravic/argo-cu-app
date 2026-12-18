use std::collections::HashMap;
use std::ffi::c_void;
use std::ptr::NonNull;

use objc2_core_foundation::{CFDictionary, CFNumber, CFRetained, CFString, CFType};
use objc2_core_graphics::{
    CGDisplayBounds, CGDisplayCopyDisplayMode, CGDisplayMode, CGMainDisplayID,
    CGWindowListCopyWindowInfo, CGWindowListOption, kCGNullWindowID, kCGWindowNumber,
};
use screencapturekit::prelude::*;
use screencapturekit::screenshot_manager::SCScreenshotManager;

use crate::error::{Error, Result};
use crate::platform::WindowInfo;
use crate::security::policy::is_sensitive_app;
use crate::vision::{CaptureRegion, PixelLayout, RawFrame};

/// Lists visible on-screen macOS windows (excluding desktop wallpaper/icon windows) via
/// ScreenCaptureKit, sorted strictly front-to-back using CoreGraphics `CGWindowListCopyWindowInfo`
/// (placing any window absent from the CoreGraphics snapshot first so hit-testing fails closed).
/// Each window is matched to the display with which it has the largest intersection area.
pub fn list_windows() -> Result<Vec<WindowInfo>> {
    let z_order = cg_window_z_order()?;
    let content = SCShareableContent::create()
        .with_exclude_desktop_windows(true)
        .with_on_screen_windows_only(true)
        .get()
        .map_err(|e| Error::Platform(format!("SCShareableContent::get failed: {e:?}")))?;
    let displays = content.displays();
    let mut scales: HashMap<u32, f64> = HashMap::new();

    let mut out = Vec::new();
    for win in content.windows() {
        if !win.is_on_screen() {
            continue;
        }
        let frame = win.frame();
        if frame.width < 1.0 || frame.height < 1.0 {
            continue;
        }
        let app_name = win
            .owning_application()
            .map(|a| a.application_name())
            .unwrap_or_default();
        // Retain nameless/titleless on-screen windows so pointer occlusion hit-testing can detect
        // overlays; `ToolRuntime` filters them out of the `list_windows` JSON returned to models.
        let title = win.title().unwrap_or_default();
        let display_id = display_for_rect(&displays, frame);
        let scale = *scales
            .entry(display_id)
            .or_insert_with(|| display_scale_factor(display_id));
        let window_id = win.window_id();
        out.push(WindowInfo {
            window_id,
            app_name,
            title,
            bounds: CaptureRegion {
                origin_x_pt: frame.x,
                origin_y_pt: frame.y,
                width_pt: frame.width,
                height_pt: frame.height,
                scale_factor: scale,
                display_id,
                window_id: Some(window_id),
            },
            on_screen: true,
        });
    }
    out.sort_by_key(|w| z_order.get(&w.window_id).copied().unwrap_or(0));
    Ok(out)
}

/// Returns a front-to-back 1-based z-order rank keyed by `CGWindowID`. Rank `0` is reserved for
/// windows missing from the snapshot so `list_windows` sorts them ahead of known windows.
fn cg_window_z_order() -> Result<HashMap<u32, usize>> {
    let array = CGWindowListCopyWindowInfo(
        CGWindowListOption::OptionOnScreenOnly | CGWindowListOption::ExcludeDesktopElements,
        kCGNullWindowID,
    )
    .ok_or_else(|| Error::Platform("CGWindowListCopyWindowInfo returned null".into()))?;
    let count = array.count();
    let mut order = HashMap::with_capacity(count.max(0) as usize);
    // SAFETY: `kCGWindowNumber` is an immutable CoreGraphics constant `CFString` reference.
    let key_ptr: *const c_void = (unsafe { kCGWindowNumber } as *const CFString).cast();
    for idx in 0..count {
        // SAFETY: `idx` is strictly within `0..array.count()`.
        let raw_item = unsafe { array.value_at_index(idx) };
        let Some(item_ptr) = NonNull::new(raw_item.cast_mut().cast::<CFType>()) else {
            continue;
        };
        // SAFETY: `CGWindowListCopyWindowInfo` returns CoreFoundation objects retained by `array`
        // for the lifetime of this loop.
        let Ok(dict) = (unsafe { CFRetained::retain(item_ptr) }).downcast::<CFDictionary>() else {
            continue;
        };
        // SAFETY: `key_ptr` points to the valid `kCGWindowNumber` `CFString` key.
        let raw_val = unsafe { dict.value(key_ptr) };
        let Some(val_ptr) = NonNull::new(raw_val.cast_mut().cast::<CFType>()) else {
            continue;
        };
        // SAFETY: Values in the returned window dictionaries are CoreFoundation objects retained by
        // `dict` for the lifetime of this iteration.
        let Ok(num) = (unsafe { CFRetained::retain(val_ptr) }).downcast::<CFNumber>() else {
            continue;
        };
        if let Some(win_id) = num.as_i64().and_then(|v| u32::try_from(v).ok()) {
            order.entry(win_id).or_insert((idx as usize) + 1);
        }
    }
    Ok(order)
}

/// Captures a single frame of either `window_id` (even if partially occluded) or the main display
/// using `SCScreenshotManager` (macOS 14+), with GPU-side downscaling to `max_long_edge`.
pub fn capture_frame(window_id: Option<u32>, max_long_edge: u32) -> Result<RawFrame> {
    let content = SCShareableContent::get()
        .map_err(|e| Error::Platform(format!("SCShareableContent::get failed: {e:?}")))?;
    let displays = content.displays();

    let windows = content.windows();
    let (filter, region) = match window_id {
        Some(target_id) => {
            let win = windows
                .iter()
                .find(|w| w.window_id() == target_id)
                .ok_or_else(|| Error::Platform(format!("window_id {target_id} not found")))?;
            let frame = win.frame();
            let display_id = display_for_rect(&displays, frame);
            let region = CaptureRegion {
                origin_x_pt: frame.x,
                origin_y_pt: frame.y,
                width_pt: frame.width,
                height_pt: frame.height,
                scale_factor: display_scale_factor(display_id),
                display_id,
                window_id: Some(target_id),
            };
            let filter = SCContentFilter::create().with_window(win).build();
            (filter, region)
        }
        None => {
            let main_id = CGMainDisplayID();
            let display = displays
                .iter()
                .find(|d| d.display_id() == main_id)
                .or_else(|| displays.first())
                .ok_or_else(|| Error::Platform("no shareable displays found".into()))?;
            let display_id = display.display_id();
            let bounds = CGDisplayBounds(display_id);
            let region = CaptureRegion {
                origin_x_pt: bounds.origin.x,
                origin_y_pt: bounds.origin.y,
                width_pt: bounds.size.width,
                height_pt: bounds.size.height,
                scale_factor: display_scale_factor(display_id),
                display_id,
                window_id: None,
            };
            // Exclude windows owned by sensitive apps (password managers, terminals, Mail, etc.)
            // as well as windows with missing/empty owners (fail closed on unidentified overlays)
            // from automatic full-display captures.
            let excluded: Vec<&SCWindow> = windows
                .iter()
                .filter(|w| {
                    w.owning_application().is_none_or(|a| {
                        let name = a.application_name();
                        name.trim().is_empty() || is_sensitive_app(&name)
                    })
                })
                .collect();
            let filter = SCContentFilter::create()
                .with_display(display)
                .with_excluding_windows(&excluded)
                .build();
            (filter, region)
        }
    };

    let (target_w, target_h) = region.target_pixels(max_long_edge);
    let mut config = SCStreamConfiguration::new()
        .with_width(target_w)
        .with_height(target_h)
        .with_pixel_format(PixelFormat::BGRA);
    if window_id.is_some() {
        // Exclude macOS drop-shadow padding so captured pixels align 1:1 with `win.frame()`.
        config = config.with_ignores_shadows_single_window(true);
    }

    let img = SCScreenshotManager::capture_image(&filter, &config).map_err(|e| {
        Error::Platform(format!("SCScreenshotManager::capture_image failed: {e:?}"))
    })?;
    let width = img.width() as u32;
    let height = img.height() as u32;
    let bytes = img
        .rgba_data()
        .map_err(|e| Error::Platform(format!("failed to read RGBA bytes from CGImage: {e:?}")))?;
    let bytes_per_row = (width as usize) * 4;

    Ok(RawFrame {
        width,
        height,
        bytes_per_row,
        layout: PixelLayout::Rgba,
        bytes,
        region,
    })
}

fn display_for_rect(displays: &[SCDisplay], rect: screencapturekit::cg::CGRect) -> u32 {
    let mut best_id = None;
    let mut best_area = 0.0f64;
    let r_right = rect.x + rect.width;
    let r_bottom = rect.y + rect.height;

    for display in displays {
        let id = display.display_id();
        let b = CGDisplayBounds(id);
        let ix = (r_right.min(b.origin.x + b.size.width) - rect.x.max(b.origin.x)).max(0.0);
        let iy = (r_bottom.min(b.origin.y + b.size.height) - rect.y.max(b.origin.y)).max(0.0);
        let area = ix * iy;
        if area > best_area {
            best_area = area;
            best_id = Some(id);
        }
    }
    best_id.unwrap_or_else(CGMainDisplayID)
}

fn display_scale_factor(display_id: u32) -> f64 {
    let bounds = CGDisplayBounds(display_id);
    if bounds.size.width <= 0.0 {
        return 1.0;
    }
    let Some(mode) = CGDisplayCopyDisplayMode(display_id) else {
        return 1.0;
    };
    let px_wide = CGDisplayMode::pixel_width(Some(&mode)) as f64;
    (px_wide / bounds.size.width).max(1.0)
}
