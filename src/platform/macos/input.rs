use std::collections::HashSet;
use std::sync::{Mutex, MutexGuard};
use std::thread;
use std::time::Duration;

use objc2_core_foundation::CGPoint;
use objc2_core_graphics::{
    CGEvent, CGEventField, CGEventFlags, CGEventSource, CGEventSourceStateID, CGEventTapLocation,
    CGEventType, CGKeyCode, CGMouseButton, CGScrollEventUnit,
};

use crate::error::{Error, Result};
use crate::security::policy::normalize_key_name;
use crate::tools::desktop::{DesktopAction, ScrollDirection};
use crate::vision::{CaptureRegion, ScreenPoint};

const KEY_CMD: CGKeyCode = 0x37;
const KEY_SHIFT: CGKeyCode = 0x38;
const KEY_OPTION: CGKeyCode = 0x3A;
const KEY_CTRL: CGKeyCode = 0x3B;
const KEY_RETURN: CGKeyCode = 0x24;
const KEY_SPACE: CGKeyCode = 0x31;
const MAX_UTF16_CHUNK: usize = 20;

#[derive(Default)]
struct HeldInputState {
    keys: HashSet<CGKeyCode>,
    left_down: bool,
    right_down: bool,
    middle_down: bool,
    last_point: Option<ScreenPoint>,
    dirty: bool,
}

struct RollbackGuard<'a> {
    ctrl: &'a InputController,
    armed: bool,
}

impl<'a> RollbackGuard<'a> {
    fn new(ctrl: &'a InputController) -> Self {
        Self { ctrl, armed: true }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for RollbackGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            self.ctrl.release_all_force();
        }
    }
}

pub struct InputController {
    held: Mutex<HeldInputState>,
}

impl InputController {
    pub fn new() -> Self {
        Self {
            held: Mutex::new(HeldInputState::default()),
        }
    }

    fn lock_held(&self) -> MutexGuard<'_, HeldInputState> {
        self.held.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn mark_dirty(&self) {
        self.lock_held().dirty = true;
    }

    pub fn execute(
        &self,
        action: &DesktopAction,
        region: Option<&CaptureRegion>,
    ) -> Result<String> {
        match action {
            DesktopAction::Click { x, y, .. } => {
                let pt = resolve(region, *x, *y)?;
                self.click(pt, CGMouseButton::Left, 1)?;
                Ok(format!("clicked ({:.1}, {:.1})", pt.x_pt, pt.y_pt))
            }
            DesktopAction::DoubleClick { x, y, .. } => {
                let pt = resolve(region, *x, *y)?;
                self.click(pt, CGMouseButton::Left, 2)?;
                Ok(format!("double-clicked ({:.1}, {:.1})", pt.x_pt, pt.y_pt))
            }
            DesktopAction::TripleClick { x, y, .. } => {
                let pt = resolve(region, *x, *y)?;
                self.click(pt, CGMouseButton::Left, 3)?;
                Ok(format!("triple-clicked ({:.1}, {:.1})", pt.x_pt, pt.y_pt))
            }
            DesktopAction::RightClick { x, y, .. } => {
                let pt = resolve(region, *x, *y)?;
                self.click(pt, CGMouseButton::Right, 1)?;
                Ok(format!("right-clicked ({:.1}, {:.1})", pt.x_pt, pt.y_pt))
            }
            DesktopAction::MiddleClick { x, y, .. } => {
                let pt = resolve(region, *x, *y)?;
                self.click(pt, CGMouseButton::Center, 1)?;
                Ok(format!("middle-clicked ({:.1}, {:.1})", pt.x_pt, pt.y_pt))
            }
            DesktopAction::MouseDown { x, y, .. } => {
                let pt = resolve(region, *x, *y)?;
                self.post_mouse(CGEventType::LeftMouseDown, CGMouseButton::Left, pt, 1)?;
                let mut state = self.lock_held();
                state.left_down = true;
                state.last_point = Some(pt);
                state.dirty = true;
                Ok(format!("mouse down ({:.1}, {:.1})", pt.x_pt, pt.y_pt))
            }
            DesktopAction::MouseUp { x, y, .. } => {
                let pt = resolve(region, *x, *y)?;
                self.post_mouse(CGEventType::LeftMouseUp, CGMouseButton::Left, pt, 1)?;
                let mut state = self.lock_held();
                state.left_down = false;
                state.last_point = Some(pt);
                Ok(format!("mouse up ({:.1}, {:.1})", pt.x_pt, pt.y_pt))
            }
            DesktopAction::Move { x, y, .. } => {
                let pt = resolve(region, *x, *y)?;
                self.post_mouse(CGEventType::MouseMoved, CGMouseButton::Left, pt, 0)?;
                self.lock_held().last_point = Some(pt);
                Ok(format!("moved to ({:.1}, {:.1})", pt.x_pt, pt.y_pt))
            }
            DesktopAction::DragAndDrop {
                start_x,
                start_y,
                end_x,
                end_y,
                ..
            } => {
                let from = resolve(region, *start_x, *start_y)?;
                let to = resolve(region, *end_x, *end_y)?;
                let mut guard = RollbackGuard::new(self);
                self.post_mouse(CGEventType::MouseMoved, CGMouseButton::Left, from, 0)?;
                {
                    let mut state = self.lock_held();
                    state.left_down = true;
                    state.last_point = Some(from);
                    state.dirty = true;
                }
                self.post_mouse(CGEventType::LeftMouseDown, CGMouseButton::Left, from, 1)?;
                let steps = 8;
                for i in 1..=steps {
                    let t = i as f64 / steps as f64;
                    let mid = ScreenPoint {
                        x_pt: from.x_pt + (to.x_pt - from.x_pt) * t,
                        y_pt: from.y_pt + (to.y_pt - from.y_pt) * t,
                    };
                    self.lock_held().last_point = Some(mid);
                    self.post_mouse(CGEventType::LeftMouseDragged, CGMouseButton::Left, mid, 1)?;
                    thread::sleep(Duration::from_millis(8));
                }
                self.post_mouse(CGEventType::LeftMouseUp, CGMouseButton::Left, to, 1)?;
                {
                    let mut state = self.lock_held();
                    state.left_down = false;
                    state.last_point = Some(to);
                }
                guard.disarm();
                Ok(format!(
                    "dragged ({:.1}, {:.1}) -> ({:.1}, {:.1})",
                    from.x_pt, from.y_pt, to.x_pt, to.y_pt
                ))
            }
            DesktopAction::Type {
                text, press_enter, ..
            } => {
                self.mark_dirty();
                self.type_unicode(text)?;
                if *press_enter {
                    self.tap_key(KEY_RETURN)?;
                }
                Ok(format!("typed {} chars", text.chars().count()))
            }
            DesktopAction::PressKey { key, .. } => {
                let code = keycode_from_name(key)?;
                self.tap_key(code)?;
                Ok(format!("pressed '{key}'"))
            }
            DesktopAction::KeyDown { key, .. } => {
                let code = keycode_from_name(key)?;
                let flags = held_flags(&self.lock_held().keys) | modifier_flag(code);
                self.key_event(code, true, flags)?;
                let mut state = self.lock_held();
                state.keys.insert(code);
                state.dirty = true;
                Ok(format!("key down '{key}'"))
            }
            DesktopAction::KeyUp { key, .. } => {
                let code = keycode_from_name(key)?;
                let flags = held_flags_without(&self.lock_held().keys, code);
                self.key_event(code, false, flags)?;
                self.lock_held().keys.remove(&code);
                Ok(format!("key up '{key}'"))
            }
            DesktopAction::Hotkey { keys, .. } => {
                if keys.is_empty() {
                    return Err(Error::InvalidArgs {
                        tool: "hotkey".into(),
                        message: "keys cannot be empty".into(),
                    });
                }
                let codes: Vec<CGKeyCode> = keys
                    .iter()
                    .map(|k| keycode_from_name(k))
                    .collect::<Result<_>>()?;
                let mut guard = RollbackGuard::new(self);
                let mut combo_flags = held_flags(&self.lock_held().keys);
                for &code in &codes {
                    combo_flags |= modifier_flag(code);
                }
                for &code in &codes {
                    {
                        let mut state = self.lock_held();
                        state.keys.insert(code);
                        state.dirty = true;
                    }
                    self.key_event(code, true, combo_flags)?;
                }
                for &code in codes.iter().rev() {
                    let remaining = {
                        let mut state = self.lock_held();
                        state.keys.remove(&code);
                        held_flags(&state.keys)
                    };
                    self.key_event(code, false, remaining)?;
                }
                guard.disarm();
                Ok(format!("pressed hotkey {}", keys.join("+")))
            }
            DesktopAction::Scroll {
                x,
                y,
                direction,
                magnitude_px,
                ..
            } => {
                let pt = resolve(region, *x, *y)?;
                self.post_mouse(CGEventType::MouseMoved, CGMouseButton::Left, pt, 0)?;
                let mag = (*magnitude_px).clamp(1, 2000) as i32;
                let (dy, dx) = match direction {
                    ScrollDirection::Up => (mag, 0),
                    ScrollDirection::Down => (-mag, 0),
                    ScrollDirection::Left => (0, mag),
                    ScrollDirection::Right => (0, -mag),
                };
                let src = event_source()?;
                let ev = CGEvent::new_scroll_wheel_event2(
                    Some(&src),
                    CGScrollEventUnit::Pixel,
                    2,
                    dy,
                    dx,
                    0,
                )
                .ok_or_else(|| Error::Platform("failed to create scroll CGEvent".into()))?;
                CGEvent::set_flags(Some(&ev), held_flags(&self.lock_held().keys));
                CGEvent::post(CGEventTapLocation::HIDEventTap, Some(&ev));
                Ok(format!(
                    "scrolled {direction:?} {mag}px at ({:.1}, {:.1})",
                    pt.x_pt, pt.y_pt
                ))
            }
            DesktopAction::Wait { .. }
            | DesktopAction::TakeScreenshot { .. }
            | DesktopAction::ListWindows { .. }
            | DesktopAction::OpenApp { .. }
            | DesktopAction::RunAppleScript { .. } => Ok("ok".into()),
        }
    }

    /// Releases tracked keys, standard modifiers, and mouse buttons only if any mutating input was
    /// dispatched since the last release, so pure Layer 1 turns never emit stray modifier `KeyUp`
    /// events while the user is typing elsewhere.
    pub fn release_if_dirty(&self) {
        self.release_inner(false);
    }

    /// Unconditionally releases every tracked key, standard modifier, and mouse button. Used by
    /// the global kill-switch, panic hook, and partial-action rollback guard.
    pub fn release_all_force(&self) {
        self.release_inner(true);
    }

    fn release_inner(&self, force: bool) {
        let (keys_to_release, left, right, middle, pt) = {
            let mut state = self.lock_held();
            let has_held =
                !state.keys.is_empty() || state.left_down || state.right_down || state.middle_down;
            if !force && !state.dirty && !has_held {
                return;
            }
            state.dirty = false;
            let mut keys: Vec<CGKeyCode> = state.keys.drain().collect();
            for m in [KEY_CMD, KEY_SHIFT, KEY_OPTION, KEY_CTRL] {
                if !keys.contains(&m) {
                    keys.push(m);
                }
            }
            let l = std::mem::take(&mut state.left_down);
            let r = std::mem::take(&mut state.right_down);
            let m = std::mem::take(&mut state.middle_down);
            let p = state.last_point.unwrap_or(ScreenPoint {
                x_pt: 0.0,
                y_pt: 0.0,
            });
            (keys, l, r, m, p)
        };

        for code in keys_to_release {
            let _ = self.key_event(code, false, CGEventFlags::empty());
        }
        if left {
            let _ = self.post_mouse(CGEventType::LeftMouseUp, CGMouseButton::Left, pt, 1);
        }
        if right {
            let _ = self.post_mouse(CGEventType::RightMouseUp, CGMouseButton::Right, pt, 1);
        }
        if middle {
            let _ = self.post_mouse(CGEventType::OtherMouseUp, CGMouseButton::Center, pt, 1);
        }
    }

    fn tap_key(&self, code: CGKeyCode) -> Result<()> {
        let mut guard = RollbackGuard::new(self);
        let down_flags = {
            let mut state = self.lock_held();
            state.keys.insert(code);
            state.dirty = true;
            held_flags(&state.keys)
        };
        self.key_event(code, true, down_flags)?;
        let up_flags = {
            let mut state = self.lock_held();
            state.keys.remove(&code);
            held_flags(&state.keys)
        };
        self.key_event(code, false, up_flags)?;
        guard.disarm();
        Ok(())
    }

    fn click(&self, pt: ScreenPoint, button: CGMouseButton, count: i64) -> Result<()> {
        let (down, up) = match button {
            CGMouseButton::Left => (CGEventType::LeftMouseDown, CGEventType::LeftMouseUp),
            CGMouseButton::Right => (CGEventType::RightMouseDown, CGEventType::RightMouseUp),
            _ => (CGEventType::OtherMouseDown, CGEventType::OtherMouseUp),
        };
        let mut guard = RollbackGuard::new(self);
        for state_idx in 1..=count {
            {
                let mut state = self.lock_held();
                state.dirty = true;
                state.last_point = Some(pt);
                match button {
                    CGMouseButton::Left => state.left_down = true,
                    CGMouseButton::Right => state.right_down = true,
                    _ => state.middle_down = true,
                }
            }
            self.post_mouse(down, button, pt, state_idx)?;
            self.post_mouse(up, button, pt, state_idx)?;
            {
                let mut state = self.lock_held();
                match button {
                    CGMouseButton::Left => state.left_down = false,
                    CGMouseButton::Right => state.right_down = false,
                    _ => state.middle_down = false,
                }
            }
        }
        guard.disarm();
        Ok(())
    }

    fn post_mouse(
        &self,
        event_type: CGEventType,
        button: CGMouseButton,
        pt: ScreenPoint,
        click_state: i64,
    ) -> Result<()> {
        let src = event_source()?;
        let ev = CGEvent::new_mouse_event(
            Some(&src),
            event_type,
            CGPoint::new(pt.x_pt, pt.y_pt),
            button,
        )
        .ok_or_else(|| Error::Platform("failed to create mouse CGEvent".into()))?;
        if click_state > 0 {
            CGEvent::set_integer_value_field(
                Some(&ev),
                CGEventField::MouseEventClickState,
                click_state,
            );
        }
        CGEvent::set_flags(Some(&ev), held_flags(&self.lock_held().keys));
        CGEvent::post(CGEventTapLocation::HIDEventTap, Some(&ev));
        Ok(())
    }

    fn key_event(&self, keycode: CGKeyCode, down: bool, flags: CGEventFlags) -> Result<()> {
        let src = event_source()?;
        let ev = CGEvent::new_keyboard_event(Some(&src), keycode, down)
            .ok_or_else(|| Error::Platform("failed to create keyboard CGEvent".into()))?;
        CGEvent::set_flags(Some(&ev), flags);
        CGEvent::post(CGEventTapLocation::HIDEventTap, Some(&ev));
        Ok(())
    }

    fn type_unicode(&self, text: &str) -> Result<()> {
        // macOS CGEventKeyboardSetUnicodeString caps reliably at 20 UTF-16 code units per event.
        // Group by Rust `char` using `len_utf16()` so surrogate pairs are never split across events.
        let mut chunk = Vec::with_capacity(MAX_UTF16_CHUNK);
        let mut encode_buf = [0u16; 2];
        for ch in text.chars() {
            let units = ch.encode_utf16(&mut encode_buf);
            if chunk.len() + units.len() > MAX_UTF16_CHUNK {
                self.post_utf16_chunk(&chunk)?;
                chunk.clear();
            }
            chunk.extend_from_slice(units);
        }
        if !chunk.is_empty() {
            self.post_utf16_chunk(&chunk)?;
        }
        Ok(())
    }

    fn post_utf16_chunk(&self, chunk: &[u16]) -> Result<()> {
        let src = event_source()?;
        for down in [true, false] {
            let ev = CGEvent::new_keyboard_event(Some(&src), 0, down)
                .ok_or_else(|| Error::Platform("failed to create unicode CGEvent".into()))?;
            CGEvent::set_flags(Some(&ev), CGEventFlags::empty());
            // SAFETY: `chunk.as_ptr()` is valid for `chunk.len()` `u16` elements during the call.
            unsafe {
                CGEvent::keyboard_set_unicode_string(Some(&ev), chunk.len() as _, chunk.as_ptr());
            }
            CGEvent::post(CGEventTapLocation::HIDEventTap, Some(&ev));
        }
        Ok(())
    }
}

fn event_source() -> Result<objc2_core_foundation::CFRetained<CGEventSource>> {
    // Use `Private` state so physical modifier keys held by the user do not leak into synthesized
    // keyboard or mouse events.
    CGEventSource::new(CGEventSourceStateID::Private)
        .ok_or_else(|| Error::Platform("failed to create CGEventSource".into()))
}

fn resolve(region: Option<&CaptureRegion>, x: i64, y: i64) -> Result<ScreenPoint> {
    let r = region.ok_or_else(|| Error::InvalidArgs {
        tool: "desktop".into(),
        message: "call take_screenshot first so coordinates can be mapped to a capture region"
            .into(),
    })?;
    Ok(r.denormalize(x, y))
}

fn held_flags(keys: &HashSet<CGKeyCode>) -> CGEventFlags {
    keys.iter()
        .fold(CGEventFlags::empty(), |acc, &k| acc | modifier_flag(k))
}

fn held_flags_without(keys: &HashSet<CGKeyCode>, excluded: CGKeyCode) -> CGEventFlags {
    keys.iter()
        .filter(|&&k| k != excluded)
        .fold(CGEventFlags::empty(), |acc, &k| acc | modifier_flag(k))
}

fn modifier_flag(code: CGKeyCode) -> CGEventFlags {
    match code {
        KEY_CMD => CGEventFlags::MaskCommand,
        KEY_SHIFT => CGEventFlags::MaskShift,
        KEY_OPTION => CGEventFlags::MaskAlternate,
        KEY_CTRL => CGEventFlags::MaskControl,
        _ => CGEventFlags::empty(),
    }
}

fn keycode_from_name(name: &str) -> Result<CGKeyCode> {
    let normalized = normalize_key_name(name);
    let code = match normalized.as_str() {
        "a" => 0x00,
        "s" => 0x01,
        "d" => 0x02,
        "f" => 0x03,
        "h" => 0x04,
        "g" => 0x05,
        "z" => 0x06,
        "x" => 0x07,
        "c" => 0x08,
        "v" => 0x09,
        "b" => 0x0B,
        "q" => 0x0C,
        "w" => 0x0D,
        "e" => 0x0E,
        "r" => 0x0F,
        "y" => 0x10,
        "t" => 0x11,
        "1" => 0x12,
        "2" => 0x13,
        "3" => 0x14,
        "4" => 0x15,
        "6" => 0x16,
        "5" => 0x17,
        "=" | "equal" => 0x18,
        "9" => 0x19,
        "7" => 0x1A,
        "-" | "minus" => 0x1B,
        "8" => 0x1C,
        "0" => 0x1D,
        "]" => 0x1E,
        "o" => 0x1F,
        "u" => 0x20,
        "[" => 0x21,
        "i" => 0x22,
        "p" => 0x23,
        "return" | "enter" => KEY_RETURN,
        "l" => 0x25,
        "j" => 0x26,
        "'" => 0x27,
        "k" => 0x28,
        ";" => 0x29,
        "\\" => 0x2A,
        "," => 0x2B,
        "/" => 0x2C,
        "n" => 0x2D,
        "m" => 0x2E,
        "." => 0x2F,
        "tab" => 0x30,
        "space" => KEY_SPACE,
        "`" => 0x32,
        "backspace" | "delete" => 0x33,
        "escape" | "esc" => 0x35,
        "cmd" | "command" | "meta" | "super" => KEY_CMD,
        "shift" => KEY_SHIFT,
        "capslock" => 0x39,
        "alt" | "option" => KEY_OPTION,
        "ctrl" | "control" => KEY_CTRL,
        "f5" => 0x60,
        "f6" => 0x61,
        "f7" => 0x62,
        "f3" => 0x63,
        "f8" => 0x64,
        "f9" => 0x65,
        "f11" => 0x67,
        "f10" => 0x6D,
        "f12" => 0x6F,
        "home" => 0x73,
        "pageup" | "page_up" => 0x74,
        "forwarddelete" => 0x75,
        "f4" => 0x76,
        "end" => 0x77,
        "f2" => 0x78,
        "pagedown" | "page_down" => 0x79,
        "f1" => 0x7A,
        "left" | "arrowleft" => 0x7B,
        "right" | "arrowright" => 0x7C,
        "down" | "arrowdown" => 0x7D,
        "up" | "arrowup" => 0x7E,
        other => {
            return Err(Error::InvalidArgs {
                tool: "keyboard".into(),
                message: format!("unknown macOS key name '{other}'"),
            });
        }
    };
    Ok(code)
}
