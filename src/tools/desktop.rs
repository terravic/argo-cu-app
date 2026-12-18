use serde::Deserialize;
use serde_json::{Map, Value, json};

use crate::error::{Error, Result};
use crate::ollama::ToolSpec;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ScrollDirection {
    Up,
    Down,
    Left,
    Right,
}

#[derive(Debug, Clone)]
pub enum DesktopAction {
    TakeScreenshot {
        window_id: Option<u32>,
        intent: String,
    },
    ListWindows {
        intent: String,
    },
    OpenApp {
        app_name: String,
        intent: String,
    },
    Click {
        x: i64,
        y: i64,
        intent: String,
    },
    DoubleClick {
        x: i64,
        y: i64,
        intent: String,
    },
    TripleClick {
        x: i64,
        y: i64,
        intent: String,
    },
    RightClick {
        x: i64,
        y: i64,
        intent: String,
    },
    MiddleClick {
        x: i64,
        y: i64,
        intent: String,
    },
    MouseDown {
        x: i64,
        y: i64,
        intent: String,
    },
    MouseUp {
        x: i64,
        y: i64,
        intent: String,
    },
    Move {
        x: i64,
        y: i64,
        intent: String,
    },
    DragAndDrop {
        start_x: i64,
        start_y: i64,
        end_x: i64,
        end_y: i64,
        intent: String,
    },
    Type {
        text: String,
        press_enter: bool,
        intent: String,
    },
    PressKey {
        key: String,
        intent: String,
    },
    KeyDown {
        key: String,
        intent: String,
    },
    KeyUp {
        key: String,
        intent: String,
    },
    Hotkey {
        keys: Vec<String>,
        intent: String,
    },
    Scroll {
        x: i64,
        y: i64,
        direction: ScrollDirection,
        magnitude_px: u32,
        intent: String,
    },
    Wait {
        seconds: u64,
        intent: String,
    },
    RunAppleScript {
        script: String,
        args: Vec<String>,
        intent: String,
    },
}

impl DesktopAction {
    pub fn intent(&self) -> &str {
        match self {
            Self::TakeScreenshot { intent, .. }
            | Self::ListWindows { intent }
            | Self::OpenApp { intent, .. }
            | Self::Click { intent, .. }
            | Self::DoubleClick { intent, .. }
            | Self::TripleClick { intent, .. }
            | Self::RightClick { intent, .. }
            | Self::MiddleClick { intent, .. }
            | Self::MouseDown { intent, .. }
            | Self::MouseUp { intent, .. }
            | Self::Move { intent, .. }
            | Self::DragAndDrop { intent, .. }
            | Self::Type { intent, .. }
            | Self::PressKey { intent, .. }
            | Self::KeyDown { intent, .. }
            | Self::KeyUp { intent, .. }
            | Self::Hotkey { intent, .. }
            | Self::Scroll { intent, .. }
            | Self::Wait { intent, .. }
            | Self::RunAppleScript { intent, .. } => intent,
        }
    }

    pub fn summary(&self) -> String {
        match self {
            Self::TakeScreenshot { window_id, .. } => match window_id {
                Some(id) => format!("capture screenshot of window {id}"),
                None => "capture screenshot of main display".into(),
            },
            Self::ListWindows { .. } => "list visible macOS windows".into(),
            Self::OpenApp { app_name, .. } => format!("open app '{app_name}'"),
            Self::Click { x, y, .. } => format!("left-click ({x}, {y})"),
            Self::DoubleClick { x, y, .. } => format!("double-click ({x}, {y})"),
            Self::TripleClick { x, y, .. } => format!("triple-click ({x}, {y})"),
            Self::RightClick { x, y, .. } => format!("right-click ({x}, {y})"),
            Self::MiddleClick { x, y, .. } => format!("middle-click ({x}, {y})"),
            Self::MouseDown { x, y, .. } => format!("mouse down ({x}, {y})"),
            Self::MouseUp { x, y, .. } => format!("mouse up ({x}, {y})"),
            Self::Move { x, y, .. } => format!("move cursor to ({x}, {y})"),
            Self::DragAndDrop {
                start_x,
                start_y,
                end_x,
                end_y,
                ..
            } => format!("drag ({start_x}, {start_y}) -> ({end_x}, {end_y})"),
            Self::Type {
                text, press_enter, ..
            } => format!(
                "type {:?}{}",
                text,
                if *press_enter { " + Enter" } else { "" }
            ),
            Self::PressKey { key, .. } => format!("press key '{key}'"),
            Self::KeyDown { key, .. } => format!("hold key '{key}'"),
            Self::KeyUp { key, .. } => format!("release key '{key}'"),
            Self::Hotkey { keys, .. } => format!("hotkey {}", keys.join("+")),
            Self::Scroll {
                x,
                y,
                direction,
                magnitude_px,
                ..
            } => format!("scroll {direction:?} {magnitude_px}px at ({x}, {y})"),
            Self::Wait { seconds, .. } => format!("wait {seconds}s"),
            Self::RunAppleScript { script, args, .. } => {
                if args.is_empty() {
                    format!("osascript:\n{script}")
                } else {
                    format!("osascript:\n{script}\nargs: {args:?}")
                }
            }
        }
    }

    pub fn captures_after(&self) -> bool {
        !matches!(
            self,
            Self::TakeScreenshot { .. } | Self::ListWindows { .. } | Self::RunAppleScript { .. }
        )
    }

    pub fn requires_vision(&self) -> bool {
        !matches!(
            self,
            Self::ListWindows { .. }
                | Self::OpenApp { .. }
                | Self::Wait { .. }
                | Self::RunAppleScript { .. }
        )
    }
}

pub fn is_desktop_tool(name: &str) -> bool {
    matches!(
        name,
        "take_screenshot"
            | "list_windows"
            | "open_app"
            | "click"
            | "double_click"
            | "triple_click"
            | "right_click"
            | "middle_click"
            | "mouse_down"
            | "mouse_up"
            | "move"
            | "drag_and_drop"
            | "type"
            | "press_key"
            | "key_down"
            | "key_up"
            | "hotkey"
            | "scroll"
            | "wait"
            | "run_applescript"
    )
}

/// Returns explicit Ollama function declarations for desktop automation. Coordinate and screenshot
/// tools are omitted when `include_vision` is false so text-only models never click blind.
pub fn tool_specs(include_vision: bool) -> Vec<ToolSpec> {
    let mut specs = vec![
        ToolSpec {
            name: "list_windows",
            description: "List visible on-screen macOS windows with their window_id, app_name, title, and bounds.",
            parameters: json!({
                "type": "object",
                "properties": {
                    "intent": { "type": "string", "description": "Brief reason for listing windows." }
                },
                "required": ["intent"]
            }),
        },
        ToolSpec {
            name: "open_app",
            description: "Launch or focus a macOS application by name (e.g. 'Calculator', 'Google Chrome', 'Notes').",
            parameters: json!({
                "type": "object",
                "properties": {
                    "app_name": { "type": "string", "description": "Application name passed to `open -a`." },
                    "intent": { "type": "string", "description": "Brief reason for opening the app." }
                },
                "required": ["app_name", "intent"]
            }),
        },
        ToolSpec {
            name: "wait",
            description: "Pause briefly (1-30 seconds) for an app or animation to settle.",
            parameters: json!({
                "type": "object",
                "properties": {
                    "seconds": { "type": "integer", "minimum": 1, "maximum": 30, "description": "Seconds to wait (default 1)." },
                    "intent": { "type": "string", "description": "Brief reason for waiting." }
                },
                "required": ["intent"]
            }),
        },
        ToolSpec {
            name: "run_applescript",
            description: "Run an AppleScript via osascript. Pass dynamic values in `args` (read via `on run argv`) instead of interpolating into `script`.",
            parameters: json!({
                "type": "object",
                "properties": {
                    "script": { "type": "string", "description": "AppleScript source code." },
                    "args": { "type": "array", "items": { "type": "string" }, "description": "Optional arguments forwarded to `on run argv`." },
                    "intent": { "type": "string", "description": "Brief reason for running the script." }
                },
                "required": ["script", "intent"]
            }),
        },
    ];

    if !include_vision {
        return specs;
    }

    let xy_schema = |desc: &str| {
        json!({
            "type": "object",
            "properties": {
                "x": { "type": "integer", "minimum": 0, "maximum": 999, "description": "Normalized horizontal coordinate (0=left, 999=right)." },
                "y": { "type": "integer", "minimum": 0, "maximum": 999, "description": "Normalized vertical coordinate (0=top, 999=bottom)." },
                "intent": { "type": "string", "description": desc }
            },
            "required": ["x", "y", "intent"]
        })
    };

    specs.extend([
        ToolSpec {
            name: "take_screenshot",
            description: "Capture a fresh screenshot of the main display or a specific window_id. Coordinates in subsequent actions map onto this capture region.",
            parameters: json!({
                "type": "object",
                "properties": {
                    "window_id": { "type": "integer", "description": "Optional window_id from list_windows (captures even if partially occluded)." },
                    "intent": { "type": "string", "description": "Brief reason for capturing." }
                },
                "required": ["intent"]
            }),
        },
        ToolSpec {
            name: "click",
            description: "Left-click at normalized (x, y) on the 0..=999 grid of the latest screenshot.",
            parameters: xy_schema("What UI element you are clicking and why."),
        },
        ToolSpec {
            name: "double_click",
            description: "Double-click at normalized (x, y) on the 0..=999 grid.",
            parameters: xy_schema("What UI element you are double-clicking and why."),
        },
        ToolSpec {
            name: "triple_click",
            description: "Triple-click at normalized (x, y) on the 0..=999 grid.",
            parameters: xy_schema("What UI element you are triple-clicking and why."),
        },
        ToolSpec {
            name: "right_click",
            description: "Right-click at normalized (x, y) on the 0..=999 grid.",
            parameters: xy_schema("What UI element you are right-clicking and why."),
        },
        ToolSpec {
            name: "middle_click",
            description: "Middle-click at normalized (x, y) on the 0..=999 grid.",
            parameters: xy_schema("What UI element you are middle-clicking and why."),
        },
        ToolSpec {
            name: "mouse_down",
            description: "Press and hold the left mouse button at normalized (x, y).",
            parameters: xy_schema("Why you are holding the mouse button."),
        },
        ToolSpec {
            name: "mouse_up",
            description: "Release the left mouse button at normalized (x, y).",
            parameters: xy_schema("Why you are releasing the mouse button."),
        },
        ToolSpec {
            name: "move",
            description: "Move the mouse cursor to normalized (x, y) without clicking.",
            parameters: xy_schema("Why you are hovering here."),
        },
        ToolSpec {
            name: "drag_and_drop",
            description: "Drag from (start_x, start_y) to (end_x, end_y) on the 0..=999 grid.",
            parameters: json!({
                "type": "object",
                "properties": {
                    "start_x": { "type": "integer", "minimum": 0, "maximum": 999 },
                    "start_y": { "type": "integer", "minimum": 0, "maximum": 999 },
                    "end_x": { "type": "integer", "minimum": 0, "maximum": 999 },
                    "end_y": { "type": "integer", "minimum": 0, "maximum": 999 },
                    "intent": { "type": "string", "description": "What you are dragging and where." }
                },
                "required": ["start_x", "start_y", "end_x", "end_y", "intent"]
            }),
        },
        ToolSpec {
            name: "type",
            description: "Type UTF-8 text into the currently focused field.",
            parameters: json!({
                "type": "object",
                "properties": {
                    "text": { "type": "string", "description": "Text to type." },
                    "press_enter": { "type": "boolean", "description": "Press Return after typing (default false)." },
                    "intent": { "type": "string", "description": "What you are typing into and why." }
                },
                "required": ["text", "intent"]
            }),
        },
        ToolSpec {
            name: "press_key",
            description: "Press and release a single named key (e.g. 'enter', 'tab', 'escape', 'backspace', 'up', 'a').",
            parameters: json!({
                "type": "object",
                "properties": {
                    "key": { "type": "string" },
                    "intent": { "type": "string" }
                },
                "required": ["key", "intent"]
            }),
        },
        ToolSpec {
            name: "key_down",
            description: "Press and hold a single named key.",
            parameters: json!({
                "type": "object",
                "properties": {
                    "key": { "type": "string" },
                    "intent": { "type": "string" }
                },
                "required": ["key", "intent"]
            }),
        },
        ToolSpec {
            name: "key_up",
            description: "Release a held key.",
            parameters: json!({
                "type": "object",
                "properties": {
                    "key": { "type": "string" },
                    "intent": { "type": "string" }
                },
                "required": ["key", "intent"]
            }),
        },
        ToolSpec {
            name: "hotkey",
            description: "Press a key combination simultaneously (e.g. ['cmd', 'c'], ['cmd', 'space']).",
            parameters: json!({
                "type": "object",
                "properties": {
                    "keys": { "type": "array", "items": { "type": "string" }, "minItems": 1 },
                    "intent": { "type": "string" }
                },
                "required": ["keys", "intent"]
            }),
        },
        ToolSpec {
            name: "scroll",
            description: "Scroll at normalized (x, y) in a direction by magnitude_px pixels.",
            parameters: json!({
                "type": "object",
                "properties": {
                    "x": { "type": "integer", "minimum": 0, "maximum": 999 },
                    "y": { "type": "integer", "minimum": 0, "maximum": 999 },
                    "direction": { "type": "string", "enum": ["up", "down", "left", "right"] },
                    "magnitude_px": { "type": "integer", "minimum": 1, "maximum": 2000, "description": "Pixel distance (default 300)." },
                    "intent": { "type": "string" }
                },
                "required": ["x", "y", "direction", "intent"]
            }),
        },
    ]);

    specs
}

#[derive(Deserialize)]
struct XyArgs {
    x: i64,
    y: i64,
    #[serde(default)]
    intent: String,
}

#[derive(Deserialize)]
struct KeyArgs {
    key: String,
    #[serde(default)]
    intent: String,
}

fn de<T: for<'de> Deserialize<'de>>(tool: &str, args: &Map<String, Value>) -> Result<T> {
    serde_json::from_value(Value::Object(args.clone())).map_err(|e| Error::InvalidArgs {
        tool: tool.into(),
        message: e.to_string(),
    })
}

pub fn parse_action(name: &str, args: &Map<String, Value>) -> Result<DesktopAction> {
    match name {
        "take_screenshot" => {
            #[derive(Deserialize)]
            struct A {
                #[serde(default)]
                window_id: Option<u32>,
                #[serde(default)]
                intent: String,
            }
            let a: A = de(name, args)?;
            Ok(DesktopAction::TakeScreenshot {
                window_id: a.window_id,
                intent: a.intent,
            })
        }
        "list_windows" => {
            #[derive(Deserialize)]
            struct A {
                #[serde(default)]
                intent: String,
            }
            let a: A = de(name, args)?;
            Ok(DesktopAction::ListWindows { intent: a.intent })
        }
        "open_app" => {
            #[derive(Deserialize)]
            struct A {
                app_name: String,
                #[serde(default)]
                intent: String,
            }
            let a: A = de(name, args)?;
            Ok(DesktopAction::OpenApp {
                app_name: a.app_name,
                intent: a.intent,
            })
        }
        "click" => {
            let a: XyArgs = de(name, args)?;
            Ok(DesktopAction::Click {
                x: a.x,
                y: a.y,
                intent: a.intent,
            })
        }
        "double_click" => {
            let a: XyArgs = de(name, args)?;
            Ok(DesktopAction::DoubleClick {
                x: a.x,
                y: a.y,
                intent: a.intent,
            })
        }
        "triple_click" => {
            let a: XyArgs = de(name, args)?;
            Ok(DesktopAction::TripleClick {
                x: a.x,
                y: a.y,
                intent: a.intent,
            })
        }
        "right_click" => {
            let a: XyArgs = de(name, args)?;
            Ok(DesktopAction::RightClick {
                x: a.x,
                y: a.y,
                intent: a.intent,
            })
        }
        "middle_click" => {
            let a: XyArgs = de(name, args)?;
            Ok(DesktopAction::MiddleClick {
                x: a.x,
                y: a.y,
                intent: a.intent,
            })
        }
        "mouse_down" => {
            let a: XyArgs = de(name, args)?;
            Ok(DesktopAction::MouseDown {
                x: a.x,
                y: a.y,
                intent: a.intent,
            })
        }
        "mouse_up" => {
            let a: XyArgs = de(name, args)?;
            Ok(DesktopAction::MouseUp {
                x: a.x,
                y: a.y,
                intent: a.intent,
            })
        }
        "move" => {
            let a: XyArgs = de(name, args)?;
            Ok(DesktopAction::Move {
                x: a.x,
                y: a.y,
                intent: a.intent,
            })
        }
        "drag_and_drop" => {
            #[derive(Deserialize)]
            struct A {
                start_x: i64,
                start_y: i64,
                end_x: i64,
                end_y: i64,
                #[serde(default)]
                intent: String,
            }
            let a: A = de(name, args)?;
            Ok(DesktopAction::DragAndDrop {
                start_x: a.start_x,
                start_y: a.start_y,
                end_x: a.end_x,
                end_y: a.end_y,
                intent: a.intent,
            })
        }
        "type" => {
            #[derive(Deserialize)]
            struct A {
                text: String,
                #[serde(default)]
                press_enter: bool,
                #[serde(default)]
                intent: String,
            }
            let a: A = de(name, args)?;
            Ok(DesktopAction::Type {
                text: a.text,
                press_enter: a.press_enter,
                intent: a.intent,
            })
        }
        "press_key" => {
            let a: KeyArgs = de(name, args)?;
            Ok(DesktopAction::PressKey {
                key: a.key,
                intent: a.intent,
            })
        }
        "key_down" => {
            let a: KeyArgs = de(name, args)?;
            Ok(DesktopAction::KeyDown {
                key: a.key,
                intent: a.intent,
            })
        }
        "key_up" => {
            let a: KeyArgs = de(name, args)?;
            Ok(DesktopAction::KeyUp {
                key: a.key,
                intent: a.intent,
            })
        }
        "hotkey" => {
            #[derive(Deserialize)]
            struct A {
                keys: Vec<String>,
                #[serde(default)]
                intent: String,
            }
            let a: A = de(name, args)?;
            Ok(DesktopAction::Hotkey {
                keys: a.keys,
                intent: a.intent,
            })
        }
        "scroll" => {
            #[derive(Deserialize)]
            struct A {
                x: i64,
                y: i64,
                direction: ScrollDirection,
                #[serde(default = "default_scroll_px")]
                magnitude_px: u32,
                #[serde(default)]
                intent: String,
            }
            let a: A = de(name, args)?;
            Ok(DesktopAction::Scroll {
                x: a.x,
                y: a.y,
                direction: a.direction,
                magnitude_px: a.magnitude_px,
                intent: a.intent,
            })
        }
        "wait" => {
            #[derive(Deserialize)]
            struct A {
                #[serde(default = "default_wait_secs")]
                seconds: u64,
                #[serde(default)]
                intent: String,
            }
            let a: A = de(name, args)?;
            Ok(DesktopAction::Wait {
                seconds: a.seconds.clamp(1, 30),
                intent: a.intent,
            })
        }
        "run_applescript" => {
            #[derive(Deserialize)]
            struct A {
                script: String,
                #[serde(default)]
                args: Vec<String>,
                #[serde(default)]
                intent: String,
            }
            let a: A = de(name, args)?;
            Ok(DesktopAction::RunAppleScript {
                script: a.script,
                args: a.args,
                intent: a.intent,
            })
        }
        other => Err(Error::InvalidArgs {
            tool: other.into(),
            message: "unknown desktop tool".into(),
        }),
    }
}

fn default_scroll_px() -> u32 {
    300
}

fn default_wait_secs() -> u64 {
    1
}
