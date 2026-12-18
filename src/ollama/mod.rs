pub mod client;
pub mod types;

pub use client::OllamaClient;
pub use types::{
    ImageData, InstalledModel, Message, ModelCapabilities, ToolCall, ToolResult, ToolSpec,
};
