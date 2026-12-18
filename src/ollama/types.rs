use std::collections::HashMap;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ModelCapabilities {
    pub tools: bool,
    pub vision: bool,
    pub thinking: bool,
    pub context_length: Option<u32>,
}

#[derive(Debug, Clone)]
pub struct InstalledModel {
    pub name: String,
    pub size_bytes: u64,
    pub parameter_size: Option<String>,
    pub quantization: Option<String>,
    pub capabilities: ModelCapabilities,
}

#[derive(Debug, Clone)]
pub struct ImageData {
    pub mime_type: &'static str,
    pub base64: String,
    pub source: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCall {
    pub name: String,
    #[serde(default)]
    pub arguments: Map<String, Value>,
}

#[derive(Debug, Clone)]
pub struct ToolResult {
    pub name: String,
    pub response: Map<String, Value>,
    pub image: Option<ImageData>,
}

#[derive(Debug, Clone)]
pub enum Message {
    User {
        text: String,
        images: Vec<ImageData>,
    },
    Assistant {
        text: String,
        tool_calls: Vec<ToolCall>,
    },
    ToolResults(Vec<ToolResult>),
}

#[derive(Debug, Clone)]
pub struct ChatTurn {
    pub text: String,
    pub tool_calls: Vec<ToolCall>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ToolSpec {
    pub name: &'static str,
    pub description: &'static str,
    pub parameters: Value,
}

// --- Raw Ollama REST payloads ---

#[derive(Debug, Deserialize)]
pub(crate) struct TagsResponse {
    #[serde(default)]
    pub models: Vec<TagModel>,
}

#[derive(Debug, Deserialize)]
pub(crate) struct TagModel {
    pub name: String,
    #[serde(default)]
    pub size: u64,
    #[serde(default)]
    pub details: Option<ModelDetails>,
}

#[derive(Debug, Deserialize)]
pub(crate) struct ModelDetails {
    pub parameter_size: Option<String>,
    pub quantization_level: Option<String>,
}

#[derive(Debug, Serialize)]
pub(crate) struct ShowRequest<'a> {
    pub model: &'a str,
}

#[derive(Debug, Deserialize)]
pub(crate) struct ShowResponse {
    #[serde(default)]
    pub capabilities: Vec<String>,
    #[serde(default)]
    pub model_info: HashMap<String, Value>,
}

impl ShowResponse {
    pub fn into_capabilities(self) -> ModelCapabilities {
        let has = |cap: &str| self.capabilities.iter().any(|c| c == cap);
        let arch_key = self
            .model_info
            .get("general.architecture")
            .and_then(Value::as_str)
            .map(|a| format!("{a}.context_length"));
        let context_length = arch_key
            .as_deref()
            .and_then(|k| self.model_info.get(k))
            .or_else(|| {
                self.model_info
                    .iter()
                    .find(|(k, _)| k.ends_with(".context_length") && !k.contains("vision"))
                    .map(|(_, v)| v)
            })
            .and_then(Value::as_u64)
            .and_then(|n| u32::try_from(n).ok());
        ModelCapabilities {
            tools: has("tools"),
            vision: has("vision"),
            thinking: has("thinking"),
            context_length,
        }
    }
}

#[derive(Debug, Serialize)]
pub(crate) struct WireChatRequest<'a> {
    pub model: &'a str,
    pub messages: Vec<WireMessage>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub tools: Vec<WireTool<'a>>,
    pub stream: bool,
    pub options: WireOptions,
}

#[derive(Debug, Serialize)]
pub(crate) struct WireOptions {
    pub num_ctx: u32,
}

#[derive(Debug, Serialize)]
pub(crate) struct WireTool<'a> {
    #[serde(rename = "type")]
    pub kind: &'static str,
    pub function: &'a ToolSpec,
}

#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct WireMessage {
    pub role: String,
    #[serde(default)]
    pub content: String,
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub images: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_name: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub tool_calls: Vec<WireToolCall>,
}

#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct WireToolCall {
    pub function: ToolCall,
}

#[derive(Debug, Deserialize)]
pub(crate) struct WireChatResponse {
    pub message: WireMessage,
}
