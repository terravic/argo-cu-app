use std::path::PathBuf;

use thiserror::Error;

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug, Error)]
pub enum Error {
    #[error("configuration error: {0}")]
    Config(String),

    #[error(
        "cannot reach Ollama at {url}: {source} (is Ollama running? start it with `ollama serve` or open the Ollama app)"
    )]
    OllamaUnreachable {
        url: String,
        #[source]
        source: reqwest::Error,
    },

    #[error("Ollama request failed ({status}): {body}")]
    OllamaHttp {
        status: reqwest::StatusCode,
        body: String,
    },

    #[error("Ollama transport error: {0}")]
    Http(#[source] reqwest::Error),

    #[error(
        "model '{model}' does not advertise tool calling via /api/show; run `argocu models` to list compatible models"
    )]
    ModelLacksTools { model: String },

    #[error("invalid tool arguments for '{tool}': {message}")]
    InvalidArgs { tool: String, message: String },

    #[error("policy error: {0}")]
    Policy(String),

    #[error("platform error: {0}")]
    Platform(String),

    #[error("image pipeline error: {0}")]
    Image(String),

    #[error("I/O error at '{path}': {source}")]
    IoPath {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("cancelled by user or kill-switch")]
    Cancelled,

    #[error("reached maximum turn limit ({0}) without a final response")]
    MaxTurns(usize),
}

impl Error {
    /// Coarse error category safe for structured logs without leaking raw payloads, paths, or SQL.
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Config(_) => "config",
            Self::OllamaUnreachable { .. } => "ollama_unreachable",
            Self::OllamaHttp { .. } => "ollama_http",
            Self::Http(_) => "http",
            Self::ModelLacksTools { .. } => "model_lacks_tools",
            Self::InvalidArgs { .. } => "invalid_args",
            Self::Policy(_) => "policy",
            Self::Platform(_) => "platform",
            Self::Image(_) => "image",
            Self::IoPath { .. } | Self::Io(_) => "io",
            Self::Json(_) => "json",
            Self::Cancelled => "cancelled",
            Self::MaxTurns(_) => "max_turns",
        }
    }
}
