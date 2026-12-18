use std::fmt;
use std::net::IpAddr;
use std::path::PathBuf;
use std::time::Duration;

use url::Url;

use crate::error::{Error, Result};
use crate::security::policy::canonicalize_for_policy;

pub const DEFAULT_OLLAMA_URL: &str = "http://127.0.0.1:11434";
pub const DEFAULT_NUM_CTX: u32 = 32_768;
pub const DEFAULT_MAX_IMAGES: usize = 2;
pub const DEFAULT_MAX_IMAGE_EDGE: u32 = 1280;
pub const DEFAULT_JPEG_QUALITY: u8 = 80;
pub const DEFAULT_MAX_TURNS: usize = 30;
pub const DEFAULT_SHELL_TIMEOUT_SECS: u64 = 30;
pub const DEFAULT_MAX_FILE_BYTES: usize = 1_048_576;
pub const DEFAULT_MAX_OUTPUT_BYTES: usize = 65_536;

#[derive(Clone)]
pub struct Config {
    pub ollama_url: Url,
    pub model: Option<String>,
    pub num_ctx: u32,
    pub max_images_in_context: usize,
    pub max_image_edge: u32,
    pub jpeg_quality: u8,
    pub desktop: bool,
    pub cwd: PathBuf,
    pub workspaces: Vec<PathBuf>,
    pub backup_dir: PathBuf,
    pub max_turns: usize,
    pub shell_timeout: Duration,
    pub max_file_bytes: usize,
    pub max_output_bytes: usize,
}

impl fmt::Debug for Config {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Config")
            .field("ollama_url", &redact_url(&self.ollama_url))
            .field("model", &self.model)
            .field("num_ctx", &self.num_ctx)
            .field("max_images_in_context", &self.max_images_in_context)
            .field("max_image_edge", &self.max_image_edge)
            .field("jpeg_quality", &self.jpeg_quality)
            .field("desktop", &self.desktop)
            .field("cwd", &self.cwd)
            .field("workspaces", &self.workspaces)
            .field("backup_dir", &self.backup_dir)
            .field("max_turns", &self.max_turns)
            .field("shell_timeout", &self.shell_timeout)
            .field("max_file_bytes", &self.max_file_bytes)
            .field("max_output_bytes", &self.max_output_bytes)
            .finish()
    }
}

#[derive(Debug, Clone)]
pub struct RawConfig {
    pub ollama_url: String,
    pub allow_remote_ollama: bool,
    pub model: Option<String>,
    pub num_ctx: u32,
    pub max_images_in_context: usize,
    pub max_image_edge: u32,
    pub jpeg_quality: u8,
    pub no_desktop: bool,
    pub workspaces: Vec<PathBuf>,
    pub backup_dir: Option<PathBuf>,
    pub max_turns: usize,
    pub shell_timeout_secs: u64,
}

impl Config {
    /// Parses and validates all external configuration once at ingress.
    pub fn from_raw(raw: RawConfig) -> Result<Self> {
        let ollama_url = parse_ollama_url(&raw.ollama_url, raw.allow_remote_ollama)?;
        if raw.num_ctx < 1024 {
            return Err(Error::Config("num_ctx must be at least 1024".into()));
        }
        if raw.max_image_edge < 64 {
            return Err(Error::Config("max_image_edge must be at least 64".into()));
        }
        if raw.jpeg_quality == 0 || raw.jpeg_quality > 100 {
            return Err(Error::Config("jpeg_quality must be in 1..=100".into()));
        }
        if raw.max_turns == 0 {
            return Err(Error::Config("max_turns must be at least 1".into()));
        }
        if raw.shell_timeout_secs == 0 {
            return Err(Error::Config(
                "shell_timeout_secs must be at least 1".into(),
            ));
        }

        let cwd = std::env::current_dir()?;
        let cwd = std::fs::canonicalize(&cwd).unwrap_or(cwd);

        let workspaces = if raw.workspaces.is_empty() {
            vec![cwd.clone()]
        } else {
            raw.workspaces
                .iter()
                .map(|p| canonicalize_for_policy(p, &cwd))
                .collect::<Result<Vec<_>>>()?
        };

        let backup_dir = match raw.backup_dir {
            Some(dir) => canonicalize_for_policy(&dir, &cwd)?,
            None => {
                let home = dirs::home_dir()
                    .ok_or_else(|| Error::Config("cannot determine home directory".into()))?;
                home.join(".argocu").join("backups")
            }
        };

        let model = raw
            .model
            .map(|m| m.trim().to_string())
            .filter(|m| !m.is_empty());

        Ok(Self {
            ollama_url,
            model,
            num_ctx: raw.num_ctx,
            max_images_in_context: raw.max_images_in_context,
            max_image_edge: raw.max_image_edge,
            jpeg_quality: raw.jpeg_quality,
            desktop: cfg!(target_os = "macos") && !raw.no_desktop,
            cwd,
            workspaces,
            backup_dir,
            max_turns: raw.max_turns,
            shell_timeout: Duration::from_secs(raw.shell_timeout_secs),
            max_file_bytes: DEFAULT_MAX_FILE_BYTES,
            max_output_bytes: DEFAULT_MAX_OUTPUT_BYTES,
        })
    }
}

/// Normalizes an Ollama base URL (accepting `host:port` like `OLLAMA_HOST`), strips unused query
/// and fragment parts, and enforces loopback unless `allow_remote` is explicitly enabled.
pub fn parse_ollama_url(raw: &str, allow_remote: bool) -> Result<Url> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(Error::Config("ollama_url cannot be empty".into()));
    }
    let with_scheme = if trimmed.contains("://") {
        trimmed.to_string()
    } else {
        format!("http://{trimmed}")
    };
    let mut url =
        Url::parse(&with_scheme).map_err(|e| Error::Config(format!("invalid ollama_url: {e}")))?;
    url.set_query(None);
    url.set_fragment(None);

    match url.scheme() {
        "http" | "https" => {}
        other => {
            return Err(Error::Config(format!(
                "unsupported ollama_url scheme '{other}'; expected http or https"
            )));
        }
    }

    let host = url
        .host_str()
        .ok_or_else(|| Error::Config("ollama_url is missing a host".into()))?;
    if !is_loopback_host(host) {
        if !allow_remote {
            return Err(Error::Config(format!(
                "refusing non-loopback Ollama host '{host}'; pass --allow-remote-ollama to override"
            )));
        }
        if url.scheme() != "https" {
            return Err(Error::Config(
                "remote Ollama hosts require https:// to protect prompts, files, and screenshots in transit"
                    .into(),
            ));
        }
    }
    if url.scheme() == "http" && (!url.username().is_empty() || url.password().is_some()) {
        return Err(Error::Config(
            "refusing URL-embedded credentials over plaintext http://".into(),
        ));
    }

    if !url.path().ends_with('/') {
        let mut path = url.path().to_string();
        path.push('/');
        url.set_path(&path);
    }
    Ok(url)
}

/// Formats a URL for diagnostics/errors without userinfo, query parameters, or fragments.
pub fn redact_url(url: &Url) -> String {
    let scheme = url.scheme();
    let auth = if !url.username().is_empty() || url.password().is_some() {
        "***@"
    } else {
        ""
    };
    let host = url.host_str().unwrap_or("");
    let port = match url.port() {
        Some(p) => format!(":{p}"),
        None => String::new(),
    };
    format!("{scheme}://{auth}{host}{port}{}", url.path())
}

/// Returns `true` when `url`'s host is syntactically loopback (`localhost`, `127.0.0.0/8`, `::1`).
pub fn is_loopback_url(url: &Url) -> bool {
    url.host_str().is_some_and(is_loopback_host)
}

fn is_loopback_host(host: &str) -> bool {
    if host.eq_ignore_ascii_case("localhost") {
        return true;
    }
    let unbracketed = host.trim_start_matches('[').trim_end_matches(']');
    unbracketed
        .parse::<IpAddr>()
        .is_ok_and(|ip| ip.is_loopback())
}
