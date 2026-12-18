use std::fs::{self, OpenOptions};
use std::io::{Read, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;

use grep_regex::RegexMatcher;
use grep_searcher::sinks::UTF8;
use grep_searcher::{BinaryDetection, SearcherBuilder};
use ignore::WalkBuilder;
use serde::Deserialize;
use serde_json::{Map, Value, json};
use tempfile::NamedTempFile;
use tokio_util::sync::CancellationToken;

use crate::error::{Error, Result};
use crate::ollama::ToolSpec;
use crate::security::policy::is_sensitive_filename;
use crate::tools::backup::snapshot_before_write;

const DEFAULT_MAX_DEPTH: usize = 4;
const MAX_LIST_ENTRIES: usize = 500;
const MAX_SEARCH_MATCHES: usize = 200;
const MAX_MATCH_LINE_BYTES: usize = 512;

pub fn tool_specs() -> Vec<ToolSpec> {
    vec![
        ToolSpec {
            name: "list_dir",
            description: "List files and directories under a path, respecting .gitignore.",
            parameters: json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "Directory path (defaults to current working directory)." },
                    "max_depth": { "type": "integer", "minimum": 1, "maximum": 12, "description": "Maximum traversal depth (default 4)." }
                }
            }),
        },
        ToolSpec {
            name: "search_files",
            description: "Search files with a regular expression (ripgrep engine), respecting .gitignore.",
            parameters: json!({
                "type": "object",
                "properties": {
                    "pattern": { "type": "string", "description": "Regular expression pattern." },
                    "path": { "type": "string", "description": "Root directory or file (defaults to current working directory)." },
                    "max_matches": { "type": "integer", "minimum": 1, "maximum": 200, "description": "Maximum matches to return (default 200)." }
                },
                "required": ["pattern"]
            }),
        },
        ToolSpec {
            name: "read_file",
            description: "Read a UTF-8 text file, optionally sliced by 1-indexed line range.",
            parameters: json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "File path to read." },
                    "offset_line": { "type": "integer", "minimum": 1, "description": "1-indexed starting line." },
                    "limit_lines": { "type": "integer", "minimum": 1, "description": "Maximum number of lines to return." }
                },
                "required": ["path"]
            }),
        },
        ToolSpec {
            name: "write_file",
            description: "Atomically write full UTF-8 content to a file, creating parent directories and backing up any existing file first.",
            parameters: json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "Destination file path." },
                    "content": { "type": "string", "description": "Complete file contents." }
                },
                "required": ["path", "content"]
            }),
        },
        ToolSpec {
            name: "edit_file",
            description: "Replace an exact, unique substring in an existing file, backing it up and writing atomically.",
            parameters: json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "File path to modify." },
                    "old_text": { "type": "string", "description": "Exact existing text to replace (must occur exactly once)." },
                    "new_text": { "type": "string", "description": "Replacement text." }
                },
                "required": ["path", "old_text", "new_text"]
            }),
        },
    ]
}

#[derive(Deserialize)]
pub struct ListDirArgs {
    #[serde(default)]
    pub path: Option<String>,
    #[serde(default)]
    pub max_depth: Option<usize>,
}

#[derive(Deserialize)]
pub struct SearchFilesArgs {
    pub pattern: String,
    #[serde(default)]
    pub path: Option<String>,
    #[serde(default)]
    pub max_matches: Option<usize>,
}

#[derive(Deserialize)]
pub struct ReadFileArgs {
    pub path: String,
    #[serde(default)]
    pub offset_line: Option<usize>,
    #[serde(default)]
    pub limit_lines: Option<usize>,
}

#[derive(Deserialize)]
pub struct WriteFileArgs {
    pub path: String,
    pub content: String,
}

#[derive(Deserialize)]
pub struct EditFileArgs {
    pub path: String,
    pub old_text: String,
    pub new_text: String,
}

pub fn list_dir(root: &Path, max_depth: Option<usize>) -> Result<Map<String, Value>> {
    let meta = fs::metadata(root).map_err(|source| Error::IoPath {
        path: root.to_path_buf(),
        source,
    })?;
    if !meta.is_dir() {
        return Err(Error::InvalidArgs {
            tool: "list_dir".into(),
            message: format!("'{}' is not a directory", root.display()),
        });
    }
    let depth = max_depth.unwrap_or(DEFAULT_MAX_DEPTH).clamp(1, 12);
    let mut entries = Vec::new();
    let mut truncated = false;

    for result in WalkBuilder::new(root)
        .follow_links(false)
        .max_depth(Some(depth))
        .build()
    {
        let entry = match result {
            Ok(e) => e,
            Err(_) => continue,
        };
        if entry.depth() == 0 {
            continue;
        }
        if is_sensitive_filename(entry.path(), true) {
            continue;
        }
        if entries.len() >= MAX_LIST_ENTRIES {
            truncated = true;
            break;
        }
        let rel = entry.path().strip_prefix(root).unwrap_or(entry.path());
        let is_dir = entry.file_type().is_some_and(|ft| ft.is_dir());
        let suffix = if is_dir { "/" } else { "" };
        entries.push(format!("{}{}", rel.display(), suffix));
    }
    entries.sort();

    Ok(obj(json!({
        "root": root.display().to_string(),
        "entries": entries,
        "truncated": truncated,
    })))
}

pub fn search_files(
    root: &Path,
    pattern: &str,
    max_matches: Option<usize>,
    max_file_bytes: usize,
    max_output_bytes: usize,
    cancel: &CancellationToken,
) -> Result<Map<String, Value>> {
    let meta = fs::metadata(root).map_err(|source| Error::IoPath {
        path: root.to_path_buf(),
        source,
    })?;
    if !meta.is_dir() && !meta.file_type().is_file() {
        return Err(Error::InvalidArgs {
            tool: "search_files".into(),
            message: format!("'{}' is not a directory or regular file", root.display()),
        });
    }
    let cap = max_matches
        .unwrap_or(MAX_SEARCH_MATCHES)
        .clamp(1, MAX_SEARCH_MATCHES);
    let matcher = RegexMatcher::new_line_matcher(pattern).map_err(|e| Error::InvalidArgs {
        tool: "search_files".into(),
        message: format!("invalid regex: {e}"),
    })?;

    let mut searcher = SearcherBuilder::new()
        .binary_detection(BinaryDetection::quit(b'\x00'))
        .build();
    let mut matches = Vec::new();
    let mut total_bytes = 0usize;
    let mut truncated = false;
    let mut budget_exhausted = false;

    for result in WalkBuilder::new(root)
        .follow_links(false)
        .max_filesize(Some(max_file_bytes as u64))
        .build()
    {
        if cancel.is_cancelled() {
            return Err(Error::Cancelled);
        }
        let entry = match result {
            Ok(e) => e,
            Err(_) => continue,
        };
        if !entry.file_type().is_some_and(|ft| ft.is_file()) {
            continue;
        }
        if entry.depth() > 0 && is_sensitive_filename(entry.path(), true) {
            continue;
        }
        let path = entry.path();
        let display_path = match path.strip_prefix(root) {
            Ok(rel) if !rel.as_os_str().is_empty() => rel.display().to_string(),
            _ => root
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| path.display().to_string()),
        };
        let _ = searcher.search_path(
            &matcher,
            path,
            UTF8(|lnum, line| {
                if matches.len() >= cap {
                    truncated = true;
                    budget_exhausted = true;
                    return Ok(false);
                }
                let trimmed = line.trim_end_matches(['\r', '\n']);
                let prefix = format!("{display_path}:{lnum}:");
                let remaining = max_output_bytes.saturating_sub(total_bytes);
                if remaining <= prefix.len() {
                    truncated = true;
                    budget_exhausted = true;
                    return Ok(false);
                }
                let avail = remaining - prefix.len();
                let line_limit = MAX_MATCH_LINE_BYTES.min(avail);
                let (formatted, line_clipped) = if trimmed.len() <= line_limit {
                    (format!("{prefix}{trimmed}"), false)
                } else {
                    let clip_budget = line_limit.saturating_sub(3);
                    let (snippet, _) = truncate_utf8(trimmed, clip_budget);
                    let suffix = if line_limit >= 3 { "..." } else { "" };
                    (format!("{prefix}{snippet}{suffix}"), true)
                };
                total_bytes += formatted.len();
                if line_clipped {
                    truncated = true;
                }
                matches.push(formatted);
                if matches.len() >= cap || total_bytes >= max_output_bytes {
                    budget_exhausted = true;
                }
                Ok(true)
            }),
        );
        if budget_exhausted {
            break;
        }
    }

    Ok(obj(json!({
        "matches": matches,
        "truncated": truncated,
    })))
}

pub fn read_file(
    path: &Path,
    offset_line: Option<usize>,
    limit_lines: Option<usize>,
    max_read_bytes: usize,
    max_output_bytes: usize,
) -> Result<Map<String, Value>> {
    let (buf, mut truncated) = read_regular_file_bounded(path, "read_file", max_read_bytes)?;
    let text = match String::from_utf8(buf) {
        Ok(s) => s,
        Err(err) if truncated && err.utf8_error().error_len().is_none() => {
            let valid = err.utf8_error().valid_up_to();
            let mut bytes = err.into_bytes();
            bytes.truncate(valid);
            String::from_utf8(bytes).map_err(|_| Error::InvalidArgs {
                tool: "read_file".into(),
                message: format!("'{}' is not valid UTF-8 text", path.display()),
            })?
        }
        Err(_) => {
            return Err(Error::InvalidArgs {
                tool: "read_file".into(),
                message: format!("'{}' is not valid UTF-8 text", path.display()),
            });
        }
    };

    let sliced = if offset_line.is_some() || limit_lines.is_some() {
        let start = offset_line.unwrap_or(1).saturating_sub(1);
        let iter = text.lines().skip(start);
        let lines: Vec<&str> = match limit_lines {
            Some(limit) => iter.take(limit).collect(),
            None => iter.collect(),
        };
        lines.join("\n")
    } else {
        text
    };
    let (head, out_truncated) = truncate_utf8(&sliced, max_output_bytes);
    truncated |= out_truncated;

    Ok(obj(json!({
        "path": path.display().to_string(),
        "content": head,
        "truncated": truncated,
    })))
}

pub fn write_file(
    path: &Path,
    content: &str,
    backup_dir: Option<&Path>,
    max_bytes: usize,
) -> Result<Map<String, Value>> {
    if content.len() > max_bytes {
        return Err(Error::InvalidArgs {
            tool: "write_file".into(),
            message: format!("content exceeds {max_bytes}-byte limit"),
        });
    }
    let backup = atomic_write_with_backup(path, content.as_bytes(), backup_dir, max_bytes)?;
    let mut resp = obj(json!({
        "path": path.display().to_string(),
        "bytes_written": content.len(),
        "backup": backup.map(|p| p.display().to_string()),
    }));
    if backup_dir.is_none() {
        resp.insert(
            "backup_skipped".into(),
            json!("sensitive path not archived"),
        );
    }
    Ok(resp)
}

pub fn edit_file(
    path: &Path,
    old_text: &str,
    new_text: &str,
    backup_dir: Option<&Path>,
    max_bytes: usize,
) -> Result<Map<String, Value>> {
    if old_text.is_empty() {
        return Err(Error::InvalidArgs {
            tool: "edit_file".into(),
            message: "old_text cannot be empty".into(),
        });
    }
    let (buf, truncated) = read_regular_file_bounded(path, "edit_file", max_bytes)?;
    if truncated {
        return Err(Error::InvalidArgs {
            tool: "edit_file".into(),
            message: format!("file exceeds {max_bytes}-byte limit"),
        });
    }
    let existing = String::from_utf8(buf).map_err(|_| Error::InvalidArgs {
        tool: "edit_file".into(),
        message: format!("'{}' is not valid UTF-8 text", path.display()),
    })?;
    let count = existing.matches(old_text).count();
    if count != 1 {
        return Err(Error::InvalidArgs {
            tool: "edit_file".into(),
            message: format!("expected old_text to match exactly once, found {count} matches"),
        });
    }
    let updated = existing.replacen(old_text, new_text, 1);
    if updated.len() > max_bytes {
        return Err(Error::InvalidArgs {
            tool: "edit_file".into(),
            message: format!("resulting file exceeds {max_bytes}-byte limit"),
        });
    }
    let backup = atomic_write_with_backup(path, updated.as_bytes(), backup_dir, max_bytes)?;
    let mut resp = obj(json!({
        "path": path.display().to_string(),
        "bytes_written": updated.len(),
        "backup": backup.map(|p| p.display().to_string()),
    }));
    if backup_dir.is_none() {
        resp.insert(
            "backup_skipped".into(),
            json!("sensitive path not archived"),
        );
    }
    Ok(resp)
}

/// Opens `path` with `O_NONBLOCK` so FIFOs/named pipes fail immediately instead of hanging a
/// `spawn_blocking` worker, verifies `file.metadata()` is a regular file, and reads at most
/// `max_bytes + 1` bytes.
fn read_regular_file_bounded(
    path: &Path,
    tool: &'static str,
    max_bytes: usize,
) -> Result<(Vec<u8>, bool)> {
    let file = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NONBLOCK)
        .open(path)
        .map_err(|source| Error::IoPath {
            path: path.to_path_buf(),
            source,
        })?;
    let meta = file.metadata().map_err(|source| Error::IoPath {
        path: path.to_path_buf(),
        source,
    })?;
    if !meta.file_type().is_file() {
        return Err(Error::InvalidArgs {
            tool: tool.into(),
            message: format!("refusing to read non-regular file '{}'", path.display()),
        });
    }
    let mut buf = Vec::new();
    file.take((max_bytes as u64).saturating_add(1))
        .read_to_end(&mut buf)
        .map_err(|source| Error::IoPath {
            path: path.to_path_buf(),
            source,
        })?;
    let truncated = buf.len() > max_bytes;
    if truncated {
        buf.truncate(max_bytes);
    }
    Ok((buf, truncated))
}

fn atomic_write_with_backup(
    path: &Path,
    bytes: &[u8],
    backup_dir: Option<&Path>,
    max_bytes: usize,
) -> Result<Option<std::path::PathBuf>> {
    let parent = path.parent().ok_or_else(|| Error::InvalidArgs {
        tool: "write_file".into(),
        message: format!("path '{}' has no parent directory", path.display()),
    })?;
    fs::create_dir_all(parent).map_err(|source| Error::IoPath {
        path: parent.to_path_buf(),
        source,
    })?;

    let existing_perms = fs::metadata(path).ok().map(|m| m.permissions());
    let backup = match backup_dir {
        Some(dir) => snapshot_before_write(dir, path, max_bytes)?,
        None => None,
    };
    let mut tmp = NamedTempFile::new_in(parent).map_err(|source| Error::IoPath {
        path: parent.to_path_buf(),
        source,
    })?;
    tmp.write_all(bytes).map_err(|source| Error::IoPath {
        path: path.to_path_buf(),
        source,
    })?;
    if let Some(perms) = existing_perms {
        tmp.as_file()
            .set_permissions(perms)
            .map_err(|source| Error::IoPath {
                path: path.to_path_buf(),
                source,
            })?;
    }
    tmp.as_file().sync_all().map_err(|source| Error::IoPath {
        path: path.to_path_buf(),
        source,
    })?;
    tmp.persist(path).map_err(|e| Error::IoPath {
        path: path.to_path_buf(),
        source: e.error,
    })?;
    Ok(backup)
}

pub(crate) fn truncate_utf8(s: &str, max_bytes: usize) -> (&str, bool) {
    if s.len() <= max_bytes {
        return (s, false);
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    (&s[..end], true)
}

pub(crate) fn obj(val: Value) -> Map<String, Value> {
    match val {
        Value::Object(map) => map,
        _ => Map::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;
    use tempfile::tempdir;

    #[test]
    fn write_edit_preserves_permissions_and_backup_roundtrip() {
        let tmp = tempdir().unwrap();
        let backups = tmp.path().join("backups");
        let file = tmp.path().join("sub/run.sh");

        write_file(&file, "#!/bin/sh\necho beta\n", Some(&backups), 1024).unwrap();
        fs::set_permissions(&file, fs::Permissions::from_mode(0o755)).unwrap();

        let res = edit_file(&file, "beta", "BETA", Some(&backups), 1024).unwrap();
        assert_eq!(fs::read_to_string(&file).unwrap(), "#!/bin/sh\necho BETA\n");
        assert!(res["backup"].as_str().is_some());
        assert_eq!(
            fs::metadata(&file).unwrap().permissions().mode() & 0o777,
            0o755
        );

        // Ambiguous ("h" appears in both "sh" and "echo") and missing matches fail closed.
        assert!(edit_file(&file, "h", "x", Some(&backups), 1024).is_err());
        assert!(edit_file(&file, "missing", "x", Some(&backups), 1024).is_err());

        let skipped = write_file(&file, "secret", None, 1024).unwrap();
        assert!(skipped["backup"].is_null());
        assert_eq!(skipped["backup_skipped"], "sensitive path not archived");
    }

    #[test]
    fn read_respects_line_slice_and_multibyte_utf8_cap() {
        let tmp = tempdir().unwrap();
        let file = tmp.path().join("lines.txt");
        fs::write(&file, "one\ntwo\nthree\nfour\n").unwrap();

        let sliced = read_file(&file, Some(2), Some(2), 1024, 1024).unwrap();
        assert_eq!(sliced["content"], "two\nthree");
        assert_eq!(sliced["truncated"], false);

        // Slicing a line beyond `max_output_bytes` succeeds as long as the slice itself fits,
        // while unsliced reads cap returned content at `max_output_bytes`.
        let padded = tmp.path().join("padded.txt");
        fs::write(&padded, format!("{}\ntail-line\n", "x".repeat(200))).unwrap();
        let tail = read_file(&padded, Some(2), Some(1), 1024, 32).unwrap();
        assert_eq!(tail["content"], "tail-line");
        assert_eq!(tail["truncated"], false);
        let full_capped = read_file(&padded, None, None, 1024, 32).unwrap();
        assert_eq!(full_capped["content"].as_str().unwrap().len(), 32);
        assert_eq!(full_capped["truncated"], true);

        // "hi🦀!" is 2 + 4 + 1 = 7 bytes; capping at 4 splits the 4-byte emoji.
        let utf8 = tmp.path().join("emoji.txt");
        fs::write(&utf8, "hi🦀!").unwrap();
        let capped = read_file(&utf8, None, None, 4, 1024).unwrap();
        assert_eq!(capped["content"], "hi");
        assert_eq!(capped["truncated"], true);

        // Truly invalid UTF-8 still fails.
        let bad = tmp.path().join("bad.bin");
        fs::write(&bad, [0xFF, 0xFE, 0xFD]).unwrap();
        assert!(read_file(&bad, None, None, 100, 100).is_err());
    }

    #[test]
    fn search_single_file_keeps_name_and_caps_bytes() {
        let tmp = tempdir().unwrap();
        let file = tmp.path().join("single.txt");
        let long = format!("needle {}", "a".repeat(2000));
        fs::write(&file, format!("{long}\nneedle two\n")).unwrap();
        let cancel = CancellationToken::new();

        let res = search_files(&file, "needle", Some(10), 1024 * 1024, 120, &cancel).unwrap();
        let matches = res["matches"].as_array().unwrap();
        assert_eq!(matches.len(), 1);
        assert!(
            matches[0]
                .as_str()
                .unwrap()
                .starts_with("single.txt:1:needle ")
        );
        assert_eq!(res["truncated"], true);
    }

    #[test]
    fn validates_roots_skips_binary_and_rejects_fifos() {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt;

        let tmp = tempdir().unwrap();
        let missing = tmp.path().join("does-not-exist");
        let cancel = CancellationToken::new();
        assert!(matches!(
            list_dir(&missing, None),
            Err(Error::IoPath { .. })
        ));
        assert!(matches!(
            search_files(&missing, "x", None, 1024, 1024, &cancel),
            Err(Error::IoPath { .. })
        ));

        let file = tmp.path().join("plain.txt");
        fs::write(&file, "needle in text\n").unwrap();
        assert!(matches!(
            list_dir(&file, None),
            Err(Error::InvalidArgs { .. })
        ));

        let bin = tmp.path().join("blob.bin");
        fs::write(&bin, b"\x00\x01needle in binary\x00").unwrap();
        let big = tmp.path().join("big.txt");
        fs::write(&big, format!("needle {}\n", "x".repeat(2048))).unwrap();
        let res = search_files(tmp.path(), "needle", None, 512, 4096, &cancel).unwrap();
        let matches = res["matches"].as_array().unwrap();
        assert_eq!(matches.len(), 1);
        assert!(matches[0].as_str().unwrap().starts_with("plain.txt:1:"));

        let cancelled = CancellationToken::new();
        cancelled.cancel();
        assert!(matches!(
            search_files(tmp.path(), "needle", None, 512, 4096, &cancelled),
            Err(Error::Cancelled)
        ));

        // FIFO must fail immediately without blocking.
        let fifo = tmp.path().join("pipe");
        let c_path = CString::new(fifo.as_os_str().as_bytes()).unwrap();
        // SAFETY: `c_path` is a valid NUL-terminated path inside `tmp`.
        assert_eq!(unsafe { libc::mkfifo(c_path.as_ptr(), 0o600) }, 0);
        assert!(matches!(
            read_file(&fifo, None, None, 1024, 1024),
            Err(Error::InvalidArgs { .. })
        ));
        assert!(matches!(
            edit_file(&fifo, "a", "b", None, 1024),
            Err(Error::InvalidArgs { .. })
        ));
        assert!(matches!(
            edit_file(&big, "needle", "x", None, 512),
            Err(Error::InvalidArgs { .. })
        ));
    }

    #[test]
    fn skips_sensitive_filenames_during_directory_walks() {
        let tmp = tempdir().unwrap();
        let cancel = CancellationToken::new();
        fs::write(tmp.path().join("ok.txt"), "TOKEN=visible\n").unwrap();
        fs::write(tmp.path().join("credentials.json"), "TOKEN=secret1\n").unwrap();
        fs::write(tmp.path().join("server.key"), "TOKEN=secret2\n").unwrap();

        let listed = list_dir(tmp.path(), None).unwrap();
        let entries: Vec<&str> = listed["entries"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
        assert_eq!(entries, vec!["ok.txt"]);

        let searched = search_files(tmp.path(), "TOKEN=", None, 4096, 4096, &cancel).unwrap();
        let matches = searched["matches"].as_array().unwrap();
        assert_eq!(matches.len(), 1);
        assert!(matches[0].as_str().unwrap().starts_with("ok.txt:1:"));

        // Explicit single-file search (already gated by policy at Tier 2) still works.
        let explicit = search_files(
            &tmp.path().join("credentials.json"),
            "TOKEN=",
            None,
            4096,
            4096,
            &cancel,
        )
        .unwrap();
        assert_eq!(explicit["matches"].as_array().unwrap().len(), 1);
    }
}
