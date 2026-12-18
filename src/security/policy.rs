use std::collections::HashSet;
use std::fmt;
use std::io::Read as _;
use std::path::{Component, Path, PathBuf};

use crate::error::Error;
use crate::error::Result;

const HOME_SENSITIVE: &[&str] = &[
    ".ssh",
    "Library",
    ".aws",
    ".config/gcloud",
    ".config/gh",
    ".gnupg",
    ".argocu",
    ".kube",
    ".docker",
    ".git-credentials",
    ".npmrc",
    ".pypirc",
    ".zshrc",
    ".bashrc",
    ".profile",
    ".bash_profile",
    ".zprofile",
    ".zsh_history",
    ".bash_history",
    ".python_history",
    ".netrc",
    ".env",
];

const SYSTEM_SENSITIVE: &[&str] = &["/etc", "/System", "/private/etc", "/private/var/db"];

/// Apps that hold credentials, communications, or elevated shell/system control and therefore
/// must never receive session-wide GUI approval.
const SENSITIVE_APPS: &[&str] = &[
    "mail",
    "messages",
    "terminal",
    "iterm",
    "iterm2",
    "warp",
    "alacritty",
    "kitty",
    "ghostty",
    "wezterm",
    "slack",
    "signal",
    "securityagent",
    "coreservicesuiagent",
    "authbrokeragent",
    "loginwindow",
    "system settings",
    "system preferences",
    "keychain access",
    "passwords",
    "1password",
    "bitwarden",
    "keepassxc",
    "dashlane",
];

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum SessionScope {
    WriteWorkspace(PathBuf),
    ControlApp(String),
}

impl fmt::Display for SessionScope {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::WriteWorkspace(path) => write!(f, "writes inside {}", path.display()),
            Self::ControlApp(app) => write!(f, "GUI input to app '{app}'"),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Tier {
    Auto,
    Session(SessionScope),
    Confirm,
}

impl Tier {
    pub fn label(&self) -> &'static str {
        match self {
            Self::Auto => "Tier 0",
            Self::Session(_) => "Tier 1",
            Self::Confirm => "Tier 2",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PolicyDecision {
    pub tier: Tier,
    pub reason: String,
    /// Offered as an explicit `[s]ession` shortcut on Tier 2 GUI prompts for non-sensitive apps.
    pub optional_session_scope: Option<SessionScope>,
}

impl PolicyDecision {
    fn auto(reason: impl Into<String>) -> Self {
        Self {
            tier: Tier::Auto,
            reason: reason.into(),
            optional_session_scope: None,
        }
    }

    fn session(scope: SessionScope, reason: impl Into<String>) -> Self {
        Self {
            tier: Tier::Session(scope),
            reason: reason.into(),
            optional_session_scope: None,
        }
    }

    pub fn confirm(
        reason: impl Into<String>,
        optional_session_scope: Option<SessionScope>,
    ) -> Self {
        Self {
            tier: Tier::Confirm,
            reason: reason.into(),
            optional_session_scope,
        }
    }

    pub fn offered_session_scope(&self) -> Option<&SessionScope> {
        match &self.tier {
            Tier::Session(scope) => Some(scope),
            Tier::Confirm => self.optional_session_scope.as_ref(),
            Tier::Auto => None,
        }
    }
}

const SENSITIVE_FILE_PATTERNS: &[&str] = &[
    ".env",
    ".env.*",
    ".git-credentials",
    ".npmrc",
    ".pypirc",
    ".netrc",
    ".pgpass",
    "*.pem",
    "*.key",
    "*.p12",
    "*.pfx",
    "id_rsa",
    "id_rsa.*",
    "id_ed25519",
    "id_ed25519.*",
    "credentials.json",
];

#[derive(Debug, Clone)]
pub struct Policy {
    workspaces: Vec<PathBuf>,
    sensitive: Vec<PathBuf>,
    approved_sessions: HashSet<SessionScope>,
    case_insensitive: bool,
    remote_egress: bool,
}

impl Policy {
    pub fn new(workspaces: Vec<PathBuf>, home_dir: Option<&Path>) -> Self {
        let root = Path::new("/");
        let mut sensitive = Vec::new();
        for sys in SYSTEM_SENSITIVE {
            push_canonical(&mut sensitive, Path::new(sys), root);
        }
        if let Some(home) = home_dir {
            let canon_home = std::fs::canonicalize(home).unwrap_or_else(|_| home.to_path_buf());
            for rel in HOME_SENSITIVE {
                push_canonical(&mut sensitive, &canon_home.join(rel), &canon_home);
            }
        }
        Self {
            workspaces,
            sensitive,
            approved_sessions: HashSet::new(),
            case_insensitive: cfg!(target_os = "macos"),
            remote_egress: false,
        }
    }

    /// Overrides path comparison case sensitivity (defaults to `true` on macOS APFS, `false`
    /// elsewhere). Also used by tests on Linux to exercise macOS APFS behavior.
    pub fn with_case_insensitive(mut self, case_insensitive: bool) -> Self {
        self.case_insensitive = case_insensitive;
        self
    }

    /// Registers an additional path prefix as sensitive (e.g., a custom `--backup-dir`).
    pub fn with_sensitive_path(mut self, path: &Path) -> Self {
        push_canonical(&mut self.sensitive, path, Path::new("/"));
        self
    }

    /// Escalates otherwise auto-approved data reads, command outputs, and screen/window captures to
    /// `Tier::Confirm` when sending requests to a non-loopback Ollama host.
    pub fn with_remote_egress(mut self, remote_egress: bool) -> Self {
        self.remote_egress = remote_egress;
        self
    }

    pub fn is_sensitive(&self, canonical: &Path) -> bool {
        self.sensitive
            .iter()
            .any(|prefix| path_starts_with(canonical, prefix, self.case_insensitive))
            || is_sensitive_filename(canonical, self.case_insensitive)
            || self.is_git_metadata(canonical)
    }

    /// Returns `true` when `canonical` is inside a sensitive path OR is an ancestor of one (e.g.,
    /// `~`, `~/.config`, `/private`, `/`) so recursive reads/listings cannot bypass the denylist.
    pub fn overlaps_sensitive(&self, canonical: &Path) -> bool {
        self.is_sensitive(canonical)
            || self
                .sensitive
                .iter()
                .any(|prefix| path_starts_with(prefix, canonical, self.case_insensitive))
    }

    pub fn is_git_metadata(&self, canonical: &Path) -> bool {
        canonical.components().any(|c| match c {
            Component::Normal(part) => {
                if self.case_insensitive {
                    part.to_string_lossy().eq_ignore_ascii_case(".git")
                } else {
                    part == ".git"
                }
            }
            _ => false,
        })
    }

    pub fn containing_workspace(&self, canonical: &Path) -> Option<PathBuf> {
        self.workspaces
            .iter()
            .find(|ws| path_starts_with(canonical, ws, self.case_insensitive))
            .cloned()
    }

    pub fn classify_read(&self, canonical: &Path) -> PolicyDecision {
        if self.is_sensitive(canonical) {
            return PolicyDecision::confirm(
                format!("read targets sensitive path '{}'", canonical.display()),
                None,
            );
        }
        if self.containing_workspace(canonical).is_none() {
            return PolicyDecision::confirm(
                format!(
                    "read targets path outside workspace '{}'",
                    canonical.display()
                ),
                None,
            );
        }
        if self.remote_egress {
            return PolicyDecision::confirm(
                "remote Ollama is enabled; reading file may send its contents off-machine",
                None,
            );
        }
        PolicyDecision::auto("read-only access to non-sensitive workspace path")
    }

    pub fn classify_read_recursive(&self, canonical: &Path) -> PolicyDecision {
        if self.overlaps_sensitive(canonical) {
            return PolicyDecision::confirm(
                format!(
                    "recursive read/list on '{}' targets or contains a sensitive path",
                    canonical.display()
                ),
                None,
            );
        }
        if self.containing_workspace(canonical).is_none() {
            return PolicyDecision::confirm(
                format!(
                    "recursive read/list on '{}' targets path outside workspace",
                    canonical.display()
                ),
                None,
            );
        }
        if self.remote_egress {
            return PolicyDecision::confirm(
                "remote Ollama is enabled; recursive read/list may send contents off-machine",
                None,
            );
        }
        PolicyDecision::auto("recursive read/list on non-sensitive workspace directory")
    }

    pub fn classify_data_query(&self, canonical_files: &[PathBuf]) -> PolicyDecision {
        for path in canonical_files {
            if self.is_sensitive(path) {
                return PolicyDecision::confirm(
                    format!("query reads sensitive path '{}'", path.display()),
                    None,
                );
            }
        }
        for path in canonical_files {
            if self.containing_workspace(path).is_none() {
                return PolicyDecision::confirm(
                    format!("query reads path outside workspace '{}'", path.display()),
                    None,
                );
            }
        }
        if self.remote_egress {
            return PolicyDecision::confirm(
                "remote Ollama is enabled; query results may be sent off-machine",
                None,
            );
        }
        PolicyDecision::auto("read-only DuckDB query over workspace files")
    }

    pub fn classify_write(&self, canonical: &Path) -> PolicyDecision {
        if self.is_git_metadata(canonical) {
            return PolicyDecision::confirm(
                format!(
                    "write targets git repository metadata '{}'",
                    canonical.display()
                ),
                None,
            );
        }
        if self.is_sensitive(canonical) {
            return PolicyDecision::confirm(
                format!("write targets sensitive path '{}'", canonical.display()),
                None,
            );
        }
        if let Some(ws) = self.containing_workspace(canonical) {
            return PolicyDecision::session(
                SessionScope::WriteWorkspace(ws),
                "write inside designated workspace (pre-mutation backup enabled)",
            );
        }
        PolicyDecision::confirm(
            format!(
                "write targets path outside workspace '{}'",
                canonical.display()
            ),
            None,
        )
    }

    pub fn classify_command(&self, program: &str, args: &[String], cwd: &Path) -> PolicyDecision {
        if self.is_sensitive(cwd) {
            return PolicyDecision::confirm(
                format!("working directory '{}' is sensitive", cwd.display()),
                None,
            );
        }
        if !is_allowlisted_readonly(program, args) {
            return PolicyDecision::confirm(
                format!("arbitrary command execution '{program}' requires explicit approval"),
                None,
            );
        }

        if program == "git" {
            // Repository-local `.git/config` and `.gitattributes` (e.g. clean filters) can trigger
            // code execution on `status`/`diff`, so only auto-approve git inside trusted workspaces
            // that contain their own `.git` entry and do not overlap sensitive trees (and `.git`
            // writes require Tier 2).
            let Some(ws) = self.containing_workspace(cwd) else {
                return PolicyDecision::confirm(
                    format!(
                        "git in '{}' is outside designated workspaces (untrusted repo config)",
                        cwd.display()
                    ),
                    None,
                );
            };
            if self.overlaps_sensitive(cwd) {
                return PolicyDecision::confirm(
                    format!(
                        "git working directory '{}' contains sensitive paths",
                        cwd.display()
                    ),
                    None,
                );
            }
            if !has_git_dir_within(cwd, &ws, self.case_insensitive) {
                return PolicyDecision::confirm(
                    format!(
                        "git in '{}' has no .git repository inside workspace '{}'",
                        cwd.display(),
                        ws.display()
                    ),
                    None,
                );
            }
            return self.classify_git_args(args, cwd);
        }

        let args_are_paths = matches!(program, "ls" | "wc" | "head" | "tail");
        let is_ls = program == "ls";
        let mut saw_path_arg = false;
        let mut skip_next = false;

        for arg in args {
            if skip_next {
                skip_next = false;
                continue;
            }
            if !saw_path_arg && arg == "-n" && matches!(program, "head" | "tail") {
                skip_next = true;
                continue;
            }
            if !saw_path_arg && arg.starts_with('-') {
                continue;
            }
            if args_are_paths || looks_like_path(arg) {
                saw_path_arg = true;
                match canonicalize_for_policy_literal(Path::new(arg), cwd) {
                    Ok(canon) if self.is_sensitive(&canon) => {
                        return PolicyDecision::confirm(
                            format!(
                                "command argument '{}' resolves to sensitive path '{}'",
                                arg,
                                canon.display()
                            ),
                            None,
                        );
                    }
                    Ok(canon) if is_ls && self.overlaps_sensitive(&canon) => {
                        return PolicyDecision::confirm(
                            format!(
                                "ls argument '{}' contains sensitive paths ('{}')",
                                arg,
                                canon.display()
                            ),
                            None,
                        );
                    }
                    Ok(canon) if self.containing_workspace(&canon).is_none() => {
                        return PolicyDecision::confirm(
                            format!(
                                "command argument '{}' targets path outside workspace ('{}')",
                                arg,
                                canon.display()
                            ),
                            None,
                        );
                    }
                    Err(_) => {
                        return PolicyDecision::confirm(
                            format!("cannot safely resolve command argument '{arg}'"),
                            None,
                        );
                    }
                    Ok(_) => {}
                }
            }
        }

        if is_ls && !saw_path_arg && self.overlaps_sensitive(cwd) {
            return PolicyDecision::confirm(
                format!("ls in '{}' contains sensitive paths", cwd.display()),
                None,
            );
        }
        if is_ls && !saw_path_arg && self.containing_workspace(cwd).is_none() {
            return PolicyDecision::confirm(
                format!("ls in '{}' is outside designated workspaces", cwd.display()),
                None,
            );
        }

        if self.remote_egress {
            return PolicyDecision::confirm(
                format!("remote Ollama is enabled; output of '{program}' may be sent off-machine"),
                None,
            );
        }
        PolicyDecision::auto(format!("allowlisted read-only command '{program}'"))
    }

    fn classify_git_args(&self, args: &[String], cwd: &Path) -> PolicyDecision {
        let mut skip_next = false;
        let mut after_double_dash = false;
        // Skip index 0 (the validated subcommand).
        for arg in args.iter().skip(1) {
            if skip_next {
                skip_next = false;
                continue;
            }
            if !after_double_dash {
                if arg == "--" {
                    after_double_dash = true;
                    continue;
                }
                if arg == "-n" && args.first().map(String::as_str) == Some("log") {
                    skip_next = true;
                    continue;
                }
                if arg.starts_with('-') {
                    continue;
                }
            }
            // Reject git pathspec magic (e.g. `:(literal).zshrc`) and `rev:path` syntax.
            if arg.contains(':') {
                return PolicyDecision::confirm(
                    format!("git argument '{arg}' uses ':' pathspec/revision syntax"),
                    None,
                );
            }
            // Reject wildcard pathspecs (e.g. `.en?`, `[.]env`) that bypass literal path checks.
            if arg.contains(['*', '?', '[']) {
                return PolicyDecision::confirm(
                    format!("git argument '{arg}' contains wildcard pathspec metacharacters"),
                    None,
                );
            }
            match canonicalize_for_policy_literal(Path::new(arg), cwd) {
                Ok(canon) if self.overlaps_sensitive(&canon) => {
                    return PolicyDecision::confirm(
                        format!(
                            "git argument '{}' resolves to sensitive path '{}'",
                            arg,
                            canon.display()
                        ),
                        None,
                    );
                }
                Ok(canon) if self.containing_workspace(&canon).is_none() => {
                    return PolicyDecision::confirm(
                        format!(
                            "git argument '{}' targets path outside workspace ('{}')",
                            arg,
                            canon.display()
                        ),
                        None,
                    );
                }
                Err(_) if after_double_dash || looks_like_path(arg) => {
                    return PolicyDecision::confirm(
                        format!("cannot safely resolve git path argument '{arg}'"),
                        None,
                    );
                }
                _ => {}
            }
        }
        if self.remote_egress {
            return PolicyDecision::confirm(
                "remote Ollama is enabled; git output may be sent off-machine",
                None,
            );
        }
        PolicyDecision::auto("allowlisted read-only git command inside workspace")
    }

    pub fn classify_desktop(
        &self,
        tool: &str,
        target_app: Option<&str>,
        hotkey_keys: Option<&[String]>,
    ) -> PolicyDecision {
        match tool {
            "take_screenshot" => {
                if let Some(app) = target_app
                    && is_sensitive_app(app)
                {
                    return PolicyDecision::confirm(
                        format!("screenshot targets sensitive app '{app}'"),
                        None,
                    );
                }
                if self.remote_egress {
                    return PolicyDecision::confirm(
                        "remote Ollama is enabled; screenshot will be sent off-machine",
                        None,
                    );
                }
                PolicyDecision::auto(
                    "read-only screenshot (sensitive windows excluded on display capture)",
                )
            }
            "list_windows" if self.remote_egress => PolicyDecision::confirm(
                "remote Ollama is enabled; window list will be sent off-machine",
                None,
            ),
            "list_windows" => PolicyDecision::auto("read-only desktop action"),
            "wait" if self.remote_egress => PolicyDecision::confirm(
                "remote Ollama is enabled; wait may capture a follow-up screenshot and send it off-machine",
                None,
            ),
            "wait" => PolicyDecision::auto("non-mutating desktop action"),
            "move" | "scroll"
                if target_app.is_none_or(|a| a.trim().is_empty() || is_sensitive_app(a)) =>
            {
                PolicyDecision::confirm(
                    "pointer move/scroll over sensitive or unknown window",
                    None,
                )
            }
            "move" | "scroll" if self.remote_egress => PolicyDecision::confirm(
                "remote Ollama is enabled; pointer move/scroll may send a follow-up screenshot off-machine",
                None,
            ),
            "move" | "scroll" => {
                PolicyDecision::auto("pointer move/scroll over non-sensitive window")
            }
            "run_applescript" => PolicyDecision::confirm(
                "AppleScript can control arbitrary apps and system state",
                None,
            ),
            "open_app" => {
                let app_label = target_app.unwrap_or("unknown");
                PolicyDecision::confirm(format!("launching application '{app_label}'"), None)
            }
            "hotkey" if hotkey_keys.is_some_and(is_global_or_focus_hotkey) => {
                PolicyDecision::confirm(
                    "global/focus-switching hotkey requires per-action approval",
                    None,
                )
            }
            "key_down" if hotkey_keys.is_some_and(has_focus_modifier_key) => {
                PolicyDecision::confirm(
                    "holding a modifier key (cmd/ctrl/alt) requires per-action approval",
                    None,
                )
            }
            _ => {
                // Ollama has no built-in safety or prompt-injection scanner; default all mutating
                // GUI input to Tier 2, offering a session scope only for known non-sensitive apps.
                let optional_scope = target_app
                    .map(str::trim)
                    .filter(|app| !app.is_empty() && !is_sensitive_app(app))
                    .map(|app| SessionScope::ControlApp(app.to_string()));
                let reason = match target_app {
                    Some(app) if is_sensitive_app(app) => format!(
                        "mutating GUI input to sensitive app '{app}' (per-action approval required)"
                    ),
                    Some(app) => format!(
                        "mutating GUI input to '{app}' (no built-in model safety scanner)"
                    ),
                    None => {
                        "mutating GUI input to unidentified frontmost app (per-action approval required)"
                            .into()
                    }
                };
                PolicyDecision::confirm(reason, optional_scope)
            }
        }
    }

    pub fn is_approved(&self, decision: &PolicyDecision) -> bool {
        match &decision.tier {
            Tier::Auto => true,
            Tier::Session(scope) => self.approved_sessions.contains(scope),
            Tier::Confirm => decision
                .optional_session_scope
                .as_ref()
                .is_some_and(|scope| self.approved_sessions.contains(scope)),
        }
    }

    pub fn record_session_approval(&mut self, scope: SessionScope) {
        self.approved_sessions.insert(scope);
    }
}

pub fn is_sensitive_app(app: &str) -> bool {
    let lower = app.trim().to_ascii_lowercase();
    SENSITIVE_APPS
        .iter()
        .any(|s| lower == *s || lower.contains(s))
}

pub fn is_sensitive_filename(canonical: &Path, case_insensitive: bool) -> bool {
    let Some(name) = canonical.file_name().map(|n| n.to_string_lossy()) else {
        return false;
    };
    let lower;
    let s: &str = if case_insensitive {
        lower = name.to_ascii_lowercase();
        &lower
    } else {
        &name
    };
    SENSITIVE_FILE_PATTERNS
        .iter()
        .any(|pat| matches_simple_glob(s, pat))
}

fn matches_simple_glob(name: &str, pattern: &str) -> bool {
    if let Some(prefix) = pattern.strip_suffix('*') {
        name.starts_with(prefix)
    } else if let Some(suffix) = pattern.strip_prefix('*') {
        name.ends_with(suffix)
    } else {
        name == pattern
    }
}

/// Normalizes a keyboard key name across policy checks and macOS `CGEvent` dispatch.
/// Maps a single literal space `" "` to `"space"` before trimming so aliases cannot drift.
pub fn normalize_key_name(name: &str) -> String {
    if name == " " {
        return "space".into();
    }
    match name.trim().to_ascii_lowercase().as_str() {
        "command" | "meta" | "super" => "cmd".into(),
        "option" => "alt".into(),
        "control" => "ctrl".into(),
        "enter" => "return".into(),
        "delete" => "backspace".into(),
        "esc" => "escape".into(),
        "arrowup" => "up".into(),
        "arrowdown" => "down".into(),
        "arrowleft" => "left".into(),
        "arrowright" => "right".into(),
        "page_up" => "pageup".into(),
        "page_down" => "pagedown".into(),
        "equal" => "=".into(),
        "minus" => "-".into(),
        other => other.into(),
    }
}

fn has_focus_modifier_key(keys: &[String]) -> bool {
    keys.iter()
        .any(|k| matches!(normalize_key_name(k).as_str(), "cmd" | "ctrl" | "alt"))
}

fn is_global_or_focus_hotkey(keys: &[String]) -> bool {
    let norm: Vec<String> = keys.iter().map(|k| normalize_key_name(k)).collect();
    let has = |k: &str| norm.iter().any(|x| x == k);
    let cmd_switch = has("cmd")
        && (has("tab")
            || has("space")
            || has("`")
            || has("q")
            || has("w")
            || has("h")
            || has("m")
            || (has("alt") && has("escape"))
            || (has("ctrl") && has("q")));
    let ctrl_switch =
        has("ctrl") && (has("space") || has("up") || has("down") || has("left") || has("right"));
    cmd_switch || ctrl_switch
}

fn has_git_dir_within(cwd: &Path, workspace: &Path, case_insensitive: bool) -> bool {
    const MAX_GITFILE_BYTES: u64 = 4096;
    let mut cur = cwd;
    loop {
        if !path_starts_with(cur, workspace, case_insensitive) {
            return false;
        }
        let dot_git = cur.join(".git");
        // Check symlink_metadata so a symlinked `.git` pointing outside the workspace is rejected.
        if let Ok(meta) = std::fs::symlink_metadata(&dot_git) {
            if meta.file_type().is_dir() {
                return true;
            }
            if meta.file_type().is_file() {
                // For worktrees/submodules, resolve `gitdir:` and require it to stay inside `workspace`.
                let Ok(file) = std::fs::File::open(&dot_git) else {
                    return false;
                };
                let mut raw = String::new();
                if file
                    .take(MAX_GITFILE_BYTES + 1)
                    .read_to_string(&mut raw)
                    .is_err()
                    || raw.len() as u64 > MAX_GITFILE_BYTES
                {
                    return false;
                }
                let Some(target) = raw
                    .trim_end_matches(['\r', '\n'])
                    .strip_prefix("gitdir:")
                    .map(str::trim)
                else {
                    return false;
                };
                if target.is_empty() || target.contains(['\r', '\n', '\0']) {
                    return false;
                }
                return canonicalize_for_policy_literal(Path::new(target), cur).is_ok_and(
                    |canon| canon.is_dir() && path_starts_with(&canon, workspace, case_insensitive),
                );
            }
        }
        if cur == workspace {
            return false;
        }
        let Some(parent) = cur.parent() else {
            return false;
        };
        cur = parent;
    }
}

/// Hardens an auto-approved `git` argument vector by disabling common repo-local command hooks
/// (`core.fsmonitor`, `diff.external`, `core.sshCommand`, `credential.helper`, `core.pager`),
/// adding `--no-ext-diff --no-textconv` for `diff`/`log`, and inserting `--` plus exclude pathspecs
/// derived from `SENSITIVE_FILE_PATTERNS` on `diff`.
pub fn hardened_git_args(args: &[String], cwd: &Path) -> Vec<String> {
    let mut out = vec![
        "-c".into(),
        "core.fsmonitor=false".into(),
        "-c".into(),
        "core.sshCommand=false".into(),
        "-c".into(),
        "diff.external=".into(),
        "-c".into(),
        "credential.helper=".into(),
        "-c".into(),
        "core.pager=cat".into(),
    ];
    if let Some((sub, rest)) = args.split_first() {
        out.push(sub.clone());
        if matches!(sub.as_str(), "diff" | "log") {
            out.push("--no-ext-diff".into());
            out.push("--no-textconv".into());
        }
        if sub == "diff" {
            if rest.iter().any(|a| a == "--") {
                out.extend(rest.iter().cloned());
            } else {
                // Insert `--` before the first positional argument that exists on disk so
                // revisions (e.g. `HEAD`) stay ahead of `--` while paths stay after it.
                let split_idx = rest
                    .iter()
                    .position(|a| {
                        !a.starts_with('-')
                            && (Path::new(a).is_absolute()
                                || std::fs::symlink_metadata(cwd.join(a)).is_ok())
                    })
                    .unwrap_or(rest.len());
                out.extend(rest[..split_idx].iter().cloned());
                out.push("--".into());
                out.extend(rest[split_idx..].iter().cloned());
            }
            for pat in SENSITIVE_FILE_PATTERNS {
                out.push(format!(":(top,exclude,glob,icase){pat}"));
                out.push(format!(":(top,exclude,glob,icase)**/{pat}"));
            }
        } else {
            out.extend(rest.iter().cloned());
        }
    }
    out
}

fn path_starts_with(path: &Path, prefix: &Path, case_insensitive: bool) -> bool {
    if !case_insensitive {
        return path.starts_with(prefix);
    }
    let mut path_it = path.components();
    for p_comp in prefix.components() {
        let Some(c_comp) = path_it.next() else {
            return false;
        };
        let eq = match (c_comp, p_comp) {
            (Component::Normal(a), Component::Normal(b)) => {
                a.to_string_lossy().to_lowercase() == b.to_string_lossy().to_lowercase()
            }
            (a, b) => a == b,
        };
        if !eq {
            return false;
        }
    }
    true
}

/// Resolves `~`, relative paths, and symlinks without lexically collapsing `..` across symlinks.
/// For paths that do not exist yet, strips trailing slashes and `.`, rejects dangling symlinks,
/// canonicalizes the nearest existing ancestor, and appends remaining normal components (rejecting
/// any `..` traversal past an existing ancestor).
pub fn canonicalize_for_policy(path: &Path, cwd: &Path) -> Result<PathBuf> {
    canonicalize_inner(path, cwd, true)
}

/// Like [`canonicalize_for_policy`], without expanding a leading `~` or `~/`. Use for raw argv
/// passed directly to `execve` (no shell) and `.git` `gitdir:` directives.
pub fn canonicalize_for_policy_literal(path: &Path, cwd: &Path) -> Result<PathBuf> {
    canonicalize_inner(path, cwd, false)
}

fn canonicalize_inner(path: &Path, cwd: &Path, expand_home: bool) -> Result<PathBuf> {
    let expanded = if expand_home {
        expand_tilde(path)?
    } else {
        path.to_path_buf()
    };
    let raw_abs = if expanded.is_absolute() {
        expanded
    } else {
        cwd.join(expanded)
    };
    // Collecting components removes trailing slashes and `.` (so POSIX `lstat` does not traverse
    // `dangling/` or `dangling/.` into `ENOENT`) while keeping `..` intact.
    let abs: PathBuf = raw_abs.components().collect();

    if let Ok(canon) = std::fs::canonicalize(&abs) {
        return Ok(canon);
    }

    let mut existing = abs.clone();
    let mut suffix = Vec::new();
    while !existing.exists() {
        // Fail closed on dangling symlinks so a write cannot create a file at a hidden target.
        if std::fs::symlink_metadata(&existing).is_ok_and(|m| m.file_type().is_symlink()) {
            return Err(Error::Policy(format!(
                "refusing dangling symlink '{}'",
                existing.display()
            )));
        }
        let Some(name) = existing.file_name() else {
            return Err(Error::Policy(format!(
                "cannot resolve path '{}': no existing ancestor",
                path.display()
            )));
        };
        suffix.push(name.to_os_string());
        if !existing.pop() {
            return Err(Error::Policy(format!(
                "cannot resolve path '{}'",
                path.display()
            )));
        }
    }

    if abs.components().any(|c| matches!(c, Component::ParentDir)) {
        return Err(Error::Policy(format!(
            "refusing non-existent path containing '..': '{}'",
            path.display()
        )));
    }

    let mut canon = std::fs::canonicalize(&existing).map_err(|source| Error::IoPath {
        path: existing,
        source,
    })?;
    for part in suffix.into_iter().rev() {
        canon.push(part);
    }
    Ok(canon)
}

fn expand_tilde(path: &Path) -> Result<PathBuf> {
    let Some(s) = path.to_str() else {
        return Ok(path.to_path_buf());
    };
    if s == "~" {
        return dirs::home_dir()
            .ok_or_else(|| Error::Policy("cannot expand '~': home directory unknown".into()));
    }
    if let Some(rest) = s.strip_prefix("~/") {
        let home = dirs::home_dir()
            .ok_or_else(|| Error::Policy("cannot expand '~/': home directory unknown".into()))?;
        return Ok(home.join(rest));
    }
    Ok(path.to_path_buf())
}

fn push_canonical(out: &mut Vec<PathBuf>, path: &Path, cwd: &Path) {
    // Reuse `canonicalize_for_policy` so symlinked parents of not-yet-created sensitive entries
    // (e.g. `~/.config -> /Volumes/Data/config`) match queried canonical paths.
    match canonicalize_for_policy(path, cwd) {
        Ok(canon) => out.push(canon),
        Err(_) => out.push(path.to_path_buf()),
    }
}

fn looks_like_path(arg: &str) -> bool {
    arg.starts_with('/') || arg.starts_with('~') || arg.starts_with('.') || arg.contains('/')
}

fn is_allowlisted_readonly(program: &str, args: &[String]) -> bool {
    match program {
        "pwd" => args.is_empty(),
        "ls" => {
            let mut saw_positional = false;
            for a in args {
                if a.starts_with('-') {
                    if saw_positional
                        || !matches!(
                            a.as_str(),
                            "-l" | "-a" | "-la" | "-al" | "-h" | "-lh" | "-1" | "-R"
                        )
                    {
                        return false;
                    }
                } else {
                    saw_positional = true;
                }
            }
            true
        }
        "wc" => {
            let mut saw_positional = false;
            for a in args {
                if a.starts_with('-') {
                    if saw_positional || !matches!(a.as_str(), "-l" | "-w" | "-c" | "-m") {
                        return false;
                    }
                } else {
                    saw_positional = true;
                }
            }
            true
        }
        "head" | "tail" => {
            let mut iter = args.iter();
            let mut saw_positional = false;
            while let Some(arg) = iter.next() {
                if !saw_positional && arg == "-n" {
                    let Some(val) = iter.next() else {
                        return false;
                    };
                    if val.parse::<usize>().is_err() {
                        return false;
                    }
                } else if arg.starts_with('-') {
                    return false;
                } else {
                    saw_positional = true;
                }
            }
            true
        }
        "git" => is_allowlisted_git(args),
        _ => false,
    }
}

fn is_allowlisted_git(args: &[String]) -> bool {
    let Some((sub, rest)) = args.split_first() else {
        return false;
    };
    match sub.as_str() {
        "status" => rest.iter().filter(|a| a.starts_with('-')).all(|f| {
            matches!(
                f.as_str(),
                "-s" | "--short" | "-b" | "--branch" | "-sb" | "--porcelain" | "--"
            )
        }),
        "diff" => {
            let mut after_dd = false;
            for a in rest {
                if a == "--" {
                    after_dd = true;
                    continue;
                }
                if !after_dd
                    && a.starts_with('-')
                    && !matches!(
                        a.as_str(),
                        "--stat" | "--name-only" | "--name-status" | "--cached" | "--staged"
                    )
                {
                    return false;
                }
            }
            true
        }
        "log" => {
            let mut iter = rest.iter();
            let mut after_dd = false;
            while let Some(arg) = iter.next() {
                if arg == "--" {
                    after_dd = true;
                    continue;
                }
                if after_dd {
                    continue;
                }
                if arg == "-n" {
                    let Some(val) = iter.next() else {
                        return false;
                    };
                    if val.parse::<usize>().is_err() {
                        return false;
                    }
                } else if arg.starts_with('-')
                    && !matches!(arg.as_str(), "--oneline" | "--stat" | "--name-only")
                {
                    return false;
                }
            }
            true
        }
        "branch" => rest
            .iter()
            .all(|f| matches!(f.as_str(), "--list" | "-a" | "-r" | "-v")),
        "rev-parse" => rest.iter().all(|f| {
            matches!(
                f.as_str(),
                "--show-toplevel" | "--abbrev-ref" | "--short" | "HEAD" | "--is-inside-work-tree"
            )
        }),
        _ => false,
    }
}
