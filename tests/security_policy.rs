use std::fs;
use std::os::unix::fs::symlink;
use std::path::Path;
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::AtomicI32;
use std::time::{Duration, Instant};

use tempfile::tempdir;
use tokio_util::sync::CancellationToken;

use argocu::config::{Config, is_loopback_url, parse_ollama_url, redact_url};
use argocu::ollama::OllamaClient;
use argocu::security::policy::{
    Policy, SessionScope, Tier, canonicalize_for_policy, canonicalize_for_policy_literal,
    hardened_git_args, normalize_key_name,
};
use argocu::tools::desktop::DesktopAction;
use argocu::tools::shell::run_command;

#[test]
fn rejects_non_loopback_ollama_url_unless_allowed() {
    assert!(is_loopback_url(
        &parse_ollama_url("http://127.0.0.1:11434", false).unwrap()
    ));
    assert!(is_loopback_url(
        &parse_ollama_url("localhost:11434", false).unwrap()
    ));
    assert!(is_loopback_url(
        &parse_ollama_url("http://[::1]:11434", false).unwrap()
    ));
    assert!(!is_loopback_url(
        &parse_ollama_url("https://192.168.1.50:11434", true).unwrap()
    ));
    assert!(parse_ollama_url("http://192.168.1.50:11434", false).is_err());
    assert!(parse_ollama_url("http://192.168.1.50:11434", true).is_err());
    assert!(parse_ollama_url("https://ollama.example.com", false).is_err());
    assert!(parse_ollama_url("https://192.168.1.50:11434", true).is_ok());
    assert!(parse_ollama_url("ftp://127.0.0.1:11434", false).is_err());
    let plain_creds = parse_ollama_url("http://alice:s3cr3t@127.0.0.1:11434", false)
        .unwrap_err()
        .to_string();
    assert!(!plain_creds.contains("s3cr3t"));

    let parsed = parse_ollama_url(
        "https://alice:s3cr3t@ollama.example.com:8443/v1?token=abc#frag",
        true,
    )
    .unwrap();
    assert!(parsed.query().is_none());
    assert!(parsed.fragment().is_none());
    assert_eq!(
        redact_url(&parsed),
        "https://***@ollama.example.com:8443/v1/"
    );
    let bad = parse_ollama_url("http://user:pw@[invalid", false)
        .unwrap_err()
        .to_string();
    assert!(!bad.contains("pw"));

    // `Debug` output for `Config` and `OllamaClient` redacts HTTPS userinfo.
    let tmp = tempdir().unwrap();
    let cfg = Config {
        ollama_url: parsed.clone(),
        model: None,
        num_ctx: 8192,
        max_images_in_context: 1,
        max_image_edge: 1280,
        jpeg_quality: 80,
        desktop: false,
        cwd: tmp.path().to_path_buf(),
        workspaces: vec![tmp.path().to_path_buf()],
        backup_dir: tmp.path().join(".backups"),
        max_turns: 4,
        shell_timeout: Duration::from_secs(5),
        max_file_bytes: 1024,
        max_output_bytes: 1024,
    };
    let client = OllamaClient::new(parsed).unwrap();
    assert!(!format!("{cfg:?}").contains("s3cr3t"));
    assert!(!format!("{client:?}").contains("s3cr3t"));
}

#[test]
fn canonicalizes_symlinks_and_rejects_traversal_and_dangling_links() {
    let tmp = tempdir().unwrap();
    let home = tmp.path().join("home");
    let ssh = home.join(".ssh");
    let ws = tmp.path().join("workspace");
    fs::create_dir_all(&ssh).unwrap();
    fs::create_dir_all(&ws).unwrap();
    let key = ssh.join("id_ed25519");
    fs::write(&key, "secret").unwrap();

    let canon_ws = fs::canonicalize(&ws).unwrap();
    let policy = Policy::new(vec![canon_ws.clone()], Some(&home));

    // Symlink inside workspace pointing to ~/.ssh escapes workspace and hits sensitive denylist.
    let link_dir = ws.join("sneaky");
    symlink(&ssh, &link_dir).unwrap();
    let resolved_file = canonicalize_for_policy(Path::new("sneaky/id_ed25519"), &ws).unwrap();
    assert_eq!(policy.classify_read(&resolved_file).tier, Tier::Confirm);
    assert_eq!(policy.classify_write(&resolved_file).tier, Tier::Confirm);

    // Not-yet-created file inside symlinked sensitive directory is also caught.
    let resolved_new = canonicalize_for_policy(Path::new("sneaky/authorized_keys"), &ws).unwrap();
    assert_eq!(policy.classify_write(&resolved_new).tier, Tier::Confirm);

    // Dangling symlinks (including trailing slash and `/.`) fail closed.
    let dangling = ws.join("dangling");
    symlink(ssh.join("future_file"), &dangling).unwrap();
    assert!(canonicalize_for_policy(Path::new("dangling"), &ws).is_err());
    assert!(canonicalize_for_policy(Path::new("dangling/"), &ws).is_err());
    assert!(canonicalize_for_policy(Path::new("dangling/."), &ws).is_err());

    // Traversal in non-existent path fails closed.
    assert!(canonicalize_for_policy(Path::new("newdir/../escape.txt"), &ws).is_err());

    // Normal file inside workspace is Tier 0 read, Tier 1 session write.
    let normal = canonicalize_for_policy(Path::new("notes/todo.md"), &ws).unwrap();
    assert_eq!(policy.classify_read(&normal).tier, Tier::Auto);
    assert_eq!(
        policy.classify_write(&normal).tier,
        Tier::Session(SessionScope::WriteWorkspace(canon_ws.clone()))
    );

    // Non-sensitive file outside designated workspace escalates to Tier 2 for reads too.
    let outside_dir = tmp.path().join("outside_docs");
    fs::create_dir_all(&outside_dir).unwrap();
    let outside_file = outside_dir.join("notes.txt");
    fs::write(&outside_file, "private").unwrap();
    let canon_outside_file = fs::canonicalize(&outside_file).unwrap();
    let canon_outside_dir = fs::canonicalize(&outside_dir).unwrap();
    assert_eq!(
        policy.classify_read(&canon_outside_file).tier,
        Tier::Confirm
    );
    assert_eq!(
        policy.classify_read_recursive(&canon_outside_dir).tier,
        Tier::Confirm
    );
    assert_eq!(
        policy
            .classify_command(
                "head",
                &[
                    "-n".into(),
                    "5".into(),
                    canon_outside_file.to_str().unwrap().into(),
                ],
                &ws
            )
            .tier,
        Tier::Confirm
    );
    assert_eq!(
        policy.classify_command("ls", &[], &canon_outside_dir).tier,
        Tier::Confirm
    );

    // Sensitive dotfiles, keys, and credential files are blocked even inside the workspace.
    let canon_home = fs::canonicalize(&home).unwrap();
    for path in [
        canon_ws.join(".env"),
        canon_ws.join(".env.production"),
        canon_ws.join(".netrc"),
        canon_ws.join(".pgpass"),
        canon_ws.join("credentials.json"),
        canon_ws.join("server.key"),
        canon_ws.join("cert.pem"),
        canon_ws.join("bundle.p12"),
        canon_ws.join("bundle.pfx"),
        canon_ws.join("id_rsa"),
        canon_ws.join("id_ed25519.pub"),
        canon_home.join(".kube/config"),
    ] {
        let dec = policy.classify_read(&path);
        assert_eq!(dec.tier, Tier::Confirm, "expected Confirm for {path:?}");
        assert!(
            dec.reason.contains("sensitive"),
            "expected sensitive reason for {path:?}, got: {}",
            dec.reason
        );
    }
    let custom_backup = tmp.path().join("custom_backups");
    fs::create_dir_all(&custom_backup).unwrap();
    let with_backup = policy.with_sensitive_path(&custom_backup);
    assert_eq!(
        with_backup
            .classify_read(&fs::canonicalize(&custom_backup).unwrap())
            .tier,
        Tier::Confirm
    );
}

#[test]
fn recursive_reads_and_ls_escalate_on_sensitive_ancestors() {
    let tmp = tempdir().unwrap();
    let home = tmp.path().join("home");
    let config_dir = home.join(".config");
    let ws = tmp.path().join("projects/ws");
    fs::create_dir_all(&config_dir).unwrap();
    fs::create_dir_all(&ws).unwrap();

    let canon_home = fs::canonicalize(&home).unwrap();
    let canon_cfg = fs::canonicalize(&config_dir).unwrap();
    let canon_ws = fs::canonicalize(&ws).unwrap();
    let policy = Policy::new(vec![canon_ws.clone()], Some(&canon_home));
    let s = |v: &[&str]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>();

    assert_eq!(
        policy.classify_read_recursive(&canon_home).tier,
        Tier::Confirm
    );
    assert_eq!(
        policy.classify_read_recursive(&canon_cfg).tier,
        Tier::Confirm
    );
    assert_eq!(
        policy.classify_read_recursive(Path::new("/private")).tier,
        Tier::Confirm
    );
    assert_eq!(
        policy.classify_read_recursive(Path::new("/")).tier,
        Tier::Confirm
    );
    assert_eq!(policy.classify_read_recursive(&canon_ws).tier, Tier::Auto);

    assert_eq!(
        policy
            .classify_command("ls", &s(&["-la"]), &canon_home)
            .tier,
        Tier::Confirm
    );
    let ls_home = policy.classify_command(
        "ls",
        &s(&["-a", "-R", canon_home.to_str().unwrap()]),
        &canon_ws,
    );
    assert_eq!(ls_home.tier, Tier::Confirm);
    assert!(
        ls_home.reason.contains("sensitive"),
        "expected sensitive reason, got: {}",
        ls_home.reason
    );
    assert_eq!(
        policy
            .classify_command("ls", &s(&["-R", "/private"]), &canon_ws)
            .tier,
        Tier::Confirm
    );
    assert_eq!(
        policy.classify_command("ls", &s(&["-la"]), &canon_ws).tier,
        Tier::Auto
    );
}

#[test]
fn case_insensitive_apfs_and_symlinked_sensitive_parent_are_caught() {
    let tmp = tempdir().unwrap();
    let home = tmp.path().join("home");
    let real_cfg = tmp.path().join("real_cfg");
    fs::create_dir_all(&home).unwrap();
    fs::create_dir_all(&real_cfg).unwrap();
    symlink(&real_cfg, home.join(".config")).unwrap();

    let canon_home = fs::canonicalize(&home).unwrap();
    let policy =
        Policy::new(vec![canon_home.clone()], Some(&canon_home)).with_case_insensitive(true);

    for rel in [
        ".ZSHRC",
        ".SSH/authorized_keys",
        ".NETRC",
        ".config/GCLOUD/creds.db",
    ] {
        let p = canonicalize_for_policy(Path::new(rel), &canon_home).unwrap();
        assert_eq!(
            policy.classify_write(&p).tier,
            Tier::Confirm,
            "missed {rel}"
        );
        assert_eq!(
            policy.classify_read(&p).tier,
            Tier::Confirm,
            "missed read {rel}"
        );
    }

    // `.GIT/config` inside workspace is still Tier 2 even when case-insensitive.
    let git_cfg = canonicalize_for_policy(Path::new("repo/.GIT/config"), &canon_home).unwrap();
    assert_eq!(policy.classify_write(&git_cfg).tier, Tier::Confirm);
}

#[test]
fn shell_allowlist_and_git_restrictions_fail_closed() {
    let tmp = tempdir().unwrap();
    let home = tmp.path().join("home");
    let ssh = home.join(".ssh");
    let ws = tmp.path().join("ws");
    let outside = tmp.path().join("outside");
    fs::create_dir_all(&ssh).unwrap();
    fs::create_dir_all(ws.join(".git")).unwrap();
    fs::create_dir_all(&outside).unwrap();
    fs::write(ssh.join("id_rsa"), "secret").unwrap();
    fs::write(ws.join("ok.txt"), "hi").unwrap();

    let canon_ws = fs::canonicalize(&ws).unwrap();
    let canon_outside = fs::canonicalize(&outside).unwrap();
    let canon_home = fs::canonicalize(&home).unwrap();
    let policy = Policy::new(vec![canon_ws.clone()], Some(&canon_home));
    let s = |v: &[&str]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>();

    assert_eq!(
        policy.classify_command("pwd", &[], &canon_ws).tier,
        Tier::Auto
    );
    assert_eq!(
        policy.classify_command("ls", &s(&["-la"]), &canon_ws).tier,
        Tier::Auto
    );
    assert_eq!(
        policy
            .classify_command("git", &s(&["status", "-sb"]), &canon_ws)
            .tier,
        Tier::Auto
    );
    assert_eq!(
        policy
            .classify_command("head", &s(&["-n", "5", "ok.txt"]), &canon_ws)
            .tier,
        Tier::Auto
    );

    // Git outside workspaces is never auto-approved (untrusted .git/config).
    assert_eq!(
        policy
            .classify_command("git", &s(&["status"]), &canon_outside)
            .tier,
        Tier::Confirm
    );
    // Git inside a workspace containing sensitive paths (like ~) is also Tier 2.
    let home_policy = Policy::new(vec![canon_home.clone()], Some(&canon_home));
    assert_eq!(
        home_policy
            .classify_command("git", &s(&["status"]), &canon_home)
            .tier,
        Tier::Confirm
    );
    // Git pathspec magic, wildcards, outside-workspace paths, and sensitive paths escalate.
    assert_eq!(
        policy
            .classify_command("git", &s(&["diff", "--", ":(literal).zshrc"]), &canon_ws)
            .tier,
        Tier::Confirm
    );
    assert_eq!(
        policy
            .classify_command("git", &s(&["diff", "--", ".en?"]), &canon_ws)
            .tier,
        Tier::Confirm
    );
    assert_eq!(
        policy
            .classify_command("git", &s(&["status", "--", "[.]env"]), &canon_ws)
            .tier,
        Tier::Confirm
    );
    let outside_note = canon_outside.join("notes.txt");
    fs::write(&outside_note, "outside").unwrap();
    assert_eq!(
        policy
            .classify_command(
                "git",
                &s(&["diff", "/dev/null", outside_note.to_str().unwrap()]),
                &canon_ws
            )
            .tier,
        Tier::Confirm
    );
    // Workspace without a `.git` entry inside it (even if a parent has `.git`) escalates.
    let parent_with_git = tmp.path().join("parent_repo");
    let ws_nogit = parent_with_git.join("sub_ws");
    fs::create_dir_all(parent_with_git.join(".git")).unwrap();
    fs::create_dir_all(&ws_nogit).unwrap();
    let canon_ws_nogit = fs::canonicalize(&ws_nogit).unwrap();
    let nogit_policy = Policy::new(vec![canon_ws_nogit.clone()], Some(&canon_home));
    assert_eq!(
        nogit_policy
            .classify_command("git", &s(&["status"]), &canon_ws_nogit)
            .tier,
        Tier::Confirm
    );
    // Reading or writing `.git/config` inside workspace escalates to Tier 2 and is sensitive.
    let git_cfg = canon_ws.join(".git/config");
    assert!(policy.is_sensitive(&git_cfg));
    let git_read = policy.classify_read(&git_cfg);
    assert_eq!(git_read.tier, Tier::Confirm);
    assert!(git_read.reason.contains("sensitive"));
    assert_eq!(policy.classify_write(&git_cfg).tier, Tier::Confirm);
    assert_eq!(
        policy
            .classify_command("head", &s(&[".git/config"]), &canon_ws)
            .tier,
        Tier::Confirm
    );
    assert_eq!(
        policy
            .classify_write(&canon_ws.join(".git/hooks/pre-commit"))
            .tier,
        Tier::Confirm
    );
    // Worktree/submodule `.git` file must resolve `gitdir:` inside the workspace.
    let ws_gitfile = tmp.path().join("ws_gitfile");
    let ext_git = tmp.path().join("ext_git");
    let int_git = ws_gitfile.join(".real-git");
    fs::create_dir_all(&ext_git).unwrap();
    fs::create_dir_all(&int_git).unwrap();
    let canon_ws_gf = fs::canonicalize(&ws_gitfile).unwrap();
    let gf_policy = Policy::new(vec![canon_ws_gf.clone()], Some(&canon_home));
    fs::write(ws_gitfile.join(".git"), "gitdir: ../ext_git\n").unwrap();
    assert_eq!(
        gf_policy
            .classify_command("git", &s(&["status"]), &canon_ws_gf)
            .tier,
        Tier::Confirm
    );
    fs::write(ws_gitfile.join(".git"), "gitdir: ./.real-git\n").unwrap();
    assert_eq!(
        gf_policy
            .classify_command("git", &s(&["status"]), &canon_ws_gf)
            .tier,
        Tier::Auto
    );
    // Hardened git args disable hooks, ext-diff/textconv, and exclude sensitive filenames on diff.
    let hardened = hardened_git_args(&s(&["diff", "--stat", "--", "ok.txt"]), &canon_ws);
    assert!(hardened.contains(&"core.fsmonitor=false".to_string()));
    assert!(hardened.contains(&"--no-ext-diff".to_string()));
    assert!(hardened.contains(&"--no-textconv".to_string()));
    assert!(hardened.contains(&":(top,exclude,glob,icase).env".to_string()));
    assert!(hardened.contains(&":(top,exclude,glob,icase)**/.env.*".to_string()));
    assert!(hardened.contains(&":(top,exclude,glob,icase)credentials.json".to_string()));
    assert_eq!(hardened.iter().filter(|a| a.as_str() == "--").count(), 1);
    let hardened_bare = hardened_git_args(&s(&["diff", "--cached"]), &canon_ws);
    assert_eq!(
        hardened_bare.iter().filter(|a| a.as_str() == "--").count(),
        1
    );

    // Trailing flags after a positional path must be rejected (macOS BSD getopt(3) treats them
    // as literal filenames).
    for (prog, args) in [
        ("head", &["ok.txt", "-n", "5"][..]),
        ("tail", &["ok.txt", "-n", "5"][..]),
        ("wc", &["ok.txt", "-l"][..]),
        ("ls", &["ok.txt", "-a"][..]),
    ] {
        assert_eq!(
            policy.classify_command(prog, &s(args), &canon_ws).tier,
            Tier::Confirm,
            "expected trailing flag rejection for {prog} {args:?}"
        );
    }

    // Raw argv and `.git` `gitdir:` resolve `~/` literally (no shell tilde expansion).
    let literal_tilde_dir = ws.join("~");
    fs::create_dir_all(&literal_tilde_dir).unwrap();
    fs::write(literal_tilde_dir.join("local.txt"), "inside").unwrap();
    symlink(ssh.join("id_rsa"), literal_tilde_dir.join("escape")).unwrap();
    assert_eq!(
        canonicalize_for_policy_literal(Path::new("~/local.txt"), &canon_ws).unwrap(),
        fs::canonicalize(literal_tilde_dir.join("local.txt")).unwrap()
    );
    assert_eq!(
        policy
            .classify_command("head", &s(&["~/local.txt"]), &canon_ws)
            .tier,
        Tier::Auto
    );
    let tilde_escape = policy.classify_command("head", &s(&["~/escape"]), &canon_ws);
    assert_eq!(tilde_escape.tier, Tier::Confirm);
    assert!(tilde_escape.reason.contains("sensitive"));

    let gf_tilde = ws_gitfile.join("~");
    fs::create_dir_all(gf_tilde.join(".real-git")).unwrap();
    symlink(&ext_git, gf_tilde.join(".ext-git")).unwrap();
    fs::write(ws_gitfile.join(".git"), "gitdir: ~/.real-git\n").unwrap();
    assert_eq!(
        gf_policy
            .classify_command("git", &s(&["status"]), &canon_ws_gf)
            .tier,
        Tier::Auto
    );
    fs::write(ws_gitfile.join(".git"), "gitdir: ~/.ext-git\n").unwrap();
    assert_eq!(
        gf_policy
            .classify_command("git", &s(&["status"]), &canon_ws_gf)
            .tier,
        Tier::Confirm
    );

    // Real `git diff` with positional path (with and without `HEAD`) succeeds and excludes secrets.
    let repo = tmp.path().join("real_repo");
    fs::create_dir_all(&repo).unwrap();
    let run_git = |args: &[&str]| {
        Command::new("git")
            .args(args)
            .current_dir(&repo)
            .output()
            .expect("git installed")
    };
    assert!(run_git(&["init", "-q"]).status.success());
    fs::write(repo.join("ok.txt"), "before\n").unwrap();
    fs::write(repo.join(".env"), "SECRET=old\n").unwrap();
    fs::write(repo.join("credentials.json"), "{\"k\":\"old\"}\n").unwrap();
    assert!(run_git(&["add", "."]).status.success());
    assert!(
        run_git(&[
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@e",
            "-c",
            "commit.gpgsign=false",
            "commit",
            "-qm",
            "init",
        ])
        .status
        .success()
    );
    fs::write(repo.join("ok.txt"), "after-visible\n").unwrap();
    fs::write(repo.join(".env"), "SECRET=LEAK_ENV\n").unwrap();
    fs::write(repo.join("credentials.json"), "{\"k\":\"LEAK_CRED\"}\n").unwrap();
    let canon_repo = fs::canonicalize(&repo).unwrap();
    for raw in [
        &["diff", "ok.txt"][..],
        &["diff", "HEAD", "ok.txt"][..],
        &["diff"][..],
    ] {
        let h_args = hardened_git_args(&s(raw), &canon_repo);
        let out = Command::new("git")
            .args(&h_args)
            .current_dir(&canon_repo)
            .output()
            .expect("git diff");
        assert!(
            out.status.success(),
            "git {h_args:?} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(stdout.contains("after-visible"), "missing diff in {raw:?}");
        assert!(!stdout.contains("LEAK_ENV"), "leaked .env in {raw:?}");
        assert!(
            !stdout.contains("LEAK_CRED"),
            "leaked credentials.json in {raw:?}"
        );
    }

    // Remote egress escalates otherwise auto-approved reads, queries, commands, and captures.
    let remote_policy = policy.clone().with_remote_egress(true);
    assert_eq!(
        remote_policy.classify_read(&canon_ws.join("ok.txt")).tier,
        Tier::Confirm
    );
    assert_eq!(
        remote_policy.classify_read_recursive(&canon_ws).tier,
        Tier::Confirm
    );
    assert_eq!(
        remote_policy
            .classify_data_query(&[canon_ws.join("ok.txt")])
            .tier,
        Tier::Confirm
    );
    assert_eq!(
        remote_policy.classify_command("ls", &[], &canon_ws).tier,
        Tier::Confirm
    );
    assert_eq!(
        remote_policy
            .classify_command("git", &s(&["status"]), &canon_ws)
            .tier,
        Tier::Confirm
    );
    assert_eq!(
        remote_policy
            .classify_desktop("take_screenshot", Some("Calculator"), None)
            .tier,
        Tier::Confirm
    );
    assert_eq!(
        remote_policy
            .classify_desktop("list_windows", None, None)
            .tier,
        Tier::Confirm
    );
    assert_eq!(
        remote_policy
            .classify_desktop("scroll", Some("Calculator"), None)
            .tier,
        Tier::Confirm
    );

    // Arbitrary / dangerous / flag-injection commands escalate to Tier 2.
    assert_eq!(
        policy
            .classify_command("rm", &s(&["-rf", "ok.txt"]), &canon_ws)
            .tier,
        Tier::Confirm
    );
    assert_eq!(
        policy
            .classify_command("sh", &s(&["-c", "ls"]), &canon_ws)
            .tier,
        Tier::Confirm
    );
    assert_eq!(
        policy
            .classify_command("python3", &s(&["-c", "print(1)"]), &canon_ws)
            .tier,
        Tier::Confirm
    );
    assert_eq!(
        policy
            .classify_command("git", &s(&["push"]), &canon_ws)
            .tier,
        Tier::Confirm
    );
    assert_eq!(
        policy
            .classify_command("git", &s(&["-c", "core.editor=evil", "status"]), &canon_ws)
            .tier,
        Tier::Confirm
    );
    assert_eq!(
        policy
            .classify_command("git", &s(&["diff", "--output=/tmp/out"]), &canon_ws)
            .tier,
        Tier::Confirm
    );
    assert_eq!(
        policy
            .classify_command("tail", &s(&["-f", "ok.txt"]), &canon_ws)
            .tier,
        Tier::Confirm
    );
    assert_eq!(
        policy
            .classify_command(
                "head",
                &s(&[ssh.join("id_rsa").to_str().unwrap()]),
                &canon_ws
            )
            .tier,
        Tier::Confirm
    );
    assert_eq!(
        policy.classify_command("ls", &s(&["id_rsa"]), &ssh).tier,
        Tier::Confirm
    );
}

#[test]
fn desktop_policy_and_applescript_summary_are_strict() {
    let policy = Policy::new(vec![], None);
    let s = |v: &[&str]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>();

    assert_eq!(
        policy
            .classify_desktop("take_screenshot", Some("Calculator"), None)
            .tier,
        Tier::Auto
    );
    assert_eq!(
        policy
            .classify_desktop("take_screenshot", Some("1Password"), None)
            .tier,
        Tier::Confirm
    );
    assert_eq!(
        policy.classify_desktop("scroll", Some("Mail"), None).tier,
        Tier::Confirm
    );
    assert_eq!(
        policy.classify_desktop("scroll", None, None).tier,
        Tier::Confirm
    );
    assert_eq!(
        policy.classify_desktop("scroll", Some("   "), None).tier,
        Tier::Confirm
    );
    assert_eq!(
        policy
            .classify_desktop("scroll", Some("Calculator"), None)
            .tier,
        Tier::Auto
    );
    assert_eq!(
        policy
            .classify_desktop("move", Some("SecurityAgent"), None)
            .tier,
        Tier::Confirm
    );
    assert_eq!(
        policy
            .classify_desktop("move", Some("Calculator"), None)
            .tier,
        Tier::Auto
    );

    let calc = policy.classify_desktop("click", Some("Calculator"), None);
    assert_eq!(calc.tier, Tier::Confirm);
    assert_eq!(
        calc.optional_session_scope,
        Some(SessionScope::ControlApp("Calculator".into()))
    );

    // Ordinary hotkey allows session scope; global focus-switching hotkeys never do.
    let copy = policy.classify_desktop("hotkey", Some("Calculator"), Some(&s(&["cmd", "c"])));
    assert_eq!(
        copy.optional_session_scope,
        Some(SessionScope::ControlApp("Calculator".into()))
    );
    assert_eq!(normalize_key_name(" "), "space");
    assert_eq!(normalize_key_name("Command"), "cmd");
    for global in [
        &["cmd", "tab"][..],
        &["cmd", "space"][..],
        &["cmd", " "][..],
        &["ctrl", " "][..],
        &["cmd", "q"][..],
        &["cmd", "w"][..],
        &["ctrl", "up"][..],
    ] {
        let dec = policy.classify_desktop("hotkey", Some("Calculator"), Some(&s(global)));
        assert_eq!(
            dec.optional_session_scope, None,
            "{global:?} must require per-action confirm"
        );
    }
    for modifier in ["cmd", "command", "ctrl", "control", "alt", "option"] {
        let dec = policy.classify_desktop("key_down", Some("Calculator"), Some(&s(&[modifier])));
        assert_eq!(
            dec.optional_session_scope, None,
            "key_down({modifier}) must not allow session scope"
        );
    }
    assert_eq!(
        policy
            .classify_desktop("key_down", Some("Calculator"), Some(&s(&["shift"])))
            .optional_session_scope,
        Some(SessionScope::ControlApp("Calculator".into()))
    );

    for sensitive in [
        "Mail",
        "Messages",
        "Terminal",
        "iTerm2",
        "System Settings",
        "1Password",
    ] {
        let dec = policy.classify_desktop("click", Some(sensitive), None);
        assert_eq!(
            dec.optional_session_scope, None,
            "{sensitive} must not allow session scope"
        );
    }

    assert_eq!(
        policy
            .classify_desktop("click", None, None)
            .optional_session_scope,
        None
    );

    // AppleScript summary includes full script (past 120 chars) and args without silent truncation.
    let long_script = format!("-- {}\ndo shell script \"id\"", " ".repeat(200));
    let action = DesktopAction::RunAppleScript {
        script: long_script,
        args: s(&["secret-arg"]),
        intent: "test".into(),
    };
    let summary = action.summary();
    assert!(summary.contains("do shell script \"id\""));
    assert!(summary.contains("secret-arg"));
}

#[tokio::test]
async fn shell_strips_env_kills_grandchild_and_bounds_open_pipe_drain() {
    let tmp = tempdir().unwrap();
    let cancel = CancellationToken::new();
    let pgid = Arc::new(AtomicI32::new(0));

    let res = run_command(
        "/bin/sh",
        &["-c".into(), "env".into()],
        tmp.path(),
        Duration::from_secs(5),
        65_536,
        &cancel,
        &pgid,
    )
    .await
    .unwrap();
    let stdout = res["stdout"].as_str().unwrap();
    let allowed = [
        "PATH", "HOME", "LANG", "LC_ALL", "TERM", "TMPDIR", "USER", "PWD", "SHLVL", "_",
    ];
    for line in stdout.lines().filter(|l| l.contains('=')) {
        let key = line.split('=').next().unwrap();
        assert!(allowed.contains(&key), "unexpected leaked env var: {key}");
    }

    // Timeout kills grandchild in the process group.
    let pid_file = tmp.path().join("grandchild.pid");
    let script = format!("sleep 60 & echo $! > '{}' ; wait", pid_file.display());
    let timed = run_command(
        "/bin/sh",
        &["-c".into(), script],
        tmp.path(),
        Duration::from_millis(250),
        65_536,
        &cancel,
        &pgid,
    )
    .await
    .unwrap();
    assert_eq!(timed["timed_out"], true);

    tokio::time::sleep(Duration::from_millis(100)).await;
    let grandchild_pid: i32 = fs::read_to_string(&pid_file)
        .unwrap()
        .trim()
        .parse()
        .unwrap();
    // SAFETY: `kill(pid, 0)` only probes whether the process still exists.
    let alive = unsafe { libc::kill(grandchild_pid, 0) } == 0;
    assert!(
        !alive,
        "grandchild process {grandchild_pid} survived killpg"
    );

    // Parent exits immediately while grandchild keeps stdout open: must not hang 60s.
    let started = Instant::now();
    let bg = run_command(
        "/bin/sh",
        &["-c".into(), "sleep 60 &".into()],
        tmp.path(),
        Duration::from_millis(400),
        65_536,
        &cancel,
        &pgid,
    )
    .await
    .unwrap();
    assert!(started.elapsed() < Duration::from_secs(3));
    assert_eq!(bg["timed_out"], true);
}
