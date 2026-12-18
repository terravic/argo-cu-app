use std::io::{self, IsTerminal, Write};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::AtomicI32;

use clap::{Parser, Subcommand};
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;
use tracing_subscriber::EnvFilter;

use argocu::agent::Agent;
use argocu::config::{
    Config, DEFAULT_JPEG_QUALITY, DEFAULT_MAX_IMAGE_EDGE, DEFAULT_MAX_IMAGES, DEFAULT_MAX_TURNS,
    DEFAULT_NUM_CTX, DEFAULT_OLLAMA_URL, DEFAULT_SHELL_TIMEOUT_SECS, RawConfig, is_loopback_url,
    redact_url,
};
use argocu::error::{Error, Result};
use argocu::ollama::{InstalledModel, ModelCapabilities, OllamaClient};
use argocu::platform::{Platform, default_platform};
use argocu::security::confirm::{
    StdinConfirmer, StdinReader, sanitize_terminal_inline, sanitize_terminal_multiline,
    strip_unsafe_terminal_chars,
};
use argocu::security::policy::Policy;
use argocu::tools::backup::{DEFAULT_BACKUP_TTL_DAYS, DEFAULT_MAX_BACKUPS, prune_backups};

struct AbortOnDrop(JoinHandle<()>);

impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        self.0.abort();
    }
}

fn with_ctrl_c(parent: &CancellationToken) -> (CancellationToken, AbortOnDrop) {
    let token = parent.child_token();
    let signal_token = token.clone();
    let guard = AbortOnDrop(tokio::spawn(async move {
        if tokio::signal::ctrl_c().await.is_ok() {
            signal_token.cancel();
        }
    }));
    (token, guard)
}

#[derive(Parser)]
#[command(
    name = "argocu",
    version,
    about = "Local-first macOS computer-use agent powered by Ollama"
)]
struct Cli {
    /// Ollama server URL (must be loopback unless --allow-remote-ollama is passed).
    #[arg(long, env = "OLLAMA_HOST", default_value = DEFAULT_OLLAMA_URL, global = true)]
    ollama_url: String,

    /// Permit connecting to a non-loopback Ollama host (requires https://).
    #[arg(long, default_value_t = false, global = true)]
    allow_remote_ollama: bool,

    /// Local Ollama model name (if omitted in an interactive TTY, prompts you to pick one).
    #[arg(short, long, env = "ARGOCU_MODEL", global = true)]
    model: Option<String>,

    /// Context window requested from Ollama (clamped to the model's reported context_length).
    #[arg(long, default_value_t = DEFAULT_NUM_CTX, global = true)]
    num_ctx: u32,

    /// Maximum number of recent screenshots kept in Ollama context.
    #[arg(long, default_value_t = DEFAULT_MAX_IMAGES, global = true)]
    max_images: usize,

    /// Maximum screenshot long edge in pixels (aspect ratio preserved).
    #[arg(long, default_value_t = DEFAULT_MAX_IMAGE_EDGE, global = true)]
    max_image_edge: u32,

    /// JPEG encoding quality (1-100).
    #[arg(long, default_value_t = DEFAULT_JPEG_QUALITY, global = true)]
    jpeg_quality: u8,

    /// Disable macOS desktop capture/input tools (Layer 1 local tools only).
    #[arg(long, default_value_t = false, global = true)]
    no_desktop: bool,

    /// Designated workspace directories for Tier 1 write approval (defaults to cwd).
    #[arg(short, long = "workspace", global = true)]
    workspaces: Vec<PathBuf>,

    /// Pre-mutation backup directory (defaults to ~/.argocu/backups).
    #[arg(long, global = true)]
    backup_dir: Option<PathBuf>,

    /// Maximum agent tool-calling turns per prompt.
    #[arg(long, default_value_t = DEFAULT_MAX_TURNS, global = true)]
    max_turns: usize,

    /// Per-command timeout in seconds.
    #[arg(long, default_value_t = DEFAULT_SHELL_TIMEOUT_SECS, global = true)]
    shell_timeout: u64,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Run a single task prompt and exit.
    Run {
        /// Task description for the agent.
        prompt: String,
    },
    /// Start an interactive multi-turn session (supports /models, /model <name>, /clear, /exit).
    Chat,
    /// List installed Ollama models and their tool/vision capabilities.
    Models,
    /// Check Ollama connectivity and (on macOS) required TCC permissions.
    Doctor,
}

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(EnvFilter::from_default_env())
        .with_writer(io::stderr)
        .without_time()
        .init();

    if let Err(err) = run_cli().await {
        eprint_error(&err.to_string());
        std::process::exit(1);
    }
}

async fn run_cli() -> Result<()> {
    let cli = Cli::parse();
    let allow_remote = cli.allow_remote_ollama;
    let config = Config::from_raw(RawConfig {
        ollama_url: cli.ollama_url,
        allow_remote_ollama: allow_remote,
        model: cli.model,
        num_ctx: cli.num_ctx,
        max_images_in_context: cli.max_images,
        max_image_edge: cli.max_image_edge,
        jpeg_quality: cli.jpeg_quality,
        no_desktop: cli.no_desktop,
        workspaces: cli.workspaces,
        backup_dir: cli.backup_dir,
        max_turns: cli.max_turns,
        shell_timeout_secs: cli.shell_timeout,
    })?;
    if allow_remote {
        eprintln!(
            "[argocu] warning: remote Ollama enabled ({}); prompts, tool outputs, and screenshots will leave this machine",
            err_inline(&redact_url(&config.ollama_url))
        );
    }

    let client = OllamaClient::new(config.ollama_url.clone())?;
    let platform = default_platform();
    let cancel = CancellationToken::new();

    match cli.command {
        Commands::Models => {
            let models = client.list_models(&cancel).await?;
            print_models_table(&models);
            Ok(())
        }
        Commands::Doctor => run_doctor(&config, &client, platform.as_ref(), &cancel).await,
        Commands::Run { prompt } => {
            let stdin = StdinReader::new();
            let (mut agent, session_cancel) = init_agent(config, client, platform, stdin).await?;
            let (run_cancel, _sig_guard) = with_ctrl_c(&session_cancel);
            let reply = agent.run_prompt(&prompt, &run_cancel).await?;
            print_reply(&reply);
            Ok(())
        }
        Commands::Chat => {
            let stdin = StdinReader::new();
            let (mut agent, session_cancel) =
                init_agent(config, client.clone(), platform, stdin.clone()).await?;
            run_chat(&mut agent, &client, &stdin, &session_cancel).await
        }
    }
}

async fn init_agent(
    config: Config,
    client: OllamaClient,
    platform: Arc<dyn Platform>,
    stdin: StdinReader,
) -> Result<(Agent, CancellationToken)> {
    let session_cancel = CancellationToken::new();
    let (model, caps) = resolve_model(&config, &client, &stdin, &session_cancel).await?;

    if !caps.vision && config.desktop {
        eprintln!(
            "[argocu] notice: '{}' does not advertise vision; screenshot and coordinate-click tools are disabled",
            err_inline(&model)
        );
    }

    let active_pgid = Arc::new(AtomicI32::new(0));
    platform.install_panic_hook(Arc::clone(&active_pgid));
    if config.desktop
        && let Err(err) =
            platform.start_killswitch(session_cancel.clone(), Arc::clone(&active_pgid))
    {
        eprintln!(
            "[argocu] warning: {} (Ctrl+C remains active)",
            err_inline(&err.to_string())
        );
    }

    prune_backups(
        &config.backup_dir,
        chrono::Utc::now(),
        DEFAULT_MAX_BACKUPS,
        DEFAULT_BACKUP_TTL_DAYS,
    )?;

    let home = dirs::home_dir();
    let policy = Policy::new(config.workspaces.clone(), home.as_deref())
        .with_sensitive_path(&config.backup_dir)
        .with_remote_egress(!is_loopback_url(&config.ollama_url));
    let confirmer = Arc::new(StdinConfirmer::new(stdin));
    let has_vision = caps.vision;
    let agent = Agent::new(
        config,
        model,
        caps,
        client,
        platform,
        confirmer,
        policy,
        active_pgid,
    )?;

    eprintln!(
        "[argocu] model={} ctx={} vision={} tools={}",
        err_inline(agent.model()),
        agent.effective_num_ctx(),
        has_vision,
        agent.active_tools().len()
    );
    Ok((agent, session_cancel))
}

async fn resolve_model(
    config: &Config,
    client: &OllamaClient,
    stdin: &StdinReader,
    cancel: &CancellationToken,
) -> Result<(String, ModelCapabilities)> {
    if let Some(model) = &config.model {
        let caps = client.inspect_model(model, cancel).await?;
        if !caps.tools {
            return Err(Error::ModelLacksTools {
                model: model.clone(),
            });
        }
        return Ok((model.clone(), caps));
    }

    let models = client.list_models(cancel).await?;
    let compatible: Vec<InstalledModel> = models
        .into_iter()
        .filter(|m| m.capabilities.tools)
        .collect();

    if compatible.is_empty() {
        return Err(Error::Config(
            "no installed Ollama models advertise tool calling; pull one (e.g. `ollama pull qwen3-vl:8b` or `ollama pull gemma4:e4b`) and run `argocu models`".into(),
        ));
    }
    if !io::stdin().is_terminal() {
        return Err(Error::Config(
            "no --model specified in non-interactive mode; pass --model <name> or set ARGOCU_MODEL"
                .into(),
        ));
    }

    {
        let mut stderr = io::stderr().lock();
        writeln!(stderr, "Select a local Ollama model:")?;
        for (idx, m) in compatible.iter().enumerate() {
            writeln!(
                stderr,
                "  [{}] {} ({}, vision={}, ctx={})",
                idx + 1,
                err_inline(&m.name),
                format_bytes(m.size_bytes),
                if m.capabilities.vision { "yes" } else { "no" },
                format_ctx(m.capabilities.context_length),
            )?;
        }
        stderr.flush()?;
    }

    loop {
        {
            let mut stderr = io::stderr().lock();
            write!(stderr, "Choice [1-{}]: ", compatible.len())?;
            stderr.flush()?;
        }
        let maybe_line = tokio::select! {
            biased;
            () = cancel.cancelled() => return Err(Error::Cancelled),
            res = tokio::signal::ctrl_c() => {
                if res.is_ok() {
                    return Err(Error::Cancelled);
                }
                continue;
            }
            res = stdin.read_line() => res?,
        };
        let Some(line) = maybe_line else {
            return Err(Error::Cancelled);
        };
        if let Ok(choice) = line.trim().parse::<usize>()
            && (1..=compatible.len()).contains(&choice)
        {
            let picked = compatible.into_iter().nth(choice - 1).unwrap();
            return Ok((picked.name, picked.capabilities));
        }
        eprintln!("Invalid selection.");
    }
}

async fn run_chat(
    agent: &mut Agent,
    client: &OllamaClient,
    stdin: &StdinReader,
    session_cancel: &CancellationToken,
) -> Result<()> {
    eprintln!("Type a prompt, or /models, /model <name>, /clear, /exit.");
    loop {
        if session_cancel.is_cancelled() {
            return Err(Error::Cancelled);
        }
        {
            let mut stderr = io::stderr().lock();
            write!(stderr, "\nargocu ({})> ", err_inline(agent.model()))?;
            stderr.flush()?;
        }
        let maybe_line = tokio::select! {
            biased;
            () = session_cancel.cancelled() => return Err(Error::Cancelled),
            res = tokio::signal::ctrl_c() => {
                if res.is_ok() {
                    eprintln!();
                    return Ok(());
                }
                continue;
            }
            res = stdin.read_line() => res?,
        };
        let Some(line) = maybe_line else {
            break;
        };
        let input = line.trim();
        if input.is_empty() {
            continue;
        }
        if input == "/exit" || input == "/quit" {
            break;
        }
        if input == "/clear" {
            agent.clear_history();
            eprintln!("History cleared.");
            continue;
        }
        if input == "/models" {
            let (req_cancel, _sig_guard) = with_ctrl_c(session_cancel);
            match client.list_models(&req_cancel).await {
                Ok(models) => print_models_table(&models),
                Err(Error::Cancelled) if !session_cancel.is_cancelled() => {
                    eprintln!("\n[argocu] cancelled.");
                }
                Err(Error::Cancelled) => return Err(Error::Cancelled),
                Err(err) => eprint_error(&err.to_string()),
            }
            continue;
        }
        if let Some(rest) = input.strip_prefix("/model")
            && (rest.is_empty() || rest.starts_with(char::is_whitespace))
        {
            let next = rest.trim();
            if next.is_empty() {
                eprintln!("usage: /model <name>");
                continue;
            }
            let (req_cancel, _sig_guard) = with_ctrl_c(session_cancel);
            match client.inspect_model(next, &req_cancel).await {
                Ok(caps) => match agent.switch_model(next.to_string(), caps.clone()) {
                    Ok(()) => eprintln!(
                        "Switched to {} (ctx={}, vision={}, tools={})",
                        err_inline(agent.model()),
                        agent.effective_num_ctx(),
                        caps.vision,
                        agent.active_tools().len()
                    ),
                    Err(err) => eprint_error(&err.to_string()),
                },
                Err(Error::Cancelled) if !session_cancel.is_cancelled() => {
                    eprintln!("\n[argocu] cancelled.");
                }
                Err(Error::Cancelled) => return Err(Error::Cancelled),
                Err(err) => eprint_error(&err.to_string()),
            }
            continue;
        }

        let (turn_cancel, _sig_guard) = with_ctrl_c(session_cancel);

        match agent.run_prompt(input, &turn_cancel).await {
            Ok(reply) => {
                println!();
                print_reply(&reply);
            }
            Err(Error::Cancelled) if !session_cancel.is_cancelled() => {
                eprintln!("\n[argocu] turn cancelled.");
            }
            Err(Error::Cancelled) => return Err(Error::Cancelled),
            Err(err) => eprint_error(&err.to_string()),
        }
    }
    Ok(())
}

async fn run_doctor(
    config: &Config,
    client: &OllamaClient,
    platform: &dyn Platform,
    cancel: &CancellationToken,
) -> Result<()> {
    println!(
        "Ollama URL: {}",
        out_inline(&redact_url(&config.ollama_url))
    );
    match client.list_models(cancel).await {
        Ok(models) => {
            let tool_count = models.iter().filter(|m| m.capabilities.tools).count();
            let vision_count = models
                .iter()
                .filter(|m| m.capabilities.tools && m.capabilities.vision)
                .count();
            println!(
                "Ollama status: OK ({} installed, {} tool-capable, {} vision+tools)",
                models.len(),
                tool_count,
                vision_count
            );
        }
        Err(err) => println!("Ollama status: ERROR ({})", out_inline(&err.to_string())),
    }

    println!("Desktop tools enabled: {}", config.desktop);
    if cfg!(target_os = "macos") {
        let perms = platform.check_permissions();
        println!("macOS Screen Recording: {}", yes_no(perms.screen_recording));
        println!(
            "macOS Accessibility (post events): {}",
            yes_no(perms.accessibility_post)
        );
        println!(
            "macOS Input Monitoring (kill-switch): {}",
            yes_no(perms.input_monitoring)
        );
        println!(
            "macOS Automation (System Events): not preflight-checked (grant if prompted in System Settings -> Privacy & Security -> Automation)"
        );
    } else {
        println!(
            "Host OS: {} (desktop capture/input requires macOS)",
            std::env::consts::OS
        );
    }
    Ok(())
}

fn print_models_table(models: &[InstalledModel]) {
    if models.is_empty() {
        println!("No Ollama models installed. Pull one with e.g. `ollama pull qwen3-vl:8b`.");
        return;
    }
    println!(
        "{:<32} {:>8} {:>8} {:>8} {:<5} {:<6} {:<5} {:>6}",
        "MODEL", "SIZE", "PARAMS", "QUANT", "TOOLS", "VISION", "THINK", "CTX"
    );
    for m in models {
        println!(
            "{:<32} {:>8} {:>8} {:>8} {:<5} {:<6} {:<5} {:>6}",
            out_inline(&m.name),
            format_bytes(m.size_bytes),
            out_inline(m.parameter_size.as_deref().unwrap_or("-")),
            out_inline(m.quantization.as_deref().unwrap_or("-")),
            yes_no(m.capabilities.tools),
            yes_no(m.capabilities.vision),
            yes_no(m.capabilities.thinking),
            format_ctx(m.capabilities.context_length),
        );
    }
}

fn format_bytes(bytes: u64) -> String {
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    if bytes as f64 >= GIB {
        format!("{:.1} GB", bytes as f64 / GIB)
    } else {
        format!("{:.0} MB", bytes as f64 / MIB)
    }
}

fn format_ctx(ctx: Option<u32>) -> String {
    match ctx {
        Some(n) if n >= 1024 => format!("{}k", n / 1024),
        Some(n) => n.to_string(),
        None => "-".into(),
    }
}

fn yes_no(b: bool) -> &'static str {
    if b { "yes" } else { "no" }
}

fn out_inline(s: &str) -> String {
    if io::stdout().is_terminal() {
        sanitize_terminal_inline(s)
    } else {
        strip_unsafe_terminal_chars(s, false)
    }
}

fn err_inline(s: &str) -> String {
    if io::stderr().is_terminal() {
        sanitize_terminal_inline(s)
    } else {
        strip_unsafe_terminal_chars(s, false)
    }
}

fn print_reply(reply: &str) {
    if io::stdout().is_terminal() {
        println!("{}", sanitize_terminal_multiline(reply, ""));
    } else {
        println!("{}", strip_unsafe_terminal_chars(reply, true));
    }
}

fn eprint_error(msg: &str) {
    if io::stderr().is_terminal() {
        eprintln!("error: {}", sanitize_terminal_multiline(msg, "  "));
    } else {
        eprintln!("error: {}", strip_unsafe_terminal_chars(msg, true));
    }
}
