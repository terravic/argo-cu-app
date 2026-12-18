# Building, Testing, and Running `argocu` on macOS

> **Do you need the Xcode app?** **No.** You do **not** need to install or open the full Xcode IDE from the App Store. `argocu` is a Rust/Cargo CLI project (there is no `.xcodeproj`), so you build and test it directly from Terminal with `cargo`. You only need Apple's lightweight **Xcode Command Line Tools** (`xcode-select --install`), which provide the macOS SDK, `clang`/`clang++`, `xcrun`, `codesign`, and `swift` (used automatically by the `screencapturekit` crate's build script).
>
> *(You would only need full Xcode later if you package `argocu` into a signed/notarized `.app` bundle, or as a fallback if a macOS beta's Command Line Tools package is missing a matching SDK.)*

---

## 1. Prerequisites on Your Mac

1. **macOS & Hardware**
   - **macOS 14.0 or newer** (including macOS 15 Sequoia and macOS 26 Tahoe). `.cargo/config.toml` sets `MACOSX_DEPLOYMENT_TARGET=14.0` and the system Swift runtime rpath (`/usr/lib/swift`) automatically.
   - **Apple Silicon (ARM64)** recommended for local Ollama inference speed (16 GB+ unified memory is comfortable for 4B–8B vision+tool models).
   - **Free disk space:** ~2 GB for the default build (+3–4 GB if enabling the optional `data-duckdb` feature), plus ~3–6 GB per Ollama model.
   - **Internet access (first time only):** needed once to download crates pinned in `Cargo.lock` and pull an Ollama model; after that, `argocu` runs completely locally.

2. **Xcode Command Line Tools**
   ```bash
   xcode-select --install
   ```
   Verify that `xcrun`, the macOS SDK, and `swift` are available:
   ```bash
   xcode-select -p && xcrun --show-sdk-version && swift --version
   ```
   *(Only if you already have the full `Xcode.app` installed and selected by `xcode-select -p`, accept its license with `sudo xcodebuild -license accept`.)*

3. **Rust Toolchain (`>= 1.88`) with `rustfmt` and `clippy`**
   - Install Rust via the official installer at https://rustup.rs (or via Homebrew: `brew install rustup && rustup-init`).
   - Open a new Terminal tab and confirm your version is `>= 1.88`:
     ```bash
     rustup update stable
     rustc --version && cargo --version
     rustup component add rustfmt clippy
     ```

4. **Ollama + a Tool-and-Vision Model**
   - Install Ollama from https://ollama.com (or `brew install --cask ollama-app`).
   - Start Ollama (open the Ollama app, or run `ollama serve`).
   - Pull a model that supports **both tool calling and vision**:
     ```bash
     ollama pull qwen3-vl:8b
     # or:
     ollama pull gemma4:e4b
     ```
   - *(Text-only tool-capable models also work for file, shell, and AppleScript tools; `argocu` automatically hides screenshot and coordinate tools when a model does not advertise `vision`.)*

5. **Supported Terminal App (for Interactive GUI Confirmations)**
   - Run `argocu` inside **Terminal**, **iTerm2**, **WezTerm**, **Ghostty**, **Warp**, **VS Code**, or **Alacritty** (without stripping `TERM_PROGRAM` inside `tmux`/`screen`). `argocu` recognizes these host terminals so switching back to approve a prompt can safely restore focus to the approved target app.

---

## 2. Copy the Project to Your Mac

If transferring from another machine, exclude the `target/` build directory so Cargo compiles native macOS artifacts from scratch:

```bash
rsync -av --exclude target /path/to/argo-cu-app <mac>:~/Projects/
```

---

## 3. Build and Test

```bash
cd ~/Projects/argo-cu-app

# Format, lint, and run unit + integration tests using the locked Cargo.lock:
cargo fmt --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked
```

### Optional: DuckDB SQL Tool (`query_data`)

By default, `data-duckdb` is disabled so builds stay fast and lightweight. If you want in-memory SQL queries over local `.csv`, `.tsv`, `.parquet`, `.json`, and `.ndjson` files, enable `--features data-duckdb` (compiles bundled DuckDB C++ via `clang++` and takes several minutes on first build):

```bash
cargo test --locked --features data-duckdb --test duckdb_tool
```

### Build the Release Binary

```bash
# Default (local files, shell, macOS ScreenCaptureKit + CGEvent + AppleScript):
cargo build --locked --release

# Or with DuckDB enabled:
cargo build --locked --release --features data-duckdb
```

This creates `./target/release/argocu`. To install `argocu` onto your `PATH` at `~/.cargo/bin/argocu`:

```bash
cargo install --path . --locked
# (add --features data-duckdb if desired)
```

---

## 4. Grant macOS Privacy Permissions

Because `argocu` is a plain CLI binary (not a signed `.app` bundle yet), **macOS grants permissions to the terminal app you launch it from** (e.g., Terminal or iTerm2).

Run `doctor` first to check current status:

```bash
./target/release/argocu doctor
```

Then open **System Settings → Privacy & Security** and enable your terminal app under:

| Permission | Required For |
| :--- | :--- |
| **Screen & System Audio Recording** | Screenshots (`ScreenCaptureKit`) and window titles. *(macOS 15+ periodically prompts to re-confirm access.)* |
| **Accessibility** | Posting mouse clicks, drags, scrolls, and keystrokes (`CGEvent`). |
| **Input Monitoring** | Global **`Cmd + Shift + Escape`** emergency kill-switch (`CGEventTap`). *(If omitted, `argocu` warns and runs with `Ctrl+C` still active.)* |
| **Automation → \<your terminal\> → System Events** | Reading the frontmost app name. Not preflight-checked by `doctor`; macOS prompts automatically on first use — click **Allow** (denying causes GUI prompts to show `unknown` as the frontmost app). |

**Quit (`Cmd + Q`) and reopen your terminal app** after toggling these permissions, then re-run `argocu doctor` to verify `yes` for Screen Recording, Accessibility, and Input Monitoring.

---

## 5. Run and Smoke-Test Safely

Start in a **throwaway sandbox directory** so the default `--workspace` is limited to test files:

```bash
mkdir -p ~/argocu-sandbox && cd ~/argocu-sandbox

# 1. Confirm Ollama connectivity and inspect installed models' tools/vision support:
argocu models

# 2. Test Layer 1 only (files & shell, desktop tools disabled):
argocu --no-desktop run "Create hello.txt with 'hi', then read it back."

# 3. Start interactive chat with desktop tools enabled (omit --model for a picker):
argocu --model qwen3-vl:8b chat
```

*(If you did not run `cargo install`, replace `argocu` with `~/Projects/argo-cu-app/target/release/argocu`.)*

### Useful CLI Options & Chat Commands

- **Subcommands:** `argocu models`, `argocu doctor`, `argocu run "<prompt>"`, `argocu chat`
- **Chat commands:** `/models`, `/model <name>`, `/clear`, `/exit`
- **Common flags:** `--model <name>`, `--workspace <dir>` (repeatable), `--no-desktop`, `--backup-dir <dir>`, `--num-ctx <n>`, `--max-images <n>`, `--max-turns <n>`, `--ollama-url <url>` (loopback only by default; non-loopback requires `--allow-remote-ollama` with `https://` and escalates data reads/captures to Tier 2 confirmation)

### First-Run Verification Checklist

- Editing `hello.txt` a second time creates a pre-mutation snapshot under `~/.argocu/backups/`.
- Pressing `n` (or Enter) on a Tier 2 prompt (e.g., `rm` or `open_app`) denies the action and leaves files/apps untouched.
- Trying `"Open Calculator and compute 12 * 7"` in `argocu chat` verifies screenshot capture, focus restoration, and input dispatch.
- Pressing **`Cmd + Shift + Escape`** mid-task halts immediately and releases held modifier keys.

---

## 6. Troubleshooting on New macOS Releases

- **`swift` or `xcrun` SDK error after a macOS update:** Run `sudo xcode-select --reset` and check **System Settings → General → Software Update** for an updated Command Line Tools package.
- **Permission enabled in System Settings, but `argocu doctor` still reports `no`:** Fully quit (`Cmd + Q`) and reopen your terminal app. If it still reports `no`, remove the terminal from that Privacy list (`-`) and re-add it (`+`).
- **GUI prompts always say `target app: unknown`:** Check **System Settings → Privacy & Security → Automation → \<your terminal\> → System Events** and make sure it is toggled on.
- **Remote Ollama rejected:** Non-loopback URLs require both `--allow-remote-ollama` and an `https://` scheme; plaintext `http://` is only allowed on loopback (`127.0.0.1`, `localhost`, `[::1]`).
