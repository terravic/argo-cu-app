use std::collections::HashSet;
use std::fmt::Write as _;
use std::fs::{self, DirBuilder, File, OpenOptions, Permissions};
use std::io::{ErrorKind, Read as _, Write as _};
use std::os::fd::AsRawFd;
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use chrono::{DateTime, Duration, NaiveDateTime, Utc};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tempfile::NamedTempFile;

use crate::error::{Error, Result};

const DIR_MODE: u32 = 0o700;
const FILE_MODE: u32 = 0o600;
const CHUNK_SIZE: usize = 8192;
pub const DEFAULT_MAX_BACKUPS: usize = 100;
pub const DEFAULT_BACKUP_TTL_DAYS: i64 = 7;

const LOCK_FILE: &str = ".lock";
const MANIFEST_FILE: &str = "manifest.jsonl";

static SNAPSHOT_SEQ: AtomicU64 = AtomicU64::new(0);

/// Advisory cross-process exclusive lock serializing backup manifest updates and pruning.
struct BackupLock(File);

impl BackupLock {
    fn acquire(backup_dir: &Path) -> Result<Self> {
        let lock_path = backup_dir.join(LOCK_FILE);
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .mode(FILE_MODE)
            .open(&lock_path)
            .map_err(|source| Error::IoPath {
                path: lock_path.clone(),
                source,
            })?;
        loop {
            // SAFETY: `file` owns an open, valid file descriptor for the duration of the call.
            let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX) };
            if rc == 0 {
                return Ok(Self(file));
            }
            let err = std::io::Error::last_os_error();
            if err.kind() != ErrorKind::Interrupted {
                return Err(Error::IoPath {
                    path: lock_path,
                    source: err,
                });
            }
        }
    }
}

impl Drop for BackupLock {
    fn drop(&mut self) {
        // SAFETY: `self.0` is an open, locked file descriptor.
        unsafe {
            let _ = libc::flock(self.0.as_raw_fd(), libc::LOCK_UN);
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ManifestEntry {
    timestamp: String,
    original_path: String,
    backup_path: String,
}

/// Streams an existing regular file into `<backup_dir>/<utc-timestamp>/<sha256-8>-<filename>` with
/// owner-only (`0700`/`0600`) permissions, updates `<backup_dir>/manifest.jsonl`, and enforces
/// bounded count/TTL retention. Callers should skip calling this for `Policy::is_sensitive` paths
/// so credentials/secrets are not archived on disk.
pub fn snapshot_before_write(
    backup_dir: &Path,
    target: &Path,
    max_bytes: usize,
) -> Result<Option<PathBuf>> {
    let mut src = match OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NONBLOCK | libc::O_NOFOLLOW)
        .open(target)
    {
        Ok(f) => f,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
        Err(e) if e.raw_os_error() == Some(libc::ELOOP) => {
            return Err(Error::InvalidArgs {
                tool: "backup".into(),
                message: format!("refusing to back up symlink '{}'", target.display()),
            });
        }
        Err(source) => {
            return Err(Error::IoPath {
                path: target.to_path_buf(),
                source,
            });
        }
    };
    let meta = src.metadata().map_err(|source| Error::IoPath {
        path: target.to_path_buf(),
        source,
    })?;
    if !meta.file_type().is_file() {
        return Err(Error::InvalidArgs {
            tool: "backup".into(),
            message: format!(
                "refusing to back up non-regular file '{}'",
                target.display()
            ),
        });
    }
    if meta.len() > max_bytes as u64 {
        return Err(Error::InvalidArgs {
            tool: "backup".into(),
            message: format!(
                "existing file '{}' ({} bytes) exceeds {max_bytes}-byte backup limit",
                target.display(),
                meta.len()
            ),
        });
    }

    ensure_private_dir(backup_dir)?;
    let _lock = BackupLock::acquire(backup_dir)?;
    let now = Utc::now();
    let seq = SNAPSHOT_SEQ.fetch_add(1, Ordering::Relaxed);
    let ts_dir = format!(
        "{}-{}-{seq}",
        now.format("%Y%m%dT%H%M%S%.9fZ"),
        std::process::id()
    );
    let dest_dir = backup_dir.join(&ts_dir);
    let mut persisted_path: Option<PathBuf> = None;

    let res = (|| -> Result<PathBuf> {
        ensure_private_dir(&dest_dir)?;
        let mut tmp = NamedTempFile::new_in(&dest_dir).map_err(|source| Error::IoPath {
            path: dest_dir.clone(),
            source,
        })?;
        tmp.as_file()
            .set_permissions(Permissions::from_mode(FILE_MODE))
            .map_err(|source| Error::IoPath {
                path: dest_dir.clone(),
                source,
            })?;

        let mut hasher = Sha256::new();
        let mut buf = [0u8; CHUNK_SIZE];
        let mut copied = 0usize;
        loop {
            let n = src.read(&mut buf).map_err(|source| Error::IoPath {
                path: target.to_path_buf(),
                source,
            })?;
            if n == 0 {
                break;
            }
            copied = copied.saturating_add(n);
            if copied > max_bytes {
                return Err(Error::InvalidArgs {
                    tool: "backup".into(),
                    message: format!(
                        "existing file '{}' grew past {max_bytes}-byte backup limit",
                        target.display()
                    ),
                });
            }
            hasher.update(&buf[..n]);
            tmp.write_all(&buf[..n]).map_err(|source| Error::IoPath {
                path: dest_dir.clone(),
                source,
            })?;
        }
        tmp.as_file().sync_all().map_err(|source| Error::IoPath {
            path: dest_dir.clone(),
            source,
        })?;

        let digest = hasher.finalize();
        let mut prefix = String::with_capacity(8);
        for b in &digest[..4] {
            let _ = write!(&mut prefix, "{b:02x}");
        }
        let file_name = target
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("file");
        let dest_path = dest_dir.join(format!("{prefix}-{file_name}"));
        tmp.persist(&dest_path).map_err(|e| Error::IoPath {
            path: dest_path.clone(),
            source: e.error,
        })?;
        persisted_path = Some(dest_path.clone());

        let mut entries = read_manifest(backup_dir)?;
        entries.push(ManifestEntry {
            timestamp: now.to_rfc3339(),
            original_path: target.display().to_string(),
            backup_path: dest_path.display().to_string(),
        });
        let retained = evict_entries(
            backup_dir,
            entries,
            now,
            DEFAULT_MAX_BACKUPS,
            DEFAULT_BACKUP_TTL_DAYS,
        )?;
        write_manifest(backup_dir, &retained)?;
        Ok(dest_path)
    })();

    match res {
        Ok(dest_path) => Ok(Some(dest_path)),
        Err(err) => {
            // Best-effort cleanup so a copy/persist/manifest failure does not orphan files or dirs.
            if let Some(path) = persisted_path {
                let _ = fs::remove_file(path);
            }
            let _ = fs::remove_dir(&dest_dir);
            Err(err)
        }
    }
}

/// Prunes snapshots older than `ttl_days` or exceeding the newest `max_backups` entries (pass `0`
/// to purge all tracked snapshots), returning an error if eviction fails.
pub fn prune_backups(
    backup_dir: &Path,
    now: DateTime<Utc>,
    max_backups: usize,
    ttl_days: i64,
) -> Result<()> {
    if !backup_dir.exists() {
        return Ok(());
    }
    let _lock = BackupLock::acquire(backup_dir)?;
    let entries = read_manifest(backup_dir)?;
    let retained = evict_entries(backup_dir, entries, now, max_backups, ttl_days)?;
    write_manifest(backup_dir, &retained)
}

fn read_manifest(backup_dir: &Path) -> Result<Vec<ManifestEntry>> {
    let manifest_path = backup_dir.join(MANIFEST_FILE);
    let raw = match fs::read_to_string(&manifest_path) {
        Ok(s) => s,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(Vec::new()),
        Err(source) => {
            return Err(Error::IoPath {
                path: manifest_path,
                source,
            });
        }
    };
    let mut out = Vec::new();
    for (idx, line) in raw.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        // Fail closed on malformed lines instead of silently dropping them and orphaning files.
        let entry =
            serde_json::from_str::<ManifestEntry>(line).map_err(|_| Error::InvalidArgs {
                tool: "backup".into(),
                message: format!("malformed backup manifest entry on line {}", idx + 1),
            })?;
        out.push(entry);
    }
    Ok(out)
}

fn evict_entries(
    backup_dir: &Path,
    entries: Vec<ManifestEntry>,
    now: DateTime<Utc>,
    max_backups: usize,
    ttl_days: i64,
) -> Result<Vec<ManifestEntry>> {
    let canon_backup_dir = fs::canonicalize(backup_dir).map_err(|source| Error::IoPath {
        path: backup_dir.to_path_buf(),
        source,
    })?;
    let cutoff = now - Duration::days(ttl_days.max(0));
    let mut fresh: Vec<(DateTime<Utc>, ManifestEntry)> = Vec::new();
    let mut expired = Vec::new();

    for entry in entries {
        match DateTime::parse_from_rfc3339(&entry.timestamp) {
            Ok(ts) => {
                let utc = ts.with_timezone(&Utc);
                if utc >= cutoff {
                    fresh.push((utc, entry));
                } else {
                    expired.push(entry);
                }
            }
            Err(_) => expired.push(entry),
        }
    }

    // Sort by parsed timestamp so clock steps or out-of-order entries still evict oldest first.
    fresh.sort_by_key(|(ts, _)| *ts);

    let overflow = fresh.len().saturating_sub(max_backups);
    let mut retained = Vec::with_capacity(fresh.len() - overflow);
    for (idx, (_, entry)) in fresh.into_iter().enumerate() {
        if idx < overflow {
            expired.push(entry);
        } else {
            retained.push(entry);
        }
    }

    let retained_raw: HashSet<&str> = retained.iter().map(|e| e.backup_path.as_str()).collect();
    let retained_canon: HashSet<PathBuf> = retained
        .iter()
        .filter_map(|e| fs::canonicalize(&e.backup_path).ok())
        .collect();

    for entry in expired {
        if retained_raw.contains(entry.backup_path.as_str()) {
            continue;
        }
        let snap = PathBuf::from(&entry.backup_path);
        let Some(resolved) = resolve_evictable_snapshot(&snap, &canon_backup_dir)? else {
            continue;
        };
        if retained_canon.contains(&resolved) {
            continue;
        }
        match fs::remove_file(&resolved) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(source) => {
                return Err(Error::IoPath {
                    path: resolved,
                    source,
                });
            }
        }
        if let Some(parent) = resolved.parent()
            && parent != canon_backup_dir
            && parent.starts_with(&canon_backup_dir)
        {
            match fs::remove_dir(parent) {
                Ok(()) => {}
                Err(e)
                    if matches!(e.kind(), ErrorKind::NotFound | ErrorKind::DirectoryNotEmpty) => {}
                Err(source) => {
                    return Err(Error::IoPath {
                        path: parent.to_path_buf(),
                        source,
                    });
                }
            }
        }
    }

    let retained_dirs: HashSet<PathBuf> = retained_canon
        .iter()
        .filter_map(|p| p.parent().map(Path::to_path_buf))
        .collect();
    sweep_untracked_expired(&canon_backup_dir, &retained_dirs, cutoff)?;
    Ok(retained)
}

/// Removes untracked timestamp-prefixed snapshot directories older than `cutoff` (for example,
/// left behind after a crash between `persist` and `write_manifest`). Never follows symlinks.
fn sweep_untracked_expired(
    canon_backup_dir: &Path,
    retained_dirs: &HashSet<PathBuf>,
    cutoff: DateTime<Utc>,
) -> Result<()> {
    let read_dir = fs::read_dir(canon_backup_dir).map_err(|source| Error::IoPath {
        path: canon_backup_dir.to_path_buf(),
        source,
    })?;
    for item in read_dir {
        let entry = item.map_err(|source| Error::IoPath {
            path: canon_backup_dir.to_path_buf(),
            source,
        })?;
        let ft = match entry.file_type() {
            Ok(ft) => ft,
            Err(e) if e.kind() == ErrorKind::NotFound => continue,
            Err(source) => {
                return Err(Error::IoPath {
                    path: entry.path(),
                    source,
                });
            }
        };
        if !ft.is_dir() {
            continue;
        }
        let path = entry.path();
        if retained_dirs.contains(&path) {
            continue;
        }
        let Some(name) = entry.file_name().to_str().map(str::to_string) else {
            continue;
        };
        let Some(ts) = parse_snapshot_dir_timestamp(&name) else {
            continue;
        };
        if ts >= cutoff {
            continue;
        }
        let children = fs::read_dir(&path).map_err(|source| Error::IoPath {
            path: path.clone(),
            source,
        })?;
        for child in children {
            let child = child.map_err(|source| Error::IoPath {
                path: path.clone(),
                source,
            })?;
            let cft = match child.file_type() {
                Ok(cft) => cft,
                Err(e) if e.kind() == ErrorKind::NotFound => continue,
                Err(source) => {
                    return Err(Error::IoPath {
                        path: child.path(),
                        source,
                    });
                }
            };
            if cft.is_file() || cft.is_symlink() {
                match fs::remove_file(child.path()) {
                    Ok(()) => {}
                    Err(e) if e.kind() == ErrorKind::NotFound => {}
                    Err(source) => {
                        return Err(Error::IoPath {
                            path: child.path(),
                            source,
                        });
                    }
                }
            }
        }
        match fs::remove_dir(&path) {
            Ok(()) => {}
            Err(e) if e.kind() == ErrorKind::NotFound => {}
            Err(source) => return Err(Error::IoPath { path, source }),
        }
    }
    Ok(())
}

fn parse_snapshot_dir_timestamp(name: &str) -> Option<DateTime<Utc>> {
    // Matches the leading `YYYYMMDDTHHMMSS` prefix of `20261218T102211.402198000Z-3`.
    let prefix = name.get(..15)?;
    let naive = NaiveDateTime::parse_from_str(prefix, "%Y%m%dT%H%M%S").ok()?;
    Some(naive.and_utc())
}

/// Ensures `snap` exists and is a regular file (not a symlink or directory) stored directly inside
/// a subdirectory of `canon_backup_dir` (protecting top-level `.lock`, `manifest.jsonl`, and temp
/// files). Returns `Ok(None)` when `snap` is already missing.
fn resolve_evictable_snapshot(snap: &Path, canon_backup_dir: &Path) -> Result<Option<PathBuf>> {
    let meta = match fs::symlink_metadata(snap) {
        Ok(m) => m,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(source) => {
            return Err(Error::IoPath {
                path: snap.to_path_buf(),
                source,
            });
        }
    };
    if !meta.file_type().is_file() {
        return Err(Error::Policy(format!(
            "refusing to evict non-regular backup path '{}'",
            snap.display()
        )));
    }
    let Some(parent) = snap.parent() else {
        return Err(Error::Policy(format!(
            "refusing to evict backup path '{}' without parent",
            snap.display()
        )));
    };
    let canon_parent = fs::canonicalize(parent).map_err(|source| Error::IoPath {
        path: parent.to_path_buf(),
        source,
    })?;
    if canon_parent == canon_backup_dir || canon_parent.parent() != Some(canon_backup_dir) {
        return Err(Error::Policy(format!(
            "refusing to evict backup path '{}' outside a snapshot subdirectory",
            snap.display()
        )));
    }
    let Some(name) = snap.file_name() else {
        return Err(Error::Policy(format!(
            "refusing to evict invalid backup path '{}'",
            snap.display()
        )));
    };
    Ok(Some(canon_parent.join(name)))
}

fn write_manifest(backup_dir: &Path, entries: &[ManifestEntry]) -> Result<()> {
    let manifest_path = backup_dir.join(MANIFEST_FILE);
    let mut tmp = NamedTempFile::new_in(backup_dir).map_err(|source| Error::IoPath {
        path: backup_dir.to_path_buf(),
        source,
    })?;
    tmp.as_file()
        .set_permissions(Permissions::from_mode(FILE_MODE))
        .map_err(|source| Error::IoPath {
            path: manifest_path.clone(),
            source,
        })?;
    for entry in entries {
        serde_json::to_writer(&mut tmp, entry)?;
        writeln!(tmp).map_err(|source| Error::IoPath {
            path: manifest_path.clone(),
            source,
        })?;
    }
    tmp.as_file().sync_all().map_err(|source| Error::IoPath {
        path: manifest_path.clone(),
        source,
    })?;
    tmp.persist(&manifest_path).map_err(|e| Error::IoPath {
        path: manifest_path,
        source: e.error,
    })?;
    Ok(())
}

fn ensure_private_dir(dir: &Path) -> Result<()> {
    DirBuilder::new()
        .recursive(true)
        .mode(DIR_MODE)
        .create(dir)
        .map_err(|source| Error::IoPath {
            path: dir.to_path_buf(),
            source,
        })?;
    fs::set_permissions(dir, Permissions::from_mode(DIR_MODE)).map_err(|source| Error::IoPath {
        path: dir.to_path_buf(),
        source,
    })?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::symlink;
    use tempfile::tempdir;

    #[test]
    fn snapshots_with_private_permissions_and_enforces_limit_and_file_type() {
        let tmp = tempdir().unwrap();
        let backups = tmp.path().join("backups");
        let file = tmp.path().join("note.txt");
        assert!(
            snapshot_before_write(&backups, &file, 1024)
                .unwrap()
                .is_none()
        );

        fs::write(&file, "original").unwrap();
        let snap = snapshot_before_write(&backups, &file, 1024)
            .unwrap()
            .unwrap();
        assert_eq!(fs::read_to_string(&snap).unwrap(), "original");
        assert_eq!(
            fs::metadata(&backups).unwrap().permissions().mode() & 0o777,
            0o700
        );
        assert_eq!(
            fs::metadata(&snap).unwrap().permissions().mode() & 0o777,
            0o600
        );
        assert_eq!(
            fs::metadata(backups.join("manifest.jsonl"))
                .unwrap()
                .permissions()
                .mode()
                & 0o777,
            0o600
        );

        let manifest = fs::read_to_string(backups.join("manifest.jsonl")).unwrap();
        assert!(manifest.contains("note.txt"));
        assert!(manifest.contains(&snap.display().to_string()));

        assert!(snapshot_before_write(&backups, &file, 4).is_err());
        let link = tmp.path().join("link.txt");
        symlink(&file, &link).unwrap();
        assert!(snapshot_before_write(&backups, &link, 1024).is_err());
    }

    #[test]
    fn prunes_by_count_and_ttl() {
        let tmp = tempdir().unwrap();
        let backups = tmp.path().join("backups");
        let file = tmp.path().join("data.txt");

        fs::write(&file, "v1").unwrap();
        let s1 = snapshot_before_write(&backups, &file, 1024)
            .unwrap()
            .unwrap();
        fs::write(&file, "v2").unwrap();
        let s2 = snapshot_before_write(&backups, &file, 1024)
            .unwrap()
            .unwrap();
        fs::write(&file, "v3").unwrap();
        let s3 = snapshot_before_write(&backups, &file, 1024)
            .unwrap()
            .unwrap();

        prune_backups(&backups, Utc::now(), 1, 7).unwrap();
        assert!(!s1.exists());
        assert!(!s2.exists());
        assert!(s3.exists());
        assert_eq!(read_manifest(&backups).unwrap().len(), 1);

        // TTL expiry removes the last entry too.
        prune_backups(&backups, Utc::now() + Duration::days(8), 10, 7).unwrap();
        assert!(!s3.exists());
        assert!(read_manifest(&backups).unwrap().is_empty());
    }

    #[test]
    fn rapid_identical_snapshots_are_distinct_and_eviction_sorts_and_confines_paths() {
        let tmp = tempdir().unwrap();
        let backups = tmp.path().join("backups");
        let file = tmp.path().join("same.txt");
        let victim = tmp.path().join("outside_victim.txt");
        fs::write(&file, "identical").unwrap();
        fs::write(&victim, "keep me").unwrap();

        let a = snapshot_before_write(&backups, &file, 1024)
            .unwrap()
            .unwrap();
        let b = snapshot_before_write(&backups, &file, 1024)
            .unwrap()
            .unwrap();
        assert_ne!(a, b);
        prune_backups(&backups, Utc::now(), 1, 7).unwrap();
        assert!(!a.exists());
        assert!(b.exists());

        // Out-of-order timestamps evict the oldest parsed timestamp, and duplicate retained paths
        // are not unlinked.
        let older_ts = (Utc::now() - Duration::hours(2)).to_rfc3339();
        let newer_ts = (Utc::now() - Duration::hours(1)).to_rfc3339();
        let newest_ts = Utc::now().to_rfc3339();
        let shared = backups.join("20990101T000000.000000000Z-1/shared.txt");
        let old_snap = backups.join("20990101T000000.000000000Z-2/old.txt");
        fs::create_dir_all(shared.parent().unwrap()).unwrap();
        fs::create_dir_all(old_snap.parent().unwrap()).unwrap();
        fs::write(&shared, "shared").unwrap();
        fs::write(&old_snap, "old").unwrap();
        write_manifest(
            &backups,
            &[
                ManifestEntry {
                    timestamp: newest_ts,
                    original_path: file.display().to_string(),
                    backup_path: shared.display().to_string(),
                },
                ManifestEntry {
                    timestamp: older_ts,
                    original_path: file.display().to_string(),
                    backup_path: old_snap.display().to_string(),
                },
                ManifestEntry {
                    timestamp: newer_ts,
                    original_path: file.display().to_string(),
                    backup_path: shared.display().to_string(),
                },
            ],
        )
        .unwrap();
        prune_backups(&backups, Utc::now(), 1, 7).unwrap();
        assert!(!old_snap.exists());
        assert!(shared.exists());

        // Tampered manifest pointing outside `backup_dir` fails closed and preserves `victim`.
        write_manifest(
            &backups,
            &[ManifestEntry {
                timestamp: "2000-01-01T00:00:00Z".into(),
                original_path: file.display().to_string(),
                backup_path: victim.display().to_string(),
            }],
        )
        .unwrap();
        let err = prune_backups(&backups, Utc::now(), 10, 7).unwrap_err();
        assert!(matches!(err, Error::Policy(_)));
        assert!(victim.exists());

        // Symlink inside `backup_dir` pointing to `victim` is also rejected.
        let link = backups.join("evil_link");
        symlink(&victim, &link).unwrap();
        write_manifest(
            &backups,
            &[ManifestEntry {
                timestamp: "2000-01-01T00:00:00Z".into(),
                original_path: file.display().to_string(),
                backup_path: link.display().to_string(),
            }],
        )
        .unwrap();
        let err = prune_backups(&backups, Utc::now(), 10, 7).unwrap_err();
        assert!(matches!(err, Error::Policy(_)));
        assert!(victim.exists());

        // Malformed manifest fails closed without overwriting `manifest.jsonl`.
        let manifest_path = backups.join(MANIFEST_FILE);
        fs::write(&manifest_path, "{not-json}\n").unwrap();
        assert!(matches!(
            prune_backups(&backups, Utc::now(), 10, 7),
            Err(Error::InvalidArgs { .. })
        ));
        assert_eq!(fs::read_to_string(&manifest_path).unwrap(), "{not-json}\n");

        // Untracked expired snapshot directories are swept while fresh ones remain.
        write_manifest(&backups, &[]).unwrap();
        let orphan_old = backups.join("20000101T000000.000000000Z-99");
        let orphan_new = backups.join("20990101T000000.000000000Z-99");
        fs::create_dir_all(&orphan_old).unwrap();
        fs::create_dir_all(&orphan_new).unwrap();
        fs::write(orphan_old.join("stale.txt"), "old").unwrap();
        symlink(&victim, orphan_old.join("dangling_or_ext")).unwrap();
        fs::write(orphan_new.join("fresh.txt"), "new").unwrap();
        prune_backups(&backups, Utc::now(), 10, 7).unwrap();
        assert!(!orphan_old.exists());
        assert!(victim.exists());
        assert!(orphan_new.exists());

        // Tampered manifest pointing to top-level `.lock` fails closed and preserves `.lock`.
        let lock_path = backups.join(LOCK_FILE);
        write_manifest(
            &backups,
            &[ManifestEntry {
                timestamp: "2000-01-01T00:00:00Z".into(),
                original_path: file.display().to_string(),
                backup_path: lock_path.display().to_string(),
            }],
        )
        .unwrap();
        let err = prune_backups(&backups, Utc::now(), 10, 7).unwrap_err();
        assert!(matches!(err, Error::Policy(_)));
        assert!(lock_path.exists());

        // Expired orphan directory containing a nested subdirectory surfaces an error.
        write_manifest(&backups, &[]).unwrap();
        let orphan_nested = backups.join("20000101T000000.000000000Z-100");
        fs::create_dir_all(orphan_nested.join("sub")).unwrap();
        assert!(prune_backups(&backups, Utc::now(), 10, 7).is_err());
    }
}
