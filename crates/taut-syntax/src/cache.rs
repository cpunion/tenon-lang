//! Unified Go-style shared build/verification cache root and two-tier async LRU GC.
//!
//! Layout under `cache_root()` (`TAUT_CACHE_DIR` or OS user cache dir):
//! - macOS:   `~/Library/Caches/taut` (or `$XDG_CACHE_HOME/taut` if set)
//! - Linux:   `$XDG_CACHE_HOME/taut` or `~/.cache/taut`
//! - Windows: `%LOCALAPPDATA%\taut\cache`
//!
//! Subdirectories (all content-addressed and safely shared across projects/worktrees):
//! - `build/`  : LLVM AOT `.o`, `rt_*.o`, `csrc_*.o`, `bin_*.out`, `fastbin_v1_*.{out,meta}`
//! - `verify/` : `verify_v*`, `fn_v*`, `mc_v*` incremental proof & model-check shards
//! - `smt/`    : `vc_cache_v*.tsv` Z3 verification-condition cache
//! - `gpu/`    : `gpu_autotune_v1.json` physical GPU Tile-IR schedule cache
//!
//! Eviction policy (designed so unchanged stable packages are NEVER needlessly recompiled):
//! 1. Orphan temp cleanup (`*_tmp_*`, `*.tmp`, `*.ll` older than `orphan_tmp_min_age`).
//! 2. **Tier 1 — Per-package/unit version cap** (`keep_versions`, default 2):
//!    Filenames using `<bucket>__<content_hash>.<ext>` are grouped by `(dir, bucket)` and
//!    paired by version stem (e.g., `.out` + `.meta`). Only the `K` most-recently-used versions
//!    per bucket are kept; older superseded edits are evicted first while untouched stable
//!    packages (`<= K` versions) remain 100% intact.
//! 3. **Tier 2 — Cold expiry** (`max_age`, default 30 days untouched via `touch_if_stale`).
//! 4. **Tier 3 — Global access-LRU safety cap** (`max_bytes`, default 1024 MiB -> trim to 80%):
//!    Only runs if total size still exceeds `max_bytes`. Evicts secondary backup versions
//!    (`rank >= 1`) across all buckets first, and only evicts a bucket's sole active version
//!    (`rank == 0`, oldest-accessed first) if active versions alone exceed the budget.

use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

/// Default total cache budget (1024 MiB = 1 GiB). Override via `TAUT_CACHE_MAX_MB`.
pub const DEFAULT_CACHE_MAX_MB: u64 = 1024;
/// Default number of recent versions kept per logical package/unit/function bucket once idle
/// past `active_grace_age`. Keeping 2 versions keeps `main` <-> feature branch switches warm.
/// Override via `TAUT_CACHE_KEEP_VERSIONS`.
pub const DEFAULT_KEEP_VERSIONS_PER_BUCKET: usize = 2;
/// Burst version cap per bucket for actively accessed versions within `active_grace_age` (24h).
/// Allows 3–8 active repos/branches/versions to coexist with zero thrashing while still capping
/// heavy same-day edit-by-edit churn. Override via `TAUT_CACHE_BURST_KEEP_VERSIONS`.
pub const DEFAULT_BURST_KEEP_VERSIONS: usize = 8;
/// Working-set grace window (24 hours): superseded versions accessed more recently than this are
/// retained up to `burst_keep_versions` as long as total cache size stays under `max_bytes`.
/// Override via `TAUT_CACHE_GRACE_HOURS`.
pub const DEFAULT_ACTIVE_GRACE_HOURS: u64 = 24;
/// Default max untouched age (30 days) for cold entries. Override via `TAUT_CACHE_MAX_AGE_DAYS`.
pub const DEFAULT_CACHE_MAX_AGE_DAYS: u64 = 30;
/// Default low-watermark percentage when trimming an over-budget cache (80%).
pub const DEFAULT_LOW_WATERMARK_PCT: u64 = 80;
/// Default minimum cooldown between automatic background GC triggers (10 minutes).
/// Override via `TAUT_CACHE_GC_INTERVAL_SECS`.
pub const DEFAULT_GC_INTERVAL_SECS: u64 = 600;
/// Minimum age before a cache hit refreshes file `mtime` (1 hour, avoids hot write amplification).
pub const LRU_TOUCH_INTERVAL: Duration = Duration::from_secs(3600);
/// Minimum age before an orphan `*_tmp_*`/`*.tmp`/`*.ll` file is considered abandoned by background GC.
pub const BACKGROUND_ORPHAN_TMP_MIN_AGE: Duration = Duration::from_secs(3600);
/// Lock files older than this are treated as stale (from a crashed GC process) and reclaimed.
pub const STALE_LOCK_AGE: Duration = Duration::from_secs(600);

const GC_LOCK_NAME: &str = ".gc.lock";
const GC_STAMP_NAME: &str = ".gc_stamp";

/// Returns whether disk caching is globally disabled via `TAUT_NO_CACHE=1` or `TAUT_NO_DISK_CACHE=1`.
pub fn disk_cache_disabled() -> bool {
    #[cfg(target_arch = "wasm32")]
    {
        true
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        std::env::var("TAUT_NO_CACHE").is_ok_and(|v| v == "1")
            || std::env::var("TAUT_NO_DISK_CACHE").is_ok_and(|v| v == "1")
    }
}

/// Returns the unified Go-style shared Taut cache root directory.
///
/// Resolution order:
/// 1. `TAUT_CACHE_DIR` (if set and non-empty)
/// 2. OS standard user cache dir:
///    - macOS: `$XDG_CACHE_HOME/taut` (if set) else `$HOME/Library/Caches/taut`
///    - Linux/Unix: `$XDG_CACHE_HOME/taut` else `$HOME/.cache/taut`
///    - Windows: `%LOCALAPPDATA%\taut\cache` else `%USERPROFILE%\AppData\Local\taut\cache`
/// 3. Fallback: `<temp_dir>/taut-cache`
pub fn cache_root() -> PathBuf {
    #[cfg(target_arch = "wasm32")]
    {
        return PathBuf::from(".taut-cache");
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        if let Ok(d) = std::env::var("TAUT_CACHE_DIR") {
            let trimmed = d.trim();
            if !trimmed.is_empty() {
                return PathBuf::from(trimmed);
            }
        }
        #[cfg(target_os = "macos")]
        {
            if let Ok(xdg) = std::env::var("XDG_CACHE_HOME") {
                let trimmed = xdg.trim();
                if !trimmed.is_empty() {
                    return PathBuf::from(trimmed).join("taut");
                }
            }
            if let Ok(home) = std::env::var("HOME") {
                let trimmed = home.trim();
                if !trimmed.is_empty() {
                    return PathBuf::from(trimmed)
                        .join("Library")
                        .join("Caches")
                        .join("taut");
                }
            }
        }
        #[cfg(target_os = "windows")]
        {
            if let Ok(local) = std::env::var("LOCALAPPDATA") {
                let trimmed = local.trim();
                if !trimmed.is_empty() {
                    return PathBuf::from(trimmed).join("taut").join("cache");
                }
            }
            if let Ok(profile) = std::env::var("USERPROFILE") {
                let trimmed = profile.trim();
                if !trimmed.is_empty() {
                    return PathBuf::from(trimmed)
                        .join("AppData")
                        .join("Local")
                        .join("taut")
                        .join("cache");
                }
            }
        }
        #[cfg(all(not(target_os = "macos"), not(target_os = "windows")))]
        {
            if let Ok(xdg) = std::env::var("XDG_CACHE_HOME") {
                let trimmed = xdg.trim();
                if !trimmed.is_empty() {
                    return PathBuf::from(trimmed).join("taut");
                }
            }
            if let Ok(home) = std::env::var("HOME") {
                let trimmed = home.trim();
                if !trimmed.is_empty() {
                    return PathBuf::from(trimmed).join(".cache").join("taut");
                }
            }
        }
        std::env::temp_dir().join("taut-cache")
    }
}

/// Shared LLVM AOT object & whole-build binary cache (`TAUT_BUILD_CACHE_DIR` or `<cache_root>/build`).
pub fn build_cache_dir() -> PathBuf {
    #[cfg(not(target_arch = "wasm32"))]
    if let Ok(d) = std::env::var("TAUT_BUILD_CACHE_DIR") {
        let trimmed = d.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    cache_root().join("build")
}

/// Shared verification & incremental proof shard cache (`<cache_root>/verify`).
pub fn verify_cache_dir() -> PathBuf {
    cache_root().join("verify")
}

/// Shared SMT verification-condition cache (`<cache_root>/smt`).
pub fn smt_cache_dir() -> PathBuf {
    cache_root().join("smt")
}

/// Shared GPU Tile-IR hardware autotune cache (`<cache_root>/gpu`).
pub fn gpu_cache_dir() -> PathBuf {
    cache_root().join("gpu")
}

/// Computes a short deterministic 8-hex-char FNV-1a 64-bit tag (zero external deps).
pub fn short_stable_tag(input: &str) -> String {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in input.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    format!("{:08x}", (h ^ (h >> 32)) as u32)
}

/// Builds a filesystem-safe, collision-resistant logical bucket slug combining a short
/// human-readable label with an 8-hex-char stable hash of `canonical_identity`.
/// Never contains `"__"` so `<bucket>__<content_hash>.<ext>` parsing is unambiguous.
pub fn bucket_slug(readable_label: &str, canonical_identity: &str) -> String {
    let mut clean = String::with_capacity(24);
    let mut prev_us = false;
    for ch in readable_label.chars() {
        if clean.len() >= 20 {
            break;
        }
        if ch.is_ascii_alphanumeric() || ch == '-' {
            clean.push(ch.to_ascii_lowercase());
            prev_us = false;
        } else if !prev_us && !clean.is_empty() {
            clean.push('_');
            prev_us = true;
        }
    }
    let clean = clean.trim_matches('_');
    let stem = if clean.is_empty() { "pkg" } else { clean };
    format!("{}_{}", stem, short_stable_tag(canonical_identity))
}

/// Refreshes a cached file's `mtime` to `now` at most once per `LRU_TOUCH_INTERVAL` (1 hour)
/// so true access-based LRU keeps actively used stable packages hot without write amplification.
pub fn touch_if_stale(path: &Path) {
    #[cfg(not(target_arch = "wasm32"))]
    touch_if_older_than(path, LRU_TOUCH_INTERVAL);
    #[cfg(target_arch = "wasm32")]
    let _ = path;
}

#[cfg(not(target_arch = "wasm32"))]
pub fn touch_if_older_than(path: &Path, min_interval: Duration) {
    let Ok(meta) = fs::metadata(path) else {
        return;
    };
    let Ok(mtime) = meta.modified() else {
        return;
    };
    let now = SystemTime::now();
    if now.duration_since(mtime).unwrap_or(Duration::ZERO) >= min_interval {
        if let Ok(file) = OpenOptions::new().write(true).open(path) {
            let _ = file.set_modified(now);
        }
    }
}

/// Eviction policy for `prune_cache_tree`.
#[derive(Debug, Clone)]
pub struct GcPolicy {
    /// Total byte cap across the pruned directory tree.
    pub max_bytes: u64,
    /// Target low-watermark percentage (`1..=100`) when trimming after exceeding `max_bytes`.
    pub low_watermark_pct: u64,
    /// Steady-state max versions retained per logical `<bucket>__<hash>` group once versions age
    /// past `active_grace_age` (`None` disables Tier 1).
    pub keep_versions_per_bucket: Option<usize>,
    /// Hard burst cap per bucket for versions accessed within `active_grace_age` (prevents
    /// unbounded same-day edit churn while keeping 3–8 active repos/branches thrash-free).
    pub burst_keep_versions: Option<usize>,
    /// Working-set grace period protecting recently accessed multi-branch/multi-repo variants
    /// from Tier-1 eviction when total cache size is still below `max_bytes`.
    pub active_grace_age: Duration,
    /// Max untouched age before cold entries are expired (`None` disables Tier 2).
    pub max_age: Option<Duration>,
    /// Minimum age before orphan `*_tmp_*` / `*.tmp` / `*.ll` files are removed.
    pub orphan_tmp_min_age: Duration,
}

impl GcPolicy {
    /// Default policy for automatic background GC (reads optional env overrides).
    pub fn from_env_background() -> Self {
        let max_mb = std::env::var("TAUT_CACHE_MAX_MB")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .unwrap_or(DEFAULT_CACHE_MAX_MB);
        let keep_versions = std::env::var("TAUT_CACHE_KEEP_VERSIONS")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(DEFAULT_KEEP_VERSIONS_PER_BUCKET)
            .max(1);
        let burst_keep = std::env::var("TAUT_CACHE_BURST_KEEP_VERSIONS")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(DEFAULT_BURST_KEEP_VERSIONS)
            .max(keep_versions);
        let grace_hours = std::env::var("TAUT_CACHE_GRACE_HOURS")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .unwrap_or(DEFAULT_ACTIVE_GRACE_HOURS);
        let max_age_days = std::env::var("TAUT_CACHE_MAX_AGE_DAYS")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .unwrap_or(DEFAULT_CACHE_MAX_AGE_DAYS);
        Self {
            max_bytes: max_mb.saturating_mul(1024 * 1024),
            low_watermark_pct: DEFAULT_LOW_WATERMARK_PCT,
            keep_versions_per_bucket: Some(keep_versions),
            burst_keep_versions: Some(burst_keep),
            active_grace_age: Duration::from_secs(grace_hours.saturating_mul(3600)),
            max_age: if max_age_days == 0 {
                None
            } else {
                Some(Duration::from_secs(max_age_days.saturating_mul(86_400)))
            },
            orphan_tmp_min_age: BACKGROUND_ORPHAN_TMP_MIN_AGE,
        }
    }

    /// Manual strict byte-budget policy (used by `taut cache gc --max-mb N` and `prune_build_cache`).
    pub fn manual_budget(max_bytes: u64, keep_versions_per_bucket: Option<usize>) -> Self {
        Self {
            max_bytes,
            low_watermark_pct: 100,
            keep_versions_per_bucket,
            burst_keep_versions: keep_versions_per_bucket,
            active_grace_age: Duration::ZERO,
            max_age: None,
            orphan_tmp_min_age: Duration::ZERO,
        }
    }
}

/// Summary statistics returned by `prune_cache_tree`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GcStats {
    pub removed_files: usize,
    pub freed_bytes: u64,
    pub superseded_removed: usize,
    pub expired_removed: usize,
    pub lru_removed: usize,
    pub remaining_files: usize,
    pub remaining_bytes: u64,
}

fn is_gc_control_file(name: &str) -> bool {
    name == GC_LOCK_NAME || name == GC_STAMP_NAME
}

fn is_preserved_pkg_subdir(name: &str) -> bool {
    matches!(name, "registry" | "git" | "pkg")
}

fn is_orphan_tmp_file(name: &str) -> bool {
    name.contains("_tmp_") || name.ends_with(".tmp") || name.ends_with(".ll")
}

/// Recursively computes `(file_count, total_bytes)` under `dir`, excluding internal `.gc.*` files.
pub fn cache_tree_stats(dir: &Path) -> (usize, u64) {
    fn walk(dir: &Path, is_root: bool, files: &mut usize, bytes: &mut u64) {
        let Ok(rd) = fs::read_dir(dir) else {
            return;
        };
        for ent in rd.flatten() {
            let p = ent.path();
            let name = ent.file_name();
            let fname = name.to_string_lossy();
            if is_root && (is_gc_control_file(&fname) || is_preserved_pkg_subdir(&fname)) {
                continue;
            }
            let Ok(ft) = ent.file_type() else {
                continue;
            };
            if ft.is_dir() {
                walk(&p, false, files, bytes);
            } else if ft.is_file() {
                *files += 1;
                *bytes += ent.metadata().map(|m| m.len()).unwrap_or(0);
            }
        }
    }
    let mut files = 0usize;
    let mut bytes = 0u64;
    walk(dir, true, &mut files, &mut bytes);
    (files, bytes)
}

#[derive(Debug, Clone)]
struct FileEntry {
    path: PathBuf,
    size: u64,
}

#[derive(Debug, Clone)]
struct VersionGroup {
    bucket_key: Option<(PathBuf, String)>,
    files: Vec<FileEntry>,
    total_size: u64,
    latest_mtime: SystemTime,
    /// `0` = newest/active version in its bucket; `>= 1` = secondary backup version.
    bucket_rank: usize,
}

/// Extracts `(Option<bucket>, version_stem)` from a cache filename.
/// Files following `<bucket>__<content_hash>.<ext>` share the same bucket and group paired
/// extensions (such as `fastbin_v1_app__<h>.out` and `.meta`) under the same `version_stem`.
fn parse_bucket_and_version(fname: &str) -> (Option<String>, String) {
    let stem = match fname.rsplit_once('.') {
        Some((s, _ext)) if !s.is_empty() => s,
        _ => fname,
    };
    if let Some((bucket, _hash)) = stem.split_once("__") {
        if !bucket.is_empty() {
            return (Some(bucket.to_string()), stem.to_string());
        }
    }
    (None, stem.to_string())
}

/// Performs two-tier cache eviction under `root`:
/// - Phase 0: Remove orphan temp files (`*_tmp_*`, `*.tmp`, `*.ll`) older than `orphan_tmp_min_age`.
/// - Phase 1: Per-bucket version cap (keep newest `K` versions per logical package/unit/fn bucket).
/// - Phase 2: Cold age expiration (`max_age`).
/// - Phase 3: Global access-LRU cap (`max_bytes` -> `low_watermark_pct`), evicting secondary
///   versions (`bucket_rank >= 1`) across all buckets before touching any sole active version.
/// - Phase 4: Prune empty subdirectories left behind.
pub fn prune_cache_tree(root: &Path, policy: &GcPolicy) -> Result<GcStats, String> {
    if !root.is_dir() {
        return Ok(GcStats::default());
    }
    let now = SystemTime::now();
    let mut stats = GcStats::default();
    let mut grouped: BTreeMap<(PathBuf, String), VersionGroup> = BTreeMap::new();

    fn collect(
        dir: &Path,
        root: &Path,
        is_root: bool,
        now: SystemTime,
        policy: &GcPolicy,
        stats: &mut GcStats,
        grouped: &mut BTreeMap<(PathBuf, String), VersionGroup>,
    ) -> Result<(), String> {
        let rd =
            fs::read_dir(dir).map_err(|e| format!("failed to read `{}`: {}", dir.display(), e))?;
        for ent in rd.flatten() {
            let p = ent.path();
            let name = ent.file_name();
            let fname = name.to_string_lossy();
            if is_root && (is_gc_control_file(&fname) || is_preserved_pkg_subdir(&fname)) {
                continue;
            }
            let Ok(ft) = ent.file_type() else {
                continue;
            };
            if ft.is_dir() {
                collect(&p, root, false, now, policy, stats, grouped)?;
                continue;
            }
            if !ft.is_file() {
                continue;
            }
            let Ok(meta) = ent.metadata() else {
                continue;
            };
            let sz = meta.len();
            let mtime = meta.modified().unwrap_or(SystemTime::UNIX_EPOCH);
            let age = now.duration_since(mtime).unwrap_or(Duration::ZERO);

            if is_orphan_tmp_file(&fname) {
                if age >= policy.orphan_tmp_min_age && fs::remove_file(&p).is_ok() {
                    stats.removed_files += 1;
                    stats.freed_bytes += sz;
                }
                continue;
            }

            let rel_dir = dir.strip_prefix(root).unwrap_or(Path::new("")).to_path_buf();
            let (bucket, version_stem) = parse_bucket_and_version(&fname);
            let group_key = (rel_dir.clone(), version_stem);
            let entry = grouped.entry(group_key).or_insert_with(|| VersionGroup {
                bucket_key: bucket.map(|b| (rel_dir, b)),
                files: Vec::new(),
                total_size: 0,
                latest_mtime: SystemTime::UNIX_EPOCH,
                bucket_rank: 0,
            });
            if mtime > entry.latest_mtime {
                entry.latest_mtime = mtime;
            }
            entry.total_size += sz;
            entry.files.push(FileEntry { path: p, size: sz });
        }
        Ok(())
    }

    collect(root, root, true, now, policy, &mut stats, &mut grouped)?;

    let remove_group = |grp: &VersionGroup, stats: &mut GcStats| -> u64 {
        let mut freed_here = 0u64;
        for f in &grp.files {
            if fs::remove_file(&f.path).is_ok() {
                stats.removed_files += 1;
                stats.freed_bytes += f.size;
                freed_here += f.size;
            }
        }
        freed_here
    };

    // Group versions by logical bucket to rank them newest -> oldest.
    let mut bucket_map: BTreeMap<(PathBuf, String), Vec<VersionGroup>> = BTreeMap::new();
    let mut unbucketed: Vec<VersionGroup> = Vec::new();
    for grp in grouped.into_values() {
        if let Some(bk) = grp.bucket_key.clone() {
            bucket_map.entry(bk).or_default().push(grp);
        } else {
            unbucketed.push(grp);
        }
    }

    let mut survivors: Vec<VersionGroup> = Vec::new();

    // Phase 1: Per-bucket version cap with working-set grace window & burst ceiling.
    //   - Always keeps newest `keep_k` versions (steady state).
    //   - Within `active_grace_age` (default 24h), retains up to `burst_k` (default 8) recently
    //     accessed variants so 3–8 active repos/branches never thrash while total size is under budget.
    //   - Evicts anything beyond `burst_k` immediately (bounds same-day edit churn) and evicts
    //     `rank >= keep_k` once idle past `active_grace_age`.
    for (_bk, mut versions) in bucket_map {
        versions.sort_by(|a, b| b.latest_mtime.cmp(&a.latest_mtime));
        for (rank, mut grp) in versions.into_iter().enumerate() {
            if let Some(keep_k) = policy.keep_versions_per_bucket {
                if rank >= keep_k {
                    let burst_k = policy.burst_keep_versions.unwrap_or(keep_k).max(keep_k);
                    let age = now.duration_since(grp.latest_mtime).unwrap_or(Duration::ZERO);
                    let outside_grace =
                        policy.active_grace_age.is_zero() || age >= policy.active_grace_age;
                    if rank >= burst_k || outside_grace {
                        let before = stats.removed_files;
                        remove_group(&grp, &mut stats);
                        stats.superseded_removed += stats.removed_files - before;
                        continue;
                    }
                }
            }
            grp.bucket_rank = rank;
            survivors.push(grp);
        }
    }
    survivors.extend(unbucketed);

    // Phase 2: Expire untouched cold entries older than `max_age`.
    if let Some(max_age) = policy.max_age {
        let mut fresh = Vec::with_capacity(survivors.len());
        for grp in survivors {
            let age = now.duration_since(grp.latest_mtime).unwrap_or(Duration::ZERO);
            if age > max_age {
                let before = stats.removed_files;
                remove_group(&grp, &mut stats);
                stats.expired_removed += stats.removed_files - before;
            } else {
                fresh.push(grp);
            }
        }
        survivors = fresh;
    }

    // Phase 3: Global access-LRU safety cap if total bytes still exceed `policy.max_bytes`.
    let mut total_bytes: u64 = survivors.iter().map(|g| g.total_size).sum();
    if total_bytes > policy.max_bytes {
        let target_bytes = if policy.max_bytes == 0 {
            0
        } else {
            let pct = policy.low_watermark_pct.clamp(1, 100);
            policy.max_bytes.saturating_mul(pct) / 100
        };
        // Strictly ordered 3-tier global budget eviction:
        //   tier 0: grace-retained superseded versions (`rank >= keep_k`)
        //   tier 1: secondary backup versions (`1 <= rank < keep_k`)
        //   tier 2: primary active versions (`rank == 0`), oldest-accessed first!
        let keep_k_for_tier = policy.keep_versions_per_bucket.unwrap_or(usize::MAX);
        survivors.sort_by(|a, b| {
            let tier = |g: &VersionGroup| -> u8 {
                if g.bucket_rank == 0 {
                    2
                } else if g.bucket_rank < keep_k_for_tier {
                    1
                } else {
                    0
                }
            };
            tier(a)
                .cmp(&tier(b))
                .then_with(|| a.latest_mtime.cmp(&b.latest_mtime))
        });
        let mut kept = Vec::with_capacity(survivors.len());
        for grp in survivors {
            if total_bytes > target_bytes {
                let before = stats.removed_files;
                let freed = remove_group(&grp, &mut stats);
                stats.lru_removed += stats.removed_files - before;
                total_bytes = total_bytes.saturating_sub(freed);
            } else {
                kept.push(grp);
            }
        }
        survivors = kept;
    }

    // Phase 4: Remove empty subdirectories (excluding `root` and package subdirs).
    prune_empty_subdirs(root, true);

    stats.remaining_files = survivors.iter().map(|g| g.files.len()).sum();
    stats.remaining_bytes = survivors.iter().map(|g| g.total_size).sum();
    Ok(stats)
}

fn prune_empty_subdirs(dir: &Path, is_root: bool) {
    let Ok(rd) = fs::read_dir(dir) else {
        return;
    };
    for ent in rd.flatten() {
        let Ok(ft) = ent.file_type() else {
            continue;
        };
        if !ft.is_dir() {
            continue;
        }
        let name = ent.file_name();
        let fname = name.to_string_lossy();
        if is_root && is_preserved_pkg_subdir(&fname) {
            continue;
        }
        let p = ent.path();
        prune_empty_subdirs(&p, false);
        let _ = fs::remove_dir(&p);
    }
}

/// RAII cross-process atomic lock guard for `<root>/.gc.lock`.
pub struct GcLockGuard {
    lock_path: PathBuf,
    stamp_path: PathBuf,
}

impl Drop for GcLockGuard {
    fn drop(&mut self) {
        let _ = write_gc_stamp(&self.stamp_path);
        let _ = fs::remove_file(&self.lock_path);
    }
}

fn write_gc_stamp(stamp_path: &Path) -> std::io::Result<()> {
    if let Some(parent) = stamp_path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    fs::write(stamp_path, format!("{}\n", std::process::id()))
}

/// Attempts to acquire `<root>/.gc.lock` atomically without blocking.
/// Reclaims stale lock files older than `stale_lock_age` from crashed processes.
pub fn try_acquire_gc_lock(root: &Path, stale_lock_age: Duration) -> Option<GcLockGuard> {
    let _ = fs::create_dir_all(root);
    let lock_path = root.join(GC_LOCK_NAME);
    let stamp_path = root.join(GC_STAMP_NAME);
    for attempt in 0..2 {
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&lock_path)
        {
            Ok(mut f) => {
                use std::io::Write;
                let _ = writeln!(f, "{}", std::process::id());
                return Some(GcLockGuard {
                    lock_path,
                    stamp_path,
                });
            }
            Err(_) if attempt == 0 => {
                // Reclaim stale lock if the previous GC process crashed.
                if let Ok(meta) = fs::metadata(&lock_path) {
                    if let Ok(mtime) = meta.modified() {
                        if SystemTime::now()
                            .duration_since(mtime)
                            .unwrap_or(Duration::ZERO)
                            >= stale_lock_age
                        {
                            let _ = fs::remove_file(&lock_path);
                            continue;
                        }
                    }
                }
                return None;
            }
            Err(_) => return None,
        }
    }
    None
}

/// Runs locked background-safe GC under `root`. Returns `Ok(None)` if another GC already holds
/// the lock; otherwise returns `Ok(Some(GcStats))`.
pub fn run_locked_gc(root: &Path, policy: &GcPolicy) -> Result<Option<GcStats>, String> {
    let Some(_guard) = try_acquire_gc_lock(root, STALE_LOCK_AGE) else {
        return Ok(None);
    };
    let stats = prune_cache_tree(root, policy)?;
    Ok(Some(stats))
}

/// Fast-path O(1) cooldown check (`< 0.05 ms` via single `stat` of `.gc_stamp`).
/// If cooldown has elapsed, optimistically updates `.gc_stamp` and returns `true` so only one
/// process spawns the detached background GC worker.
pub fn should_trigger_async_gc(root: &Path, interval: Duration) -> bool {
    if !root.is_dir() {
        return false;
    }
    let stamp = root.join(GC_STAMP_NAME);
    if let Ok(meta) = fs::metadata(&stamp) {
        if let Ok(mtime) = meta.modified() {
            if SystemTime::now()
                .duration_since(mtime)
                .unwrap_or(Duration::ZERO)
                < interval
            {
                return false;
            }
        }
    }
    // Optimistically claim this cooldown window so concurrent builds don't spawn duplicate GC workers.
    let _ = write_gc_stamp(&stamp);
    true
}

/// Spawns a detached zero-latency background `taut cache gc --background` child process after a
/// build or check completes, gated by `DEFAULT_GC_INTERVAL_SECS` (10 min).
///
/// - Disabled when `TAUT_NO_CACHE=1`, `TAUT_NO_DISK_CACHE=1`, or `TAUT_CACHE_NO_AUTO_GC=1`.
/// - Never calls `.wait()` — parent exits immediately with zero added compile latency.
pub fn maybe_spawn_async_gc(root: &Path) {
    #[cfg(target_arch = "wasm32")]
    {
        let _ = root;
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        if disk_cache_disabled()
            || std::env::var("TAUT_CACHE_NO_AUTO_GC").is_ok_and(|v| v == "1")
        {
            return;
        }
        let interval_secs = std::env::var("TAUT_CACHE_GC_INTERVAL_SECS")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .unwrap_or(DEFAULT_GC_INTERVAL_SECS);
        if !should_trigger_async_gc(root, Duration::from_secs(interval_secs)) {
            return;
        }
        let Ok(exe) = std::env::current_exe() else {
            return;
        };
        let mut cmd = std::process::Command::new(exe);
        cmd.args(["cache", "gc", "--background", "--dir"])
            .arg(root)
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null());
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            cmd.process_group(0);
        }
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            const DETACHED_PROCESS: u32 = 0x0000_0008;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            cmd.creation_flags(DETACHED_PROCESS | CREATE_NO_WINDOW);
        }
        // Intentionally drop Child handle without wait() so parent returns immediately.
        let _ = cmd.spawn();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn write_with_age(path: &Path, bytes: usize, age_secs: u64) {
        if let Some(p) = path.parent() {
            fs::create_dir_all(p).unwrap();
        }
        fs::write(path, vec![0xABu8; bytes]).unwrap();
        let ts = SystemTime::now()
            .checked_sub(Duration::from_secs(age_secs))
            .unwrap_or(SystemTime::UNIX_EPOCH);
        let f = OpenOptions::new().write(true).open(path).unwrap();
        f.set_modified(ts).unwrap();
    }

    #[test]
    fn per_bucket_version_lru_protects_unchanged_stable_packages() {
        let tmp = std::env::temp_dir().join(format!(
            "taut_cache_bucket_lru_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp);
        let build_dir = tmp.join("build");

        // Stable unchanged `std_deque` compiled 5 days ago (oldest mtime of all!)
        let stable_deque = build_dir.join("unit_deque_11223344_o3__aaaaaaaaaaaaaaaaaaaaaaaa.o");
        write_with_age(&stable_deque, 4096, 5 * 86_400);

        // Actively edited `main` compiled 5 times in the last hour
        let mut main_versions = Vec::new();
        for i in 0..5u64 {
            let p = build_dir.join(format!(
                "unit_main_deadbeef_o3__{:024x}.o",
                i + 1
            ));
            write_with_age(&p, 4096, (5 - i) * 60);
            main_versions.push(p);
        }

        // Paired fastbin `.out` + `.meta`: 3 versions -> keep latest 2 pairs, evict oldest pair together
        for i in 0..3u64 {
            let age = (3 - i) * 60;
            write_with_age(
                &build_dir.join(format!("fastbin_v1_app_o3__{:024x}.out", i + 1)),
                2048,
                age,
            );
            write_with_age(
                &build_dir.join(format!("fastbin_v1_app_o3__{:024x}.meta", i + 1)),
                64,
                age,
            );
        }

        let policy = GcPolicy {
            max_bytes: 1024 * 1024,
            low_watermark_pct: 80,
            keep_versions_per_bucket: Some(2),
            burst_keep_versions: Some(2),
            active_grace_age: Duration::ZERO,
            max_age: Some(Duration::from_secs(30 * 86_400)),
            orphan_tmp_min_age: Duration::ZERO,
        };
        let stats = prune_cache_tree(&tmp, &policy).unwrap();

        // Stable `std_deque` MUST survive even though it is days older than every `main` version!
        assert!(
            stable_deque.exists(),
            "unchanged stable package must NOT be evicted by edit churn in another package"
        );
        // Oldest 3 `main` versions evicted; newest 2 kept
        assert!(!main_versions[0].exists());
        assert!(!main_versions[1].exists());
        assert!(!main_versions[2].exists());
        assert!(main_versions[3].exists());
        assert!(main_versions[4].exists());
        // Oldest fastbin pair evicted together; newest 2 pairs kept together
        assert!(!build_dir.join(format!("fastbin_v1_app_o3__{:024x}.out", 1)).exists());
        assert!(!build_dir.join(format!("fastbin_v1_app_o3__{:024x}.meta", 1)).exists());
        assert!(build_dir.join(format!("fastbin_v1_app_o3__{:024x}.out", 2)).exists());
        assert!(build_dir.join(format!("fastbin_v1_app_o3__{:024x}.meta", 2)).exists());
        assert!(build_dir.join(format!("fastbin_v1_app_o3__{:024x}.out", 3)).exists());
        assert!(build_dir.join(format!("fastbin_v1_app_o3__{:024x}.meta", 3)).exists());
        assert_eq!(stats.superseded_removed, 5); // 3 main `.o` + 1 fastbin `.out` + 1 `.meta`

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn global_budget_evicts_secondary_versions_before_any_primary_active_version() {
        let tmp = std::env::temp_dir().join(format!(
            "taut_cache_primary_protect_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp);
        let build_dir = tmp.join("build");

        // Package A: sole active version, 10 days old (4096 B)
        let pkg_a_v1 = build_dir.join("unit_pkga_11111111_o3__aaaaaaaaaaaaaaaaaaaaaaaa.o");
        write_with_age(&pkg_a_v1, 4096, 10 * 86_400);

        // Package B: 2 versions (v1 backup 2 min old, v2 active 1 min old; 4096 B each)
        let pkg_b_v1 = build_dir.join("unit_pkgb_22222222_o3__bbbbbbbbbbbbbbbbbbbbbbbb.o");
        let pkg_b_v2 = build_dir.join("unit_pkgb_22222222_o3__cccccccccccccccccccccccc.o");
        write_with_age(&pkg_b_v1, 4096, 120);
        write_with_age(&pkg_b_v2, 4096, 60);

        // Total = 12288 B; set budget to 8192 B (100% watermark).
        // Must evict `pkg_b_v1` (secondary backup) FIRST, keeping BOTH `pkg_a_v1` and `pkg_b_v2`!
        let policy = GcPolicy::manual_budget(8192, Some(2));
        let stats = prune_cache_tree(&tmp, &policy).unwrap();
        assert_eq!(stats.remaining_bytes, 8192);
        assert!(pkg_a_v1.exists(), "primary active version of pkg A must be protected");
        assert!(pkg_b_v2.exists(), "primary active version of pkg B must be kept");
        assert!(!pkg_b_v1.exists(), "secondary backup of pkg B should be evicted first");

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn touch_if_older_than_refreshes_stale_mtime_without_touching_fresh_files() {
        let tmp = std::env::temp_dir().join(format!("taut_cache_touch_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let p = tmp.join("item.o");
        write_with_age(&p, 64, 7200); // 2 hours old
        let old_m = fs::metadata(&p).unwrap().modified().unwrap();

        touch_if_older_than(&p, Duration::from_secs(3600));
        let new_m = fs::metadata(&p).unwrap().modified().unwrap();
        assert!(new_m > old_m, "expected stale file mtime to be refreshed");

        // Fresh file should NOT be rewritten within interval
        touch_if_older_than(&p, Duration::from_secs(3600));
        let same_m = fs::metadata(&p).unwrap().modified().unwrap();
        assert_eq!(same_m, new_m);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn lock_cooldown_and_stale_lock_recovery_work() {
        let tmp = std::env::temp_dir().join(format!("taut_cache_lock_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        // Cooldown: first trigger true, immediate second false
        assert!(should_trigger_async_gc(&tmp, Duration::from_secs(600)));
        assert!(!should_trigger_async_gc(&tmp, Duration::from_secs(600)));

        // Active lock blocks concurrent acquire
        let g1 = try_acquire_gc_lock(&tmp, Duration::from_secs(600)).expect("acquire lock");
        assert!(try_acquire_gc_lock(&tmp, Duration::from_secs(600)).is_none());
        drop(g1);

        // Stale lock is reclaimed automatically
        let lock_path = tmp.join(GC_LOCK_NAME);
        write_with_age(&lock_path, 8, 900); // 15 min old
        let g2 = try_acquire_gc_lock(&tmp, Duration::from_secs(600));
        assert!(g2.is_some(), "stale lock should be reclaimed");
        drop(g2);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn active_grace_window_prevents_multi_branch_thrashing_while_burst_cap_bounds_churn() {
        let tmp = std::env::temp_dir().join(format!(
            "taut_cache_grace_burst_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp);
        let build_dir = tmp.join("build");

        // 1. 4 active branch/version builds all accessed within the last hour (under budget,
        //    keep=2, burst=6, grace=24h) -> ALL 4 must survive (zero same-day thrashing)!
        let mut active_4 = Vec::new();
        for i in 0..4u64 {
            let p = build_dir.join(format!("unit_branch_12345678_o3__{:024x}.o", i + 1));
            write_with_age(&p, 2048, (4 - i) * 60);
            active_4.push(p);
        }
        // Plus 1 stale superseded version from 3 days ago (> 24h grace) in the same bucket -> evicted!
        let stale_old = build_dir.join(format!("unit_branch_12345678_o3__{:024x}.o", 99));
        write_with_age(&stale_old, 2048, 3 * 86_400);

        // 2. Heavy same-day edit churn bucket with 9 versions -> burst cap (6) bounds it to newest 6!
        let mut churn_9 = Vec::new();
        for i in 0..9u64 {
            let p = build_dir.join(format!("unit_churn_87654321_o3__{:024x}.o", i + 1));
            write_with_age(&p, 1024, (9 - i) * 30);
            churn_9.push(p);
        }

        let policy = GcPolicy {
            max_bytes: 10 * 1024 * 1024,
            low_watermark_pct: 80,
            keep_versions_per_bucket: Some(2),
            burst_keep_versions: Some(6),
            active_grace_age: Duration::from_secs(24 * 3600),
            max_age: Some(Duration::from_secs(30 * 86_400)),
            orphan_tmp_min_age: Duration::ZERO,
        };
        let st = prune_cache_tree(&tmp, &policy).unwrap();
        assert_eq!(st.superseded_removed, 4); // 1 stale_old + 3 excess churn versions
        assert!(!stale_old.exists(), "stale >24h superseded version should be evicted");
        for p in &active_4 {
            assert!(p.exists(), "active <24h variant `{}` must survive under budget", p.display());
        }
        for p in &churn_9[..3] {
            assert!(!p.exists(), "excess burst edit `{}` must be evicted", p.display());
        }
        for p in &churn_9[3..] {
            assert!(p.exists(), "newest 6 burst edits `{}` must be kept", p.display());
        }

        // 3. Under tight byte budget, Tier 3 must evict grace-retained `rank >= keep_k` BEFORE
        //    secondary `rank == 1` BEFORE primary `rank == 0`!
        let tight = GcPolicy {
            max_bytes: 6 * 1024, // force eviction across the two buckets
            low_watermark_pct: 100,
            keep_versions_per_bucket: Some(2),
            burst_keep_versions: Some(6),
            active_grace_age: Duration::from_secs(24 * 3600),
            max_age: None,
            orphan_tmp_min_age: Duration::ZERO,
        };
        let _ = prune_cache_tree(&tmp, &tight).unwrap();
        // Both buckets' primary active versions (`active_4[3]` and `churn_9[8]`) MUST survive!
        assert!(active_4[3].exists(), "primary version of bucket 1 must survive tight budget");
        assert!(churn_9[8].exists(), "primary version of bucket 2 must survive tight budget");
        // Grace-retained rank >= 2 versions must be evicted first!
        assert!(!active_4[0].exists(), "rank 3 grace version must be evicted first");
        assert!(!active_4[1].exists(), "rank 2 grace version must be evicted first");

        let _ = fs::remove_dir_all(&tmp);
    }
}
