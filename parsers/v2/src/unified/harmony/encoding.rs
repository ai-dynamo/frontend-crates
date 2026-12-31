// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::fs::{self, File, OpenOptions};
use std::hash::{BuildHasher, RandomState};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::{OnceLock, mpsc};
use std::time::Duration;

use anyhow::{Context, Result};
use openai_harmony::{HarmonyEncoding, HarmonyEncodingName, load_harmony_encoding};
use sha2::{Digest, Sha256};

const VOCAB_CACHE_KEY: &str = "fb374d419588a4632f3f557e76b4b70aebbca790";
const VOCAB_SHA256: &str = "446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d";

static HARMONY_GPT_OSS_ENCODING: RetryingEncoding<HarmonyEncoding> = RetryingEncoding::new();

// Only v2 loaders participate; v1 and direct upstream callers do not take this lock.
pub(super) fn harmony_gpt_oss_encoding() -> Result<&'static HarmonyEncoding, &'static anyhow::Error>
{
    HARMONY_GPT_OSS_ENCODING.get_or_load(load_gpt_oss_encoding)
}

fn load_gpt_oss_encoding() -> Result<HarmonyEncoding> {
    let cache_dir = resolve_cache_dir();
    let explicit_vocab = explicit_vocab_path();
    with_vocab_lock_at(&cache_dir, explicit_vocab.as_deref(), || {
        load_harmony_encoding(HarmonyEncodingName::HarmonyGptOss)
            .context("loading GPT-OSS Harmony encoding")
    })
}

struct RetryingEncoding<T: 'static> {
    ready: OnceLock<T>,
    initial: OnceLock<Result<&'static T>>,
}

impl<T: Send + Sync + 'static> RetryingEncoding<T> {
    const fn new() -> Self {
        Self {
            ready: OnceLock::new(),
            initial: OnceLock::new(),
        }
    }

    #[inline]
    fn get_or_load(
        &'static self,
        load: impl Fn() -> Result<T> + Send + 'static,
    ) -> Result<&'static T, &'static anyhow::Error> {
        if let Some(encoding) = self.ready.get() {
            return Ok(encoding);
        }
        let initial = self.initial.get_or_init(|| self.start_loader(load));
        // The background loader can publish a success while this caller observes the
        // initial result. Until it does, return the original error without waiting.
        self.ready
            .get()
            .map_or_else(|| initial.as_ref().copied(), Ok)
    }

    #[cold]
    fn start_loader(
        &'static self,
        load: impl Fn() -> Result<T> + Send + 'static,
    ) -> Result<&'static T> {
        let (send, receive) = mpsc::channel();
        // Harmony's blocking HTTP client owns a Tokio runtime. Keep it outside
        // the caller's runtime, including on retries.
        std::thread::Builder::new()
            .name("harmony-vocab-loader".into())
            .spawn(move || match load() {
                Ok(encoding) => {
                    let _ = send.send(Ok(self.ready.get_or_init(|| encoding)));
                }
                Err(error) => {
                    let _ = send.send(Err(error));
                    self.retry(load);
                }
            })
            .context("starting Harmony encoding loader thread")?;
        receive
            .recv()
            .context("Harmony encoding loader thread exited without a result")?
    }

    fn retry(&'static self, load: impl Fn() -> Result<T>) {
        let random = RandomState::new();
        let mut delay = Duration::from_secs(1);
        for attempt in 0u64.. {
            // Spread replicas' retries across the upper half of each backoff window.
            let half = delay / 2;
            let jitter = Duration::from_nanos(random.hash_one(attempt) % half.as_nanos() as u64);
            std::thread::sleep(half + jitter);
            match load() {
                Ok(encoding) => {
                    self.ready.get_or_init(|| encoding);
                    tracing::info!("GPT-OSS Harmony encoding loaded after retry");
                    return;
                }
                Err(error) => {
                    tracing::debug!(attempt = attempt + 1, error = %format_args!("{error:#}"), "GPT-OSS Harmony encoding retry failed");
                }
            }
            delay = (delay * 2).min(Duration::from_secs(30));
        }
    }
}

fn explicit_vocab_path() -> Option<PathBuf> {
    std::env::var("TIKTOKEN_ENCODINGS_BASE")
        .ok()
        .map(|base| PathBuf::from(base).join("o200k_base.tiktoken"))
}

fn resolve_cache_dir() -> PathBuf {
    std::env::var("TIKTOKEN_RS_CACHE_DIR")
        .ok()
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::temp_dir().join("tiktoken-rs-cache"))
}

fn with_vocab_lock_at<T>(
    cache_dir: &Path,
    explicit_vocab: Option<&Path>,
    load: impl FnOnce() -> Result<T>,
) -> Result<T> {
    with_vocab_lock_at_using(
        cache_dir,
        explicit_vocab,
        VOCAB_SHA256,
        load,
        open_lock_file,
    )
}

fn with_vocab_lock_at_using<T>(
    cache_dir: &Path,
    explicit_vocab: Option<&Path>,
    expected_vocab_sha256: &str,
    load: impl FnOnce() -> Result<T>,
    open_lock_file: impl FnOnce(&Path) -> std::io::Result<File>,
) -> Result<T> {
    let lock_file = if let Some(vocab_path) = explicit_vocab {
        // Explicit vocabularies bypass Harmony's download cache, including its permissions and lifetime.
        open_verified_vocab_lock([vocab_path.to_path_buf()], expected_vocab_sha256)?
    } else {
        acquire_cache_lock_at_using(cache_dir, expected_vocab_sha256, open_lock_file)?
    };
    let result = load();
    drop(lock_file);
    result
}

fn acquire_cache_lock_at_using(
    cache_dir: &Path,
    expected_vocab_sha256: &str,
    open_lock_file: impl FnOnce(&Path) -> std::io::Result<File>,
) -> Result<File> {
    fs::create_dir_all(cache_dir)
        .with_context(|| format!("creating Harmony vocabulary cache directory {cache_dir:?}"))?;
    let lock_path = cache_dir.join("harmony-vocab.lock");
    let lock_file = match open_lock_file(&lock_path) {
        Ok(lock_file) => lock_file,
        Err(error)
            if matches!(
                error.kind(),
                std::io::ErrorKind::PermissionDenied | std::io::ErrorKind::ReadOnlyFilesystem
            ) =>
        {
            if lock_path.exists() {
                // Existing read-only caches can still share an already-created lock file.
                OpenOptions::new()
                    .read(true)
                    .open(&lock_path)
                    .with_context(|| {
                        format!("opening Harmony vocabulary lock file {lock_path:?}")
                    })?
            } else {
                // A verified cached vocabulary can serve as a stable lock inode on read-only mounts.
                let standard_path = cache_dir.join(VOCAB_CACHE_KEY);
                // Harmony 0.0.8 opens this key directly; searchable caches need not permit listing.
                if standard_path.is_file()
                    && let Some(file) =
                        try_verified_vocab_lock(&standard_path, expected_vocab_sha256)?
                {
                    return Ok(file);
                }
                let mut paths = Vec::new();
                for entry in fs::read_dir(cache_dir).with_context(|| {
                    format!("listing Harmony vocabulary cache directory {cache_dir:?}")
                })? {
                    let path = entry?.path();
                    if path != standard_path && path.is_file() {
                        paths.push(path);
                    }
                }
                paths.sort();
                return open_verified_vocab_lock(paths, expected_vocab_sha256);
            }
        }
        Err(error) => {
            return Err(error)
                .with_context(|| format!("opening Harmony vocabulary lock file {lock_path:?}"));
        }
    };
    lock_file
        .lock()
        .with_context(|| format!("locking Harmony vocabulary cache {cache_dir:?}"))?;
    Ok(lock_file)
}

fn open_lock_file(lock_path: &Path) -> std::io::Result<File> {
    OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(lock_path)
}

fn open_verified_vocab_lock(
    vocab_paths: impl IntoIterator<Item = PathBuf>,
    expected_sha256: &str,
) -> Result<File> {
    for vocab_path in vocab_paths {
        if let Some(file) = try_verified_vocab_lock(&vocab_path, expected_sha256)? {
            return Ok(file);
        }
    }
    anyhow::bail!("no checksum-verified Harmony vocabulary file was found")
}

fn try_verified_vocab_lock(vocab_path: &Path, expected_sha256: &str) -> Result<Option<File>> {
    let Ok(mut vocab_file) = File::open(vocab_path) else {
        return Ok(None);
    };
    if !matches_vocab_checksum(&mut vocab_file, expected_sha256)? {
        return Ok(None);
    }
    vocab_file
        .lock()
        .with_context(|| format!("locking Harmony vocabulary cache file {vocab_path:?}"))?;
    if matches_vocab_checksum(&mut vocab_file, expected_sha256)? {
        Ok(Some(vocab_file))
    } else {
        Ok(None)
    }
}

fn matches_vocab_checksum(vocab_file: &mut File, expected_sha256: &str) -> Result<bool> {
    let mut bytes = Vec::new();
    vocab_file.seek(SeekFrom::Start(0))?;
    vocab_file.read_to_end(&mut bytes)?;
    Ok(format!("{:x}", Sha256::digest(&bytes)) == expected_sha256)
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::io;
    use std::path::{Path, PathBuf};
    use std::process::{Child, Command, ExitStatus, Stdio};
    use std::sync::mpsc;
    use std::thread;
    use std::time::{Duration, Instant};

    use anyhow::Result;

    use super::{RetryingEncoding, VOCAB_CACHE_KEY, with_vocab_lock_at, with_vocab_lock_at_using};

    const TEST_VOCAB_SHA256: &str =
        "5d459a81205fa7ba34f57d3af8e41660c76527de1759589b487b96491f3d3793";

    #[cfg(unix)]
    #[test]
    fn known_vocabulary_does_not_require_cache_directory_listing() -> Result<()> {
        use std::os::unix::fs::PermissionsExt;

        let directory = tempfile::tempdir()?;
        let cache = directory.path().join("cache");
        fs::create_dir(&cache)?;
        fs::write(cache.join(VOCAB_CACHE_KEY), b"test vocabulary")?;
        for permissions in [0o111, 0o555] {
            fs::set_permissions(&cache, fs::Permissions::from_mode(permissions))?;
            let result = with_vocab_lock_at_using(
                &cache,
                None,
                TEST_VOCAB_SHA256,
                || Ok(true),
                |_| Err(io::Error::from(io::ErrorKind::PermissionDenied)),
            );
            fs::set_permissions(&cache, fs::Permissions::from_mode(0o755))?;
            assert!(result?);
        }
        assert!(!cache.join("harmony-vocab.lock").exists());
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn read_only_cache_accepts_symlinked_vocabulary() -> Result<()> {
        use std::os::unix::fs::symlink;

        let directory = tempfile::tempdir()?;
        let cache = directory.path().join("cache");
        fs::create_dir(&cache)?;
        let vocabulary = directory.path().join("vocabulary");
        fs::write(&vocabulary, b"test vocabulary")?;
        symlink(&vocabulary, cache.join(VOCAB_CACHE_KEY))?;
        symlink(directory.path().join("missing"), cache.join("dangling"))?;
        fs::create_dir(cache.join("directory"))?;

        let loaded = with_vocab_lock_at_using(
            &cache,
            None,
            TEST_VOCAB_SHA256,
            || Ok(true),
            |_| Err(io::Error::from(io::ErrorKind::ReadOnlyFilesystem)),
        )?;
        assert!(loaded);
        assert!(!cache.join("harmony-vocab.lock").exists());
        fs::write(&vocabulary, b"partial vocabulary")?;
        let mut loaded = false;
        let invalid = with_vocab_lock_at_using(
            &cache,
            None,
            TEST_VOCAB_SHA256,
            || {
                loaded = true;
                Ok(())
            },
            |_| Err(io::Error::from(io::ErrorKind::ReadOnlyFilesystem)),
        );
        assert!(invalid.is_err());
        assert!(!loaded, "symlink target bypassed checksum verification");
        Ok(())
    }

    #[test]
    fn subprocess_explicit_vocab_helper() -> Result<()> {
        let Some(cache) = std::env::var_os("DYNAMO_HARMONY_EXPLICIT_TEST_CACHE") else {
            return Ok(());
        };
        with_vocab_lock_at_using(
            Path::new(&cache),
            super::explicit_vocab_path().as_deref(),
            TEST_VOCAB_SHA256,
            || Ok(()),
            |_| panic!("explicit vocabulary loading accessed the download-cache lock"),
        )
    }

    #[test]
    fn explicit_vocabulary_bypasses_unavailable_download_cache() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let base = directory.path().join("encodings");
        fs::create_dir(&base)?;
        fs::write(base.join("o200k_base.tiktoken"), b"test vocabulary")?;
        let blocker = directory.path().join("not-a-directory");
        fs::write(&blocker, b"block cache creation")?;
        let cache = blocker.join("cache");
        let output =
            test_subprocess("unified::harmony::encoding::tests::subprocess_explicit_vocab_helper")?
                .env("TIKTOKEN_ENCODINGS_BASE", &base)
                .env("DYNAMO_HARMONY_EXPLICIT_TEST_CACHE", &cache)
                .output()?;
        assert!(
            output.status.success(),
            "explicit vocabulary failed with an unavailable cache: {}",
            String::from_utf8_lossy(&output.stdout)
        );
        assert!(!cache.exists());
        Ok(())
    }

    // Cache permissions, file aliases and process termination cannot be represented by model-output fixtures.
    #[test]
    fn explicit_vocabulary_rejects_invalid_files_before_accessing_cache() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let blocker = directory.path().join("not-a-directory");
        fs::write(&blocker, b"block cache creation")?;
        let cache = blocker.join("cache");
        let partial = directory.path().join("partial");
        fs::write(&partial, b"partial vocabulary")?;
        let missing = directory.path().join("missing");
        for vocabulary in [&partial, &missing] {
            let mut loaded = false;
            let result = with_vocab_lock_at_using(
                &cache,
                Some(vocabulary),
                TEST_VOCAB_SHA256,
                || {
                    loaded = true;
                    Ok(())
                },
                |_| panic!("explicit vocabulary accessed download-cache lock"),
            );
            assert!(result.is_err());
            assert!(!loaded);
            assert!(!cache.exists());
        }
        let result = with_vocab_lock_at_using(
            &cache,
            None,
            TEST_VOCAB_SHA256,
            || Ok(()),
            |_| panic!("unavailable cache unexpectedly reached lock creation"),
        );
        assert!(
            result.is_err(),
            "cache mode bypassed its unavailable directory"
        );
        Ok(())
    }

    #[test]
    fn failed_load_retries_in_background_and_publishes_recovery() -> Result<()> {
        static CACHE: RetryingEncoding<u32> = RetryingEncoding::new();

        let (retry_started, started) = mpsc::channel();
        let (allow_success, can_succeed) = mpsc::channel();
        let first = std::cell::Cell::new(true);
        let initial_error = CACHE
            .get_or_load(move || {
                if first.replace(false) {
                    anyhow::bail!("vocabulary unavailable");
                }
                retry_started.send(())?;
                can_succeed.recv_timeout(Duration::from_secs(5))?;
                Ok(42)
            })
            .unwrap_err();
        started.recv_timeout(Duration::from_secs(5))?;

        // The retry is blocked in the loader. Concurrent callers must get the
        // same error without waiting for it or starting additional loads.
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    let error = CACHE.get_or_load(|| panic!("duplicate load")).unwrap_err();
                    assert!(std::ptr::eq(error, initial_error));
                });
            }
        });
        allow_success.send(())?;

        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        loop {
            if let Ok(encoding) = CACHE.get_or_load(|| panic!("duplicate load")) {
                assert_eq!(*encoding, 42);
                break;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "retry never published the encoding"
            );
            std::thread::sleep(Duration::from_millis(5));
        }
        Ok(())
    }

    #[test]
    fn subprocess_real_encoding_helper() -> Result<()> {
        let Some(directory) = std::env::var_os("DYNAMO_HARMONY_REAL_VOCAB_TEST") else {
            return Ok(());
        };
        let directory = PathBuf::from(directory);
        let worker = std::env::var("DYNAMO_HARMONY_REAL_WORKER")?;
        fs::write(directory.join(format!("{worker}.ready")), b"ready")?;
        wait_for_file(&directory.join("release"));

        let encoding =
            super::harmony_gpt_oss_encoding().map_err(|error| anyhow::anyhow!("{error:#}"))?;
        let text = "hello from Harmony";
        let tokens = super::super::encode_harmony(text)?;
        assert_eq!(super::super::decode_harmony(&tokens)?, text);
        assert!(std::ptr::eq(encoding, super::super::harmony_encoding()?));
        fs::write(directory.join(format!("{worker}.complete")), b"complete")?;
        Ok(())
    }

    #[test]
    #[ignore = "downloads the Harmony vocabulary; run explicitly with network access"]
    fn concurrent_real_loader_initializes_an_empty_cache() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let cache = directory.path().join("cache");
        fs::create_dir(&cache)?;
        assert_eq!(fs::read_dir(&cache)?.count(), 0);

        let mut children = Vec::new();
        for worker in 0..6 {
            let log = fs::File::create(directory.path().join(format!("{worker}.log")))?;
            children.push(ChildGuard(
                test_subprocess(
                    "unified::harmony::encoding::tests::subprocess_real_encoding_helper",
                )?
                .env("DYNAMO_HARMONY_REAL_VOCAB_TEST", directory.path())
                .env("DYNAMO_HARMONY_REAL_WORKER", worker.to_string())
                .env("TIKTOKEN_RS_CACHE_DIR", &cache)
                .stdout(Stdio::from(log.try_clone()?))
                .stderr(Stdio::from(log))
                .spawn()?,
            ));
        }
        for worker in 0..children.len() {
            wait_for_file(&directory.path().join(format!("{worker}.ready")));
        }
        fs::write(directory.path().join("release"), b"release")?;

        let deadline = Instant::now() + Duration::from_secs(120);
        for (worker, child) in children.iter_mut().enumerate() {
            let status = loop {
                if let Some(status) = child.try_wait()? {
                    break status;
                }
                assert!(Instant::now() < deadline, "real-loader worker timed out");
                thread::yield_now();
            };
            assert!(
                status.success(),
                "real-loader worker {worker} failed: {}",
                fs::read_to_string(directory.path().join(format!("{worker}.log")))?,
            );
            assert!(directory.path().join(format!("{worker}.complete")).exists());
        }
        assert!(super::matches_vocab_checksum(
            &mut fs::File::open(cache.join(VOCAB_CACHE_KEY))?,
            super::VOCAB_SHA256,
        )?);
        assert!(cache.join("harmony-vocab.lock").exists());
        Ok(())
    }

    fn test_subprocess(test: &str) -> Result<Command> {
        let mut command = Command::new(std::env::current_exe()?);
        command
            .env_clear()
            .envs(std::env::vars_os().filter(|(key, _)| {
                ["PATH", "HOME", "LD_LIBRARY_PATH", "TMPDIR", "TMP", "TEMP"]
                    .iter()
                    .any(|allowed| key == allowed)
            }));
        command.arg("--exact").arg(test).arg("--nocapture");
        Ok(command)
    }

    struct ChildGuard(Child);

    impl ChildGuard {
        fn kill(&mut self) -> io::Result<()> {
            self.0.kill()
        }

        fn try_wait(&mut self) -> io::Result<Option<ExitStatus>> {
            self.0.try_wait()
        }

        fn wait(&mut self) -> io::Result<ExitStatus> {
            self.0.wait()
        }
    }

    impl Drop for ChildGuard {
        fn drop(&mut self) {
            if matches!(self.0.try_wait(), Ok(None)) {
                let _ = self.0.kill();
                let _ = self.0.wait();
            }
        }
    }

    fn wait_for_file(path: &Path) {
        let deadline = Instant::now() + Duration::from_secs(10);
        while !path.exists() {
            assert!(Instant::now() < deadline, "timed out waiting for {path:?}");
            thread::yield_now();
        }
    }

    fn assert_file_stays_absent(path: &Path) {
        let deadline = Instant::now() + Duration::from_millis(200);
        while Instant::now() < deadline {
            assert!(
                !path.exists(),
                "unexpectedly entered the held critical section"
            );
            thread::yield_now();
        }
    }

    fn spawn_helper(
        mode: &str,
        cache_dir: &Path,
        marker_dir: &Path,
        read_only_fs: bool,
        explicit_vocab: Option<&Path>,
    ) -> ChildGuard {
        for suffix in ["entered", "attempting"] {
            assert!(
                !marker_dir.join(format!("{mode}.{suffix}")).exists(),
                "readiness from an earlier child would invalidate the lock observation"
            );
        }
        let mut command =
            test_subprocess("unified::harmony::encoding::tests::subprocess_lock_helper").unwrap();
        command
            .env("DYNAMO_HARMONY_LOCK_TEST_MODE", mode)
            .env("DYNAMO_HARMONY_LOCK_TEST_CACHE", cache_dir)
            .env("DYNAMO_HARMONY_LOCK_TEST_MARKERS", marker_dir)
            .env(
                "DYNAMO_HARMONY_LOCK_TEST_READ_ONLY_FS",
                read_only_fs.to_string(),
            )
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        if let Some(path) = explicit_vocab {
            command.env("DYNAMO_HARMONY_LOCK_TEST_EXPLICIT_VOCAB", path);
        }
        ChildGuard(command.spawn().unwrap())
    }

    #[test]
    fn subprocess_lock_helper() {
        let Ok(mode) = std::env::var("DYNAMO_HARMONY_LOCK_TEST_MODE") else {
            return;
        };
        let cache_dir = PathBuf::from(std::env::var_os("DYNAMO_HARMONY_LOCK_TEST_CACHE").unwrap());
        let marker_dir =
            PathBuf::from(std::env::var_os("DYNAMO_HARMONY_LOCK_TEST_MARKERS").unwrap());
        let name = mode.replace(':', "-");
        match mode.as_str() {
            "hold" | "waiter" | "other-cache" => {
                if mode == "waiter" {
                    fs::write(marker_dir.join("waiter.attempting"), b"attempting").unwrap();
                }
                let load = || {
                    fs::write(marker_dir.join(format!("{name}.entered")), b"entered")?;
                    if mode == "hold" {
                        let release = marker_dir.join("hold.release");
                        let deadline = Instant::now() + Duration::from_secs(10);
                        while !release.exists() {
                            assert!(Instant::now() < deadline, "holder release timed out");
                            thread::yield_now();
                        }
                    }
                    Ok(())
                };
                let explicit_vocab =
                    std::env::var_os("DYNAMO_HARMONY_LOCK_TEST_EXPLICIT_VOCAB").map(PathBuf::from);
                let read_only_fs = std::env::var("DYNAMO_HARMONY_LOCK_TEST_READ_ONLY_FS")
                    .is_ok_and(|value| value == "true");
                let result = with_vocab_lock_at_using(
                    &cache_dir,
                    explicit_vocab.as_deref(),
                    TEST_VOCAB_SHA256,
                    load,
                    |path| {
                        if read_only_fs {
                            Err(io::Error::from(io::ErrorKind::ReadOnlyFilesystem))
                        } else {
                            super::open_lock_file(path)
                        }
                    },
                );
                result.unwrap();
            }
            _ => panic!("unknown subprocess lock mode {mode}"),
        }
    }

    #[test]
    fn locks_are_exclusive_across_processes_and_independent_by_cache() -> Result<()> {
        let directory = tempfile::tempdir()?;
        for read_only_fs in [false, true] {
            let scenario = if read_only_fs { "vocab-lock" } else { "cache" };
            let markers = directory.path().join(format!("{scenario}-markers"));
            let first_cache = directory.path().join(format!("{scenario}-first"));
            let second_cache = directory.path().join(format!("{scenario}-second"));
            fs::create_dir_all(&markers)?;
            if read_only_fs {
                fs::create_dir_all(&first_cache)?;
                fs::create_dir_all(&second_cache)?;
                fs::write(first_cache.join(VOCAB_CACHE_KEY), b"test vocabulary")?;
                fs::write(second_cache.join(VOCAB_CACHE_KEY), b"test vocabulary")?;
            }

            let mut holder = spawn_helper("hold", &first_cache, &markers, read_only_fs, None);
            wait_for_file(&markers.join("hold.entered"));

            let mut other_cache =
                spawn_helper("other-cache", &second_cache, &markers, read_only_fs, None);
            wait_for_file(&markers.join("other-cache.entered"));
            assert!(other_cache.wait()?.success());

            let mut waiter = spawn_helper("waiter", &first_cache, &markers, read_only_fs, None);
            wait_for_file(&markers.join("waiter.attempting"));
            let waiter_status = waiter.try_wait()?;
            assert!(
                waiter_status.is_none(),
                "same-cache process did not block on the held {scenario} lock"
            );
            assert_file_stays_absent(&markers.join("waiter.entered"));

            fs::write(markers.join("hold.release"), b"release")?;
            assert!(holder.wait()?.success());
            assert!(waiter.wait()?.success());
            assert!(markers.join("waiter.entered").exists());
            if read_only_fs {
                assert!(!first_cache.join("harmony-vocab.lock").exists());
                assert!(!second_cache.join("harmony-vocab.lock").exists());
            } else {
                assert!(first_cache.join("harmony-vocab.lock").exists());
                assert!(second_cache.join("harmony-vocab.lock").exists());
            }
        }
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn explicit_vocabularies_lock_by_inode_and_release_after_failure() -> Result<()> {
        use std::os::unix::fs::symlink;

        let directory = tempfile::tempdir()?;
        let markers = directory.path().join("markers");
        fs::create_dir(&markers)?;
        let cache = directory.path().join("unused-cache");
        let other_cache = directory.path().join("other-unused-cache");
        let vocabulary = directory.path().join("vocabulary");
        let alias = directory.path().join("alias");
        let independent = directory.path().join("independent-vocabulary");
        fs::write(&vocabulary, b"test vocabulary")?;
        fs::write(&independent, b"test vocabulary")?;
        symlink(&vocabulary, &alias)?;
        let error: Result<()> = with_vocab_lock_at_using(
            &cache,
            Some(&vocabulary),
            TEST_VOCAB_SHA256,
            || anyhow::bail!("injected explicit-loader failure"),
            super::open_lock_file,
        );
        assert!(error.is_err());

        let mut holder = spawn_helper("hold", &cache, &markers, false, Some(&vocabulary));
        wait_for_file(&markers.join("hold.entered"));
        let mut other = spawn_helper("other-cache", &cache, &markers, false, Some(&independent));
        wait_for_file(&markers.join("other-cache.entered"));
        assert!(other.wait()?.success());
        let mut waiter = spawn_helper("waiter", &other_cache, &markers, false, Some(&alias));
        wait_for_file(&markers.join("waiter.attempting"));
        assert!(waiter.try_wait()?.is_none());
        assert_file_stays_absent(&markers.join("waiter.entered"));
        holder.kill()?;
        assert!(!holder.wait()?.success());
        assert!(waiter.wait()?.success());
        assert!(markers.join("waiter.entered").exists());
        assert!(!cache.exists());
        assert!(!other_cache.exists());
        Ok(())
    }

    #[test]
    fn lock_is_released_after_load_error_and_process_termination() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let markers = directory.path().join("markers");
        let cache = directory.path().join("cache");
        fs::create_dir_all(&markers)?;

        let error =
            with_vocab_lock_at::<()>(&cache, None, || anyhow::bail!("injected loader failure"));
        assert!(error.is_err());
        with_vocab_lock_at(&cache, None, || Ok(()))?;

        let mut holder = spawn_helper("hold", &cache, &markers, false, None);
        wait_for_file(&markers.join("hold.entered"));
        holder.kill()?;
        assert!(!holder.wait()?.success());

        let next = with_vocab_lock_at(&cache, None, || Ok(()));
        assert!(
            next.is_ok(),
            "OS did not release the lock after holder termination"
        );
        assert!(cache.join("harmony-vocab.lock").exists());

        let read_only_cache = directory.path().join("read-only-cache");
        let read_only_markers = directory.path().join("read-only-markers");
        fs::create_dir(&read_only_cache)?;
        fs::create_dir(&read_only_markers)?;
        fs::write(read_only_cache.join(VOCAB_CACHE_KEY), b"test vocabulary")?;
        let mut holder = spawn_helper("hold", &read_only_cache, &read_only_markers, true, None);
        wait_for_file(&read_only_markers.join("hold.entered"));
        holder.kill()?;
        assert!(!holder.wait()?.success());
        let released = with_vocab_lock_at_using(
            &read_only_cache,
            None,
            TEST_VOCAB_SHA256,
            || Ok(()),
            |_| Err(io::Error::from(io::ErrorKind::ReadOnlyFilesystem)),
        );
        assert!(
            released.is_ok(),
            "OS did not release the vocabulary lock after holder termination"
        );
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn read_only_cache_without_lock_file_can_load_existing_vocabulary() -> Result<()> {
        use std::os::unix::fs::PermissionsExt;

        let directory = tempfile::tempdir()?;
        let cache = directory.path().join("cache");
        fs::create_dir(&cache)?;
        fs::write(cache.join(VOCAB_CACHE_KEY), b"test vocabulary")?;
        fs::set_permissions(&cache, fs::Permissions::from_mode(0o555))?;

        let result = with_vocab_lock_at_using(
            &cache,
            None,
            TEST_VOCAB_SHA256,
            || Ok("loaded"),
            |_| Err(io::Error::from(io::ErrorKind::ReadOnlyFilesystem)),
        );

        fs::set_permissions(&cache, fs::Permissions::from_mode(0o755))?;
        assert_eq!(result?, "loaded");
        assert!(!cache.join("harmony-vocab.lock").exists());
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn read_only_cache_can_lock_an_existing_read_only_lock_file() -> Result<()> {
        use std::os::unix::fs::PermissionsExt;

        let directory = tempfile::tempdir()?;
        let cache = directory.path().join("cache");
        fs::create_dir(&cache)?;
        let lock_path = cache.join("harmony-vocab.lock");
        fs::write(&lock_path, b"")?;
        fs::set_permissions(&lock_path, fs::Permissions::from_mode(0o444))?;
        fs::set_permissions(&cache, fs::Permissions::from_mode(0o555))?;

        let result = with_vocab_lock_at_using(
            &cache,
            None,
            TEST_VOCAB_SHA256,
            || Ok("loaded"),
            |_| Err(io::Error::from(io::ErrorKind::ReadOnlyFilesystem)),
        );

        fs::set_permissions(&cache, fs::Permissions::from_mode(0o755))?;
        assert_eq!(result?, "loaded");
        assert!(lock_path.exists());
        Ok(())
    }

    #[test]
    fn read_only_filesystem_without_lock_file_can_load_existing_vocabulary() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let cache = directory.path().join("cache");
        fs::create_dir(&cache)?;

        fs::write(cache.join(VOCAB_CACHE_KEY), b"test vocabulary")?;
        let result = with_vocab_lock_at_using(
            &cache,
            None,
            TEST_VOCAB_SHA256,
            || Ok("loaded"),
            |_| Err(io::Error::from(io::ErrorKind::ReadOnlyFilesystem)),
        );

        assert_eq!(result?, "loaded");
        assert!(!cache.join("harmony-vocab.lock").exists());
        Ok(())
    }

    #[test]
    fn read_only_cache_finds_a_custom_url_cache_entry() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let cache = directory.path().join("cache");
        fs::create_dir(&cache)?;
        fs::write(
            cache.join("custom-url-derived-cache-key"),
            b"test vocabulary",
        )?;
        let result = with_vocab_lock_at_using(
            &cache,
            None,
            TEST_VOCAB_SHA256,
            || Ok("loaded"),
            |_| Err(io::Error::from(io::ErrorKind::ReadOnlyFilesystem)),
        );

        assert_eq!(result?, "loaded");
        assert!(!cache.join("harmony-vocab.lock").exists());
        Ok(())
    }

    #[test]
    fn read_only_cache_without_a_verified_vocabulary_fails_closed() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let cache = directory.path().join("cache");
        fs::create_dir(&cache)?;
        fs::write(cache.join(VOCAB_CACHE_KEY), b"partial vocabulary")?;
        let mut loaded = false;

        let result = with_vocab_lock_at_using(
            &cache,
            None,
            TEST_VOCAB_SHA256,
            || {
                loaded = true;
                Ok(())
            },
            |_| Err(io::Error::from(io::ErrorKind::ReadOnlyFilesystem)),
        );

        assert!(result.is_err());
        assert!(
            !loaded,
            "loader ran without a lock on a verified vocabulary"
        );
        assert!(!cache.join("harmony-vocab.lock").exists());
        Ok(())
    }
}
