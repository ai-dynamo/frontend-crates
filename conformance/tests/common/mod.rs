// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared helpers for the conformance parity test binaries (audit B8): fixture
//! discovery + the crate-relative display path used in failure messages, which
//! were copied verbatim across `conformance_toolcalling`, `conformance_toolcalling_stream`,
//! and `conformance_toolcalling_batch_via_stream`. Each test binary declares
//! `mod common;` so this compiles into it; a binary that uses only a subset is
//! fine (hence the allow).
#![allow(dead_code)]
// The copied historical harness supplies this cfg without editing old manifests.
#![allow(unexpected_cfgs)]

pub mod authored;
pub mod known_unified_divergences;
pub mod unified_capture;

use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

#[macro_export]
macro_rules! unified_family_tests {
    ($tests:ident, $runner:ident) => {
        mod $tests {
            use super::$runner;

            #[test]
            fn beam() {
                $runner("beam");
            }
            #[test]
            fn deepseek_v3() {
                $runner("deepseek_v3");
            }
            #[test]
            fn deepseek_v3_1() {
                $runner("deepseek_v3_1");
            }
            #[test]
            fn deepseek_v3_2() {
                $runner("deepseek_v3_2");
            }
            #[test]
            fn deepseek_v4() {
                $runner("deepseek_v4");
            }
            #[test]
            fn deepseek_v41() {
                $runner("deepseek_v41");
            }
            #[test]
            fn ergo() {
                $runner("ergo");
            }
            #[test]
            fn gemma4() {
                $runner("gemma4");
            }
            #[test]
            fn glm47() {
                $runner("glm47");
            }
            #[test]
            fn gpt_oss() {
                $runner("gpt_oss");
            }
            #[test]
            fn harmony() {
                $runner("harmony");
            }
            #[test]
            fn harmony_text() {
                $runner("harmony_text");
            }
            #[test]
            fn hermes() {
                $runner("hermes");
            }
            #[test]
            fn inkling() {
                $runner("inkling");
            }
            #[test]
            fn jamba() {
                $runner("jamba");
            }
            #[test]
            fn kimi_k2() {
                $runner("kimi_k2");
            }
            #[test]
            fn kimi_k3() {
                $runner("kimi_k3");
            }
            #[test]
            fn llama3_json() {
                $runner("llama3_json");
            }
            #[test]
            fn minimax_m2() {
                $runner("minimax_m2");
            }
            #[test]
            fn minimax_m3() {
                $runner("minimax_m3");
            }
            #[test]
            fn mistral() {
                $runner("mistral");
            }
            #[test]
            fn mistral_4() {
                $runner("mistral_4");
            }
            #[test]
            fn muse_glimmer() {
                $runner("muse_glimmer");
            }
            #[test]
            fn muse_spark() {
                $runner("muse_spark");
            }
            #[test]
            fn nemotron_deci() {
                $runner("nemotron_deci");
            }
            #[test]
            fn nemotron_nano() {
                $runner("nemotron_nano");
            }
            #[test]
            fn nemotron_shortcut() {
                $runner("nemotron_shortcut");
            }
            #[test]
            fn nemotron_v3() {
                $runner("nemotron_v3");
            }
            #[test]
            fn phi4() {
                $runner("phi4");
            }
            #[test]
            fn pythonic() {
                $runner("pythonic");
            }
            #[test]
            fn qwen25() {
                $runner("qwen25");
            }
            #[test]
            fn qwen3() {
                $runner("qwen3");
            }
            #[test]
            fn qwen3_coder() {
                $runner("qwen3_coder");
            }
            #[test]
            fn solar_open2() {
                $runner("solar_open2");
            }
        }
    };
}

#[macro_export]
macro_rules! native_family_tests {
    ($tests:ident, $runner:ident) => {
        mod $tests {
            use super::$runner;

            #[test]
            fn beam() {
                $runner("beam");
            }
            #[test]
            fn deepseek_v4() {
                $runner("deepseek_v4");
            }
            #[test]
            fn deepseek_v41() {
                $runner("deepseek_v41");
            }
            #[test]
            fn ergo() {
                $runner("ergo");
            }
            #[test]
            fn gemma4() {
                $runner("gemma4");
            }
            #[test]
            fn glm47() {
                $runner("glm47");
            }
            #[test]
            fn gpt_oss() {
                $runner("gpt_oss");
            }
            #[test]
            fn hermes() {
                $runner("hermes");
            }
            #[test]
            fn kimi_k2() {
                $runner("kimi_k2");
            }
            #[test]
            fn kimi_k3() {
                $runner("kimi_k3");
            }
            #[test]
            fn minimax_m3() {
                $runner("minimax_m3");
            }
            #[test]
            fn mistral_4() {
                $runner("mistral_4");
            }
            #[test]
            fn muse_glimmer() {
                $runner("muse_glimmer");
            }
            #[test]
            fn muse_spark() {
                $runner("muse_spark");
            }
            #[test]
            fn nemotron_shortcut() {
                $runner("nemotron_shortcut");
            }
            #[test]
            fn nemotron_v3() {
                $runner("nemotron_v3");
            }
            #[test]
            fn qwen3() {
                $runner("qwen3");
            }
            #[test]
            fn qwen3_coder() {
                $runner("qwen3_coder");
            }
            #[test]
            fn solar_open2() {
                $runner("solar_open2");
            }
        }
    };
}

pub fn canonical_argument_json(raw: &str) -> String {
    match raw.as_bytes().first() {
        Some(b'{') => {
            let fields: BTreeMap<String, Box<serde_json::value::RawValue>> =
                serde_json::from_str(raw).expect("validated object arguments");
            let fields = fields
                .into_iter()
                .map(|(key, value)| {
                    format!(
                        "{}={}",
                        serde_json::to_string(&key).expect("serialize object key"),
                        canonical_argument_json(value.get()),
                    )
                })
                .collect::<Vec<_>>();
            format!("object:[{}]", fields.join(","))
        }
        Some(b'[') => {
            let items: Vec<Box<serde_json::value::RawValue>> =
                serde_json::from_str(raw).expect("validated array arguments");
            let items = items
                .iter()
                .map(|item| canonical_argument_json(item.get()))
                .collect::<Vec<_>>();
            format!("array:[{}]", items.join(","))
        }
        Some(b'"') => {
            let value: String = serde_json::from_str(raw).expect("validated string argument");
            format!(
                "string:{}",
                serde_json::to_string(&value).expect("serialize string")
            )
        }
        Some(b't') => "boolean:true".to_string(),
        Some(b'f') => "boolean:false".to_string(),
        Some(b'n') => "null".to_string(),
        Some(b'-' | b'0'..=b'9') => canonical_argument_number(raw),
        _ => unreachable!("RawValue only accepts JSON"),
    }
}

fn canonical_argument_number(raw: &str) -> String {
    let (negative, unsigned) = match raw.strip_prefix('-') {
        Some(unsigned) => (true, unsigned),
        None => (false, raw),
    };
    let (mantissa, exponent) = match unsigned.split_once(['e', 'E']) {
        Some((mantissa, exponent)) => match exponent.parse::<i64>() {
            Ok(exponent) => (mantissa, exponent),
            Err(_) => return format!("number-token:{raw}"),
        },
        None => (unsigned, 0),
    };
    let (whole, fraction) = mantissa.split_once('.').unwrap_or((mantissa, ""));
    let digits = format!("{whole}{fraction}");
    let digits = digits.trim_start_matches('0');
    if digits.is_empty() {
        return "number:0".to_string();
    }
    let trailing_zeroes = digits.len() - digits.trim_end_matches('0').len();
    let significant = digits.trim_end_matches('0');
    let adjustment = match i64::try_from(trailing_zeroes)
        .ok()
        .zip(i64::try_from(fraction.len()).ok())
        .and_then(|(trailing, fractional)| trailing.checked_sub(fractional))
    {
        Some(adjustment) => adjustment,
        None => return format!("number-token:{raw}"),
    };
    let Some(exponent) = exponent.checked_add(adjustment) else {
        return format!("number-token:{raw}");
    };
    format!(
        "number:{}:{}:{exponent}",
        if negative { "-" } else { "+" },
        significant
    )
}

pub fn json_values_equal<T: serde::Serialize>(left: &T, right: &T) -> bool {
    let left = serde_json::to_string(left).expect("JSON comparison input");
    let right = serde_json::to_string(right).expect("JSON comparison input");
    canonical_argument_json(&left) == canonical_argument_json(&right)
}

#[derive(Debug)]
pub struct EngineResult {
    pub calls: Vec<(String, serde_json::Value)>,
    pub normal_text: String,
}

impl PartialEq for EngineResult {
    fn eq(&self, other: &Self) -> bool {
        self.normal_text == other.normal_text && json_values_equal(&self.calls, &other.calls)
    }
}

impl Eq for EngineResult {}

#[cfg(test)]
mod json_comparison_tests {
    #[test]
    fn number_spelling_does_not_hide_value_type_or_order_changes() {
        for (left, right, equal) in [
            (r#"{"value":2.50}"#, r#"{"value":25e-1}"#, true),
            (r#"{"value":42.0}"#, r#"{"value":42}"#, true),
            (r#"{"value":2.5}"#, r#"{"value":"2.5"}"#, false),
            (
                r#"{"value":9007199254740992.5}"#,
                r#"{"value":9007199254740992.0}"#,
                false,
            ),
            (r#"{"value":1e-400}"#, r#"{"value":0}"#, false),
            ("[1,2]", "[2,1]", false),
        ] {
            let left: Box<serde_json::value::RawValue> = serde_json::from_str(left).unwrap();
            let right: Box<serde_json::value::RawValue> = serde_json::from_str(right).unwrap();
            assert_eq!(super::json_values_equal(&left, &right), equal);
        }
    }
}

pub fn decoded_golden_arguments(arguments: &serde_json::Value) -> serde_json::Value {
    match arguments {
        serde_json::Value::String(raw) => serde_json::from_str(raw).unwrap_or_else(|_| {
            serde_json::from_str::<Box<serde_json::value::RawValue>>(raw)
                .expect("authored JSON arguments");
            arguments.clone()
        }),
        value => value.clone(),
    }
}

#[test]
fn golden_numeric_overflow_stays_raw_and_malformed_json_is_rejected() {
    let overflow = serde_json::Value::String(r#"{"city":"Paris","value":1e400}"#.into());
    let decoded = decoded_golden_arguments(&overflow);
    let raw = decoded
        .as_str()
        .map(str::to_owned)
        .unwrap_or_else(|| decoded.to_string());
    assert_eq!(
        canonical_argument_json(&raw),
        canonical_argument_json(overflow.as_str().unwrap())
    );
    assert_eq!(
        decoded_golden_arguments(&serde_json::Value::String(r#"{"value":1.5}"#.into())),
        serde_json::json!({"value":1.5})
    );
    assert!(
        std::panic::catch_unwind(|| {
            decoded_golden_arguments(&serde_json::Value::String("{broken}".into()))
        })
        .is_err()
    );
}

pub fn json_to_yaml_value<T: serde::Serialize>(value: &T) -> serde_yaml::Value {
    fn convert(value: &serde_json::value::RawValue) -> serde_yaml::Value {
        let raw = value.get();
        match raw.as_bytes().first() {
            Some(b'n') => serde_yaml::Value::Null,
            Some(b't') => serde_yaml::Value::Bool(true),
            Some(b'f') => serde_yaml::Value::Bool(false),
            Some(b'"') => serde_yaml::Value::String(serde_json::from_str(raw).unwrap()),
            Some(b'[') => {
                let values: Vec<Box<serde_json::value::RawValue>> =
                    serde_json::from_str(raw).unwrap();
                serde_yaml::Value::Sequence(values.iter().map(|value| convert(value)).collect())
            }
            Some(b'{') => {
                let values: BTreeMap<String, Box<serde_json::value::RawValue>> =
                    serde_json::from_str(raw).unwrap();
                serde_yaml::Value::Mapping(
                    values
                        .into_iter()
                        .map(|(key, value)| (serde_yaml::Value::String(key), convert(&value)))
                        .collect(),
                )
            }
            Some(b'-' | b'0'..=b'9') => {
                // YAML scalars use bounded numbers; preserve tokens whose value
                // changes when that representation is serialized back to JSON.
                let yaml = serde_yaml::from_str::<serde_yaml::Value>(raw)
                    .ok()
                    .filter(serde_yaml::Value::is_number)
                    .or_else(|| {
                        raw.parse::<f64>()
                            .ok()
                            .and_then(|value| serde_yaml::to_value(value).ok())
                    });
                if let Some(yaml) = yaml
                    && let Ok(round_trip) = serde_json::to_string(&yaml)
                    && canonical_argument_json(&round_trip) == canonical_argument_json(raw)
                {
                    return yaml;
                }
                serde_yaml::Value::String(raw.to_string())
            }
            _ => unreachable!("RawValue only accepts JSON"),
        }
    }

    let raw = serde_json::value::to_raw_value(value).expect("value serializes as JSON");
    convert(&raw)
}

pub fn unified_event_to_yaml_value<T: serde::Serialize>(event: &T) -> serde_yaml::Value {
    let event = serde_json::value::to_raw_value(event).expect("event serializes as JSON");
    if !event.get().starts_with('{') {
        return json_to_yaml_value(&event);
    }
    let mut event: BTreeMap<String, Box<serde_json::value::RawValue>> =
        serde_json::from_str(event.get()).expect("event object");
    let tool_call = event.get("kind").is_some_and(|kind| {
        serde_json::from_str::<String>(kind.get()).is_ok_and(|kind| kind == "tool_call")
    });
    if tool_call && let Some(arguments) = event.get_mut("arguments") {
        // Preserve the whole JSON payload: YAML float scalars round decimals,
        // and quoting individual numbers would change their argument types.
        *arguments = serde_json::value::to_raw_value(&arguments.get())
            .expect("tool arguments serialize as JSON text");
    }
    json_to_yaml_value(&event)
}

/// Copy the schema file with historical harnesses: tool registration and argument
/// typing are request inputs, not parser-version differences.
pub fn unified_tools() -> Vec<dynamo_parsers_v2::Tool> {
    serde_json::from_value(unified_tool_schemas()).expect("Unified corpus tool schemas")
}

pub fn unified_tools_for_schemas(
    schemas: Option<&serde_json::Value>,
) -> Vec<dynamo_parsers_v2::Tool> {
    match schemas {
        Some(schemas) => {
            serde_json::from_value(schemas.clone()).expect("case-specific Unified tool schemas")
        }
        None => unified_tools(),
    }
}

pub fn unified_tool_schemas_for_case(schemas: Option<&serde_json::Value>) -> serde_json::Value {
    schemas.cloned().unwrap_or_else(unified_tool_schemas)
}

pub fn unified_tool_schemas() -> serde_json::Value {
    serde_json::from_str(include_str!("../../utils/src/unified_tools.json"))
        .expect("Unified corpus tool schemas")
}

/// Recursively collect `*.yaml` fixture files under `dir` into `out`.
pub fn collect_yaml(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in rd.flatten() {
        let p = entry.path();
        if p.is_dir() {
            collect_yaml(&p, out);
        } else if p.extension().is_some_and(|x| x == "yaml") {
            out.push(p);
        }
    }
}

/// Ensures fixture files are available and returns the fixtures root path.
///
/// Priority:
/// 1. `CONFORMANCE_FIXTURES_ROOT` env var — set by `check.sh` after it has
///    already extracted and verified the cache.
/// 2. Cache at `~/.cache/dynamo/conformance-fixtures/` (or `$XDG_CACHE_HOME`),
///    kept current by running `extract_fixtures.py` every time (extracts the
///    in-repo LFS shard store; no network). The script exits instantly on a
///    cache hit and re-extracts when the committed manifest pin moved — an
///    exists-check here would silently test against a stale snapshot. A
///    `flock` on `/tmp/dynamo-conformance-extract.lock` serializes parallel
///    test binaries so only one extraction runs at a time.
///
/// If extraction fails (e.g. shards are un-pulled git-lfs pointers), the test
/// panics with the exact command to fix the checkout.
pub fn ensure_fixtures() -> PathBuf {
    if let Ok(r) = std::env::var("CONFORMANCE_FIXTURES_ROOT") {
        return PathBuf::from(r);
    }

    let script = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("utils/src/extract_fixtures.py");

    // flock serializes parallel test binaries so only one extraction runs.
    let output = std::process::Command::new("flock")
        .args([
            "/tmp/dynamo-conformance-extract.lock",
            "python3",
            script.to_str().expect("non-UTF-8 script path"),
            "--legacy-only",
            "--include-history",
        ])
        .output()
        .expect("flock/python3 not found — ensure python3 is in PATH");

    // `.output()` captures stderr instead of inheriting it (needed to also
    // capture stdout below) -- forward it so extraction progress ("Extracting
    // N shard(s)...", "Cache hit: ...") is still visible in the test run,
    // not silently swallowed. A failure writing to this process's own
    // stderr is itself unusual enough to fail fast on rather than ignore.
    std::io::stderr()
        .write_all(&output.stderr)
        .expect("failed to forward extract_fixtures.py stderr to this process's stderr");

    if !output.status.success() {
        panic!(
            "fixture extraction failed (exit {}). If the shards are git-lfs \
             pointers, run:\n  git lfs install && git lfs pull\nthen retry:\n  python3 {}",
            output.status.code().unwrap_or(-1),
            script.display()
        );
    }

    // `extract_fixtures.py` prints its resolved, content-addressed snapshot
    // dir as the last stdout line. Return THAT, not `cache_root` (the
    // directory holding the mutable `toolcalling`/`reasoning`/`unified`
    // symlinks): every caller does `ensure_fixtures().join("<family>/...")`
    // and then reads many files under it over the test's lifetime, and
    // `Path::join` never touches the filesystem — the OS re-resolves any
    // symlink component on EVERY subsequent file access. A concurrent
    // sibling checkout publishing a different manifest's identity and
    // retargeting the symlink mid-test would silently switch which
    // snapshot later reads in the SAME test see, even though extraction
    // itself is now race-free (`fixtures_identity`-keyed, atomically
    // published). Resolving to the immutable identity dir once, up front,
    // keeps every later read bound to the same extraction generation.
    let stdout = String::from_utf8(output.stdout).expect("extract_fixtures.py stdout is not UTF-8");
    match resolve_snap_dir(&stdout) {
        Ok(snap_dir) => snap_dir,
        // A missing, malformed, or non-directory printed path is NOT
        // recovered by falling back to `cache_root` — that fallback is
        // exactly the mutable, racy path this function exists to stop
        // returning. Fail loudly with the full captured output instead, so a
        // broken contract is caught here, not silently downgraded back to
        // the old ownership model.
        Err(reason) => panic!(
            "extract_fixtures.py did not print a valid resolved snapshot directory as its \
             last stdout line: {reason}.\nfull stdout: {stdout:?}\nstderr: {:?}",
            String::from_utf8_lossy(&output.stderr)
        ),
    }
}

/// Native parser checks consume authored inputs and only their two selected captures.
pub fn ensure_unified_fixtures() -> PathBuf {
    if let Ok(root) = std::env::var("CONFORMANCE_FIXTURES_ROOT") {
        return PathBuf::from(root);
    }
    static SELECTED: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();
    SELECTED
        .get_or_init(|| {
            let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
            let nonce = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let root = std::env::temp_dir()
                .join(format!("unified-selected-{}-{nonce}", std::process::id()));
            let status = std::process::Command::new("python3")
                .arg(manifest.join("utils/src/unified_history.py"))
                .arg("--materialize")
                .arg("--store")
                .arg(manifest.join("fixtures-unified-v2"))
                .arg("--output")
                .arg(root.join("unified"))
                .args([
                    "--capture",
                    "latest:dynamo_v2",
                    "--capture",
                    "latest:vllm_rust",
                ])
                .status()
                .expect("python3 selected fixture materialization failed to start");
            assert!(
                status.success(),
                "selected Unified fixture materialization failed"
            );
            root
        })
        .clone()
}

/// Pure parsing/validation of `ensure_fixtures`'s subprocess contract,
/// split out so the failure shapes (empty output, a non-existent path, a
/// malformed line, extra noisy lines) are directly unit-testable without a
/// real `flock`/`python3` subprocess.
fn resolve_snap_dir(stdout: &str) -> Result<PathBuf, String> {
    let printed = stdout.lines().next_back().unwrap_or("").trim();
    if printed.is_empty() {
        return Err("stdout was empty (or only blank lines)".to_string());
    }
    let snap_dir = PathBuf::from(printed);
    if !snap_dir.is_dir() {
        return Err(format!(
            "printed path {printed:?} is not an existing directory"
        ));
    }
    Ok(snap_dir)
}

#[cfg(test)]
mod resolve_snap_dir_tests {
    use super::resolve_snap_dir;

    #[test]
    fn accepts_a_real_directory_on_the_last_line() {
        let dir = std::env::temp_dir().join(format!(
            "dynamo-resolve-snap-dir-test-{}-{}",
            std::process::id(),
            "ok"
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let stdout = format!("Extracting 3 shard(s) into ...\n{}\n", dir.display());
        assert_eq!(resolve_snap_dir(&stdout), Ok(dir.clone()));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn rejects_empty_stdout() {
        assert!(resolve_snap_dir("").is_err());
        assert!(resolve_snap_dir("\n\n").is_err());
    }

    #[test]
    fn rejects_a_malformed_or_missing_path() {
        let err = resolve_snap_dir("not a real path at all\n").unwrap_err();
        assert!(err.contains("not an existing directory"), "{err}");
    }

    #[test]
    fn rejects_a_path_that_does_not_exist_on_disk() {
        let err = resolve_snap_dir("/definitely/does/not/exist/anywhere\n").unwrap_err();
        assert!(err.contains("not an existing directory"), "{err}");
    }

    #[test]
    fn uses_only_the_last_line_ignoring_noisy_progress_output() {
        let dir = std::env::temp_dir().join(format!(
            "dynamo-resolve-snap-dir-test-{}-{}",
            std::process::id(),
            "noisy"
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let stdout = format!(
            "Extracting 47 shard(s) into {}\n  [extract] a.tar.gz -> ...\n  [extract] b.tar.gz -> ...\n{}\n",
            dir.display(),
            dir.display()
        );
        assert_eq!(resolve_snap_dir(&stdout), Ok(dir.clone()));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn rejects_a_directory_that_is_actually_a_file() {
        let file = std::env::temp_dir().join(format!(
            "dynamo-resolve-snap-dir-test-{}-{}",
            std::process::id(),
            "file"
        ));
        std::fs::write(&file, b"not a directory").unwrap();
        let stdout = format!("{}\n", file.display());
        let err = resolve_snap_dir(&stdout).unwrap_err();
        assert!(err.contains("not an existing directory"), "{err}");
        std::fs::remove_file(&file).unwrap();
    }
}

/// Ensures the authored unified golden spec exists and returns its directory.
///
/// The golden corpus is the AUTHORED oracle — a spec, not a capture — so it is
/// NOT committed (that would leave a stray loose YAML tree next to the versioned
/// `*.tar.gz` shards). Instead `gen_unified_golden.py` renders it from one
/// scenario spec into the gitignored build tree (`conformance/unified/golden_spec/`)
/// on demand, mirroring how [`ensure_fixtures`] shells out to `extract_fixtures.py`.
/// The committed canonical family YAML is DERIVED from this via render -> explode
/// -> package. CI prepares one job-owned `CONFORMANCE_GOLDEN_ROOT` for all readers.
/// Alternate-source subprocesses regenerate against their changed authored inputs
/// into a private temporary directory.
/// Otherwise each test process copies the generated tree to its own immutable
/// directory while holding the lock, because the generator truncates files before
/// rewriting them and another test binary may start as soon as the lock is released.
/// Panics with the fix command if generation fails.
pub fn ensure_unified_golden() -> PathBuf {
    if let Some(root) = prepared_unified_golden(
        std::env::var_os("CONFORMANCE_GOLDEN_ROOT").map(PathBuf::from),
        std::env::var_os("FRONTEND_CRATES_ROOT").is_some(),
    ) {
        return root;
    }
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let script = manifest.join("utils/src/gen_unified_golden.py");
    let generated = manifest.join("unified/golden_spec");
    static GOLDEN_COPY_ID: AtomicUsize = AtomicUsize::new(0);
    let copy_id = GOLDEN_COPY_ID.fetch_add(1, Ordering::Relaxed);
    if std::env::var_os("FRONTEND_CRATES_ROOT").is_some() {
        // An alternate source renders into a private directory, so the run never
        // writes into the checkout (sandboxed test runners keep it read-only).
        let private =
            std::env::temp_dir().join(format!("unified-golden-{}-{copy_id}", std::process::id()));
        let status = std::process::Command::new("python3")
            .arg(&script)
            .arg("--output")
            .arg(&private)
            .status()
            .expect("python3 not found — ensure python3 is in PATH");
        assert!(
            status.success(),
            "unified golden generation failed (exit {}). Run manually:\n  python3 {} --output {}",
            status.code().unwrap_or(-1),
            script.display(),
            private.display()
        );
        return private;
    }
    let isolated = manifest.join(format!(
        "unified/golden_spec-{}-{copy_id}",
        std::process::id()
    ));
    let status = std::process::Command::new("flock")
        .args([
            "/tmp/dynamo-unified-golden.lock",
            "sh",
            "-c",
            "python3 \"$GOLDEN_SCRIPT\" --output \"$GOLDEN_SOURCE\" && rm -rf \"$GOLDEN_DEST\" && cp -a \"$GOLDEN_SOURCE\" \"$GOLDEN_DEST\"",
        ])
        .env("GOLDEN_SCRIPT", &script)
        .env("GOLDEN_SOURCE", &generated)
        .env("GOLDEN_DEST", &isolated)
        .status()
        .expect("flock/python3 not found — ensure python3 is in PATH");
    if !status.success() {
        panic!(
            "unified golden generation failed (exit {}). Run manually:\n  python3 {}",
            status.code().unwrap_or(-1),
            script.display()
        );
    }
    isolated
}

/// Share one immutable generated golden snapshot across tests in this process.
pub fn ensure_unified_golden_once() -> PathBuf {
    static GOLDEN_DIR: OnceLock<PathBuf> = OnceLock::new();
    GOLDEN_DIR.get_or_init(ensure_unified_golden).clone()
}

pub(crate) fn prepared_unified_golden(
    root: Option<PathBuf>,
    alternate_source: bool,
) -> Option<PathBuf> {
    if alternate_source {
        return None;
    }
    root.inspect(|root| {
        assert!(root.is_dir(), "CONFORMANCE_GOLDEN_ROOT must be a directory");
        for family in unified_families().values() {
            let file = root.join(&family.golden_spec);
            assert!(
                file.is_file(),
                "CONFORMANCE_GOLDEN_ROOT is missing {}",
                file.display()
            );
        }
    })
}

/// Crate-relative display path for a fixture (for failure messages).
pub fn fixture_name(path: &Path) -> String {
    path.strip_prefix(env!("CARGO_MANIFEST_DIR"))
        .unwrap_or(path)
        .display()
        .to_string()
}

/// Current stream fixtures carry their own release identities, independent of the build.
pub const STREAM_DYNAMO_V2_CURRENT_CAPTURE: &str = "dynamo_v2-latest-recorded";

/// The retained batch-on-stream oracle predates the current stream captures.
pub const BATCH_ON_STREAM_DYNAMO_V2_CAPTURE: &str = "dynamo_v2-0.7.24";

// Consumers may reuse verified archives in tagless clones; producers still require tags.
pub const UNIFIED_DYNAMO_V2_CURRENT_CAPTURE: &str = "dynamo_v2-current";

fn dynamo_identity_command() -> std::process::Command {
    let repo = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    // Historical worktrees need the current checker, not their version-only helper.
    let script = std::env::var_os("CONFORMANCE_DYNAMO_PROVENANCE_SCRIPT")
        .map(PathBuf::from)
        .unwrap_or_else(|| repo.join("conformance/utils/src/dynamo_version.py"));
    let mut command = std::process::Command::new("python3");
    command.arg(script).arg("--repo-root").arg(repo);
    command
}

pub fn dynamo_capture_provenance(label: Option<&str>) -> serde_json::Value {
    let mut command = dynamo_identity_command();
    if let Some(label) = label {
        command.arg("--label").arg(label);
    }
    let output = command.output().expect("run Dynamo capture identity check");
    assert!(
        output.status.success(),
        "Dynamo capture identity check failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).expect("Dynamo capture provenance JSON")
}

/// Version-sorted capture directories for one implementation prefix, ascending
/// by numeric version. Later historical captures override earlier records.
pub type VersionCaptureSortKey = (Vec<u64>, bool, String);

pub fn version_dirs_ascending(root: &Path, prefix: &str) -> Vec<PathBuf> {
    let mut dirs: Vec<(VersionCaptureSortKey, PathBuf)> = std::fs::read_dir(root)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .filter_map(|p| {
            let key = p
                .file_name()
                .and_then(|n| n.to_str())
                .and_then(|n| version_capture_sort_key(n, prefix))?;
            Some((key, p))
        })
        .collect();
    dirs.sort();
    dirs.into_iter().map(|(_, p)| p).collect()
}

/// Consumer comparisons use recorded evidence, even when the parser build is newer.
pub fn latest_recorded_capture_dir(root: &Path, prefix: &str) -> Option<PathBuf> {
    version_dirs_ascending(root, prefix)
        .into_iter()
        .rfind(|path| !path.to_string_lossy().contains('+'))
}

/// The normal capture history plus one caller-selected current capture. `+tag`
/// directories remain historical unless a test names the exact directory it needs.
pub fn version_dirs_ascending_with_current(
    root: &Path,
    prefix: &str,
    current_dir: &str,
) -> Vec<PathBuf> {
    version_dirs_with_identity_command(root, prefix, current_dir, dynamo_identity_command())
}

fn version_dirs_with_identity_command(
    root: &Path,
    prefix: &str,
    current_dir: &str,
    mut command: std::process::Command,
) -> Vec<PathBuf> {
    let current_dir = if current_dir == STREAM_DYNAMO_V2_CURRENT_CAPTURE {
        latest_recorded_capture_dir(root, prefix).expect("no recorded stream release capture")
    } else if current_dir == UNIFIED_DYNAMO_V2_CURRENT_CAPTURE {
        let output = command
            .args(["--format", "label"])
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .output()
            .expect("run Dynamo capture version reader");
        assert!(
            output.status.success(),
            "Dynamo capture version lookup failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let label = String::from_utf8(output.stdout).expect("capture label UTF-8");
        let resolved = format!("{prefix}{}", label.trim());
        root.join(resolved)
    } else {
        root.join(current_dir)
    };
    let current = current_dir;
    assert!(
        current.is_dir(),
        "expected current capture directory {}",
        current.display()
    );
    let mut dirs = version_dirs_ascending(root, prefix)
        .into_iter()
        .filter(|path| path != &current && !path.to_string_lossy().contains('+'))
        .collect::<Vec<_>>();
    dirs.push(current);
    dirs
}

/// Use the same snapshot and request-binding validator as the Python renderer.
pub fn capture_stimulus_command() -> std::process::Command {
    let mut command = std::process::Command::new("python3");
    command.arg(Path::new(env!("CARGO_MANIFEST_DIR")).join("utils/src/capture_stimulus.py"));
    command
}

#[cfg(test)]
mod capture_selector_tests {
    use super::*;

    fn git(root: &Path, args: &[&str]) -> String {
        let output = std::process::Command::new("git")
            .arg("-C")
            .arg(root)
            .args(args)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        String::from_utf8(output.stdout).unwrap().trim().to_string()
    }

    fn checker(repo: &Path) -> std::process::Command {
        let mut command = dynamo_identity_command();
        command
            .arg("--repo-root")
            .arg(repo)
            .env_remove("CONFORMANCE_DYNAMO_V2_LABEL")
            .env_remove("CONFORMANCE_GIT_FACTS");
        command
    }

    fn select(root: &Path, repo: &Path, label: Option<&str>) -> Vec<PathBuf> {
        let mut command = checker(repo);
        if let Some(label) = label {
            command.env("CONFORMANCE_DYNAMO_V2_LABEL", label);
        }
        version_dirs_with_identity_command(
            root,
            "dynamo_v2-",
            UNIFIED_DYNAMO_V2_CURRENT_CAPTURE,
            command,
        )
    }

    fn write_capture_with_record(
        dir: &Path,
        provenance: &serde_json::Value,
        record: serde_json::Value,
    ) {
        std::fs::create_dir_all(dir.join("gemma4")).unwrap();
        std::fs::write(
            dir.join("gemma4/probe.yaml"),
            serde_json::to_string(&serde_json::json!({
                "family": "gemma4",
                "capture_provenance": provenance,
                "cases": {"probe": record}
            }))
            .unwrap(),
        )
        .unwrap();
    }

    fn write_capture(dir: &Path, provenance: &serde_json::Value) {
        write_capture_with_record(dir, provenance, serde_json::json!({}));
    }

    #[test]
    fn tagless_rust_consumer_reuses_verified_release() {
        let scratch =
            std::env::temp_dir().join(format!("dynamo-tagless-selector-{}", std::process::id()));
        let repo = scratch.join("release");
        std::fs::create_dir_all(repo.join("parsers/v2/src")).unwrap();
        std::fs::write(
            repo.join("parsers/v2/Cargo.toml"),
            "[package]\nname='dynamo-parsers-v2'\nversion='0.6.0'\n",
        )
        .unwrap();
        std::fs::write(repo.join("parsers/v2/src/lib.rs"), "pub fn parser() {}\n").unwrap();
        git(&repo, &["init", "-q"]);
        git(&repo, &["add", "."]);
        let tree = git(&repo, &["write-tree"]);
        let commit = git(
            &repo,
            &[
                "-c",
                "user.name=Test",
                "-c",
                "user.email=test@example.invalid",
                "commit-tree",
                &tree,
                "-m",
                "fixture",
            ],
        );
        git(&repo, &["update-ref", "HEAD", &commit]);
        git(
            &repo,
            &["update-ref", "refs/tags/dynamo-parsers-v2-v0.6.0", &commit],
        );
        let output = checker(&repo).output().unwrap();
        assert!(output.status.success());
        let recorded: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(recorded["label"], "0.6.0");
        let clone = scratch.join("shallow");
        git(
            &repo,
            &[
                "clone",
                "--depth=1",
                "--no-tags",
                &format!("file://{}", repo.display()),
                clone.to_str().unwrap(),
            ],
        );
        assert_eq!(
            git(&clone, &["rev-parse", "--is-shallow-repository"]),
            "true"
        );
        assert_eq!(git(&clone, &["tag", "--list"]), "");
        let captures = scratch.join("unified");
        let release = captures.join("dynamo_v2-0.6.0");
        write_capture(&release, &recorded);
        let selected = select(&captures, &clone, None);
        assert_eq!(selected.last(), Some(&release));
        assert!(
            !checker(&clone)
                .args(["--label", "0.6.0"])
                .output()
                .unwrap()
                .status
                .success()
        );
        assert_eq!(
            select(&captures, &clone, Some("current")).last(),
            Some(&release)
        );
        assert_eq!(
            select(&captures, &clone, Some("0.6.0")).last(),
            Some(&release)
        );
        write_capture(&release, &serde_json::Value::Null);
        assert_eq!(select(&captures, &clone, None).last(), Some(&release));
        write_capture(&release, &recorded);
        assert_eq!(select(&captures, &clone, None).last(), Some(&release));

        let stream = captures.join("dynamo_v2-0.7.33");
        std::fs::create_dir_all(&stream).unwrap();
        let stream_dirs = version_dirs_with_identity_command(
            &captures,
            "dynamo_v2-",
            STREAM_DYNAMO_V2_CURRENT_CAPTURE,
            std::process::Command::new("this-command-must-not-run"),
        );
        assert_eq!(stream_dirs.last(), Some(&stream));
    }
}

/// Sort a PR-qualified capture after its matching release. The PR capture represents
/// the current branch, while a plain release remains a historical comparison point.
pub fn version_capture_sort_key(name: &str, prefix: &str) -> Option<VersionCaptureSortKey> {
    let version = name.strip_prefix(prefix)?;
    // `.patchN` dirs are display-only overlays from an old binary. They fill missing
    // cases in that binary's column and must never participate in latest-capture folds.
    if version.contains(".patch") {
        return None;
    }
    let base = version.split_once('+').map_or(version, |(base, _)| base);
    let numeric = base
        .split(|c: char| !c.is_ascii_digit())
        .filter(|s| !s.is_empty())
        .map(|s| s.parse().unwrap_or(0))
        .collect();
    Some((numeric, version.contains('+'), version.to_string()))
}

/// One row of the `unified:` block in `conformance/utils/src/parser_families.yaml`.
///
/// That block is the ONE place a family is declared for the unified tab. It replaced
/// five lists that had to agree — `FAMILIES` / `FAM_FILE` / `UNIFIED_FAMILIES` in
/// `gen_unified_golden.py`, `parsers_for()` in two separate Rust test binaries, the
/// `family_leak` match, and `MARKER_FAMILY` — where a family added to one and missed in
/// another either panicked at "no parser mapping" or silently lost its leak detection.
#[derive(Debug, Clone, serde::Deserialize)]
pub struct UnifiedFamily {
    /// Key into `families:` / `markers:`; differs from the corpus name for qwen3.
    #[serde(default)]
    pub registry: Option<String>,
    /// Has a native UnifiedParser, versus being driven through the v1/v2 split path.
    #[serde(default)]
    pub native: bool,
    #[serde(default)]
    pub scenario_profile: Option<String>,
    #[serde(default)]
    pub shared_scenarios: bool,
    pub reasoning_parser: String,
    pub tool_parser: String,
    pub golden_spec: String,
    /// Markup invisible to the shared leak list, so it has to be named per family.
    #[serde(default)]
    pub leak_markers: Vec<String>,
}

impl UnifiedFamily {
    /// The `families:` / `markers:` key for this corpus family.
    pub fn registry_key<'a>(&'a self, corpus_name: &'a str) -> &'a str {
        self.registry.as_deref().unwrap_or(corpus_name)
    }
}

/// Path to the family manifest. `CONFORMANCE_FAMILIES` overrides it so a harness copied
/// into an OLDER worktree (see `capture_cross_version.rs`) still reads the CURRENT
/// declarations rather than whatever that commit happened to ship.
pub fn family_manifest_path() -> PathBuf {
    if let Ok(p) = std::env::var("CONFORMANCE_FAMILIES") {
        return PathBuf::from(p);
    }
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("utils/src/parser_families.yaml")
}

/// Every family declared for the unified tab, keyed by CORPUS name.
pub fn unified_families() -> std::collections::BTreeMap<String, UnifiedFamily> {
    #[derive(serde::Deserialize)]
    struct Doc {
        unified: std::collections::BTreeMap<String, UnifiedFamily>,
    }
    let path = family_manifest_path();
    let text =
        std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let doc: Doc =
        serde_yaml::from_str(&text).unwrap_or_else(|e| panic!("parse {}: {e}", path.display()));
    doc.unified
}

/// Scope a producer run without changing the shared corpus or its family registry.
pub fn capture_families() -> Option<std::collections::BTreeSet<String>> {
    let registered = unified_families();
    let requested = std::env::var("CONFORMANCE_CAPTURE_FAMILIES").ok()?;
    let selected: std::collections::BTreeSet<String> = requested
        .split(',')
        .map(|name| name.trim().to_string())
        .collect();
    assert!(!selected.is_empty(), "empty capture family selection");
    for family in &selected {
        assert!(
            registered.contains_key(family),
            "unknown capture family: {family}"
        );
    }
    Some(selected)
}

/// One family, or a panic naming the manifest — a family reaching the harness without a
/// declaration is a missing row, and saying so beats a generic "no parser mapping".
pub fn unified_family(corpus_name: &str) -> UnifiedFamily {
    unified_families().remove(corpus_name).unwrap_or_else(|| {
        panic!(
            "family `{corpus_name}` is not declared under `unified:` in {} — add a row there",
            family_manifest_path().display()
        )
    })
}

/// The request-scoped parser configuration a unified case declares.
///
/// Read from the case's `init:` block and passed to the parser verbatim, by BOTH
/// unified harnesses (`unified_render` draws the tab, `unified_parity` gates CI). It
/// lives here so there is exactly one answer to "how is a case's parser configured":
/// each harness previously carried its own copy that INFERRED the config by sniffing
/// the input text, and the copies could disagree with each other and with the `init:`
/// the popup displayed — a case could declare `tool_output_mode=GuidedJson` and be
/// parsed as `Native` because its input did not happen to start with `[`.
#[derive(Debug, Clone, Default, serde::Deserialize, serde::Serialize, PartialEq)]
pub struct Init {
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub preserve_message_phases: bool,
    #[serde(default)]
    pub starting_state: String,
    #[serde(default)]
    pub tool_output_mode: String,
    #[serde(default)]
    pub named_tool: Option<String>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub reject_malformed_tool_calls: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub finish_at_eos: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub structural_tag: Option<StructuralTagRequest>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "unified_capture::present"
    )]
    pub model_context: Option<unified_capture::ModelContext>,
}

#[derive(Debug, Clone, serde::Deserialize, serde::Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct StructuralTagRequest {
    pub schema: serde_json::Value,
    pub rejected: Vec<String>,
}

impl Init {
    /// Report defaults as applied, retaining generation constraints in captures
    /// and popups rather than silently presenting a parser-only request.
    pub fn applied(&self) -> serde_json::Value {
        let mut value = serde_json::json!({
            "starting_state": if self.starting_state.is_empty() { "None" } else { &self.starting_state },
            "tool_output_mode": if self.tool_output_mode.is_empty() { "Native" } else { &self.tool_output_mode },
            "named_tool": self.named_tool,
        });
        if self.preserve_message_phases {
            value["preserve_message_phases"] = serde_json::json!(true);
        }
        if self.reject_malformed_tool_calls {
            value["reject_malformed_tool_calls"] = serde_json::json!(true);
        }
        if self.finish_at_eos {
            value["finish_at_eos"] = serde_json::json!(true);
        }
        if let Some(request) = &self.structural_tag {
            value["structural_tag"] =
                serde_json::to_value(request).expect("structural-tag request");
        }
        if let Some(context) = &self.model_context {
            value["model_context"] = serde_json::to_value(context).expect("model context");
        }
        value
    }
}

#[cfg(not(any(conformance_legacy_init, conformance_split_only)))]
impl Init {
    #[cfg(conformance_no_structural_tag)]
    pub fn validate_capture(
        &self,
        _family: &str,
        _tools: &[dynamo_parsers_v2::Tool],
        _chunks: &[String],
    ) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.structural_tag.is_none(),
            "structural-tag API unavailable"
        );
        Ok(())
    }

    #[cfg(not(conformance_no_structural_tag))]
    pub fn validate_capture(
        &self,
        family: &str,
        tools: &[dynamo_parsers_v2::Tool],
        chunks: &[String],
    ) -> anyhow::Result<()> {
        use dynamo_parsers_v2::structural_tag::{
            StructuralTagContext, StructuralTagSchemaMode, StructuralTagToolChoice,
        };
        use std::io::Write;
        let Some(request) = &self.structural_tag else {
            return Ok(());
        };
        anyhow::ensure!(
            !request.rejected.is_empty(),
            "structural-tag request needs rejection probes"
        );
        let builder = dynamo_parsers_v2::structural_tag_builder_for_family(family)
            .ok_or_else(|| anyhow::anyhow!("no structural-tag builder for {family}"))?;
        let tag = builder
            .build(&StructuralTagContext {
                tool_choice: StructuralTagToolChoice::None,
                tools,
                parallel_tool_calls: None,
                schema_mode: StructuralTagSchemaMode::Auto,
                structured_output_schema: Some(&request.schema),
                starts_in_reasoning: self.starting_state()
                    == dynamo_parsers_v2::UnifiedParserStartingState::Reasoning,
            })?
            .ok_or_else(|| anyhow::anyhow!("response schema produced no structural tag"))?;
        let stop_tokens: &[&str] = match family {
            "gpt_oss" | "harmony" => &["<|return|>"],
            _ => &[],
        };
        let script = std::env::var_os("CONFORMANCE_STRUCTURAL_TAG_CHECKER")
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("utils/src/check_structural_tag.py")
            });
        let python =
            std::env::var_os("CONFORMANCE_GRAMMAR_PYTHON").unwrap_or_else(|| "python3".into());
        let mut child = std::process::Command::new(python)
            .env_clear()
            .envs(
                [
                    "PATH",
                    "LD_LIBRARY_PATH",
                    "DYLD_LIBRARY_PATH",
                    "SystemRoot",
                    "PYTHONOPTIMIZE",
                    "TMPDIR",
                    "TMP",
                    "TEMP",
                ]
                .into_iter()
                .filter_map(|key| std::env::var_os(key).map(|value| (key, value))),
            )
            .arg(script)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()?;
        child
            .stdin
            .take()
            .expect("piped verifier input")
            .write_all(&serde_json::to_vec(&serde_json::json!({
                "structural_tag": tag, "chunks": chunks, "rejected": request.rejected,
                "stop_tokens": stop_tokens,
            }))?)?;
        let output = child.wait_with_output()?;
        anyhow::ensure!(
            output.status.success(),
            "structural-tag verifier: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let receipt: serde_json::Value = serde_json::from_slice(&output.stdout)?;
        anyhow::ensure!(
            receipt["engine"] == "xgrammar"
                && receipt["version"]
                    .as_str()
                    .is_some_and(|version| !version.is_empty())
                && receipt["checks"].as_u64().is_some_and(|n| n > 1),
            "invalid structural-tag verifier receipt"
        );
        Ok(())
    }
    /// An unknown value is a spec bug, not something to paper over with a default:
    /// silently falling back to `None`/`Native` is exactly the failure this replaced.
    pub fn starting_state(&self) -> dynamo_parsers_v2::UnifiedParserStartingState {
        use dynamo_parsers_v2::UnifiedParserStartingState as P;
        match self.starting_state.as_str() {
            "" | "None" => P::None,
            "Reasoning" => P::Reasoning,
            "Response" => P::Response,
            other => panic!("unknown init.starting_state `{other}` (None|Reasoning|Response)"),
        }
    }

    pub fn output_mode(&self) -> dynamo_parsers_v2::UnifiedToolOutputMode {
        use dynamo_parsers_v2::UnifiedToolOutputMode as O;
        match self.tool_output_mode.as_str() {
            "" | "Native" => O::Native,
            "GuidedJson" => O::GuidedJson {
                named_tool: self.named_tool.clone(),
            },
            other => panic!("unknown init.tool_output_mode `{other}` (Native|GuidedJson)"),
        }
    }

    /// Apply this configuration to a freshly created parser.
    pub fn apply(&self, parser: &mut Box<dyn dynamo_parsers_v2::UnifiedParser>, what: &str) {
        self.try_apply(parser)
            .unwrap_or_else(|e| panic!("{what}: initialize_request {self:?}: {e}"));
    }

    pub fn try_apply(
        &self,
        parser: &mut Box<dyn dynamo_parsers_v2::UnifiedParser>,
    ) -> anyhow::Result<()> {
        self.try_apply_to(parser.as_mut())
    }

    pub fn try_apply_to(
        &self,
        parser: &mut dyn dynamo_parsers_v2::UnifiedParser,
    ) -> anyhow::Result<()> {
        use dynamo_parsers_v2::{InvalidGuidedPayloadPolicy, UnifiedParserInit};
        #[cfg(not(conformance_legacy_message_phases))]
        parser.preserve_message_phases(self.preserve_message_phases);
        // A response schema constrains the answer to one JSON document, which is the
        // request fact the serving layer passes as the response framing.
        #[cfg(not(conformance_no_response_framing))]
        if self.structural_tag.is_some() {
            parser.set_response_framing(dynamo_parsers_v2::ResponseFraming::ConstrainedJson)?;
        }
        parser.initialize_request(UnifiedParserInit {
            starting_state: self.starting_state(),
            tool_output_mode: self.output_mode(),
            invalid_guided_payload: InvalidGuidedPayloadPolicy::RecoverAsText,
            ..UnifiedParserInit::default()
        })?;
        #[cfg(not(conformance_no_native_tool_policy))]
        if self.reject_malformed_tool_calls {
            parser.set_tool_call_policy(dynamo_parsers_v2::ToolCallPolicy {
                malformed: dynamo_parsers_v2::MalformedToolCallPolicy::Reject,
                ..Default::default()
            })?;
        }
        Ok(())
    }
}
