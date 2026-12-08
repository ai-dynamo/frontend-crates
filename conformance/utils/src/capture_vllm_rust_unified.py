#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Capture vLLM Rust parser output for the Unified conformance tab.

vLLM's native Rust `UnifiedParser` (crate `vllm-parser`, module `unified`) is NOT
exposed to Python (the PyO3 bindings only bind tool parsers), so — like
capture_vllm_rust.py — this builds a small temporary Rust binary that depends on the
`vllm-parser` + `vllm-tokenizer` crates from a checked-out vLLM source tree and feeds
the cases through the right unified parser per family:

  * gemma4 -> Gemma4UnifiedParser (native unified: one ordered pass)
  * qwen3/kimi_k2 -> CombinedParser(reasoning, tool)

Both emit ordered `UnifiedParserEvent { Text | Reasoning | ToolCall }`, which is exactly
the golden event schema. Output JSON: {"vllm_rust_version", "results": {id: {assembled,
chunks, parser}}}. Runs on the HOST (needs cargo + the vLLM rust source).

Usage:
  python3 capture_vllm_rust_unified.py --vllm-rust-source /path/to/vllm-0.25.1/rust \
      --job job.json --out conformance/unified/vllm_rust_capture.json
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

import yaml

from capture_stimulus import capture_input, capture_peer_results, unavailable_result, validate_family_scoped_cases
from dynamo_version import git_subprocess_env
from impls import vllm_capture_profile, vllm_tokenizer_markers
from unified_tools import SCHEMA_PATH

# Family parser wiring for the released 0.25.1 capture.
FAMILY_PARSERS = {
    "gemma4": ("unified", None, None),
    "deepseek_v4": ("combined", "DeepSeekV4ReasoningParser", "DeepSeekV4ToolParser"),
    "deepseek_v41": ("combined", "DeepSeekV4ReasoningParser", "DeepSeekV4ToolParser"),
    "glm47": ("combined", "Glm45ReasoningParser", "Glm47MoeToolParser"),
    "qwen3": ("combined", "Qwen3ReasoningParser", "Qwen3CoderToolParser"),
    "nemotron_v3": ("combined", "NemotronV3ReasoningParser", "Qwen3CoderToolParser"),
    "kimi_k2": ("combined", "KimiReasoningParser", "KimiK2ToolParser"),
}


TOKENIZER_AWARE_PARSERS = {
    **FAMILY_PARSERS,
    "beam": ("unified", None, None),
    "gpt_oss": ("harmony", None, None),
    "hermes": ("combined", None, "HermesToolParser"),
    "kimi_k3": ("unified", None, None),
    "minimax_m3": ("combined", "MiniMaxM3ReasoningParser", "MinimaxM3ToolParser"),
    "muse_glimmer": ("unified", None, None),
    "muse_spark": ("unified", None, None),
    "qwen3_coder": FAMILY_PARSERS["qwen3"],
}
BEAM_TEMPLATE = Path(__file__).with_name("beam_response_template.json")
HARMONY_HARNESS = Path(__file__).with_name("vllm_rust_harmony_capture.rs")


def _unsupported_request(case: dict) -> tuple[str, str] | None:
    """Classify request state the Rust parser API cannot receive."""
    init = case.get("init") or {}
    if init.get("tool_output_mode", "Native") == "GuidedJson":
        return (
            "vllm_rust_guided_json_unsupported",
            "vLLM Rust UnifiedParser accepts native model text only; it has no GuidedJson/tool-choice request API.",
        )
    if init.get("named_tool") is not None:
        return (
            "vllm_rust_named_tool_unsupported",
            "vLLM Rust UnifiedParser has no named-tool request API.",
        )
    starting_state = init.get("starting_state", "None")
    if starting_state == "Response":
        return (
            "vllm_rust_starting_state_unsupported",
            "vLLM Rust UnifiedParser has no request-prefilled Response starting-state API.",
        )
    if starting_state not in {"None", "Reasoning"}:
        return (
            "vllm_rust_starting_state_unsupported",
            f"vLLM Rust UnifiedParser capture does not recognize starting_state={starting_state!r}.",
        )
    return None

RUST_MAIN = r'''
use std::collections::BTreeMap;
use std::io::Read;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use vllm_parser::reasoning::{Qwen3ReasoningParser, ReasoningParser};
use vllm_parser::tool::{DeepSeekV4ToolParser, Glm47MoeToolParser, KimiK2ToolParser, Qwen3CoderToolParser, Tool, ToolParser};
use vllm_parser::unified::{
    CombinedParser, Gemma4UnifiedParser, UnifiedParser, UnifiedParserEvent, UnifiedParserOutput,
};
use vllm_tokenizer::test_utils::TestTokenizer;
use vllm_tokenizer::DynTokenizer;

#[derive(Deserialize)]
struct Job {
    cases: Vec<Case>,
}
#[derive(Deserialize)]
struct Case {
    id: String,
    family: String,
    input: String,
    tools: Vec<Tool>,
    #[serde(default)]
    chunks: Vec<String>,
    #[serde(default)]
    terminal_step: bool,
    #[serde(default)]
    init: Init,
}

#[derive(Default, Deserialize)]
struct Init {
    #[serde(default)]
    starting_state: String,
}

#[derive(Serialize)]
struct CaseOut {
    assembled: Vec<Value>,
    chunks: Vec<Vec<Value>>,
    parser: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
}

fn make_parser(family: &str, tools: &[Tool]) -> (Box<dyn UnifiedParser>, String) {
    if family == "gemma4" {
        let tok: DynTokenizer = Arc::new(
            TestTokenizer::new()
                .with_special_token("<|channel>", 256)
                .with_special_token("<channel|>", 257),
        );
        return (
            Gemma4UnifiedParser::create(tools, tok).expect("gemma4 unified create"),
            "vLLM Rust (UnifiedParser)".to_string(),
        );
    }
    let tokenizer = if family == "kimi_k2" {
        TestTokenizer::new()
            .with_special_token("<think>", 256)
            .with_special_token("</think>", 257)
    } else {
        TestTokenizer::new()
            .with_regular_token("<think>", 256)
            .with_regular_token("</think>", 257)
    };
    let reasoning = Qwen3ReasoningParser::create(Arc::new(tokenizer))
        .expect("standard think reasoning parser");
    let tool = match family {
        "qwen3" | "nemotron_v3" => Qwen3CoderToolParser::create(tools),
        "kimi_k2" => KimiK2ToolParser::create(tools),
        "deepseek_v4" | "deepseek_v41" => DeepSeekV4ToolParser::create(tools),
        "glm47" => Glm47MoeToolParser::create(tools),
        other => panic!("no vLLM Rust unified mapping for family `{other}`"),
    }.expect("registered tool parser");
    (
        Box::new(CombinedParser::new(Some(reasoning), Some(tool))),
        "vLLM Rust (CombinedParser)".to_string(),
    )
}

fn prompt_token_ids(case: &Case) -> Vec<u32> {
    if case.init.starting_state != "Reasoning" {
        return Vec::new();
    }
    match case.family.as_str() {
        // These IDs match the TestTokenizer profiles in make_parser(). The
        // parser only needs the open-reasoning marker to detect the prompt's
        // initial state; generated text still supplies the closing marker.
        "gemma4" => vec![256],
        "qwen3" | "nemotron_v3" | "kimi_k2" | "deepseek_v4" | "deepseek_v41" | "glm47" => vec![256],
        other => panic!("no prompt marker profile for family `{other}`"),
    }
}

/// Coalesce an ordered event list into JSON [reasoning|text|tool_call], merging
/// per-`tool_index` ToolCall deltas into one call (mirrors the Dynamo feed()).
fn events_to_json(events: &[UnifiedParserEvent]) -> Vec<Value> {
    let mut out: Vec<Value> = Vec::new();
    let mut slots: BTreeMap<usize, usize> = BTreeMap::new();
    let mut names: BTreeMap<usize, String> = BTreeMap::new();
    let mut raw_args: BTreeMap<usize, String> = BTreeMap::new();
    for ev in events {
        match ev {
            UnifiedParserEvent::Reasoning(t) => out.push(json!({"kind":"reasoning","text":t})),
            UnifiedParserEvent::Text(t) => out.push(json!({"kind":"text","text":t})),
            UnifiedParserEvent::ToolCall(d) => {
                slots.entry(d.tool_index).or_insert_with(|| {
                    out.push(json!({"kind":"tool_call","name":"","arguments":{}}));
                    out.len() - 1
                });
                if let Some(n) = &d.name {
                    names.entry(d.tool_index).or_default().push_str(n);
                }
                raw_args.entry(d.tool_index).or_default().push_str(&d.arguments);
            }
        }
    }
    for (ti, pos) in &slots {
        let name = names.get(ti).cloned().unwrap_or_default();
        let raw = raw_args.get(ti).cloned().unwrap_or_default();
        let args: Value = if raw.trim().is_empty() {
            json!({})
        } else {
            serde_json::from_str(&raw).unwrap_or(Value::String(raw))
        };
        out[*pos] = json!({"kind":"tool_call","name":name,"arguments":args});
    }
    out
}

/// Raw per-chunk deltas (not coalesced), matching the Dynamo chunk feed shape.
fn deltas_to_json(events: &[UnifiedParserEvent]) -> Vec<Value> {
    events
        .iter()
        .map(|ev| match ev {
            UnifiedParserEvent::Reasoning(t) => json!({"kind":"reasoning","text":t}),
            UnifiedParserEvent::Text(t) => json!({"kind":"text","text":t}),
            UnifiedParserEvent::ToolCall(d) => {
                json!({"kind":"tool_call","name":d.name,"arguments":d.arguments})
            }
        })
        .collect()
}

fn main() {
    let mut buf = String::new();
    std::io::stdin().read_to_string(&mut buf).unwrap();
    let job: Job = serde_json::from_str(&buf).unwrap();
    let mut results: BTreeMap<String, CaseOut> = BTreeMap::new();

    for case in &job.cases {
        let (mut p, parser) = make_parser(&case.family, &case.tools);
        let mut error: Option<String> = None;

        let prompt_ids = prompt_token_ids(case);
        if !prompt_ids.is_empty() {
            if let Err(e) = p.initialize(&prompt_ids) {
                error = Some(format!("UnifiedParserError::{e:?}"));
            }
        }

        // Batch: whole input -> assembled events.
        let mut out = UnifiedParserOutput::default();
        if error.is_none() {
            if let Err(e) = p.parse_into(&case.input, &mut out) {
            error = Some(format!("UnifiedParserError::{e:?}"));
            }
        }
        if error.is_none() {
            match p.finish() {
                Ok(fin) => out.events.extend(fin.events),
                Err(e) => {
                    error.get_or_insert_with(|| format!("UnifiedParserError::{e:?}"));
                }
            }
        }
        let assembled = events_to_json(&out.events);

        // Streaming: fresh parser, per-chunk deltas.
        let (mut ps, _) = make_parser(&case.family, &case.tools);
        if !prompt_ids.is_empty() {
            if let Err(e) = ps.initialize(&prompt_ids) {
                error.get_or_insert_with(|| format!("UnifiedParserError::{e:?}"));
            }
        }
        let mut chunk_rows: Vec<Vec<Value>> = Vec::new();
        for (i, ch) in case.chunks.iter().enumerate() {
            let mut co = UnifiedParserOutput::default();
            if let Err(e) = ps.parse_into(ch, &mut co) {
                error.get_or_insert_with(|| format!("UnifiedParserError::{e:?}"));
            }
            if !case.terminal_step && i == case.chunks.len() - 1 {
                match ps.finish() {
                    Ok(fin) => co.events.extend(fin.events),
                    Err(e) => {
                        error.get_or_insert_with(|| format!("UnifiedParserError::{e:?}"));
                    }
                }
            }
            chunk_rows.push(deltas_to_json(&co.events));
        }
        if case.terminal_step {
            match ps.finish() {
                Ok(fin) => chunk_rows.push(deltas_to_json(&fin.events)),
                Err(e) => {
                    error.get_or_insert_with(|| format!("UnifiedParserError::{e:?}"));
                    chunk_rows.push(Vec::new());
                }
            }
        }

        results.insert(
            case.id.clone(),
            CaseOut { assembled, chunks: chunk_rows, parser, error },
        );
    }

    let feed = json!({"vllm_rust_version": "0.25.1", "results": results});
    println!("{}", serde_json::to_string(&feed).unwrap());
}
'''


TOKENIZER_AWARE_SETUP = r'''
fn tokenizer(family: &str) -> DynTokenizer {
    let tokens: &[&str] = match family {
        "gemma4" => &["<|channel>", "<channel|>", "<|tool_call>", "<tool_call|>", "<|turn>", "<|tool_response>"],
        "kimi_k3" => &["<|open|>", "<|close|>", "<|sep|>", "<|end_of_msg|>"],
        "muse_glimmer" | "muse_spark" => &["<|start|>", "<|message|>", "<|eom|>", "<|eot|>"],
        "beam" => &["<|start|>", "<|channel|>", "<|message|>", "<|end|>", "<|call|>", "<|return|>", "<|constrain|>"],
        "minimax_m3" => &["<mm:think>", "</mm:think>", "]<]minimax[>["],
        "hermes" => &["<tool_call>", "</tool_call>"],
        "mistral_4" => &[__MISTRAL_4_MARKERS__],
        _ => &["<think>", "</think>"],
    };
    let mut tok = TestTokenizer::new();
    for (index, marker) in tokens.iter().enumerate() {
        tok = tok.with_special_token(*marker, 256 + index as u32);
    }
    Arc::new(tok)
}

fn decoded_input(tokenizer: &DynTokenizer, input: &str) -> DecodedText {
    let mut decoder = tokenizer.create_decode_stream(&[], false, 0);
    for id in tokenizer.encode(input, false).expect("encode authored text") {
        decoder.push_token(id).expect("feed authored token");
    }
    let decoded = decoder.flush(None).expect("flush authored tokens").1;
    assert_eq!(decoded.text, input);
    decoded
}

fn make_parser(family: &str, tools: &[Tool], tok: DynTokenizer) -> (Box<dyn UnifiedParser>, String) {
    use vllm_parser::reasoning::{
        DeepSeekV4ReasoningParser, DeepSeekV41ReasoningParser, Glm47ReasoningParser,
        KimiK2ReasoningParser, MiniMaxM3ReasoningParser, NemotronV3ReasoningParser,
    };
    use vllm_parser::tool::{DeepSeekV41ToolParser, HermesToolParser, MinimaxM3ToolParser};
    use vllm_parser::unified::{BeamUnifiedParser, KimiK3UnifiedParser, MuseUnifiedParser, ResponseTemplate};

    let unified = match family {
        "beam" => {
            let json = serde_json::from_str(include_str!("beam_response_template.json")).expect("decode upstream Beam template");
            let template = ResponseTemplate::from_json(&json).expect("validate upstream Beam template");
            Some(Box::new(BeamUnifiedParser::new(Arc::new(template), tools, tok.clone())) as Box<dyn UnifiedParser>)
        }
        "gemma4" => Some(Gemma4UnifiedParser::create(tools, tok.clone()).expect("Gemma4 constructor")),
        "kimi_k3" => Some(KimiK3UnifiedParser::create(tools, tok.clone()).expect("Kimi K3 constructor")),
        "muse_glimmer" | "muse_spark" => Some(MuseUnifiedParser::create(tools, tok.clone()).expect("Muse constructor")),
        _ => None,
    };
    if let Some(parser) = unified {
        return (parser, "vLLM Rust (UnifiedParser)".to_string());
    }
    let reasoning = match family {
        "deepseek_v4" => Some(DeepSeekV4ReasoningParser::create(tok.clone())),
        "deepseek_v41" => Some(DeepSeekV41ReasoningParser::create(tok.clone())),
        "glm47" => Some(Glm47ReasoningParser::create(tok.clone())),
        "kimi_k2" => Some(KimiK2ReasoningParser::create(tok.clone())),
        "minimax_m3" => Some(MiniMaxM3ReasoningParser::create(tok.clone())),
        #[cfg(feature = "vllm_035")]
        "mistral_4" => Some(vllm_parser::reasoning::MistralReasoningParser::create(tok.clone())),
        "nemotron_v3" => Some(NemotronV3ReasoningParser::create(tok.clone())),
        "qwen3" | "qwen3_coder" => Some(Qwen3ReasoningParser::create(tok.clone())),
        "hermes" => None,
        other => panic!("no released reasoning parser mapping for {other}"),
    }.transpose().expect("registered reasoning constructor");
    let tool = match family {
        "deepseek_v4" => DeepSeekV4ToolParser::create(tools, tok),
        "deepseek_v41" => DeepSeekV41ToolParser::create(tools, tok),
        "glm47" => Glm47MoeToolParser::create(tools, tok),
        "hermes" => HermesToolParser::create(tools, tok),
        "kimi_k2" => KimiK2ToolParser::create(tools, tok),
        "minimax_m3" => MinimaxM3ToolParser::create(tools, tok),
        #[cfg(feature = "vllm_035")]
        "mistral_4" => vllm_parser::tool::MistralToolParser::create(tools, tok),
        "qwen3" | "qwen3_coder" | "nemotron_v3" => Qwen3CoderToolParser::create(tools, tok),
        other => panic!("no released tool parser mapping for {other}"),
    }.expect("registered tool constructor");
    (Box::new(CombinedParser::new(reasoning, Some(tool))), "vLLM Rust (CombinedParser)".to_string())
}

fn prompt_token_ids(case: &Case, tok: &DynTokenizer) -> Vec<u32> {
    let prompt = match (case.family.as_str(), case.init.starting_state.as_str()) {
        ("beam", "Reasoning") => "<|start|>assistant<|channel|>analysis<|message|>",
        ("beam", "Response") => "<|start|>assistant<|channel|>final<|message|>",
        ("beam", _) => "<|start|>assistant",
        ("kimi_k3", "Reasoning") => "<|open|>think<|sep|>",
        ("kimi_k3", "Response") => "<|open|>response<|sep|>",
        ("gemma4", "Reasoning") => "<|channel>",
        ("minimax_m3", "Reasoning") => "<mm:think>",
        ("mistral_4", "Reasoning") => "[THINK]",
        (_, "Reasoning") => "<think>",
        _ => "",
    };
    tok.encode(prompt, false).expect("encode authored prompt state")
}

'''


def _vllm_rust_version(vllm_rust_source: Path, parser_crate: Path) -> str:
    """Read the version from the checked-out vLLM Rust workspace, never a literal."""
    root = vllm_rust_source.parent.resolve()
    git_env = git_subprocess_env()
    top = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"],
        cwd=root, env=git_env, capture_output=True, text=True,
    )
    if top.returncode != 0 or Path(top.stdout.strip()).resolve() != root:
        raise ValueError(f"vLLM Rust capture requires its own Git checkout: {root}")
    status = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=all", "--", str(vllm_rust_source.resolve())],
        cwd=root, env=git_env, capture_output=True, text=True,
    )
    if status.returncode != 0 or status.stdout.strip():
        raise ValueError(f"vLLM Rust capture requires clean Rust source: {vllm_rust_source}")
    tag = subprocess.run(
        ["git", "describe", "--tags", "--exact-match", "HEAD"],
        cwd=root, env=git_env, capture_output=True, text=True,
    )
    if tag.returncode == 0 and re.fullmatch(r"v?\d+\.\d+\.\d+", tag.stdout.strip()):
        return tag.stdout.strip().removeprefix("v")
    # The parser crate has its own version, and a checkout's directory can be
    # renamed. Neither establishes which vLLM release produced the observation.
    raise ValueError(
        f"vLLM Rust capture requires an exact semantic release tag at HEAD: {vllm_rust_source}"
    )


def rust_main(version: str, unified_api: str) -> str:
    source = RUST_MAIN.replace('"vllm_rust_version": "0.25.1"',
                               f'"vllm_rust_version": {json.dumps(version)}')
    # Newer releases carry token attribution with decoded reasoning text. The
    # authored corpus supplies text, so use the released unattributed constructor.
    if re.search(r"fn\s+parse_into\s*\([^)]*\bdelta:\s*DecodedText\b", unified_api):
        source = source.replace("use vllm_tokenizer::DynTokenizer;", "use vllm_tokenizer::{DecodedText, DynTokenizer};")
        source = source.replace('"kind":"reasoning","text":t', '"kind":"reasoning","text":t.text')
        source = source.replace("p.parse_into(&case.input, &mut out)", "p.parse_into(DecodedText::unattributed(case.input.clone()), &mut out)")
        source = source.replace("ps.parse_into(ch, &mut co)", "ps.parse_into(DecodedText::unattributed(ch.clone()), &mut co)")
    if vllm_capture_profile(version).tokenizer_aware:
        start = source.index("fn make_parser(")
        end = source.index("/// Coalesce", start)
        mistral_markers = ", ".join(json.dumps(marker) for marker in vllm_tokenizer_markers("mistral_4"))
        setup = TOKENIZER_AWARE_SETUP.replace("__MISTRAL_4_MARKERS__", mistral_markers)
        source = source[:start] + setup + source[end:]
        source = source.replace(
            "let (mut p, parser) = make_parser(&case.family, &case.tools);",
            "let tokenizer = tokenizer(&case.family);\n"
            "        let (mut p, parser) = make_parser(&case.family, &case.tools, tokenizer.clone());",
        )
        source = source.replace("prompt_token_ids(case)", "prompt_token_ids(case, &tokenizer)")
        source = source.replace(
            "let (mut ps, _) = make_parser(&case.family, &case.tools);",
            "let (mut ps, _) = make_parser(&case.family, &case.tools, tokenizer.clone());\n"
            "        let mut attributed = decoded_input(&tokenizer, &case.input);",
        )
        source = source.replace("DecodedText::unattributed(case.input.clone())", "decoded_input(&tokenizer, &case.input)")
        source = source.replace("DecodedText::unattributed(ch.clone())", "attributed.drain_prefix(ch.len())")
    return source


def workspace_patch_tables(workspace: Path) -> str:
    # Cargo ignores dependency manifests' patches and resolves local paths
    # against the manifest that declares them.
    manifest = tomllib.loads((workspace / "Cargo.toml").read_text())
    lines = []
    for registry, crates in manifest.get("patch", {}).items():
        lines.append(f"[patch.{json.dumps(registry, ensure_ascii=False)}]")
        for name, spec in crates.items():
            if isinstance(spec, str):
                value = json.dumps(spec, ensure_ascii=False)
            else:
                if "path" in spec:
                    spec = {**spec, "path": str((workspace / spec["path"]).resolve())}
                fields = []
                for key, field in spec.items():
                    if not (isinstance(field, (str, bool))
                            or isinstance(field, list) and all(isinstance(item, str) for item in field)):
                        raise ValueError(f"Unsupported Cargo patch value: {registry}.{name}.{key}")
                    fields.append(f"{json.dumps(key, ensure_ascii=False)} = {json.dumps(field, ensure_ascii=False)}")
                value = "{ " + ", ".join(fields) + " }"
            lines.append(f"{json.dumps(name, ensure_ascii=False)} = {value}")
    return "\n".join(lines)


def build_and_run(vllm_rust_source: Path, job_json: str, *, harmony=False) -> str:
    """Create a temp crate depending on the vLLM rust parser/tokenizer crates, build,
    and run it with the job on stdin. Returns the captured stdout JSON."""
    parser_crate = vllm_rust_source / "src/parser"
    tok_crate = vllm_rust_source / "src/tokenizer"
    for p in (parser_crate / "Cargo.toml", tok_crate / "Cargo.toml"):
        if not p.exists():
            sys.exit(f"vLLM rust crate not found: {p}")
    version = _vllm_rust_version(vllm_rust_source, parser_crate)
    profile = vllm_capture_profile(version)
    default_features = '["vllm_035"]' if profile.rust_035_api else "[]"
    unified_api = (parser_crate / "src/unified/mod.rs").read_text()
    workspace_patches = workspace_patch_tables(vllm_rust_source)

    with tempfile.TemporaryDirectory(prefix="vllm-rust-uni-") as td:
        crate = Path(td)
        # Cargo's build lock ends before execution; each harness must own its
        # binary even when concurrent jobs share the dependency target directory.
        package_name = f"vllm-rust-unified-capture-{crate.name}"
        (crate / "src").mkdir()
        harmony_dependencies = ""
        if harmony:
            harmony_dependencies = f'''
anyhow = "1"
futures = "0.3"
openai-harmony = {{ package = "oss-harmony", git = "https://github.com/oss-harmony/harmony", tag = "v0.0.11", default-features = false }}
vllm-chat = {{ path = "{vllm_rust_source / 'src/chat'}" }}
vllm-llm = {{ path = "{vllm_rust_source / 'src/llm'}" }}
vllm-text = {{ path = "{vllm_rust_source / 'src/text'}" }}
'''
        (crate / "Cargo.toml").write_text(f'''[package]
name = "{package_name}"
version = "0.0.0"
edition = "2024"

[features]
default = {default_features}
vllm_035 = []

[dependencies]
vllm-parser = {{ path = "{parser_crate}" }}
vllm-tokenizer = {{ path = "{tok_crate}", features = ["test-utils"] }}
serde = {{ version = "1", features = ["derive"] }}
serde_json = "1"
{harmony_dependencies}

[workspace]
{workspace_patches}
''')
        harness = HARMONY_HARNESS.read_text() if harmony else rust_main(version, unified_api)
        (crate / "src/main.rs").write_text(harness)
        if profile.tokenizer_aware and not harmony:
            (crate / "src/beam_response_template.json").write_bytes(BEAM_TEMPLATE.read_bytes())
        subprocess.run(["cargo", "fmt"], cwd=crate, check=True, capture_output=True, text=True)
        build = subprocess.run(
            ["cargo", "build", "--quiet"],
            cwd=crate, capture_output=True, text=True)
        if build.returncode != 0:
            sys.exit(f"cargo build failed:\n{build.stderr}")
        target = Path(os.environ.get("CARGO_TARGET_DIR", str(crate / "target")))
        if not target.is_absolute():
            target = (crate / target).resolve()
        run = subprocess.run(
            [str(target / "debug" / package_name)],
            input=job_json, capture_output=True, text=True)
        if run.returncode != 0:
            sys.exit(f"capture run failed:\n{run.stderr}")
        return run.stdout


def capture_job(vllm_rust_source, job):
    validate_family_scoped_cases(job.get("cases", []))
    feed = {}
    schema_bytes = SCHEMA_PATH.read_bytes()
    version = _vllm_rust_version(vllm_rust_source, vllm_rust_source / "src/parser")

    profile = vllm_capture_profile(version)
    family_parsers = TOKENIZER_AWARE_PARSERS if profile.tokenizer_aware else FAMILY_PARSERS
    if profile.rust_035_api:
        family_parsers = {
            **family_parsers,
            "mistral_4": ("combined", "MistralReasoningParser", "MistralToolParser"),
        }

    def unsupported_reason(case):
        if profile.tokenizer_aware:
            init = case.get("init") or {}
            family = case["family"]
            state = init.get("starting_state", "None")
            if case.get("finish_reason", "stop") not in {"stop", "length"}:
                return "peer_termination_unsupported", "Parser-only replay supports serving stop or length termination."
            if state == "Reasoning" and family in {"gpt_oss", "hermes", "muse_glimmer", "muse_spark"}:
                return "vllm_rust_starting_state_unsupported", "The released parser cannot apply reasoning prefill for this family."
            if state == "Response" and family in {"beam", "kimi_k3"}:
                # These released parsers select the response state from prompt IDs.
                case = {**case, "init": {**init, "starting_state": "None"}}
        return _unsupported_request(case)

    unsupported = {}
    for case in job.get("cases", []):
        if case["family"] in family_parsers:
            continue
        request = capture_input({**case, "chunks": [{"delta_text": chunk} for chunk in case.get("chunks", [])]})
        detail = f"No vLLM Rust Unified parser is registered for {case['family']} at {version}."
        unsupported[case["id"]] = unavailable_result(
            "vllm_rust_parser_not_registered",
            detail,
            capture=request,
            observation=True,
        )

    if unsupported and all(case["family"] not in family_parsers for case in job.get("cases", [])):
        return {
            "vllm_rust_version": version,
            "results": unsupported,
        }

    def capture(cases):
        harmony = profile.tokenizer_aware and cases[0]["family"] == "gpt_oss"
        feed.update(json.loads(build_and_run(vllm_rust_source, json.dumps({"cases": cases}), harmony=harmony)))
        return feed["results"]

    results = capture_peer_results(
        job.get("cases", []),
        family_parsers,
        capture,
        tools=json.loads(schema_bytes),
        supports_finish=True,
        supports_init=True,
        supports_tools=True,
        unsupported_reason=unsupported_reason,
    )
    if SCHEMA_PATH.read_bytes() != schema_bytes:
        raise ValueError("tool schema changed during peer capture")
    feed["vllm_rust_version"] = version
    return {**feed, "results": {**unsupported, **results}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vllm-rust-source", required=True, type=Path)
    ap.add_argument("--job", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    data = capture_job(args.vllm_rust_source, json.loads(args.job.read_text()))
    args.out.write_text(yaml.dump(data, default_flow_style=False, sort_keys=False,
                                  allow_unicode=True, width=4096))
    print(f"wrote {args.out} "
          f"(vllm_rust_version={data.get('vllm_rust_version')}, "
          f"results={len(data['results'])})")


if __name__ == "__main__":
    main()
