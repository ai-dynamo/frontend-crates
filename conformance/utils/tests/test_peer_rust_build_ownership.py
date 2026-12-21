# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
from bazel_test_support import STUB_PYTHON
import yaml

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import capture_vllm_rust_unified as capture
from impls import parser_families_path, vllm_capture_profile, vllm_rust_families, vllm_unified_pipelines


@pytest.mark.parametrize(("version", "features"), [("0.34.1", []), ("0.35.1", ["vllm_035"])])
def test_vllm_release_profile(version, features):
    profile = vllm_capture_profile(version)
    assert profile["tokenizer_aware"]
    assert profile["cargo_features"] == features
    assert ("mistral_4" in vllm_rust_families(profile)) == bool(features)
    assert vllm_unified_pipelines(version)["deepseek_v41"] == ("deepseek_v41", "deepseek_v41")


def test_unknown_vllm_release_requires_registry_entry():
    with pytest.raises(ValueError, match=r"Unsupported vLLM release '0\.99\.0'.*parser_families\.yaml"):
        vllm_capture_profile("0.99.0")


@pytest.mark.parametrize("version", ["0.34.0", "0.35.0"])
def test_generated_rust_arms_follow_registry(version):
    registry = yaml.safe_load(parser_families_path().read_text())
    profile = registry["vllm_releases"][version.rsplit(".", 1)[0]]
    release_additions = {family for config in registry["vllm_releases"].values() for family in config["rust_additions"]}
    source = capture.rust_main(version, "fn parse_into(&mut self, delta: DecodedText)")
    for family, row in registry["unified"].items():
        rust = row.get("vllm_rust")
        if not rust:
            continue
        if rust.get("mode") == "harmony" or (family in release_additions and family not in profile["rust_additions"]):
            assert f'"{family}" =>' not in source
            continue
        if "marker_set" in rust or "markers" in rust:
            markers = row[rust["marker_set"]] if "marker_set" in rust else rust["markers"]
            assert f'"{family}" => &{json.dumps(markers, ensure_ascii=False)}' in source
        for state, prefix in rust.get("prompt", {}).items():
            pattern = "_" if state == "default" else json.dumps(state)
            assert f'("{family}", {pattern}) => {json.dumps(prefix)}' in source
        arms = re.findall(rf'^        "{family}" =>.*(?:\n {{12,}}.*)*', source, re.MULTILINE)
        for kind in ("unified", "reasoning", "tool"):
            constructor = rust.get(kind)
            if constructor:
                assert any(f"::{constructor}::" in arm for arm in arms)


@pytest.mark.parametrize("target_mode", ["local", "absolute", "relative"])
@pytest.mark.parametrize(("first", "second"), [("0.25.1", "0.26.0"), ("0.34.1", "0.35.1")])
def test_interleaved_release_builds_execute_their_own_binary(tmp_path, monkeypatch, target_mode, first, second):
    sources = {}
    for version in (first, second):
        source = tmp_path / version / "rust"
        for name in ("parser", "tokenizer"):
            crate = source / "src" / name
            crate.mkdir(parents=True)
            (crate / "Cargo.toml").write_text(f'[package]\nname = "vllm-{name}"\nversion = "0.0.0"\n')
        (source / "Cargo.toml").write_text(
            '[workspace]\n[patch.crates-io]\npcre2 = { git = "https://example.com/pcre2", rev = "deadbeef" }\n'
            'local-patch = { path = "vendor/local", features = ["test"], default-features = false }\n'
            '[patch."https://example.com/empty"]\n'
            '[profile.dev]\npanic = "abort"\n'
        )
        unified = source / "src/parser/src/unified"
        unified.mkdir(parents=True)
        (unified / "mod.rs").write_text("trait UnifiedParser { fn parse_into(&mut self, delta: &str); }\n")
        sources[version] = source
    monkeypatch.setattr(capture, "_vllm_rust_version", lambda source, _parser: source.parent.name)
    if target_mode == "absolute":
        monkeypatch.setenv("CARGO_TARGET_DIR", str(tmp_path / "shared-target"))
    elif target_mode == "relative":
        monkeypatch.setenv("CARGO_TARGET_DIR", "../shared-target")
    else:
        monkeypatch.delenv("CARGO_TARGET_DIR", raising=False)

    real_run = subprocess.run
    second_results = []
    built_paths = []

    def run(command, **kwargs):
        if command[0] != "cargo":
            return real_run(command, **kwargs)
        if command[1] == "build":
            crate = Path(kwargs["cwd"])
            manifest = tomllib.loads((crate / "Cargo.toml").read_text())
            assert manifest["patch"]["crates-io"]["pcre2"]["rev"] == "deadbeef"
            assert "profile" not in manifest
            source = Path(manifest["dependencies"]["vllm-parser"]["path"]).parents[1]
            version = source.parent.name
            assert manifest["patch"]["crates-io"]["local-patch"] == {
                "path": str(source / "vendor/local"), "features": ["test"], "default-features": False,
            }
            assert manifest["features"]["default"] == (["vllm_035"] if version == "0.35.1" else [])
            target = Path(os.environ.get("CARGO_TARGET_DIR", str(crate / "target")))
            if not target.is_absolute():
                target = (crate / target).resolve()
            binary = target / "debug" / manifest["package"]["name"]
            binary.parent.mkdir(parents=True, exist_ok=True)
            binary.write_text(
                f"#!{STUB_PYTHON}\n"
                "import json\nimport sys\n"
                f"print(json.dumps({{'version': {version!r}, 'job': json.load(sys.stdin)}}))\n"
            )
            binary.chmod(0o700)
            built_paths.append(binary)
            if version == first:
                # A second build finishes and runs after the first publication,
                # before its caller spawns the executable. No timing is assumed.
                second_results.append(json.loads(capture.build_and_run(sources[second], '{"job": "second"}')))
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(capture.subprocess, "run", run)
    first_result = json.loads(capture.build_and_run(sources[first], '{"job": "first"}'))
    assert first_result == {"version": first, "job": {"job": "first"}}
    assert second_results == [{"version": second, "job": {"job": "second"}}]
    assert len(set(built_paths)) == 2
    if target_mode != "local":
        assert built_paths[0].parent == built_paths[1].parent
