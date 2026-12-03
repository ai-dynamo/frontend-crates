# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Validate capture origins shared by refresh, export, and capture harnesses.

Conformance selections and filenames use only crate versions. The legacy
producer protocol retains source-qualified identities as provenance, never as
selectable versions. The digest covers parser crates, the split-path protocol
dependency, and workspace build inputs. Conformance outputs are excluded so a
capture cannot change its own producer identity.
"""

import argparse
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path

from capture_versions import DYNAMO_VERSION_RE

ENV_OVERRIDE = "CONFORMANCE_DYNAMO_V2_LABEL"
GIT_FACTS_ENV = "CONFORMANCE_GIT_FACTS"
CRATE_SOURCE_PATHS = (
    "parsers/v1/src", "parsers/v1/Cargo.toml", "parsers/v1/build.rs",
    "parsers/v2/src", "parsers/v2/Cargo.toml", "parsers/v2/build.rs",
    "protocols/src", "protocols/Cargo.toml", "protocols/build.rs",
)
SOURCE_PATHS = (
    *CRATE_SOURCE_PATHS,
    "Cargo.toml", "Cargo.lock",
    "rust-toolchain", "rust-toolchain.toml", ".cargo",
)
_EXTERNAL_GIT_ENV = (
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    "GIT_COMMON_DIR",
    "GIT_DIR",
    "GIT_INDEX_FILE",
    "GIT_OBJECT_DIRECTORY",
    "GIT_WORK_TREE",
)


def _capture_records(captures: dict, version: str) -> list:
    layer = captures.get(version)
    if isinstance(layer, dict):
        records = layer.get("records")
        return list(records.values()) if isinstance(records, dict) else []
    return list(layer) if isinstance(layer, list) else []


def _legacy_records(captures: dict, version: str) -> list:
    records = _capture_records(captures, version)
    for label in captures:
        if isinstance(label, str) and re.fullmatch(rf"{re.escape(version)}\.patch\d+", label):
            records.extend(_capture_records(captures, label))
    return records


def _legacy_record_matches_current_source(record: object, current: dict) -> bool:
    return isinstance(record, dict) and all(
        record.get(key) == current[key]
        for key in ("crate_version", "source_sha256", "source_id", "source_paths")
    )


def git_subprocess_env() -> dict[str, str]:
    env = os.environ.copy()
    for name in _EXTERNAL_GIT_ENV:
        env.pop(name, None)
    return env


def crate_version(cargo_toml: Path) -> str:
    package = tomllib.loads(cargo_toml.read_text()).get("package", {})
    version = package.get("version")
    if not isinstance(version, str) or not DYNAMO_VERSION_RE.fullmatch(version):
        raise ValueError(f"no explicit valid [package] version in {cargo_toml}")
    return version


def _git(repo_root: Path, *args: str) -> bytes:
    return subprocess.run(
        ["git", "-C", str(repo_root), *args],
        check=True,
        capture_output=True,
        env=git_subprocess_env(),
    ).stdout


def source_fingerprint(repo_root: Path, revision: str | None = None, *, source_paths: tuple[str, ...] = SOURCE_PATHS) -> str:
    entries = {}
    if revision is not None:
        # Read blobs directly: export-ignore/subst attributes must not alter identity.
        tree = _git(repo_root, "ls-tree", "-rz", revision, "--", *source_paths)
        records = [entry.split(b"\t", 1) for entry in tree.split(b"\0") if entry]
        objects = b"".join(meta.split()[2] + b"\n" for meta, _ in records)
        blobs = subprocess.run(
            ["git", "-C", str(repo_root), "cat-file", "--batch"],
            input=objects,
            check=True,
            capture_output=True,
            env=git_subprocess_env(),
        ).stdout
        stream = io.BytesIO(blobs)
        for meta, name in records:
            mode, kind, _oid = meta.split()
            if kind != b"blob" or mode not in (b"100644", b"100755", b"120000"):
                raise ValueError(f"unsupported source entry: {os.fsdecode(name)}")
            size = int(stream.readline().split()[2])
            entries[os.fsdecode(name)] = (2 if mode == b"120000" else int(mode == b"100755"), stream.read(size))
            assert stream.read(1) == b"\n"
    else:
        # Include ignored/untracked files too: Rust can compile an untracked module.
        paths = _git(repo_root, "ls-files", "-z", "--cached", "--others", "--", *source_paths)
        for raw in set(paths.split(b"\0")) - {b""}:
            name = os.fsdecode(raw)
            path = repo_root / name
            if path.is_symlink():
                # Git owns the link text, never the external target's bytes.
                entries[name] = (2, os.fsencode(os.readlink(path)))
                continue
            if not path.exists():
                continue
            entries[name] = (bool(path.stat().st_mode & 0o111), path.read_bytes())
    digest = hashlib.sha256(b"dynamo-capture-source-v1\0")
    for name, (executable, contents) in sorted(entries.items()):
        digest.update(os.fsencode(name) + b"\0" + bytes([executable]))
        digest.update(len(contents).to_bytes(8, "big"))
        digest.update(contents)
    return digest.hexdigest()


def git_facts(repo_root: Path) -> dict:
    """Capture the Git-derived identity once for conformance readers."""
    repo_root = repo_root.resolve()
    actual_root = Path(os.fsdecode(_git(repo_root, "rev-parse", "--show-toplevel")).strip())
    if actual_root != repo_root:
        raise ValueError(f"expected repository root {actual_root}, got {repo_root}")
    version = crate_version(repo_root / "parsers/v2/Cargo.toml")
    tag = f"dynamo-parsers-v2-v{version}"
    ref = f"refs/tags/{tag}"
    tags = _git(repo_root, "tag", "--list", tag).decode().splitlines()
    release_commit = _git(repo_root, "rev-parse", f"{ref}^{{commit}}").decode().strip() if tag in tags else None
    return {
        "repo_root": str(repo_root),
        "crate_version": version,
        "source_sha256": source_fingerprint(repo_root),
        "git_commit": _git(repo_root, "rev-parse", "HEAD").decode().strip(),
        "git_head_tree": _git(repo_root, "rev-parse", "HEAD^{tree}").decode().strip(),
        "release_tag": tag,
        "release_commit": release_commit,
        "release_source_sha256": source_fingerprint(repo_root, release_commit) if release_commit else None,
    }


def read_git_facts(path: Path, repo_root: Path) -> dict | None:
    facts = json.loads(path.read_bytes())
    expected = {
        "repo_root", "crate_version", "source_sha256", "git_commit", "git_head_tree",
        "release_tag", "release_commit", "release_source_sha256",
    }
    if not isinstance(facts, dict) or set(facts) != expected:
        raise ValueError("Git facts file has an invalid schema")
    repo_root = repo_root.resolve()
    if facts["repo_root"] != str(repo_root):
        return None
    version = crate_version(repo_root / "parsers/v2/Cargo.toml")
    if facts["crate_version"] != version or facts["release_tag"] != f"dynamo-parsers-v2-v{version}":
        raise ValueError("Git facts do not match the current parser version")
    if any(re.fullmatch(r"[0-9a-f]{64}", facts[key]) is None for key in ("source_sha256",)):
        raise ValueError("Git facts contain an invalid source digest")
    if any(re.fullmatch(r"[0-9a-f]{40}", facts[key]) is None for key in ("git_commit", "git_head_tree")):
        raise ValueError("Git facts contain an invalid commit or tree")
    if facts["release_commit"] is None:
        if facts["release_source_sha256"] is not None:
            raise ValueError("Git facts contain release source data without a release commit")
    elif (re.fullmatch(r"[0-9a-f]{40}", facts["release_commit"]) is None
          or re.fullmatch(r"[0-9a-f]{64}", facts["release_source_sha256"] or "") is None):
        raise ValueError("Git facts contain invalid release identity data")
    if (facts["source_sha256"] != source_fingerprint(repo_root)
            or facts["git_commit"] != _git(repo_root, "rev-parse", "HEAD").decode().strip()
            or facts["git_head_tree"] != _git(repo_root, "rev-parse", "HEAD^{tree}").decode().strip()):
        return None
    tag_ref = f"refs/tags/{facts['release_tag']}"
    tags = _git(repo_root, "tag", "--list", facts["release_tag"]).decode().splitlines()
    current_release = _git(repo_root, "rev-parse", f"{tag_ref}^{{commit}}").decode().strip() if tags else None
    if current_release != facts["release_commit"]:
        return None
    return facts


def dynamo_v2_provenance(repo_root: Path, override: str | None = None, *, release_refs: str | None = None) -> dict:
    """Deprecated producer protocol retained until the Rust harnesses migrate."""
    repo_root = repo_root.resolve()
    facts_path = os.environ.get(GIT_FACTS_ENV)
    facts = read_git_facts(Path(facts_path), repo_root) if facts_path and release_refs is None else None
    if facts is None:
        actual_root = Path(os.fsdecode(_git(repo_root, "rev-parse", "--show-toplevel")).strip())
        if actual_root != repo_root:
            raise ValueError(f"expected repository root {actual_root}, got {repo_root}")
    version = crate_version(repo_root / "parsers/v2/Cargo.toml")
    supplied = override if override is not None else os.environ.get(ENV_OVERRIDE)
    if supplied is not None and not supplied.strip():
        raise ValueError("empty Dynamo v2 capture label")
    requested = None if supplied is None else supplied.strip()
    fingerprint = facts["source_sha256"] if facts is not None else source_fingerprint(repo_root)
    qualified = f"{version}+source.{fingerprint}"
    tag = f"dynamo-parsers-v2-v{version}"
    ref = f"refs/tags/{tag}"
    frozen = dict(line.split() for line in release_refs.splitlines()) if release_refs is not None else None
    if facts is not None:
        release_commit = facts["release_commit"]
        released = release_commit is not None and facts["release_source_sha256"] == fingerprint
    else:
        tags = [name.removeprefix("refs/tags/") for name in frozen] if frozen is not None else _git(repo_root, "tag", "--list", tag).decode().splitlines()
        release_commit = None
        released = False
        if tag in tags:
            release_ref = frozen[ref] if frozen is not None else ref
            release_commit = _git(repo_root, "rev-parse", f"{release_ref}^{{commit}}").decode().strip()
            released = source_fingerprint(repo_root, release_commit) == fingerprint
    if requested is None:
        requested = version if released else "current"
    if requested == version:
        if not released:
            raise ValueError(
                f"source does not match release tag {tag}; use an explicit 'current' "
                f"capture ({qualified}), not release label {version}"
            )
        label, kind = version, "release"
    elif requested in ("current", qualified):
        label, kind = qualified, "unpublished"
    else:
        raise ValueError(f"capture label {requested!r} does not identify this source; expected {qualified!r}")
    return {
        "label": label,
        "kind": kind,
        "crate_version": version,
        "source_sha256": fingerprint,
        "source_id": f"sha256:{fingerprint}",
        "source_paths": list(SOURCE_PATHS),
        "git_commit": facts["git_commit"] if facts is not None else _git(repo_root, "rev-parse", "HEAD").decode().strip(),
        "git_head_tree": facts["git_head_tree"] if facts is not None else _git(repo_root, "rev-parse", "HEAD^{tree}").decode().strip(),
        "release_tag": tag if kind == "release" else None,
        "release_commit": release_commit if kind == "release" else None,
    }


def compact_capture_origin(provenance: dict) -> dict:
    """Retain the producer identity beside captured results, without display fields."""
    return {key: provenance[key] for key in ("crate_version", "source_sha256", "git_commit")}


def dynamo_v2_label(repo_root: Path, override: str | None = None) -> str:
    version = crate_version(repo_root / "parsers/v2/Cargo.toml")
    supplied = override if override is not None else os.environ.get(ENV_OVERRIDE)
    if supplied is not None and supplied.strip() not in ("current", version):
        raise ValueError(f"capture version must be {version!r}, got {supplied!r}")
    return version


def capture_source_fingerprint(repo_root: Path, label: str) -> str:
    """Resolve a stream capture label to its released or current parser source."""
    if label == "current" or "+source." in label:
        return dynamo_v2_provenance(repo_root, label)["source_sha256"]

    patch_match = re.fullmatch(r"(?P<base>\d+\.\d+\.\d+)\.patch\d+", label)
    if patch_match is not None:
        label = patch_match["base"]

    release_tag = f"dynamo-parsers-v2-v{label}"
    tags = _git(repo_root, "tag", "--list", release_tag).decode().splitlines()
    if release_tag in tags:
        return source_fingerprint(repo_root, f"refs/tags/{release_tag}")

    if crate_version(repo_root / "parsers/v2/Cargo.toml") == label:
        return dynamo_v2_provenance(repo_root, "current")["source_sha256"]
    raise ValueError(f"capture label has no verifiable parser source: {label}")


def select_capture_label(repo_root: Path, captures: dict) -> str:
    """Deprecated Rust-only selector; normal readers use dynamo_v2_label."""
    current = dynamo_v2_provenance(repo_root)
    version = current["crate_version"]
    semantic_records = _capture_records(captures, version)
    if semantic_records:
        # Schema-v3 materializations are a semantic current view. This generated
        # marker distinguishes them from older fixtures that explicitly stored null.
        if all(
            isinstance(record, dict) and record.get("format") == "schema_v3"
            for record in semantic_records
        ):
            return version
        if current["label"] != version and current["label"] in captures:
            return current["label"]
        records = _legacy_records(captures, version)
        if (
            os.environ.get(ENV_OVERRIDE) is None
            and records
            and all(_legacy_record_matches_current_source(record, current) for record in records)
        ):
            return version
        # A legacy release directory in a tagless checkout is not proof that it
        # represents the current source. Preserve the old reader's fail-closed path.
        return current["label"]
    # New schema-v3 materializations always provide the semantic directory. These
    # fallbacks only keep existing Rust readers able to open older extracted trees.
    if current["label"] in captures:
        return current["label"]
    patch_pattern = re.compile(rf"{re.escape(version)}\.patch(?P<number>\d+)$")
    patches = [
        (int(match["number"]), label)
        for label in captures
        if isinstance(label, str) and (match := patch_pattern.fullmatch(label))
    ]
    if patches:
        return max(patches)[1]
    # A released crate can advance without a new capture when its behavior is
    # unchanged. Carry forward the latest earlier semantic checkpoint; the
    # report records that it was inherited instead of inventing a new source
    # or patch identity. An explicit `current` override still reaches the
    # fail-closed path below.
    if os.environ.get(ENV_OVERRIDE) is None:
        current_parts = tuple(int(part) for part in version.split(".")[:3])
        earlier = sorted(
            (
                tuple(int(part) for part in label.split(".")),
                label,
            )
            for label in captures
            if isinstance(label, str)
            and re.fullmatch(r"\d+\.\d+\.\d+", label)
            and _capture_records(captures, label)
            and all(
                isinstance(record, dict) and record.get("format") == "schema_v3"
                for record in _capture_records(captures, label)
            )
            and tuple(int(part) for part in label.split(".")) <= current_parts
        )
        if earlier:
            return earlier[-1][1]
    # An unpublished checkout without a semantic record cannot claim that a
    # version-only directory was produced by its source.
    return current["label"] if current["label"] != version else version


def validate_capture_provenance(repo_root: Path, recorded: dict) -> dict:
    if not isinstance(recorded, dict) or not isinstance(recorded.get("label"), str):
        raise ValueError("capture feed has no producer source identity; recapture it")
    current = dynamo_v2_provenance(repo_root, recorded["label"])
    _validate_provenance_identity(recorded, current)
    _validate_provenance_origin(repo_root, recorded)
    version = current["crate_version"]
    tag = f"dynamo-parsers-v2-v{version}"
    # Workspace build inputs retain their exact unpublished provenance. Changes
    # to parser/protocol crate files still require a new version after release.
    if _git(repo_root, "tag", "--list", tag).strip():
        released_source = source_fingerprint(repo_root, f"refs/tags/{tag}", source_paths=CRATE_SOURCE_PATHS)
        current_source = source_fingerprint(repo_root, source_paths=CRATE_SOURCE_PATHS)
        if released_source != current_source:
            raise ValueError(
                f"Parser version {version} is already released with different source; "
                "set a new unpublished crate version before recording Unified output"
            )
    supplied = os.environ.get(ENV_OVERRIDE)
    origin = compact_capture_origin(recorded)
    if supplied is not None and dynamo_v2_label(repo_root, supplied) != origin["crate_version"]:
        raise ValueError("capture feed version differs from the requested capture version")
    return origin


def _validate_provenance_identity(recorded: dict, current: dict) -> None:
    if not isinstance(recorded, dict):
        raise ValueError("capture feed has no producer source identity; recapture it")
    # Squash merges can discard PR origin objects without changing captured source.
    # Consumers bind source identity; only producers require the origin objects.
    anchors = {"git_commit", "git_head_tree"}
    if {key: value for key, value in recorded.items() if key not in anchors} != {
        key: value for key, value in current.items() if key not in anchors
    }:
        raise ValueError("capture feed source identity differs from the current checkout; recapture it")
    commit = recorded.get("git_commit", "")
    tree = recorded.get("git_head_tree", "")
    if (not isinstance(commit, str) or not isinstance(tree, str)
            or not re.fullmatch(r"[0-9a-f]{40,64}", commit) or not re.fullmatch(r"[0-9a-f]{40,64}", tree)):
        raise ValueError("capture feed source identity differs: invalid Git anchor")


def _validate_provenance_origin(repo_root: Path, recorded: dict) -> None:
    commit = recorded["git_commit"]
    try:
        tree = _git(repo_root, "rev-parse", f"{commit}^{{tree}}").decode().strip()
    except subprocess.CalledProcessError as exc:
        raise ValueError(f"capture feed source identity cannot be verified: Git anchor {commit} is unavailable") from exc
    if tree != recorded["git_head_tree"]:
        raise ValueError("capture feed source identity differs: Git commit/tree mismatch")
    if source_fingerprint(repo_root, commit) != recorded["source_sha256"]:
        raise ValueError("capture feed source identity differs: Git commit/source fingerprint mismatch; commit parser source before capturing")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument("--label", help="crate version or current; legacy JSON producer labels are deprecated")
    parser.add_argument("--format", choices=("json", "label"), default="json")
    args = parser.parse_args()
    if args.format == "label":
        print(dynamo_v2_label(args.repo_root, args.label))
    else:
        # Rust producers still consume the old JSON protocol. Never use its label
        # for filenames or report selection; explode writes the crate version.
        print(json.dumps(dynamo_v2_provenance(args.repo_root, args.label), sort_keys=True))


if __name__ == "__main__":
    main()
