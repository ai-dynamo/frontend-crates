# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Render PARITY.md and one page per model in parity/ from the committed
`<model>.json` tables and the sentences in notes/<model>.toml.

    python multimodal/tests/fixtures/mm_parity/report.py [--check]

People write notes/<model>.toml; no script does. It holds a top-level
`provenance` string (where the baseline values come from), then one section per
column that differs from HF, the crate included. A key is a label that the page
shows (`ids`, `offsets`, `grid`, `shapes`, `features`, `positions`, `mrope`,
`omits <field>`, `rejects`, `accepts`, `n/a`, or several that have one cause,
such as "shapes, ids"), and its value is one plain sentence:

    provenance = '''Generated on corpus images (transformers 5.19.0).'''

    ["dynamo-multimodal"]
    mrope = "The crate gives ..."

A known gap of the crate takes the `known_gap` sentence of the family's `CRATE`
table. Each difference needs one sentence, and each sentence needs a difference.
`--check` writes nothing and exits 1 when a page differs. It needs Python 3.11
or later, for `tomllib`.
"""

import argparse
import json
import sys
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAGES = HERE / "parity"
NOTES = HERE / "notes"
CRATE = "dynamo-multimodal"
NAMES = {"hf": "HF", "sglang": "SGLang", "vllm": "vLLM"}
SHORT = {
    "input_ids_sha256": "ids",
    "num_input_ids": "ids",
    "offsets": "offsets",
    "item_offsets": "offsets",
    "image_grid_thw": "grid",
    "image_sizes": "grid",
    "feature_shapes": "shapes",
    "feature_dtypes": "features",
    "feature_sha256": "features",
    "mrope_sha256": "mrope",
    "mrope_delta": "mrope",
    "image_position_ids_sha256": "positions",
    "error": "accepts",
}
MARKS = "¹²³⁴⁵⁶⁷⁸⁹"
INDEX = """\
# Multimodal parity

`report.py` writes this page and the pages in `parity/` from the `<model>.json`
tables and the sentences in `notes/`. Do not edit them. `report.py --help`
gives the format of `notes/`.

Each model page compares SGLang, vLLM, llm-multimodal and this crate
(`dynamo-multimodal`) with the checkpoint's own Hugging Face processor (HF),
case by case. It gives one sentence for each difference from HF, the crate's
included, and one for each known gap of the crate.

"""
INDEX_LEGEND = """
A framework cell lists the fields where the framework differs from HF. The model
page gives the reason for each. `same`: no difference. `known gaps`: the crate
also differs from HF in some of its known gaps. `n/a`: the framework cannot run
some cases. `cannot run`: the framework runs no case. Crate gaps: the
cases where the crate does not yet give the result of the framework that its
model page names; the page says why.
"""
LEGEND = """\
Fields: `ids` the expanded prompt, `offsets` the feature spans, `grid` the
patch grid, `shapes` and `features` the pixel values, `mrope` the M-RoPE
positions and delta. `omits`: the framework does not give the field.
`rejects`: the framework refuses an input that HF accepts. `accepts`: the
framework accepts an input that HF refuses. `n/a`: the framework cannot run the
case. Cases: the cases with the difference, of those where it can occur (the
framework runs the case, and HF or the framework gives a value for the field).
"""


def name(column):
    return NAMES.get(column, column)


def count(n, noun):
    return f"{n} {noun}" + ("" if n == 1 else "s")


def cell_of(case, column):
    if column != "hf":
        return case["frameworks"][column]
    return {"rejects": case["error"]} if "error" in case else {"=": True}


def labels(case, cell):
    """The cell's differences from the baseline, by the names that the pages use."""
    if "n/a" in cell:
        return ["n/a"]
    if "rejects" in cell:
        return [] if "error" in case else ["rejects"]
    found = [SHORT.get(field, field) for field in cell.get("differs", [])]
    found += [f"omits {SHORT.get(field, field)}" for field in cell.get("omits", [])]
    return list(dict.fromkeys(found))


def can_occur(case, cell, label):
    if label == "n/a":
        return True
    if "n/a" in cell:
        return False
    if label == "accepts":
        return "error" in case
    if "error" in case:
        return False
    if label == "rejects":
        return True
    given = {SHORT.get(f, f) for f, value in case["expected"].items() if value not in (None, [])}
    return "rejects" not in cell and label.removeprefix("omits ") in given


def differences(table, column):
    """{label: (the cases with it, the cases where it can occur)}. The crate's known
    gaps are not differences: the gap section explains them."""
    cases = [c for c in table["cases"] if column != CRATE or "known_gap" not in c]
    found = {}
    for case in cases:
        for label in labels(case, case["frameworks"][column]):
            found.setdefault(label, []).append(case["name"])
    return {
        label: (
            names,
            set(names) | {c["name"] for c in cases if can_occur(c, c["frameworks"][column], label)},
        )
        for label, names in found.items()
    }


def matches_target(case, target):
    """The replay's rule: the crate's cell is the target's, or both refuse and
    the crate refuses with `rust_error`."""
    if "known_gap" in case:
        return False
    cell = cell_of(case, target)
    crate = case["frameworks"][CRATE]
    if "rejects" in cell:
        return crate.get("rejects") == case.get("rust_error")
    # The crate is gated on the baseline's values of the fields the target omits.
    return crate == ({key: value for key, value in cell.items() if key != "omits"} or {"=": True})


def explain(table, notes, found, source, problems):
    """The rows of the "why" table: (column, labels, cases with them, cases where
    they can occur, sentence)."""

    def row(column, group, sentence):
        hits = set().union(*(found[column][label][0] for label in group))
        total = set().union(*(found[column][label][1] for label in group))
        return column, group, len(hits), len(total), sentence

    for column in sorted(set(notes) - set(found)):
        problems.append(f"{source}: [{column}] is not a column of the table")
    rows = []
    for column, diffs in found.items():
        given = notes.get(column, {})
        keys = {}
        for key, sentence in given.items():
            if not isinstance(sentence, str) or not sentence.strip():
                problems.append(f'{source}: {name(column)} "{key}" has no sentence')
            for label in key.split(", "):
                if label in keys:
                    problems.append(f"{source}: {name(column)} `{label}` is in two keys")
                if label not in diffs:
                    problems.append(
                        f"{source}: {name(column)} has no `{label}` difference; "
                        f'remove it from "{key}"'
                    )
                keys[label] = key
        for label, (names, _) in diffs.items():
            if label not in keys:
                problems.append(
                    f"{source}: no sentence for {name(column)} `{label}` "
                    f"(such as {names[0]}; {len(names)} in all)"
                )
        for key in dict.fromkeys(keys[label] for label in diffs if label in keys):
            rows.append(
                row(column, [label for label in diffs if keys.get(label) == key], given[key])
            )
    return rows


def matrix(table, found):
    """The case-by-case table. A difference that holds in every case where it can
    occur goes to a note under the table, not into each cell."""
    wide = {
        column: [label for label, (names, total) in diffs.items() if len(names) == len(total)]
        for column, diffs in found.items()
    }
    columns = [column for column in found if wide[column] != ["n/a"]]
    marks = {}
    for column in columns:
        if wide[column]:
            marks[column] = MARKS[len(marks)]
    heads = [f"{name(c)} {marks[c]}" if c in marks else name(c) for c in columns]
    lines = ["| case | " + " | ".join(heads) + " |", "| --- |" + " --- |" * len(columns)]
    for case in table["cases"]:
        cells = []
        for column in columns:
            found_here = labels(case, case["frameworks"][column])
            if column == CRATE and "known_gap" in case:
                cells.append("gap")
            else:
                rest = [label for label in found_here if label not in wide[column]]
                cells.append(", ".join(rest) if found_here else "=")
        lines.append(f"| {case['name']} | " + " | ".join(cells) + " |")
    lines.append("")
    for column, mark in marks.items():
        lines.append(
            f"{mark} {name(column)}: `{', '.join(wide[column])}` in every case where it can "
            "occur.  "
        )
    hidden = [name(column) for column in found if wide[column] == ["n/a"]]
    if hidden:
        lines.append(f"Not shown, because they run no case: {', '.join(hidden)}.  ")
    lines.append(
        "A cell lists the differences that are not in its column's note. A blank cell has "
        "only the note's differences. `=`: the same as HF. `gap`: a known gap of the crate."
    )
    return lines


def page(table, stem, notes, problems):
    """The model's page and its row of the index."""
    target, cases = table["target"], table["cases"]
    source = f"notes/{stem}.toml"
    notes = dict(notes)
    provenance = notes.pop("provenance", None)
    if not isinstance(provenance, str) or not provenance.strip():
        problems.append(f"{source}: no `provenance` string; say where the baseline values come from")
    columns = [CRATE, *(c for c in cases[0]["frameworks"] if c != CRATE)]
    found = {column: differences(table, column) for column in columns}
    title, baseline = table["model"].split("/")[-1], table["baseline"]
    lines = [
        f"# {title}",
        "",
        (
            f"[All models](../PARITY.md). `report.py` writes this page from `{stem}.json` "
            f"and `{source}`. Do not edit it."
        ),
        "",
        (
            f"`{table['model']}` at revision `{table['revision'][:10]}`, {len(cases)} cases. "
            "Each framework runs each case from the image bytes. Its output is compared with "
            f"the baseline (HF): `{baseline['processor']}`, transformers "
            f"{table['frameworks']['hf']['version']}, `{baseline['backend']}` backend."
        ),
        "",
        f"Provenance: {provenance}",
        "",
        "| framework | same as HF | differs | cannot run |",
        "| --- | ---: | ---: | ---: |",
    ]
    for column in found:
        marks = [labels(c, c["frameworks"][column]) for c in cases]
        same, na = sum(not m for m in marks), sum(m == ["n/a"] for m in marks)
        lines.append(f"| {name(column)} | {same} | {len(cases) - same - na} | {na} |")
    gaps = [case for case in cases if "known_gap" in case]
    matched = sum(matches_target(case, target) for case in cases)
    known = (
        f"; {count(len(gaps), 'case')} {'is a known gap' if len(gaps) == 1 else 'are known gaps'}"
    )
    lines += [
        "",
        (
            f"The crate gives the same result as {name(target)} in {matched} of {len(cases)} "
            f"cases{known if gaps else ''}."
        ),
        "",
        "## Why each framework differs from HF",
        "",
    ]
    rows = explain(table, notes, found, source, problems)
    if rows:
        lines += ["| framework | difference | cases | why |", "| --- | --- | --- | --- |"]
        for column, group, hits, total, sentence in rows:
            where = f"all {total}" if hits == total else f"{hits} of {total}"
            lines.append(f"| {name(column)} | {', '.join(group)} | {where} | {sentence} |")
        lines += ["", LEGEND]
    else:
        lines += [f"No framework differs from HF{' outside the known gaps of the crate' if gaps else ''}.", ""]
    if gaps:
        lines += ["## Known gaps of the crate", "", "| cases | why |", "| --- | --- |"]
        reasons = {}
        for case in gaps:
            reasons.setdefault(case["known_gap"], []).append(f"`{case['name']}`")
        lines += [f"| {', '.join(names)} | {reason} |" for reason, names in reasons.items()]
        lines.append("")
    lines += [
        "<details><summary>Case by case</summary>",
        "",
        *matrix(table, found),
        "",
        "</details>",
    ]
    lines += [
        "",
        "<details><summary>Versions and code paths</summary>",
        "",
        "| framework | version | libraries | source | omits |",
        "| --- | --- | --- | --- | --- |",
    ]
    for column, info in table["frameworks"].items():
        omits = ", ".join(info.get("omits", [])) or "-"
        libraries = ", ".join(f"{k} {v}" for k, v in info.get("versions", {}).items()) or "-"
        lines.append(
            f"| {name(column)} | {info['version']} | {libraries} | {info['source']} | {omits} |"
        )
    lines += ["", "</details>"]
    cells = {}
    for column in found:
        diffs = [label for c, group, *_ in rows if c == column for label in group]
        if column == CRATE and any(labels(c, c["frameworks"][column]) for c in gaps):
            diffs.append("known gaps")
        runs = any(labels(c, c["frameworks"][column]) != ["n/a"] for c in cases)
        cells[column] = ", ".join(diffs) or "same" if runs else "cannot run"
    index = [f"[{title}](parity/{stem}.md)", str(len(cases)), str(len(gaps))]
    return "\n".join(lines) + "\n", (index, cells)


def render():
    """{path: text} of every page, or exit with each difference that has no sentence."""
    decode_tables = {"decode.json", "decode_crate.json"}
    tables = sorted(path for path in HERE.glob("*.json") if path.name not in decode_tables)
    pages, index, problems = {}, [], []
    for path in tables:
        notes_path = NOTES / f"{path.stem}.toml"
        if not notes_path.exists():
            problems.append(f"notes/{path.stem}.toml: missing; `report.py --help` gives its format")
        notes = tomllib.loads(notes_path.read_text()) if notes_path.exists() else {}
        table = json.loads(path.read_text())
        pages[PAGES / f"{path.stem}.md"], row = page(table, path.stem, notes, problems)
        index.append(row)
    for path in sorted(NOTES.glob("*.toml")):
        if path.stem not in {table.stem for table in tables}:
            problems.append(f"notes/{path.name}: matches no parity table")
    if problems:
        sys.exit("\n".join(problems))
    columns = list(dict.fromkeys(column for _, cells in index for column in cells))
    lines = [
        "| model | cases | crate gaps | " + " | ".join(name(c) for c in columns) + " |",
        "| --- | ---: | ---: |" + " --- |" * len(columns),
    ]
    for head, cells in index:
        lines.append("| " + " | ".join([*head, *(cells.get(c, "-") for c in columns)]) + " |")
    pages[HERE / "PARITY.md"] = INDEX + "\n".join(lines) + "\n" + INDEX_LEGEND
    return pages


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--check", action="store_true", help="compare, do not write")
    args = parser.parse_args()
    pages = render()
    stale = set(PAGES.glob("*.md")) - set(pages)
    if not args.check:
        PAGES.mkdir(exist_ok=True)
        for path in stale:
            path.unlink()
        for path, text in pages.items():
            path.write_text(text)
        print(f"wrote PARITY.md and {len(pages) - 1} pages in parity/")
    elif stale or any(not p.exists() or p.read_text() != t for p, t in pages.items()):
        sys.exit("PARITY.md or a page in parity/ differs from the tables: run report.py")
    else:
        print("PARITY.md and parity/ match the tables")


if __name__ == "__main__":
    main()
