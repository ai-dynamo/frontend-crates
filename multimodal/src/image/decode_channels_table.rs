// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Replay `tests/fixtures/mm_parity/decode_channels.json`, which
//! `decode_channels.py` records from Pillow: each file of the table through
//! `decode_channels`, without and with the EXIF orientation of Pillow.

use super::decode::{DecodeOptions, ExifOptions, PixelFormat, decode_channels};
use crate::{MmError, Result};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

const COLUMNS: [&str; 2] = ["decode_channels", "decode_channels_exif"];
/// The directories of the rows, and the suffixes of their image files.
const DIRECTORIES: [(&str, Option<&[&str]>); 3] = [
    ("images", None),
    ("../decode", Some(&["jpg", "png", "gif"])),
    ("decode_channels", None),
];

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/mm_parity")
}

fn read_json(name: &str) -> Value {
    serde_json::from_str(&std::fs::read_to_string(fixtures().join(name)).unwrap()).unwrap()
}

fn kind(error: &MmError) -> &'static str {
    match error {
        MmError::Unsupported { .. } => "Unsupported",
        MmError::InvalidInput { .. } => "InvalidInput",
        MmError::LimitExceeded { .. } => "LimitExceeded",
        _ => "Internal",
    }
}

/// The fields `decode_channels.py` records from Pillow, from the crate's output.
fn decode(column: &str, data: &[u8]) -> Result<Value> {
    let options = DecodeOptions {
        other_formats: true,
        exif: (column == "decode_channels_exif").then(ExifOptions::default),
        ..DecodeOptions::default()
    };
    let image = decode_channels(data, &options)?;
    let format = match image.pixel_format {
        PixelFormat::L8 => "L8",
        PixelFormat::La8 => "La8",
        PixelFormat::Rgb8 => "Rgb8",
        PixelFormat::Rgba8 => "Rgba8",
    };
    Ok(json!({
        "format": format,
        "sha256": format!("{:x}", Sha256::digest(&image.pixels)),
        "width": image.width,
        "height": image.height,
    }))
}

/// A cell holds Pillow's output; or the error kind of a refusal; or Pillow's
/// output with a `diverges` reason, where the crate must keep decoding
/// something else; or Pillow's error with an `accepted` reason, where the
/// crate must keep decoding. A refusal that also holds Pillow's output
/// applies only when the build has no `image` decoder for the format.
fn check(cell: &Value, actual: &Result<Value>, decoder: bool) -> std::result::Result<(), String> {
    let mut pillow = cell.clone();
    let fields = pillow.as_object_mut().unwrap();
    if decoder && fields.contains_key("width") {
        fields.remove("rejected");
        fields.remove("known_gap");
    }
    let diverges = fields.remove("diverges");
    if fields.remove("accepted").is_some() {
        return match actual {
            Ok(_) => Ok(()),
            Err(error) => Err(format!(
                "now refused as Pillow refuses ({error}); drop its accepted"
            )),
        };
    }
    match (actual, pillow["rejected"].as_str()) {
        (Err(error), Some(expected)) if kind(error) == expected => Ok(()),
        (Err(error), expected) => Err(format!(
            "expected {}, got {} ({error})",
            expected.unwrap_or("pixels"),
            kind(error)
        )),
        (Ok(actual), Some(expected)) => Err(format!("expected {expected}, decoded {actual}")),
        (Ok(actual), None) => match (diverges, *actual == pillow) {
            (None, true) => Ok(()),
            (None, false) => Err(format!("{actual} differs from Pillow's {pillow}")),
            (Some(_), true) => Err("now matches Pillow; drop its diverges".into()),
            (Some(_), false) => Ok(()),
        },
    }
}

#[test]
fn decode_channels_matches_pillow() {
    let table = read_json("decode_channels.json");
    let rows = table["images"].as_object().unwrap();
    let mut files = BTreeSet::new();
    for (directory, suffixes) in DIRECTORIES {
        for entry in std::fs::read_dir(fixtures().join(directory)).unwrap() {
            let path = entry.unwrap().path();
            let suffix = path.extension().and_then(|suffix| suffix.to_str());
            if suffixes.is_none_or(|suffixes| suffix.is_some_and(|s| suffixes.contains(&s))) {
                let name = path.file_name().unwrap().to_str().unwrap();
                files.insert(format!("{directory}/{name}"));
            }
        }
    }
    assert_eq!(files, rows.keys().cloned().collect(), "a row per file");
    let mut failures = Vec::new();
    // The crate's own cell where it differs from Pillow and decodes.
    let mut crate_cells: BTreeMap<&str, BTreeMap<&str, Value>> = BTreeMap::new();
    for (name, row) in rows {
        let data = std::fs::read(fixtures().join(name)).unwrap();
        let decoder = image::guess_format(&data).is_ok_and(|format| format.reading_enabled());
        for column in COLUMNS {
            let cell = &row[column];
            assert!(cell.is_object(), "{name} {column}");
            let actual = decode(column, &data);
            let differs = cell.get("diverges").or(cell.get("accepted")).is_some();
            if let (true, Ok(actual)) = (differs, &actual) {
                let cells = crate_cells.entry(name).or_default();
                cells.insert(column, actual.clone());
            }
            if let Err(error) = check(cell, &actual, decoder) {
                failures.push(format!("{name} {column}: {error}"));
            }
        }
    }
    // A cell that differs pins the crate's own output too, so a change to it
    // fails. The cells of a format behind `image-extra-formats` exist only in
    // a build with its decoder.
    let path = fixtures().join("decode_channels_crate.json");
    let complete = cfg!(feature = "image-extra-formats");
    if std::env::var_os("MM_DECODE_CHANNELS_RECORD_CRATE").is_some() {
        assert!(complete, "record with --features image-extra-formats");
        let rows = crate_cells.iter();
        let rows: Vec<String> = rows
            .map(|(name, cells)| format!("  {}: {}", json!(name), json!(cells)))
            .collect();
        std::fs::write(&path, format!("{{\n{}\n}}\n", rows.join(",\n"))).unwrap();
    } else {
        let pinned = read_json("decode_channels_crate.json");
        let pinned = pinned.as_object().unwrap();
        let stale = crate_cells.iter().any(|(name, cells)| {
            let pinned = pinned.get(*name);
            let differs = |(column, cell): (&&str, &Value)| {
                pinned.and_then(|row| row.get(*column)) != Some(cell)
            };
            cells.iter().any(differs)
        });
        let unused = complete && json!(crate_cells) != json!(pinned);
        if stale || unused {
            failures.push(
                "the crate's output where it differs from Pillow is not that of \
                 decode_channels_crate.json; MM_DECODE_CHANNELS_RECORD_CRATE=1 with \
                 --features image-extra-formats records it and git diff names the cells"
                    .into(),
            );
        }
    }
    assert!(failures.is_empty(), "\n{}", failures.join("\n"));
}
