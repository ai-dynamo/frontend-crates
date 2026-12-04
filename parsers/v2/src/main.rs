// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::ffi::OsStr;
use std::io::{self, Write};

use dynamo_parsers_v2::unified_parser_registrations;
use serde_json::{Value, json};

fn registry_json() -> serde_json::Result<Value> {
    let parsers = unified_parser_registrations()
        .into_iter()
        .map(|entry| {
            let mut descriptor = serde_json::to_value(&entry.descriptor)?;
            let source = if entry.is_vendor() {
                "vendor"
            } else {
                "builtin"
            };
            descriptor["source"] = json!(source);
            Ok(descriptor)
        })
        .collect::<serde_json::Result<Vec<_>>>()?;
    Ok(json!({ "parsers": parsers }))
}

fn main() -> anyhow::Result<()> {
    let mut args = std::env::args_os().skip(1);
    if args.next().as_deref() != Some(OsStr::new("--list-parsers")) || args.next().is_some() {
        eprintln!("Usage: dynamo-parsers-v2 --list-parsers");
        std::process::exit(2);
    }

    let mut stdout = io::stdout().lock();
    serde_json::to_writer_pretty(&mut stdout, &registry_json()?)?;
    writeln!(stdout)?;
    Ok(())
}
