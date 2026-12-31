// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::io::Write;
use std::process::{Command, Stdio};

use serde_json::Value;

pub(super) fn run_xgrammar(requests: Vec<Value>) -> Vec<Value> {
    let expected_count = requests.len();
    let python = std::env::var_os("CONFORMANCE_GRAMMAR_PYTHON").unwrap_or_else(|| "python3".into());
    let mut child = Command::new(python)
        .arg(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/check_structural_tag_xgrammar.py"
        ))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .expect("start XGrammar worker");
    let mut stdin = child.stdin.take().unwrap();
    // Writing in a thread avoids a pipe deadlock if the worker emits a large result.
    let writer =
        std::thread::spawn(move || stdin.write_all(&serde_json::to_vec(&requests).unwrap()));
    let output = child.wait_with_output().unwrap();
    let write_res = writer.join().unwrap();
    assert!(
        output.status.success(),
        "XGrammar worker failed: {}",
        output.status
    );
    write_res.unwrap();
    let results: Vec<Value> = serde_json::from_slice(&output.stdout).expect("worker JSON");
    assert_eq!(results.len(), expected_count, "worker skipped cases");
    results
}
