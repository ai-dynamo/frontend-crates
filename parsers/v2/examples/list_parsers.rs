// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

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
    let mut stdout = io::stdout().lock();
    serde_json::to_writer_pretty(&mut stdout, &registry_json()?)?;
    writeln!(stdout)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lists_builtin_descriptors() {
        let registry = registry_json().unwrap();
        let parsers = registry["parsers"].as_array().unwrap();
        let find = |family| {
            parsers
                .iter()
                .find(|entry| entry["family"] == family)
                .unwrap()
        };

        let mistral = find("mistral_4");
        assert_eq!(
            mistral["legacy_configuration_selectors"],
            json!(["mistral"])
        );
        assert_eq!(mistral["required_tokens"][0]["token"], "[ARGS]");

        let gpt_oss = find("gpt_oss");
        assert_eq!(gpt_oss["aliases"], json!(["harmony"]));
        assert_eq!(gpt_oss["token_id_input"], true);
        assert!(parsers.iter().all(|entry| entry["source"] == "builtin"));
    }
}
