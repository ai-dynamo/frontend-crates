// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use dynamo_renderer::{OAIChatLikeRequest, OAIPromptFormatter, inkling::InklingFormatter};
use minijinja::Value;
use serde_json::Value as JsonValue;

struct Request<'a>(&'a JsonValue);

impl OAIChatLikeRequest for Request<'_> {
    fn model(&self) -> String {
        "thinkingmachines/Inkling-Small-NVFP4".into()
    }
    fn messages(&self) -> Value {
        Value::from_serialize(&self.0["messages"])
    }
    fn tools(&self) -> Option<Value> {
        self.0.get("tools").map(Value::from_serialize)
    }
    fn reasoning_effort(&self) -> Option<Value> {
        self.0.get("reasoning_effort").map(Value::from_serialize)
    }
    fn should_add_generation_prompt(&self) -> bool {
        true
    }
}

#[test]
fn matches_tml_renderers_render_for_completion() {
    let cases: Vec<JsonValue> =
        serde_json::from_str(include_str!("fixtures/inkling_tml.json")).unwrap();
    for case in &cases {
        assert_eq!(
            InklingFormatter.render(&Request(case)).unwrap(),
            case["expected"].as_str().unwrap(),
            "{}",
            case["name"]
        );
    }
}
