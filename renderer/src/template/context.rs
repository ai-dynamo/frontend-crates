// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::{ContextMixins, PromptContextMixin};
use crate::PromptRenderError;

use chrono::{DateTime, Utc};
use minijinja::value::{Object, Value};
use std::sync::Arc;

impl Object for ContextMixins {
    fn get_value(self: &Arc<Self>, field: &Value) -> Option<Value> {
        match field.as_str()? {
            "datetime" => self.datetime(),
            _ => None,
        }
    }
}

impl ContextMixins {
    pub fn new(allowed_mixins: &[PromptContextMixin]) -> Self {
        ContextMixins {
            context_mixins: allowed_mixins.iter().cloned().collect(),
        }
    }

    pub(super) fn context_with_fallbacks(
        &self,
        entries: &serde_json::Map<String, serde_json::Value>,
    ) -> Result<Value, PromptRenderError> {
        let datetime = if entries.contains_key("datetime") {
            None
        } else {
            self.datetime().map(|value| Ok(("datetime", value)))
        };
        entries
            .iter()
            .map(|(key, value)| {
                crate::python::try_template_value(value)
                    .map(|value| (key.as_str(), value))
                    .map_err(PromptRenderError::invalid_request)
            })
            .chain(datetime)
            .collect()
    }

    /// Implements the `datetime` context mixin.
    /// Different mixins can be implemented here for the same key.
    /// We need to valiate that multiple mixins do not conflict with each other.
    fn datetime(&self) -> Option<Value> {
        if self
            .context_mixins
            .contains(&PromptContextMixin::Llama3DateTime)
        {
            let now = chrono::Utc::now();
            Some(Value::from(llama3_datetime(now)))
        } else {
            None
        }
    }
}

fn llama3_datetime(datetime: DateTime<Utc>) -> String {
    datetime.format("%d, %B, %Y").to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn root_iteration_appends_missing_fallbacks_in_caller_key_order() {
        let mixins = ContextMixins::new(&[PromptContextMixin::Llama3DateTime]);
        for (input, expected, expect_none) in [
            (json!({"z": 1, "a": 2}), ["z", "a", "datetime"], false),
            (
                json!({"z": 1, "datetime": null, "a": 2}),
                ["z", "datetime", "a"],
                true,
            ),
        ] {
            let root = mixins
                .context_with_fallbacks(input.as_object().unwrap())
                .unwrap();
            let keys: Vec<_> = root
                .try_iter()
                .unwrap()
                .map(|key| key.to_string())
                .collect();
            assert_eq!(keys, expected);
            let dt = root.get_attr("datetime").unwrap();
            if expect_none {
                assert!(dt.is_none(), "explicit null must not be overwritten: {dt}");
            } else {
                assert!(dt.as_str().is_some(), "missing datetime must use fallback");
            }
        }
    }
}
