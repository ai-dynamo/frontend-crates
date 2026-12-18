// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::HashMap;

use serde_json::Value;

/// Parsed client input. Each frontend validates its own wire shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ThinkingInput {
    Enabled,
    Disabled,
    Adaptive,
}

/// Fold top-level thinking and effort into the template kwargs. Run once at
/// ingress, before selecting a model's rendering dialect.
pub fn fold_reasoning_args(
    chat_template_args: &mut Option<HashMap<String, Value>>,
    thinking_mode: Option<ThinkingInput>,
    reasoning_effort: Option<Value>,
) {
    // vLLM's order: an explicit top-level grade wins, else the nested one.
    let reasoning_effort = reasoning_effort.or_else(|| {
        chat_template_args
            .as_ref()
            .and_then(|args| args.get("reasoning_effort"))
            // `null` means the client set nothing.
            .filter(|effort| !effort.is_null())
            .cloned()
    });

    let has_template_control = chat_template_args
        .as_ref()
        .is_some_and(|args| THINKING_KEYS.iter().any(|key| args.contains_key(*key)));
    if thinking_mode.is_none() && reasoning_effort.is_none() && !has_template_control {
        return;
    }

    let args = chat_template_args.get_or_insert_with(HashMap::new);
    if let Some(mode) = thinking_mode {
        match mode {
            ThinkingInput::Enabled => set_thinking(args, true),
            ThinkingInput::Disabled => set_thinking(args, false),
            ThinkingInput::Adaptive => {
                // `adaptive` defers to the model, so no toggle may survive.
                args.remove("thinking");
                args.remove("enable_thinking");
                args.insert(
                    "thinking_mode".to_string(),
                    serde_json::Value::String("adaptive".to_string()),
                );
            }
        }
    }
    // Downstream readers compare modes case-insensitively; match them.
    let mode = args
        .get("thinking_mode")
        .and_then(|v| v.as_str())
        .map(str::to_ascii_lowercase);
    // Highest wins, then it is stated in every dialect. Restating is the
    // point: a decision left in one dialect reaches only the families that
    // read it. A bool here is the client's own, because the root `adaptive`
    // param cleared both above, so it outranks a nested mode.
    let decided = crate::thinking_bool_from_args(Some(args)).or_else(|| match mode.as_deref() {
        // The model decides, so nothing is written.
        Some("adaptive") => None,
        Some("enabled") => Some(true),
        Some("disabled") => Some(false),
        // Only a string is a grade; anything else decides nothing.
        _ => reasoning_effort
            .as_ref()
            .and_then(|effort| effort.as_str())
            .map(|effort| !reasoning_effort_disables_thinking(effort)),
    });
    if let Some(on) = decided {
        set_thinking(args, on);
    }
    if let Some(effort) = reasoning_effort {
        args.insert("reasoning_effort".to_string(), effort);
    }
}

/// Whether a `reasoning_effort` grade turns thinking off. `off` is the Qwen4
/// spelling of `none`; a nested one reaches the model's readers as written.
pub fn reasoning_effort_disables_thinking(effort: &str) -> bool {
    matches!(effort, "none" | "off")
}

const THINKING_KEYS: [&str; 3] = ["thinking", "enable_thinking", "thinking_mode"];

/// A `chat_template_kwargs` key that the normalizer reads as a thinking control.
pub fn is_thinking_control_key(key: &str) -> bool {
    THINKING_KEYS.contains(&key) || key == "reasoning_effort"
}

fn set_thinking(args: &mut HashMap<String, Value>, on: bool) {
    set_toggles(args, on);
    args.insert(
        "thinking_mode".to_string(),
        Value::String(if on { "enabled" } else { "disabled" }.to_string()),
    );
}

fn set_toggles(args: &mut HashMap<String, Value>, on: bool) {
    args.insert("thinking".to_string(), Value::Bool(on));
    args.insert("enable_thinking".to_string(), Value::Bool(on));
}

/// Report whether the request carried any of the preserved template controls.
pub fn has_thinking_control(args: Option<&HashMap<String, Value>>) -> bool {
    args.is_some_and(|args| args.keys().any(|key| is_thinking_control_key(key)))
}

/// Fill model deployment defaults only when the caller found no explicit control.
pub fn apply_default_thinking(args: &mut Option<HashMap<String, Value>>, enabled: bool) {
    set_thinking(args.get_or_insert_default(), enabled);
}

/// Model-side template dialect. The caller selects it without exposing
/// its parser registry or deployment configuration to the renderer.
#[derive(Clone, Copy, Debug, Default)]
pub struct ThinkingRules {
    implicit_on: bool,
    canonicalize_mode: bool,
}

impl ThinkingRules {
    /// Select the fallback-to-on dialect and whether a model needs canonical
    /// `thinking_mode` strings as well as boolean aliases.
    pub fn new(implicit_on: bool, canonicalize_mode: bool) -> Self {
        Self {
            implicit_on,
            canonicalize_mode,
        }
    }

    /// Resolve model aliases in the same order regardless of the source API.
    pub fn resolve(self, args: Option<&HashMap<String, Value>>) -> Option<bool> {
        let value = args.and_then(|args| {
            for key in ["thinking", "enable_thinking", "thinking_mode"] {
                let value = match args.get(key) {
                    Some(value) => value,
                    None => continue,
                };
                match value {
                    Value::Bool(value) => return Some(*value),
                    Value::Number(value) => {
                        if let Some(value) = value.as_f64() {
                            return Some(value != 0.0);
                        }
                    }
                    Value::String(value) if key == "thinking_mode" => {
                        return if value.eq_ignore_ascii_case("enabled") {
                            Some(true)
                        } else if value.eq_ignore_ascii_case("disabled") {
                            Some(false)
                        } else {
                            template_bool(value)
                        };
                    }
                    Value::String(value) => return Some(template_bool(value) == Some(true)),
                    _ => {}
                }
            }
            None
        });
        value.or(self.implicit_on.then_some(true))
    }

    /// Normalize the arguments visible to a model's template. The caller sets
    /// `disable_for_constraint` only when the request is constrained and the
    /// client did not supply its own thinking control.
    pub fn apply(self, args: &mut Option<HashMap<String, Value>>, disable_for_constraint: bool) {
        if self.canonicalize_mode && disable_for_constraint {
            let args = args.get_or_insert_default();
            args.insert(
                "thinking_mode".to_owned(),
                Value::String("disabled".to_owned()),
            );
            set_toggles(args, false);
            return;
        }
        let Some(on) = self.resolve(args.as_ref()) else {
            return;
        };
        let args = args.get_or_insert_default();
        let adaptive = args
            .get("thinking_mode")
            .and_then(Value::as_str)
            .is_some_and(|value| value.eq_ignore_ascii_case("adaptive"));
        if self.canonicalize_mode && !adaptive {
            set_thinking(args, on);
        } else {
            set_toggles(args, on);
        }
    }
}

// Template input accepts explicit word and number spellings for the mode,
// but leaves model-specific values such as "adaptive" and "thinking" alone.
fn template_bool(value: &str) -> Option<bool> {
    match value.trim().to_lowercase().as_str() {
        "1" | "true" | "on" | "yes" => Some(true),
        "0" | "false" | "off" | "no" => Some(false),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn args(value: Value) -> Option<HashMap<String, Value>> {
        serde_json::from_value(value).unwrap()
    }

    #[test]
    fn ingress_precedence_and_adaptive() {
        for (root, effort, kwargs, expected) in [
            (None, None, json!(null), json!(null)),
            (
                None,
                None,
                json!({"reasoning_effort": null}),
                json!({"reasoning_effort": null}),
            ),
            (
                None,
                None,
                json!({"reasoning_effort": 1}),
                json!({"reasoning_effort": 1}),
            ),
            (
                None,
                None,
                json!({"reasoning_effort":"none"}),
                json!({"reasoning_effort":"none","thinking":false,"enable_thinking":false,"thinking_mode":"disabled"}),
            ),
            (
                None,
                None,
                json!({"reasoning_effort":"off"}),
                json!({"reasoning_effort":"off","thinking":false,"enable_thinking":false,"thinking_mode":"disabled"}),
            ),
            (
                None,
                Some(json!("high")),
                json!({"reasoning_effort":"none"}),
                json!({"reasoning_effort":"high","thinking":true,"enable_thinking":true,"thinking_mode":"enabled"}),
            ),
            (
                None,
                Some(json!("high")),
                json!({"thinking":false,"enable_thinking":true}),
                json!({"reasoning_effort":"high","thinking":false,"enable_thinking":false,"thinking_mode":"disabled"}),
            ),
            (
                None,
                None,
                json!({"thinking_mode":"ENABLEd"}),
                json!({"thinking_mode":"enabled","thinking":true,"enable_thinking":true}),
            ),
            (
                None,
                None,
                json!({"thinking_mode":"DiSaBlEd"}),
                json!({"thinking_mode":"disabled","thinking":false,"enable_thinking":false}),
            ),
            (
                Some(ThinkingInput::Enabled),
                None,
                json!({"thinking":false}),
                json!({"thinking_mode":"enabled","thinking":true,"enable_thinking":true}),
            ),
            (
                Some(ThinkingInput::Disabled),
                None,
                json!({"thinking":true}),
                json!({"thinking_mode":"disabled","thinking":false,"enable_thinking":false}),
            ),
            (
                None,
                None,
                json!({"thinking_mode":"adaptive","enable_thinking":false}),
                json!({"thinking_mode":"disabled","thinking":false,"enable_thinking":false}),
            ),
            (
                Some(ThinkingInput::Adaptive),
                Some(json!("high")),
                json!({"thinking":true,"enable_thinking":true}),
                json!({"thinking_mode":"adaptive","reasoning_effort":"high"}),
            ),
        ] {
            let mut actual = args(kwargs.clone());
            fold_reasoning_args(&mut actual, root, effort.clone());
            assert_eq!(
                actual,
                args(expected),
                "root={root:?}, effort={effort:?}, kwargs={kwargs}"
            );
        }
    }

    #[test]
    fn model_aliases_and_defaults() {
        let minimax = ThinkingRules::new(false, true);
        let implicit = ThinkingRules::new(true, false);
        let ordinary = ThinkingRules::default();
        for (rules, constrained, kwargs, expected) in [
            (
                minimax,
                false,
                json!({"thinking_mode":"adaptive"}),
                json!({"thinking_mode":"adaptive"}),
            ),
            (
                ordinary,
                false,
                json!({"thinking_mode":"thinking"}),
                json!({"thinking_mode":"thinking"}),
            ),
            (
                ordinary,
                false,
                json!({"thinking_mode":"chat"}),
                json!({"thinking_mode":"chat"}),
            ),
            (
                minimax,
                false,
                json!({"enable_thinking":false}),
                json!({"thinking":false,"enable_thinking":false,"thinking_mode":"disabled"}),
            ),
            (
                minimax,
                false,
                json!({"thinking_mode":" YeS "}),
                json!({"thinking":true,"enable_thinking":true,"thinking_mode":"enabled"}),
            ),
            (
                minimax,
                true,
                json!({"thinking":true,"thinking_mode":"enabled"}),
                json!({"thinking":false,"enable_thinking":false,"thinking_mode":"disabled"}),
            ),
            (
                ordinary,
                false,
                json!({"thinking":1}),
                json!({"thinking":true,"enable_thinking":true}),
            ),
            (
                ordinary,
                false,
                json!({"thinking_mode":""}),
                json!({"thinking_mode":""}),
            ),
            (
                ordinary,
                false,
                json!({"thinking":"unknown","enable_thinking":true}),
                json!({"thinking":false,"enable_thinking":false}),
            ),
            (
                implicit,
                false,
                json!(null),
                json!({"thinking":true,"enable_thinking":true}),
            ),
            (minimax, false, json!(null), json!(null)),
        ] {
            let mut actual = args(kwargs.clone());
            rules.apply(&mut actual, constrained);
            assert_eq!(actual, args(expected), "rules={rules:?}, kwargs={kwargs}");
        }
        for on in [false, true] {
            let mut actual = None;
            apply_default_thinking(&mut actual, on);
            assert_eq!(
                actual,
                args(
                    json!({"thinking":on,"enable_thinking":on,"thinking_mode": if on {"enabled"} else {"disabled"}})
                )
            );
        }
    }
}
