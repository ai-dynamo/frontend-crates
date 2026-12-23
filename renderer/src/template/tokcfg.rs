// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//based on: https://github.com/EricLBuehler/mistral.rs/blob/d970bb5feb863acf8e8ec90de97e18221fb959f1/mistralrs-core/src/pipeline/chat_template.rs

use std::collections::HashMap;

use chrono::{DateTime, Local};
use either::Either;
use std::borrow::Cow;
use std::fmt;
use std::sync::Arc;

use minijinja::value::{
    Enumerator, Kwargs, Object, ObjectRepr, Rest, StringInput, ValueKind, from_args,
};
use minijinja::{Error, ErrorKind, Output, State, Value, escape_formatter};
use serde::Deserialize;

use crate::python::{
    PyJsonFormatter, is_python_space, python_float_repr, python_split_whitespace, python_splitlines,
};

#[allow(dead_code)]
#[derive(Debug, Deserialize)]
pub struct AddedTokensDecoder {
    __type: Option<String>,
    pub content: String,
    lstrip: bool,
    normalized: bool,
    rstrip: bool,
    single_word: bool,
    special: Option<bool>,
}

pub fn raise_exception(msg: String) -> Result<String, minijinja::Error> {
    Err(minijinja::Error::new(ErrorKind::InvalidOperation, msg))
}

#[derive(Debug, Deserialize)]
pub struct BeginEndUnkTok(
    #[serde(with = "either::serde_untagged")] pub Either<String, AddedTokensDecoder>,
);

/// Support older tool use patterns where the tool use template was separate from the default/chat template.
/// Modern patterns use a single template with a `tool_use` key, e.g.
///
/// ```jinja
/// {%- if tools is not none and tool_choice is not none %}
/// ```
#[derive(Debug, Deserialize)]
pub struct ChatTemplateValue(
    #[serde(with = "either::serde_untagged")] pub Either<String, Vec<HashMap<String, String>>>,
);

/// Hugging Face saves list entries as `{"name": "default", "template": "..."}`;
/// Dynamo also accepts name-to-source maps.
pub(super) fn named_templates(
    entries: &[HashMap<String, String>],
) -> impl Iterator<Item = (&String, &String)> {
    entries
        .iter()
        .flat_map(|entry| match (entry.get("name"), entry.get("template")) {
            (Some(name), Some(source)) if entry.len() == 2 => {
                Either::Left(std::iter::once((name, source)))
            }
            _ => Either::Right(entry.iter()),
        })
}

/// If present, pad_token is usually a single value. Deepseek R1 and it's distill's use a map.
#[allow(dead_code)]
#[derive(Debug, Deserialize)]
pub struct PadTokenValue(
    #[serde(with = "either::serde_untagged")] pub Either<String, AddedTokensDecoder>,
);

#[allow(dead_code)]
#[derive(Debug, Deserialize, Default)]
/// Template for chat models including bos/eos/unk as well as the chat template.
pub struct ChatTemplate {
    pub bos_token: Option<BeginEndUnkTok>,
    pub eos_token: Option<BeginEndUnkTok>,
    pub unk_token: Option<BeginEndUnkTok>,

    /// Jinja format [chat templating] for chat completion.
    ///
    /// [chat templating]: https://huggingface.co/docs/transformers/chat_templating
    pub chat_template: Option<ChatTemplateValue>,

    // future
    add_bos_token: Option<bool>,
    add_eos_token: Option<bool>,
    added_tokens_decoder: Option<HashMap<String, AddedTokensDecoder>>,
    additional_special_tokens: Option<Vec<String>>,
    clean_up_tokenization_spaces: Option<bool>,
    device_map: Option<String>,
    legacy: Option<bool>,
    model_max_length: Option<f64>,
    pad_token: Option<PadTokenValue>,
    sp_model_kwargs: Option<HashMap<String, String>>,
    spaces_between_special_tokens: Option<bool>,
    tokenizer_class: Option<String>,
    truncation_size: Option<String>,
    use_default_system_prompt: Option<bool>,

    /// The `added_tokens` of the model's `tokenizer.json`; see
    /// [`ChatTemplate::with_tokenizer_json`].
    #[serde(skip)]
    tokenizer_added_tokens: Vec<AddedTokensDecoder>,

    /// See [`ChatTemplate::with_request_control_tokens_as_text`]; `None` is the
    /// default, on.
    #[serde(skip)]
    pub(crate) request_control_tokens_as_text: Option<bool>,
}

impl ChatTemplate {
    pub(super) fn required_chat_template(&self) -> anyhow::Result<&ChatTemplateValue> {
        self.chat_template.as_ref().ok_or_else(|| {
            anyhow::anyhow!("chat_template field is required in the tokenizer_config.json file")
        })
    }

    pub fn eos_tok(&self) -> Option<String> {
        match self.eos_token.as_ref()?.0 {
            Either::Left(ref lit) => Some(lit.clone()),
            Either::Right(ref added) => Some(added.content.clone()),
        }
    }

    pub fn bos_tok(&self) -> Option<String> {
        match self.bos_token.as_ref()?.0 {
            Either::Left(ref lit) => Some(lit.clone()),
            Either::Right(ref added) => Some(added.content.clone()),
        }
    }

    pub fn unk_tok(&self) -> Option<String> {
        match self.unk_token.as_ref()?.0 {
            Either::Left(ref lit) => Some(lit.clone()),
            Either::Right(ref added) => Some(added.content.clone()),
        }
    }

    /// Add the `added_tokens` of the model's `tokenizer.json` to
    /// [`ChatTemplate::added_token_spellings`]. Some repos declare no
    /// `added_tokens_decoder` in `tokenizer_config.json` (DeepSeek V3/R1,
    /// GLM-5, Gemma 4), so their chat markers are listed only there.
    pub fn with_tokenizer_json(mut self, tokenizer_json: &str) -> anyhow::Result<Self> {
        #[derive(Deserialize)]
        struct TokenizerJson {
            #[serde(default)]
            added_tokens: Vec<AddedTokensDecoder>,
        }
        self.tokenizer_added_tokens =
            serde_json::from_str::<TokenizerJson>(tokenizer_json)?.added_tokens;
        Ok(self)
    }

    /// Whether control-token spellings in request text render as ordinary
    /// text, so that only the template's own markers encode as control tokens.
    /// On by default; `false` turns it off, except under a template with
    /// Harmony framing, which always renders this way.
    ///
    /// The spellings come back as ordinary segments of
    /// [`OAIPromptFormatter::render_prompt`](crate::OAIPromptFormatter::render_prompt),
    /// to encode with [`crate::RenderedPrompt::encode_segments`]; `render`
    /// returns the same text without them. A model that lists its markers
    /// only in `tokenizer.json` also needs [`ChatTemplate::with_tokenizer_json`].
    /// In assistant history, a marker the template itself reads stays a
    /// control token.
    pub fn with_request_control_tokens_as_text(mut self, enabled: bool) -> Self {
        self.request_control_tokens_as_text = Some(enabled);
        self
    }

    /// Spellings the tokenizer turns into one added token, each with whether it
    /// is `special`: every `added_tokens_decoder` entry, the `tokenizer.json`
    /// `added_tokens` when given, the `additional_special_tokens`, and the
    /// bos/eos/unk literals. Whitespace-only spellings are dropped; a spelling
    /// listed twice is special if either entry says so. Sorted for a stable
    /// result.
    pub(crate) fn added_token_spellings(&self) -> Vec<(String, bool)> {
        fn insert(spellings: &mut HashMap<String, bool>, spelling: Option<String>, special: bool) {
            if let Some(spelling) = spelling
                && !spelling.trim().is_empty()
            {
                *spellings.entry(spelling).or_insert(false) |= special;
            }
        }
        let mut spellings = HashMap::new();
        for token in self
            .added_tokens_decoder
            .iter()
            .flat_map(HashMap::values)
            .chain(&self.tokenizer_added_tokens)
        {
            insert(
                &mut spellings,
                Some(token.content.clone()),
                token.special.unwrap_or(false),
            );
        }
        for token in self.additional_special_tokens.iter().flatten() {
            insert(&mut spellings, Some(token.clone()), true);
        }
        insert(&mut spellings, self.bos_tok(), true);
        insert(&mut spellings, self.eos_tok(), true);
        insert(&mut spellings, self.unk_tok(), true);
        let mut spellings: Vec<_> = spellings.into_iter().collect();
        spellings.sort();
        spellings
    }
}

#[allow(dead_code)]
#[derive(Debug, Deserialize)]
pub struct GenerationConfig {
    #[serde(with = "either::serde_untagged")]
    bos_token_id: Either<u32, Vec<u32>>,
    #[serde(with = "either::serde_untagged")]
    eos_token_id: Either<u32, Vec<u32>>,
}

/// Python `str` of a non-integer float (`1e-06`, `1e+16`, `nan`); minijinja never uses
/// an exponent (`0.000001`, `10000000000000000.0`) and prints `NaN`. `None` for every
/// other value.
fn python_float_str(value: &Value) -> Option<String> {
    if !value.is_number() || value.is_integer() {
        return None;
    }
    f64::try_from(value.clone()).ok().map(python_float_repr)
}

/// Python `str` of a list or dict, which is its `repr` (`['a', None]`, `{'k': 1e-06}`)
/// where minijinja writes `["a", none]`; otherwise [`python_float_str`].
fn python_str(value: &Value) -> Option<String> {
    if !matches!(value.kind(), ValueKind::Seq | ValueKind::Map) {
        return python_float_str(value);
    }
    let mut out = String::new();
    python_repr(value, &mut out).map(|()| out)
}

/// Appends Python's `repr` of `value`; `None` for a kind Python has no spelling for.
fn python_repr(value: &Value, out: &mut String) -> Option<()> {
    let is_map = value.kind() == ValueKind::Map;
    match value.kind() {
        ValueKind::None => out.push_str("None"),
        ValueKind::Bool => out.push_str(if value.is_true() { "True" } else { "False" }),
        ValueKind::Number => out.push_str(&python_float_str(value).unwrap_or(value.to_string())),
        ValueKind::String => crate::python::python_str_repr(value.as_str()?, out),
        ValueKind::Seq | ValueKind::Map => {
            out.push(if is_map { '{' } else { '[' });
            for (i, item) in value.try_iter().ok()?.enumerate() {
                out.push_str(if i == 0 { "" } else { ", " });
                python_repr(&item, out)?;
                if is_map {
                    out.push_str(": ");
                    python_repr(&value.get_item(&item).ok()?, out)?;
                }
            }
            out.push(if is_map { '}' } else { ']' });
        }
        _ => return None,
    }
    Some(())
}

/// Output formatter for `{{ x }}`. HF renders through Python, which prints values
/// with `str`; see [`python_str`]. Other values are unchanged. `~` concatenation
/// is a VM op that can't be overridden, and filters that stringify values themselves
/// (`join`, `replace`, ...) use minijinja's spelling, so `'x' ~ 1e-6` and
/// `[1e-6] | join` still render `0.000001`. The Python spelling is written as a plain
/// string through [`escape_formatter`], so an active autoescape still applies to it.
pub fn python_formatter(out: &mut Output, state: &State, value: &Value) -> Result<(), Error> {
    match python_str(value) {
        Some(text) => escape_formatter(out, state, &Value::from(text)),
        None => escape_formatter(out, state, value),
    }
}

/// The `string` filter with Python `str` floats, lists and dicts, matching
/// [`python_formatter`]; other values go to the builtin.
pub fn python_string(state: &State, value: &Value) -> Result<Value, Error> {
    match python_str(value) {
        Some(text) => Ok(Value::from(text)),
        None => minijinja::filters::string(state, value),
    }
}

/// The `format` filter with Python `str` for list and dict arguments, matching
/// [`python_formatter`]. Llama 4 replays tool-call arguments as `"%s" | format(value)`,
/// so a list or dict argument must print as Python's `repr`. A mapping argument (a dict
/// or keyword arguments) stays a mapping so `%(key)s` still looks keys up, and the value
/// it selects prints the same way. Other arguments go to the builtin unchanged, so
/// numeric conversions keep working.
pub fn python_format(state: &State, format_str: &Value, args: Rest<Value>) -> Result<Value, Error> {
    let args = args.iter().map(python_format_arg).collect();
    minijinja::filters::format(state, format_str, Rest(args))
}

fn python_format_arg(arg: &Value) -> Value {
    match arg.kind() {
        ValueKind::Seq => python_str(arg).map_or_else(|| arg.clone(), Value::from),
        ValueKind::Map => Value::from_object(PyFormatMapping(arg.clone())),
        _ => arg.clone(),
    }
}

/// A `format` mapping argument: `%(key)s` reads a key and gets its value with Python
/// `str` for lists and dicts, and `%s` prints the whole mapping as Python's `repr`.
#[derive(Debug)]
struct PyFormatMapping(Value);

impl Object for PyFormatMapping {
    fn repr(self: &Arc<Self>) -> ObjectRepr {
        ObjectRepr::Map
    }

    fn get_value(self: &Arc<Self>, key: &Value) -> Option<Value> {
        let value = self.0.get_item(key).ok().filter(|v| !v.is_undefined())?;
        Some(match value.kind() {
            ValueKind::Seq | ValueKind::Map => python_str(&value).map_or(value, Value::from),
            _ => value,
        })
    }

    fn enumerate(self: &Arc<Self>) -> Enumerator {
        match self.0.try_iter() {
            Ok(keys) => Enumerator::Values(keys.collect()),
            Err(_) => Enumerator::NonEnumerable,
        }
    }

    fn render(self: &Arc<Self>, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match python_str(&self.0) {
            Some(text) => f.write_str(&text),
            None => fmt::Display::fmt(&self.0, f),
        }
    }
}

/// minijinja-contrib's pycompat string methods, with Python's whitespace where
/// Rust's differs: `strip`, `lstrip`, `rstrip` and `split()` also treat U+001C..U+001F
/// as whitespace, `isspace` is false for `""`, and `splitlines` ends lines at every
/// Python line break. HF renders templates through Python, so `m.content.strip()` must
/// strip what Python strips.
pub fn python_methods(
    state: &State,
    value: &Value,
    method: &str,
    args: &[Value],
) -> Result<Value, Error> {
    if let Some(s) = value.as_str() {
        match method {
            "strip" | "lstrip" | "rstrip" => {
                let (chars,): (Option<&str>,) = from_args(args)?;
                if chars.is_none() {
                    let trimmed = match method {
                        "strip" => s.trim_matches(is_python_space),
                        "lstrip" => s.trim_start_matches(is_python_space),
                        _ => s.trim_end_matches(is_python_space),
                    };
                    return Ok(StringInput::new(state, value)?.preserve_safety(trimmed.to_owned()));
                }
            }
            "split" => {
                let (sep, maxsplit): (Option<&str>, Option<i64>) = from_args(args)?;
                if sep.is_none() {
                    let maxsplit = maxsplit.and_then(|n| usize::try_from(n).ok());
                    return Ok(python_split_whitespace(s, maxsplit)
                        .into_iter()
                        .map(|part| {
                            if value.is_safe() {
                                Value::from_safe_string(part.to_owned())
                            } else {
                                Value::from(part)
                            }
                        })
                        .collect());
                }
            }
            "splitlines" => {
                let (keepends,): (Option<bool>,) = from_args(args)?;
                return Ok(python_splitlines(s, keepends.unwrap_or(false))
                    .into_iter()
                    .map(|part| {
                        if value.is_safe() {
                            Value::from_safe_string(part.to_owned())
                        } else {
                            Value::from(part)
                        }
                    })
                    .collect());
            }
            "isspace" => {
                let () = from_args(args)?;
                return Ok(Value::from(!s.is_empty() && s.chars().all(is_python_space)));
            }
            _ => {}
        }
    }
    minijinja_contrib::pycompat::unknown_method_callback(state, value, method, args)
}

/// Jinja2's `trim` filter, `str.strip(chars)`, with Python's whitespace by default;
/// see [`python_methods`].
pub fn python_trim(value: StringInput<'_>, chars: Option<Cow<'_, str>>) -> Value {
    match chars {
        Some(chars) => minijinja::filters::trim(value, Some(chars)),
        None => {
            let trimmed = value.as_str().trim_matches(is_python_space).to_owned();
            value.preserve_safety(trimmed)
        }
    }
}

/// Mirrors HF transformers' `tojson` filter, not stock Jinja2's. Transformers
/// overrides Jinja's HTML-safe `tojson` with plain
/// `json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators,
/// sort_keys=sort_keys)`, `ensure_ascii` defaulting to `False`, in its chat-template
/// environment, and vLLM/SGLang render through that — so chat templates (and the
/// models trained on their output) expect Python separators and **no** HTML
/// escaping (`'`, `<`, `>`, `&` stay literal).
pub fn tojson(value: Value, kwargs: Kwargs) -> Result<Value, Error> {
    // Python takes a space count or the indent string itself.
    let indent = kwargs
        .get::<Option<Value>>("indent")?
        .map(|indent| match indent.as_str() {
            Some(text) => Ok(text.to_owned()),
            None => i64::try_from(indent)
                .map(|n| " ".repeat(usize::try_from(n).unwrap_or(0)))
                .map_err(|_| {
                    Error::new(
                        ErrorKind::InvalidOperation,
                        "tojson indent must be an int or a string",
                    )
                }),
        })
        .transpose()?;
    // Python unpacks any two-item iterable of strings, so `',:'` works too.
    let separators = kwargs
        .get::<Option<Value>>("separators")?
        .map(|pair| {
            let pair: Vec<Value> = pair.try_iter().map(Iterator::collect).unwrap_or_default();
            match pair.as_slice() {
                [item, key] => item.as_str().zip(key.as_str()),
                _ => None,
            }
            .map(|(item, key)| (item.to_owned(), key.to_owned()))
            .ok_or_else(|| {
                Error::new(
                    ErrorKind::InvalidOperation,
                    "tojson separators must be an (item, key) pair of strings",
                )
            })
        })
        .transpose()?;
    // Python defaults to `(", ", ": ")`, or `(",", ": ")` when `indent` is set.
    let (item_sep, key_sep) = match &separators {
        Some((item, key)) => (item.as_str(), key.as_str()),
        None if indent.is_some() => (",", ": "),
        None => (", ", ": "),
    };
    let flag = |key| -> Result<bool, Error> {
        Ok(kwargs
            .get::<Option<Value>>(key)?
            .is_some_and(|v| v.is_true()))
    };
    let formatter =
        PyJsonFormatter::new(item_sep, key_sep, indent.as_deref(), flag("ensure_ascii")?);
    let buf = crate::python::serialize_template_json(&value, flag("sort_keys")?, formatter)
        .map_err(|err| {
            Error::new(ErrorKind::BadSerialization, "cannot serialize to JSON").with_source(err)
        })?;
    String::from_utf8(buf)
        .map_err(|err| {
            Error::new(ErrorKind::BadSerialization, "cannot serialize to JSON").with_source(err)
        })
        .map(Value::from_safe_string)
}

/// Parse a JSON string into a structured value.
///
/// HuggingFace/transformers chat-template environments expose this filter, and several
/// published templates depend on it — e.g. Step-3.7-Flash's `tool_use` block applies it to
/// a tool call's `arguments`, which arrive as a JSON *string*, to iterate the decoded
/// object. Without it minijinja aborts the render with `unknown filter: fromjson`, which
/// fails every multi-turn tool-call request.
///
/// Values that are not strings pass through untouched, so templates that apply the filter
/// defensively to an already-decoded value keep rendering.
pub fn fromjson(value: Value) -> Result<Value, Error> {
    let Some(text) = value.as_str() else {
        return Ok(value);
    };
    crate::python::parse_template_json_str(text)
}

pub fn strftime_now(format_str: &str) -> Result<Value, Error> {
    let local: DateTime<Local> = Local::now();
    let mut formatted = String::new();
    local
        .format(format_str)
        .write_to(&mut formatted)
        .map_err(|_| {
            Error::new(
                ErrorKind::InvalidOperation,
                format!("invalid strftime_now format: {format_str:?}"),
            )
        })?;
    Ok(Value::from_safe_string(formatted))
}

#[cfg(test)]
mod fromjson_tests {
    use super::*;

    #[test]
    fn parses_json_object_string() {
        let out = fromjson(Value::from(r#"{"location":"San Francisco","n":3}"#)).unwrap();
        assert_eq!(
            out.get_attr("location").unwrap().as_str(),
            Some("San Francisco")
        );
        assert_eq!(out.get_attr("n").unwrap().to_string(), "3");
    }

    #[test]
    fn parses_json_array_string() {
        let out = fromjson(Value::from(r#"[1,2,3]"#)).unwrap();
        assert_eq!(out.len(), Some(3));
    }

    #[test]
    fn passes_through_non_string() {
        // Already-decoded values must survive a defensive `| fromjson`.
        let already = crate::python::template_value(&serde_json::json!({"a": 1}));
        let out = fromjson(already).unwrap();
        assert_eq!(out.get_attr("a").unwrap().to_string(), "1");
    }

    #[test]
    fn errors_on_malformed_json() {
        assert!(fromjson(Value::from("{not json")).is_err());
    }

    #[test]
    fn fromjson_preserves_i128_u128_and_rejects_out_of_range() {
        let ok = fromjson(Value::from(
            r#"{"id": 18446744073709551617, "max": 340282366920938463463374607431768211455, "min": -170141183460469231731687303715884105728}"#,
        ))
        .unwrap();
        assert!(ok.get_attr("id").unwrap().is_integer());
        assert_eq!(
            ok.get_attr("id").unwrap().to_string(),
            "18446744073709551617"
        );
        assert!(ok.get_attr("max").unwrap().is_integer());
        assert_eq!(
            ok.get_attr("max").unwrap().to_string(),
            "340282366920938463463374607431768211455"
        );
        assert!(ok.get_attr("min").unwrap().is_integer());
        assert_eq!(
            ok.get_attr("min").unwrap().to_string(),
            "-170141183460469231731687303715884105728"
        );

        let repr = "340282366920938463463374607431768211456";
        let err = fromjson(Value::from(format!(r#"{{"too_big": {repr}}}"#))).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::InvalidOperation);
        assert!(
            err.detail().is_some_and(|detail| detail.contains(repr)),
            "unexpected error: {err:?}"
        );

        let float_err = fromjson(Value::from(r#"{"overflow": 1e400}"#)).unwrap_err();
        assert_eq!(float_err.kind(), ErrorKind::InvalidOperation);
        assert!(
            float_err
                .detail()
                .is_some_and(|detail| detail.contains("finite f64")),
            "unexpected error: {float_err:?}"
        );
    }

    /// Regression: renders the shape of Step-3.7-Flash's `tool_use` block, where a tool
    /// call's `arguments` arrive as a JSON string. Before the filter existed this failed
    /// with `unknown filter: fromjson`, 500-ing every multi-turn tool-call request.
    #[test]
    fn renders_tool_use_block_with_json_string_arguments() {
        let mut env = minijinja::Environment::new();
        env.add_filter("fromjson", fromjson);
        env.add_template(
            "tool_use",
            "{% for tc in tool_calls %}{% set a = tc.function.arguments | fromjson %}\
CALL {{ tc.function.name }} loc={{ a.location }} unit={{ a.unit }}{% endfor %}",
        )
        .unwrap();
        let rendered = env
            .get_template("tool_use")
            .unwrap()
            .render(minijinja::context! { tool_calls => serde_json::json!([{
                "function": {
                    "name": "get_weather",
                    "arguments": "{\"location\":\"San Francisco\",\"unit\":\"F\"}"
                }
            }])})
            .expect("tool_use template must render once `fromjson` is registered");
        assert_eq!(rendered, "CALL get_weather loc=San Francisco unit=F");
    }
}

/// Expected strings are HF transformers' `tojson` output for the same input and
/// kwargs, i.e. Python `json.dumps(x, ensure_ascii=False, ...)`.
#[cfg(test)]
mod tojson_tests {
    use super::*;
    use serde_json::json;

    fn try_render(tmpl: &str, x: serde_json::Value) -> Result<String, Error> {
        let mut env = minijinja::Environment::new();
        env.add_filter("tojson", tojson);
        env.render_str(
            tmpl,
            minijinja::context! { x => crate::python::template_value(&x) },
        )
    }

    fn render(tmpl: &str, x: serde_json::Value) -> String {
        try_render(tmpl, x).unwrap()
    }

    fn shape() -> serde_json::Value {
        json!({"a": [1, 2], "b": {"c": "é"}, "d": [], "e": {}})
    }

    /// Kimi K2.x `tool_declare` renders `tools | tojson(separators=(',', ':'))`.
    #[test]
    fn honours_separators() {
        let tools = json!([{"type": "function", "function": {"name": "get_weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]);
        assert_eq!(
            render("{{ x | tojson(separators=(',', ':')) }}", tools),
            r#"[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}]"#
        );
    }

    #[test]
    fn honours_separators_with_indent() {
        assert_eq!(
            render(
                "{{ x | tojson(indent=2, separators=(', ', ':')) }}",
                shape()
            ),
            "{\n  \"a\":[\n    1, \n    2\n  ], \n  \"b\":{\n    \"c\":\"é\"\n  }, \n  \"d\":[], \n  \"e\":{}\n}"
        );
    }

    /// Python takes the indent string itself as well as a space count.
    #[test]
    fn indent_accepts_a_string() {
        assert_eq!(
            render("{{ x | tojson(indent='\t') }}", json!({"a": [1]})),
            "{\n\t\"a\": [\n\t\t1\n\t]\n}"
        );
    }

    /// Python unpacks `separators` from any two-item iterable, a string included.
    #[test]
    fn separators_accept_a_two_character_string() {
        assert_eq!(
            render("{{ x | tojson(separators=',:') }}", shape()),
            r#"{"a":[1,2],"b":{"c":"é"},"d":[],"e":{}}"#
        );
    }

    /// Python's `json.dumps` raises on these too.
    #[test]
    fn rejects_malformed_kwargs() {
        for tmpl in [
            "{{ x | tojson(separators=(',',)) }}",
            "{{ x | tojson(separators=(1, 2)) }}",
            "{{ x | tojson(indent=[2]) }}",
        ] {
            let err = try_render(tmpl, shape()).unwrap_err();
            assert_eq!(err.kind(), ErrorKind::InvalidOperation, "{tmpl}");
        }
    }

    #[test]
    fn sort_keys_sorts_nested_maps() {
        let x = json!({"b": 1, "a": {"d": [{"z": 1, "y": 2}], "c": 3}});
        assert_eq!(
            render("{{ x | tojson(sort_keys=true) }}", x),
            r#"{"a": {"c": 3, "d": [{"y": 2, "z": 1}]}, "b": 1}"#
        );
    }

    /// Python sorts the original keys and only then writes them as strings, so 2
    /// precedes 10, and comparing a string key with a number key raises.
    #[test]
    fn sort_keys_compares_original_keys() {
        assert_eq!(
            render(
                "{{ {10: 'ten', 2: 'two'} | tojson(sort_keys=true) }}",
                json!(null)
            ),
            r#"{"2": "two", "10": "ten"}"#
        );
        assert!(
            try_render(
                "{{ {'2': 'str', 2: 'int'} | tojson(sort_keys=true) }}",
                json!(null)
            )
            .is_err()
        );
    }

    #[test]
    fn ensure_ascii_escapes_like_python() {
        let x = json!({"clé": "café 😀 \u{7f} \n"});
        assert_eq!(
            render("{{ x | tojson(ensure_ascii=true) }}", x),
            r#"{"cl\u00e9": "caf\u00e9 \ud83d\ude00 \u007f \n"}"#
        );
    }

    #[test]
    fn defaults_unchanged() {
        let flat = r#"{"a": [1, 2], "b": {"c": "é"}, "d": [], "e": {}}"#;
        assert_eq!(render("{{ x | tojson }}", shape()), flat);
        assert_eq!(
            render(
                "{{ x | tojson(separators=none, ensure_ascii=false) }}",
                shape()
            ),
            flat
        );
        assert_eq!(
            render("{{ x | tojson(indent=2) }}", shape()),
            "{\n  \"a\": [\n    1,\n    2\n  ],\n  \"b\": {\n    \"c\": \"é\"\n  },\n  \"d\": [],\n  \"e\": {}\n}"
        );
    }

    /// `sort_keys` preserves Python float spelling through `PyJsonFormatter`.
    #[test]
    fn sort_keys_keeps_python_floats() {
        assert_eq!(
            render(
                "{{ x | tojson(separators=(',', ':'), sort_keys=true) }}",
                json!({"n": 1e16, "lr": 0.000001})
            ),
            r#"{"lr":1e-06,"n":1e+16}"#
        );
    }

    /// Pins `serde_json::Map` (`preserve_order`) baseline parity across both default and
    /// `arbitrary_precision` feature modes (notably colliding stringified keys and float keys).
    #[test]
    fn colliding_stringified_keys_keep_first_position_and_last_value() {
        assert_eq!(
            render("{{ {2: 'int', '2': 'str'} | tojson }}", json!(null)),
            r#"{"2": "str"}"#
        );
        assert_eq!(
            render(
                "{{ {'x': 0, 2: 'int', 'y': 1, '2': 'str'} | tojson }}",
                json!(null)
            ),
            r#"{"x": 0, "2": "str", "y": 1}"#
        );
        assert_eq!(
            render("{{ {'2': 'str', 2: 'int'} | tojson }}", json!(null)),
            r#"{"2": "int"}"#
        );
        assert_eq!(
            render("{{ {true: 'bool', 'true': 'str'} | tojson }}", json!(null)),
            r#"{"true": "str"}"#
        );
        assert_eq!(
            render("{{ {0.000001: 'f', '1e-6': 's'} | tojson }}", json!(null)),
            r#"{"1e-6": "s"}"#
        );
        assert_eq!(
            render(
                "{{ {18446744073709551617: 'int', '18446744073709551617': 'str'} | tojson }}",
                json!(null)
            ),
            r#"{"18446744073709551617": "str"}"#
        );
        assert_eq!(
            render(
                "{{ [{'a': {2: 'int', '2': 'str'}}] | tojson }}",
                json!(null)
            ),
            r#"[{"a": {"2": "str"}}]"#
        );
        assert_eq!(
            render(
                "{{ {1: 'int', true: 'bool'} | tojson(sort_keys=true) }}",
                json!(null)
            ),
            r#"{"1": "int", "true": "bool"}"#
        );
        assert_eq!(
            render("{{ range(3) | tojson }}", json!(null)),
            r#"[0, 1, 2]"#
        );
        // Caller-owned maps resembling serde_json's private Number token survive verbatim
        // in both overwritten and non-colliding positions across both feature builds.
        assert_eq!(
            render(
                "{{ {2: {'$serde_json::private::Number': 'bad'}, '2': 'ok'} | tojson }}",
                json!(null)
            ),
            r#"{"2": "ok"}"#
        );
        assert_eq!(
            render(
                "{{ {'$serde_json::private::Number': '42'} | tojson }}|{{ {'$serde_json::private::Number': 'bad'} | tojson }}",
                json!(null)
            ),
            r#"{"$serde_json::private::Number": "42"}|{"$serde_json::private::Number": "bad"}"#
        );
        for bad_template in [
            "{{ {none: 'a'} | tojson }}",
            "{{ {2: {none: 'bad'}, '2': 'ok'} | tojson }}",
        ] {
            let err = try_render(bad_template, json!(null)).unwrap_err();
            assert_eq!(err.kind(), ErrorKind::BadSerialization, "{bad_template}");
            assert!(
                std::error::Error::source(&err)
                    .is_some_and(|source| source.to_string().contains("key must be a string")),
                "unexpected error for {bad_template}: {err:?}"
            );
        }
    }
}

#[cfg(test)]
mod strftime_now_tests {
    use super::*;

    #[test]
    fn returns_error_on_malformed_format() {
        assert_eq!(strftime_now("%Y").unwrap().as_str().unwrap().len(), 4);
        for bad in ["%", "%Y-%", "%Q"] {
            let err = strftime_now(bad).unwrap_err();
            assert_eq!(err.kind(), ErrorKind::InvalidOperation, "{bad:?}");
            assert!(
                err.detail()
                    .is_some_and(|detail| detail.contains("invalid strftime_now format")),
                "unexpected error for {bad:?}: {err:?}"
            );
        }
    }
}
