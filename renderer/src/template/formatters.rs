// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{collections::HashSet, sync::Arc};

use super::effort::EffortTemplate;
use super::minimax_m2::{adapt_minimax_m2_thinking_template_source, is_minimax_m2_template_source};
use super::tokcfg::{
    ChatTemplate, fromjson, python_format, python_formatter, python_methods, python_string,
    python_trim, raise_exception, strftime_now, tojson,
};
use super::{
    ChatTemplateContentFormat, ContextMixins, DeveloperFallback, HfTokenizerConfigJsonFormatter,
    JinjaEnvironment, SystemNormalization,
};
use either::Either;
use minijinja::{Environment, Value, context};
use serde_json::json;

/// Renders the `default` template with the given `messages` and
/// `add_generation_prompt=false`, returning the output (empty string on any
/// error). Shared probe used by the load-time template-capability detectors
/// (`detect_content_array_usage`, `detect_passthrough_template`).
fn render_default_probe(env: &Environment, messages: serde_json::Value) -> String {
    let ctx = context! {
        messages => messages,
        add_generation_prompt => false,
    };
    env.get_template("default")
        .and_then(|t| t.render(&ctx))
        .unwrap_or_default()
}

/// Passed to probe renders so a template that appends them doesn't raise for a
/// missing token, which would read as a message-shape rejection.
struct ProbeTokens {
    bos: Option<String>,
    eos: Option<String>,
    unk: Option<String>,
}

/// Unlike [`render_default_probe`], surfaces the error: a template's
/// `raise_exception` is the signal that it rejects this message shape.
fn probe_template_raises(
    env: &Environment,
    template_name: &str,
    messages: serde_json::Value,
    tools: &Option<serde_json::Value>,
    tok: &ProbeTokens,
) -> bool {
    render_template_probe(env, template_name, messages, tools, tok)
        .is_some_and(|result| result.is_err())
}

fn render_template_probe(
    env: &Environment,
    template_name: &str,
    messages: serde_json::Value,
    tools: &Option<serde_json::Value>,
    tok: &ProbeTokens,
) -> Option<Result<String, minijinja::Error>> {
    let ctx = context! {
        messages => messages,
        add_generation_prompt => false,
        tools => tools,
        bos_token => tok.bos,
        eos_token => tok.eos,
        unk_token => tok.unk,
    };
    env.get_template(template_name)
        .ok()
        .map(|template| template.render(&ctx))
}

/// Look for templates that read inline `<think>` blocks as a fallback for
/// absent reasoning, including templates that treat an empty string as explicit.
fn preserves_think_literals_with_reasoning(
    env: &Environment,
    template_name: &str,
    tools: &Option<serde_json::Value>,
    tok: &ProbeTokens,
) -> bool {
    const CONTENT: &str = "dynamo_prefix<think>dynamo_inline</think>dynamo_answer";
    let render = |reasoning: Option<&str>| {
        let mut assistant = json!({"role": "assistant", "content": CONTENT});
        if let Some(reasoning) = reasoning {
            assistant["reasoning_content"] = json!(reasoning);
        }
        let messages = json!([
            {"role": "user", "content": "u"},
            assistant,
            {"role": "user", "content": "v"}
        ]);
        render_template_probe(env, template_name, messages, tools, tok)?.ok()
    };
    let keeps_content = |reasoning: &str| {
        let expected = format!("<think>{reasoning}</think>{CONTENT}");
        render(Some(reasoning)).is_some_and(|prompt| prompt.contains(&expected))
    };
    keeps_content("dynamo_separate")
        && keeps_content("")
        && render(None).is_some_and(|prompt| {
            prompt.contains("<think>dynamo_inline</think>dynamo_answer")
                && !prompt.contains(CONTENT)
        })
}

/// Detects which message shapes agent clients send that this template rejects,
/// so `render` applies only the rewrites this template needs.
///
/// The non-leading `system` restriction takes two probes because strict families
/// disagree on where they enforce it: Gemma-3 accepts `[system, user, system]`
/// but rejects the same turn after an assistant reply.
fn detect_system_normalization(
    env: &Environment,
    template_name: &str,
    tools: &Option<serde_json::Value>,
    tok: &ProbeTokens,
) -> SystemNormalization {
    let sys = |c: &str| json!({"role": "system", "content": c});
    let usr = |c: &str| json!({"role": "user", "content": c});
    let asst = |c: &str| json!({"role": "assistant", "content": c});

    // A template that can't render even this isn't rejecting shape, it's broken.
    let baseline_ok =
        !probe_template_raises(env, template_name, json!([sys("s"), usr("u")]), tools, tok);
    if !baseline_ok {
        return SystemNormalization::default();
    }
    let nonleading_system = probe_template_raises(
        env,
        template_name,
        json!([sys("s0"), usr("u"), sys("s1")]),
        tools,
        tok,
    );
    let mid_after_assistant = probe_template_raises(
        env,
        template_name,
        json!([sys("s0"), usr("u"), asst("a"), sys("s1"), usr("u2")]),
        tools,
        tok,
    );
    let consecutive_users = probe_template_raises(
        env,
        template_name,
        json!([sys("s"), usr("u0"), usr("u1")]),
        tools,
        tok,
    );
    SystemNormalization {
        fallback_developer: DeveloperFallback::Preserve,
        fallback_developer_in_history: DeveloperFallback::Preserve,
        demote_nonleading_system: nonleading_system || mid_after_assistant,
        coalesce_consecutive_users: consecutive_users,
    }
}

/// Probe the representation actually used for rendering. An array-only
/// template rejecting strings is not evidence that it rejects a message role.
fn detect_developer_fallback(
    env: &Environment,
    template_name: &str,
    tools: &Option<serde_json::Value>,
    tok: &ProbeTokens,
    requires_content_arrays: bool,
    native_text_array_roles: &[&str],
    in_history: bool,
) -> DeveloperFallback {
    // Digits survive common case and escaping filters.
    const PROBE: &str = "57296048310762";
    let message = |role: &str, text: &str| {
        let content = if requires_content_arrays || native_text_array_roles.contains(&role) {
            json!([{"type": "text", "text": text}])
        } else {
            json!(text)
        };
        json!({"role": role, "content": content})
    };
    let render = |messages| render_template_probe(env, template_name, messages, tools, tok);
    let Some(Ok(system)) = render(json!([message("system", PROBE), message("user", "user")]))
    else {
        return DeveloperFallback::Preserve;
    };
    let developer_messages = if in_history {
        json!([
            message("user", "first"),
            message("assistant", "reply"),
            message("developer", PROBE),
            message("user", "second")
        ])
    } else {
        json!([message("developer", PROBE), message("user", "user")])
    };
    match render(developer_messages) {
        Some(Err(_)) => DeveloperFallback::Consolidate,
        Some(Ok(developer)) if system.contains(PROBE) && !developer.contains(PROBE) => {
            // Keep the original position when the template actually renders a late system turn.
            let late_system = render(json!([
                message("system", "instructions"),
                message("user", "first"),
                message("assistant", "reply"),
                message("system", PROBE),
                message("user", "second")
            ]));
            if late_system.is_some_and(|result| result.is_ok_and(|text| text.contains(PROBE))) {
                DeveloperFallback::RewriteInPlace
            } else {
                DeveloperFallback::Consolidate
            }
        }
        _ => DeveloperFallback::Preserve,
    }
}

/// Detects whether a template renders JSON-string `tool_calls[].function.arguments`
/// itself, so `render` should pass them through unparsed.
///
/// Templates that branch on `arguments is string` (Qwen3, Hermes) print the
/// string verbatim; pre-parsing it would send them down their `tojson` branch and
/// break byte-level append-only across tool-use turns. But some templates use the
/// same test only to reject strings (unsloth's Qwen3.8 template raises unless the
/// arguments are a mapping), so the text match alone would hand them strings they
/// can't render and fail every request with a tool call in its history. Confirm
/// by rendering one historical tool call with string arguments.
fn detect_tool_calls_arguments_string(
    env: &Environment,
    template_name: &str,
    tools: &Option<serde_json::Value>,
    tok: &ProbeTokens,
) -> bool {
    let Ok(template) = env.get_template(template_name) else {
        return false;
    };
    if !template.source().contains("arguments is string") {
        return false;
    }
    let arguments = r#"{"probe": "value"}"#;
    let ctx = context! {
        messages => json!([
            {"role": "user", "content": "u"},
            {"role": "assistant", "content": "", "tool_calls": [{
                "id": "call_probe",
                "type": "function",
                "function": {"name": "probe", "arguments": arguments}
            }]},
            {"role": "tool", "tool_call_id": "call_probe", "content": "r"}
        ]),
        add_generation_prompt => true,
        tools => tools,
        bos_token => tok.bos,
        eos_token => tok.eos,
        unk_token => tok.unk,
    };
    template
        .render(&ctx)
        .is_ok_and(|rendered| rendered.contains(arguments))
}

/// Conservative load-time extension of SGLang's tool-result ID-read gate.
/// Reading an ID does not prove sorting; canonicalizing eligible media runs
/// before rendering gives call-order and arrival-order templates the same input.
/// Recognized ID-value orderings instead retain main's root-template GLM gate.
fn template_may_reorder_tool_results(env: &Environment, template_name: &str) -> bool {
    let legacy_glm = env.get_template(template_name).is_ok_and(|template| {
        template.source().contains("ns_chk.can_sort") && template.source().contains("tc_id_exists")
    });
    let mut reads_id = false;
    let mut pending = vec![template_name.to_owned()];
    let mut visited = HashSet::new();
    while let Some(name) = pending.pop() {
        if !visited.insert(name.clone()) {
            continue;
        }
        let Ok(template) = env.get_template(&name) else {
            continue;
        };
        // The gate retains recognized prefix reads even if a later tag is incomplete.
        let (tags, _) = walk_template_tags(env, template.source());
        for tag in tags {
            let (tokens, block) = match tag {
                OrderStatement::Tag(tokens) => (tokens, true),
                OrderStatement::Output(tokens) => (tokens, false),
                _ => continue,
            };
            if code_orders_tool_results_by_id(&tokens) {
                return legacy_glm;
            }
            reads_id |= code_reads_tool_call_id(&tokens);
            if block && tokens.first().is_some_and(|token| token.name("include")) {
                if let Some(names) = included_template_names(&tokens[1..]) {
                    pending.extend(names);
                } else {
                    // A request-selected include may choose any registered source.
                    pending.extend(env.templates().map(|(name, _)| name.to_owned()));
                }
            }
        }
    }
    reads_id
}

#[derive(Debug, PartialEq, Eq)]
enum ReadGateToken<'a> {
    Name(&'a str),
    String(String),
    Symbol(char),
}

impl ReadGateToken<'_> {
    fn name(&self, expected: &str) -> bool {
        matches!(self, Self::Name(name) if *name == expected)
    }

    fn symbol(&self, expected: char) -> bool {
        matches!(self, Self::Symbol(symbol) if *symbol == expected)
    }
}

/// Keep literals distinct from executable names. MiniJinja decodes escaped
/// constants at load time; no expression from a request is evaluated here.
fn read_gate_tokens<'a>(env: &Environment, code: &'a str) -> Vec<ReadGateToken<'a>> {
    let mut tokens = Vec::new();
    let mut offset = 0;
    while offset < code.len() {
        let ch = code[offset..].chars().next().unwrap();
        if ch.is_whitespace() {
            offset += ch.len_utf8();
            continue;
        }
        let start = offset;
        offset += ch.len_utf8();
        if ch == '\'' || ch == '"' {
            let mut escaped = false;
            while offset < code.len() {
                let next = code[offset..].chars().next().unwrap();
                offset += next.len_utf8();
                if escaped {
                    escaped = false;
                } else if next == '\\' {
                    escaped = true;
                } else if next == ch {
                    break;
                }
            }
            let literal = &code[start..offset];
            let decoded = if !literal.contains('\\') {
                Some(literal[1..literal.len() - 1].to_owned())
            } else {
                env.compile_expression(literal)
                    .ok()
                    .and_then(|expression| expression.eval(()).ok())
                    .and_then(|value| value.as_str().map(str::to_owned))
            };
            if let Some(decoded) = decoded {
                // Jinja joins adjacent string literals into one constant.
                if let Some(ReadGateToken::String(previous)) = tokens.last_mut() {
                    previous.push_str(&decoded);
                } else {
                    tokens.push(ReadGateToken::String(decoded));
                }
            } else {
                tokens.push(ReadGateToken::Symbol('?'));
            }
        } else if ch.is_ascii_alphanumeric() || ch == '_' || !ch.is_ascii() {
            while offset < code.len() {
                let next = code[offset..].chars().next().unwrap();
                if !(next.is_ascii_alphanumeric() || next == '_' || !next.is_ascii()) {
                    break;
                }
                offset += next.len_utf8();
            }
            tokens.push(ReadGateToken::Name(&code[start..offset]));
        } else {
            tokens.push(ReadGateToken::Symbol(ch));
        }
    }
    tokens
}

/// Parentheses and adjacent quoted pieces still form a constant AST argument.
fn string_argument<'a>(tokens: &'a [ReadGateToken<'_>], start: usize) -> Option<(&'a str, usize)> {
    let mut cursor = start;
    while tokens.get(cursor).is_some_and(|token| token.symbol('(')) {
        cursor += 1;
    }
    let parentheses = cursor - start;
    let ReadGateToken::String(value) = tokens.get(cursor)? else {
        return None;
    };
    cursor += 1;
    for _ in 0..parentheses {
        if !tokens.get(cursor)?.symbol(')') {
            return None;
        }
        cursor += 1;
    }
    Some((value, cursor))
}

fn argument_ends(tokens: &[ReadGateToken<'_>], cursor: usize) -> bool {
    tokens
        .get(cursor)
        .is_some_and(|token| token.symbol(',') || token.symbol(')'))
}

fn literal_filter_attribute<'a>(
    tokens: &'a [ReadGateToken<'_>],
    pipe: usize,
) -> Option<(&'a str, std::ops::Range<usize>, usize)> {
    if !tokens.get(pipe + 2)?.symbol('(') {
        return None;
    }
    let start = pipe + 3;
    let mut attribute = None;
    let mut depth = 0usize;
    for cursor in start..tokens.len() {
        let token = &tokens[cursor];
        if depth == 0 {
            if token.symbol(')') {
                return attribute.map(|(value, range)| (value, range, cursor + 1));
            }
            let value = if (cursor == start || tokens[cursor - 1].symbol(','))
                && token.name("attribute")
                && tokens
                    .get(cursor + 1)
                    .is_some_and(|token| token.symbol('='))
            {
                Some(cursor + 2)
            } else if cursor == start && tokens[pipe + 1].name("groupby") {
                Some(cursor)
            } else {
                None
            };
            if let Some(value) = value
                && let Some((key, end)) = string_argument(tokens, value)
                && argument_ends(tokens, end)
            {
                attribute = Some((key, value..end));
            }
        }
        match token {
            ReadGateToken::Symbol('(' | '[' | '{') => depth += 1,
            ReadGateToken::Symbol(')' | ']' | '}') => depth = depth.saturating_sub(1),
            _ => {}
        }
    }
    None
}

/// A closed subset of template statements, used only to recognize the common
/// ID-ordering layouts. Unknown statements fall back to the existing policy.
#[derive(Debug)]
enum OrderStatement<'a> {
    Text(&'a str),
    Output(Vec<ReadGateToken<'a>>),
    Tag(Vec<ReadGateToken<'a>>),
    Block {
        head: Vec<ReadGateToken<'a>>,
        body: Vec<OrderStatement<'a>>,
        branches: Vec<(Vec<ReadGateToken<'a>>, Vec<OrderStatement<'a>>)>,
    },
}

/// Flat executable tags and literal text. The gate uses an incomplete prefix;
/// the ordering recognizer requires a complete walk before nesting statements.
fn walk_template_tags<'a>(env: &Environment, source: &'a str) -> (Vec<OrderStatement<'a>>, bool) {
    let mut tags = Vec::new();
    let mut offset = 0;
    let mut leading = (false, b'+');
    while offset < source.len() {
        let rest = &source[offset..];
        let next = ["{{", "{%", "{#"]
            .iter()
            .filter_map(|tag| rest.find(tag))
            .min();
        let Some(next) = next else {
            tags.push(OrderStatement::Text(order_text(
                env,
                rest,
                leading,
                (false, b'+'),
                "",
            )));
            break;
        };
        let open = offset + next;
        let block = source[open..].starts_with("{%");
        let comment = source[open..].starts_with("{#");
        if next > 0 {
            tags.push(OrderStatement::Text(order_text(
                env,
                &rest[..next],
                leading,
                (
                    block || comment,
                    source.as_bytes().get(open + 2).copied().unwrap_or_default(),
                ),
                &source[..open],
            )));
        }
        offset = open;
        let Some(end) = find_tag_end(
            source,
            offset + 2,
            if comment {
                "#}"
            } else if block {
                "%}"
            } else {
                "}}"
            },
        ) else {
            return (tags, false);
        };
        leading = (block || comment, source.as_bytes()[end - 3]);
        if !comment {
            let code = source[offset + 2..end - 2]
                .trim()
                .trim_matches(['-', '+'])
                .trim();
            if block && is_jinja_block_name(code, "raw") {
                let Some(raw_end) = find_raw_block_end(source, end) else {
                    return (tags, false);
                };
                let close = end + source[end..raw_end].rfind("{%").unwrap();
                tags.push(OrderStatement::Text(order_text(
                    env,
                    &source[end..close],
                    leading,
                    (true, source.as_bytes()[close + 2]),
                    &source[end..close],
                )));
                leading = (true, source.as_bytes()[raw_end - 3]);
                offset = raw_end;
                continue;
            }
            let tokens = read_gate_tokens(env, code);
            tags.push(if block {
                OrderStatement::Tag(tokens)
            } else {
                OrderStatement::Output(tokens)
            });
        }
        offset = end;
    }
    (tags, true)
}

/// Apply only the source whitespace controls that affect constant output.
fn order_text<'a>(
    env: &Environment,
    mut text: &'a str,
    leading: (bool, u8),
    trailing: (bool, u8),
    prefix: &str,
) -> &'a str {
    if leading.1 == b'-' {
        text = text.trim_start();
    } else if leading.0 && leading.1 != b'+' && env.trim_blocks() {
        text = text.strip_prefix('\r').unwrap_or(text);
        text = text.strip_prefix('\n').unwrap_or(text);
    }
    if trailing.1 == b'-' {
        text = text.trim_end();
    } else if trailing.0
        && trailing.1 != b'+'
        && env.lstrip_blocks()
        && prefix
            .rsplit(['\r', '\n'])
            .next()
            .is_none_or(|line| line.chars().all(char::is_whitespace))
    {
        text = text.trim_end_matches(|c: char| c.is_whitespace() && c != '\r' && c != '\n');
    }
    text
}

fn order_statements<'a>(env: &Environment, source: &'a str) -> Option<Vec<OrderStatement<'a>>> {
    let (tags, complete) = walk_template_tags(env, source);
    if !complete {
        return None;
    }
    let mut tags = tags.into_iter().peekable();
    let statements = nest_order_statements(&mut tags, 0)?;
    tags.next().is_none().then_some(statements)
}

fn nest_order_statements<'a>(
    tags: &mut std::iter::Peekable<std::vec::IntoIter<OrderStatement<'a>>>,
    depth: usize,
) -> Option<Vec<OrderStatement<'a>>> {
    if depth > 64 {
        return None;
    }
    let mut result = Vec::new();
    while let Some(tag) = tags.peek() {
        if let OrderStatement::Tag(tokens) = tag
            && tokens.first().is_some_and(|token| {
                ["endfor", "endif", "endmacro", "elif", "else"]
                    .iter()
                    .any(|name| token.name(name))
            })
        {
            break;
        }
        let tag = tags.next()?;
        if let OrderStatement::Tag(head) = tag {
            let end = match head.first()? {
                ReadGateToken::Name("for") => "endfor",
                ReadGateToken::Name("if") => "endif",
                ReadGateToken::Name("macro") => "endmacro",
                _ => {
                    result.push(OrderStatement::Tag(head));
                    continue;
                }
            };
            let body = nest_order_statements(tags, depth + 1)?;
            let mut branches = Vec::new();
            loop {
                let OrderStatement::Tag(close) = tags.next()? else {
                    return None;
                };
                if close.len() == 1 && close[0].name(end) {
                    break;
                }
                if end != "endif"
                    || !close
                        .first()
                        .is_some_and(|t| t.name("elif") || t.name("else"))
                {
                    return None;
                }
                branches.push((close, nest_order_statements(tags, depth + 1)?));
            }
            result.push(OrderStatement::Block {
                head,
                body,
                branches,
            });
        } else {
            result.push(tag);
        }
    }
    Some(result)
}

struct OrderTokens<'t, 'a> {
    tokens: &'t [ReadGateToken<'a>],
    at: usize,
}

impl<'t, 'a> OrderTokens<'t, 'a> {
    fn new(tokens: &'t [ReadGateToken<'a>]) -> Self {
        Self { tokens, at: 0 }
    }

    fn name(&mut self, name: &str) -> bool {
        let matched = self.tokens.get(self.at).is_some_and(|t| t.name(name));
        self.at += usize::from(matched);
        matched
    }

    fn symbol(&mut self, symbol: char) -> bool {
        let matched = self.tokens.get(self.at).is_some_and(|t| t.symbol(symbol));
        self.at += usize::from(matched);
        matched
    }

    fn string(&mut self, string: &str) -> bool {
        let matched =
            matches!(self.tokens.get(self.at), Some(ReadGateToken::String(s)) if s == string);
        self.at += usize::from(matched);
        matched
    }

    fn identifier(&mut self) -> Option<&'a str> {
        let ReadGateToken::Name(name) = self.tokens.get(self.at)? else {
            return None;
        };
        if name.chars().next().is_some_and(|c| c.is_ascii_digit()) {
            return None;
        }
        self.at += 1;
        Some(name)
    }

    fn property(&mut self, name: &str, property: &str) -> bool {
        self.name(name) && self.symbol('.') && self.name(property)
    }

    fn done(&self) -> bool {
        self.at == self.tokens.len()
    }

    fn boolean(&mut self) -> Option<bool> {
        if self.name("true") || self.name("True") {
            Some(true)
        } else if self.name("false") || self.name("False") {
            Some(false)
        } else {
            None
        }
    }
}

fn order_scope(tokens: &mut OrderTokens<'_, '_>, binding: Option<&str>) -> bool {
    if binding.is_some_and(|name| tokens.name(name)) {
        return true;
    }
    if !(tokens.name("messages")
        && tokens.symbol('|')
        && tokens.name("selectattr")
        && tokens.symbol('(')
        && tokens.string("role")
        && tokens.symbol(',')
        && tokens.string("equalto")
        && tokens.symbol(',')
        && tokens.string("tool")
        && tokens.symbol(')'))
    {
        return false;
    }
    if tokens.tokens.get(tokens.at).is_some_and(|t| t.symbol('|'))
        && tokens
            .tokens
            .get(tokens.at + 1)
            .is_some_and(|t| t.name("list"))
    {
        tokens.at += 2;
    }
    true
}

fn order_filter_options(
    tokens: &mut OrderTokens<'_, '_>,
    plan: &mut super::tool_result_order::CommonOrderPlan,
    attribute: bool,
) -> Option<()> {
    use super::tool_result_order::CommonOrderShape;
    if !tokens.symbol('(') {
        return (!attribute).then_some(());
    }
    let mut found_attribute = !attribute;
    if plan.shape == CommonOrderShape::GroupBy && tokens.string("tool_call_id") {
        found_attribute = true;
        if !tokens.symbol(',') {
            return tokens.symbol(')').then_some(());
        }
    }
    while !tokens.symbol(')') {
        let key = tokens.identifier()?;
        if !tokens.symbol('=') {
            return None;
        }
        match key {
            "attribute" if attribute && !found_attribute => {
                if !tokens.string("tool_call_id") {
                    return None;
                }
                found_attribute = true;
            }
            "reverse" if plan.shape != CommonOrderShape::GroupBy && plan.sort_reverse.is_none() => {
                plan.sort_reverse = Some(tokens.boolean()?);
            }
            "case_sensitive" if plan.case_sensitive.is_none() => {
                plan.case_sensitive = Some(tokens.boolean()?);
            }
            _ => return None,
        }
        if !tokens.symbol(',') {
            return (tokens.symbol(')') && found_attribute).then_some(());
        }
    }
    found_attribute.then_some(())
}

fn common_order_header<'a>(
    head: &[ReadGateToken<'a>],
    binding: Option<&str>,
) -> Option<(super::tool_result_order::CommonOrderPlan, &'a str)> {
    let mut tokens = OrderTokens::new(head);
    if !tokens.name("for") {
        return None;
    }
    let variable = tokens.identifier()?;
    if variable == "messages"
        || binding == Some(variable)
        || !tokens.name("in")
        || !order_scope(&mut tokens, binding)
    {
        return None;
    }
    common_order_pipeline(&mut tokens).map(|plan| (plan, variable))
}

fn common_order_pipeline(
    tokens: &mut OrderTokens<'_, '_>,
) -> Option<super::tool_result_order::CommonOrderPlan> {
    use super::tool_result_order::{CommonOrderLayout, CommonOrderPlan, CommonOrderShape};
    if !tokens.symbol('|') {
        return None;
    }
    let shape = match tokens.identifier()? {
        "sort" => CommonOrderShape::Sort,
        "groupby" => CommonOrderShape::GroupBy,
        "map" => CommonOrderShape::MapSortLookup,
        _ => return None,
    };
    let mut plan = CommonOrderPlan {
        shape,
        sort_reverse: None,
        case_sensitive: None,
        reverse_sequence: false,
        layout: CommonOrderLayout::ToolsOnly,
    };
    if shape == CommonOrderShape::MapSortLookup {
        if !(tokens.symbol('(')
            && tokens.name("attribute")
            && tokens.symbol('=')
            && tokens.string("tool_call_id")
            && tokens.symbol(')')
            && tokens.symbol('|')
            && tokens.name("sort"))
        {
            return None;
        }
        order_filter_options(tokens, &mut plan, false)?;
    } else {
        order_filter_options(tokens, &mut plan, true)?;
        if shape == CommonOrderShape::Sort && tokens.symbol('|') {
            if !tokens.name("reverse") {
                return None;
            }
            plan.reverse_sequence = true;
        }
    }
    tokens.done().then_some(plan)
}

fn one_order_statement<'n, 'a>(nodes: &'n [OrderStatement<'a>]) -> Option<&'n OrderStatement<'a>> {
    let mut nodes = nodes
        .iter()
        .filter(|node| !matches!(node, OrderStatement::Text(text) if text.trim().is_empty()));
    let node = nodes.next()?;
    nodes.next().is_none().then_some(node)
}

fn one_order_output(
    nodes: &[OrderStatement<'_>],
    predicate: impl Fn(&[ReadGateToken<'_>]) -> bool,
) -> bool {
    matches!(one_order_statement(nodes), Some(OrderStatement::Output(tokens)) if predicate(tokens))
}

fn order_property(tokens: &[ReadGateToken<'_>], variable: &str, property: &str) -> bool {
    let mut tokens = OrderTokens::new(tokens);
    tokens.property(variable, property) && tokens.done()
}

fn order_literal<'a>(node: &'a OrderStatement<'_>) -> Option<&'a str> {
    match node {
        OrderStatement::Text(text) => Some(text),
        OrderStatement::Output(tokens) => match tokens.as_slice() {
            [ReadGateToken::String(text)] => Some(text),
            _ => None,
        },
        _ => None,
    }
}

#[derive(Default)]
struct OrderLiterals {
    image: Option<String>,
    runs: Vec<String>,
    pending: String,
}

impl OrderLiterals {
    fn boundary(&mut self) {
        if !self.pending.is_empty() {
            self.runs.push(std::mem::take(&mut self.pending));
        }
    }

    fn image(&mut self, value: String) -> bool {
        self.boundary();
        if value.trim().is_empty() || self.image.as_ref().is_some_and(|image| *image != value) {
            return false;
        }
        self.image = Some(value);
        true
    }

    fn exclusive(mut self, markers: &super::oai::ControlMarkers) -> bool {
        self.boundary();
        let Some(image) = self.image else {
            return false;
        };
        let mut needles = markers.spellings_in(&image);
        if needles.is_empty() {
            needles.push(&image);
        }
        // Whitespace controls may join literal fragments. Ignoring whitespace
        // here is conservative: ambiguity can only disable this optional path.
        let compact = |text: &str| {
            text.chars()
                .filter(|c| !c.is_whitespace())
                .collect::<String>()
        };
        let runs: Vec<_> = self
            .runs
            .iter()
            .map(|run| compact(run))
            .filter(|run| !run.is_empty())
            .collect();
        needles.into_iter().map(compact).all(|needle| {
            if runs.iter().any(|run| run.contains(&needle)) {
                return false;
            }
            // Treat framing runs as repeatable in any order. This over-approximates
            // loops and empty dynamic output without interpreting template control flow.
            let mut reachable = vec![false; needle.len() + 1];
            for (at, _) in needle.char_indices().skip(1) {
                reachable[at] |= runs.iter().any(|run| run.ends_with(&needle[..at]));
                if !reachable[at] {
                    continue;
                }
                for run in &runs {
                    let rest = &needle[at..];
                    if run.starts_with(rest) {
                        return false;
                    }
                    if rest.starts_with(run) {
                        reachable[at + run.len()] = true;
                    }
                }
            }
            true
        })
    }
}

fn order_image_constant(
    nodes: &[OrderStatement<'_>],
    macros: &[OrderMacro<'_, '_>],
) -> Option<String> {
    let node = one_order_statement(nodes)?;
    if let Some(value) = order_literal(node) {
        return Some(value.to_owned());
    }
    let OrderStatement::Output(tokens) = node else {
        return None;
    };
    let mut call = OrderTokens::new(tokens);
    let name = call.identifier()?;
    if !(call.symbol('(') && call.symbol(')') && call.done()) {
        return None;
    }
    let mac = macros
        .iter()
        .find(|mac| mac.name == name && mac.parameter.is_none())?;
    mac.body
        .iter()
        .map(order_literal)
        .collect::<Option<Vec<_>>>()
        .map(|parts| parts.concat())
}

fn order_content_body(
    node: &OrderStatement<'_>,
    variable: &str,
    macros: &[OrderMacro<'_, '_>],
    literals: &mut OrderLiterals,
) -> bool {
    let OrderStatement::Block {
        head,
        body,
        branches,
    } = node
    else {
        return false;
    };
    let mut tokens = OrderTokens::new(head);
    if !(tokens.name("if")
        && tokens.property(variable, "content")
        && tokens.name("is")
        && tokens.name("string")
        && tokens.done()
        && one_order_output(body, |t| order_property(t, variable, "content")))
        || branches.len() != 1
        || branches[0].0.len() != 1
        || !branches[0].0[0].name("else")
    {
        return false;
    }
    let Some(OrderStatement::Block {
        head,
        body,
        branches,
    }) = one_order_statement(&branches[0].1)
    else {
        return false;
    };
    let mut tokens = OrderTokens::new(head);
    if !tokens.name("for") {
        return false;
    }
    let Some(part) = tokens.identifier() else {
        return false;
    };
    if part == variable
        || !tokens.name("in")
        || !tokens.property(variable, "content")
        || !tokens.done()
        || !branches.is_empty()
    {
        return false;
    }
    let Some(OrderStatement::Block {
        head,
        body,
        branches,
    }) = one_order_statement(body)
    else {
        return false;
    };
    let mut tokens = OrderTokens::new(head);
    if !(tokens.name("if")
        && tokens.property(part, "type")
        && tokens.symbol('=')
        && tokens.symbol('=')
        && tokens.string("text")
        && tokens.done()
        && one_order_output(body, |t| order_property(t, part, "text")))
        || branches.len() != 1
    {
        return false;
    }
    let mut tokens = OrderTokens::new(&branches[0].0);
    if !tokens.name("elif") || !tokens.property(part, "type") {
        return false;
    }
    let image_test = if tokens.name("in") {
        tokens.symbol('[')
            && tokens.string("image")
            && tokens.symbol(',')
            && tokens.string("image_url")
            && tokens.symbol(']')
    } else {
        tokens.symbol('=') && tokens.symbol('=') && tokens.string("image")
    };
    image_test
        && tokens.done()
        && order_image_constant(&branches[0].1, macros).is_some_and(|image| literals.image(image))
}

#[derive(Clone, Copy)]
struct OrderMacro<'a, 'n> {
    name: &'a str,
    parameter: Option<&'a str>,
    body: &'n [OrderStatement<'a>],
}

fn order_emitter(
    body: &[OrderStatement<'_>],
    variable: &str,
    macros: &[OrderMacro<'_, '_>],
    empty_guard: bool,
    literals: &mut OrderLiterals,
) -> bool {
    let mut content = 0;
    for node in body {
        if let Some(text) = order_literal(node) {
            literals.pending.push_str(text);
            continue;
        }
        match node {
            OrderStatement::Output(tokens) => {
                if order_property(tokens, variable, "role")
                    || order_property(tokens, variable, "tool_call_id")
                {
                    literals.boundary();
                    continue;
                }
                let mut call = OrderTokens::new(tokens);
                let Some(name) = call.identifier() else {
                    return false;
                };
                let Some(mac) = macros
                    .iter()
                    .find(|mac| mac.name == name && name != variable)
                else {
                    return false;
                };
                if !(call.symbol('(') && call.name(variable) && call.symbol(')')) {
                    return false;
                }
                if !(call.done()
                    || empty_guard
                        && call.name("if")
                        && call.property(variable, "content")
                        && call.name("else")
                        && call.string(""))
                {
                    return false;
                }
                let Some(parameter) = mac.parameter else {
                    return false;
                };
                let constants: Vec<_> = macros
                    .iter()
                    .copied()
                    .filter(|mac| mac.parameter.is_none())
                    .collect();
                if !call.done() || !order_emitter(mac.body, parameter, &constants, false, literals)
                {
                    return false;
                }
                content += 1;
            }
            node if order_content_body(node, variable, macros, literals) => content += 1,
            _ => return false,
        }
    }
    content == 1
}

fn order_shape_body(
    plan: &super::tool_result_order::CommonOrderPlan,
    variable: &str,
    body: &[OrderStatement<'_>],
    binding: Option<&str>,
    macros: &[OrderMacro<'_, '_>],
    literals: &mut OrderLiterals,
) -> bool {
    use super::tool_result_order::CommonOrderShape;
    if plan.shape == CommonOrderShape::Sort {
        return order_emitter(body, variable, macros, false, literals);
    }
    let Some(OrderStatement::Block {
        head,
        body,
        branches,
    }) = one_order_statement(body)
    else {
        return false;
    };
    let mut tokens = OrderTokens::new(head);
    if !tokens.name("for") {
        return false;
    }
    let Some(message) = tokens.identifier() else {
        return false;
    };
    if message == variable
        || message == "messages"
        || binding == Some(message)
        || !tokens.name("in")
        || !branches.is_empty()
    {
        return false;
    }
    if plan.shape == CommonOrderShape::GroupBy {
        if !tokens.property(variable, "list") {
            return false;
        }
    } else if !(order_scope(&mut tokens, binding)
        && tokens.name("if")
        && tokens.property(message, "tool_call_id")
        && tokens.symbol('=')
        && tokens.symbol('=')
        && tokens.name(variable))
    {
        return false;
    }
    tokens.done() && order_emitter(body, message, macros, false, literals)
}

fn order_name_count(nodes: &[OrderStatement<'_>], name: &str) -> usize {
    nodes
        .iter()
        .map(|node| {
            let (tokens, children, branches): (&[_], &[_], &[_]) = match node {
                OrderStatement::Text(_) => return 0,
                OrderStatement::Output(tokens) | OrderStatement::Tag(tokens) => {
                    (tokens.as_slice(), &[], &[])
                }
                OrderStatement::Block {
                    head,
                    body,
                    branches,
                } => (head.as_slice(), body.as_slice(), branches.as_slice()),
            };
            tokens.iter().filter(|token| token.name(name)).count()
                + order_name_count(children, name)
                + branches
                    .iter()
                    .map(|(tokens, nodes)| {
                        tokens.iter().filter(|t| t.name(name)).count()
                            + order_name_count(nodes, name)
                    })
                    .sum::<usize>()
        })
        .sum()
}

fn order_pure_read(tokens: &[ReadGateToken<'_>]) -> bool {
    let mut cursor = OrderTokens::new(tokens);
    match cursor.tokens.first() {
        Some(ReadGateToken::Name(_) | ReadGateToken::String(_)) => cursor.at += 1,
        _ => return false,
    }
    loop {
        if cursor.symbol('.') {
            if cursor.identifier().is_none() {
                return false;
            }
        } else if cursor.symbol('[') {
            if !matches!(
                cursor.tokens.get(cursor.at),
                Some(ReadGateToken::String(_) | ReadGateToken::Name(_))
            ) {
                return false;
            }
            cursor.at += 1;
            if !cursor.symbol(']') {
                return false;
            }
        } else {
            break;
        }
    }
    if cursor.done() {
        return true;
    }
    // An unused native ID-ordering chain is pure, but never an unknown call.
    common_order_pipeline(&mut cursor).is_some()
}

fn order_unrelated(
    nodes: &[OrderStatement<'_>],
    loop_variable: Option<&str>,
    literals: &mut OrderLiterals,
) -> bool {
    nodes.iter().all(|node| match node {
        OrderStatement::Text(text) => {
            literals.pending.push_str(text);
            true
        }
        OrderStatement::Output(tokens) => match tokens.as_slice() {
            [ReadGateToken::String(text)] => {
                literals.pending.push_str(text);
                true
            }
            [ReadGateToken::Name("bos_token" | "eos_token" | "unk_token")] => {
                literals.boundary();
                true
            }
            _ => loop_variable.is_some_and(|name| {
                literals.boundary();
                let mut tokens = OrderTokens::new(tokens);
                tokens.name(name) && {
                    while tokens.symbol('.') {
                        if tokens.identifier().is_none() {
                            return false;
                        }
                    }
                    tokens.done()
                }
            }),
        },
        OrderStatement::Block {
            head,
            body,
            branches,
        } => {
            let mut tokens = OrderTokens::new(head);
            if tokens.name("if") && tokens.name("add_generation_prompt") && tokens.done() {
                branches.is_empty() && order_unrelated(body, loop_variable, literals)
            } else {
                let mut tokens = OrderTokens::new(head);
                if !tokens.name("for") {
                    return false;
                }
                let Some(variable) = tokens.identifier() else {
                    return false;
                };
                variable != "messages"
                    && variable != "content"
                    && tokens.name("in")
                    && tokens.name("tools")
                    && tokens.done()
                    && branches.is_empty()
                    && order_unrelated(body, Some(variable), literals)
            }
        }
        _ => false,
    })
}

fn recognize_common_order(
    env: &Environment,
    name: &str,
    markers: &super::oai::ControlMarkers,
) -> Option<super::tool_result_order::CommonOrderPlan> {
    use super::tool_result_order::CommonOrderLayout;
    let template = env.get_template(name).ok()?;
    let nodes = order_statements(env, template.source())?;
    let mut binding = None;
    let mut macros = Vec::new();
    // Declarations are collected first; reassignment and namespace shadowing
    // are rejected before any ordering loop can be admitted.
    let mut declared = HashSet::new();
    for node in &nodes {
        match node {
            OrderStatement::Tag(tokens) if tokens.first().is_some_and(|t| t.name("set")) => {
                let mut cursor = OrderTokens::new(tokens);
                cursor.name("set");
                let variable = cursor.identifier()?;
                if variable == "messages" || !declared.insert(variable) || !cursor.symbol('=') {
                    return None;
                }
                let expression = cursor.at;
                if order_scope(&mut cursor, None) && cursor.done() {
                    if binding.replace(variable).is_some() {
                        return None;
                    }
                } else if order_name_count(&nodes, variable) != 1
                    || !order_pure_read(&tokens[expression..])
                {
                    return None;
                }
            }
            OrderStatement::Block {
                head,
                body,
                branches,
            } if head.first().is_some_and(|t| t.name("macro")) => {
                let mut cursor = OrderTokens::new(head);
                cursor.name("macro");
                let name = cursor.identifier()?;
                if name == "messages" || !declared.insert(name) {
                    return None;
                }
                // Unused macros cannot affect the execution path.
                if order_name_count(&nodes, name) == 1 {
                    continue;
                }
                if !cursor.symbol('(') {
                    return None;
                }
                let parameter = if cursor.symbol(')') {
                    None
                } else {
                    let parameter = cursor.identifier()?;
                    if !cursor.symbol(')') {
                        return None;
                    }
                    Some(parameter)
                };
                if !cursor.done() || !branches.is_empty() {
                    return None;
                }
                macros.push(OrderMacro {
                    name,
                    parameter,
                    body,
                });
            }
            _ => (),
        }
    }
    let mut plan = None;
    let mut literals = OrderLiterals::default();
    let mut prefix = false;
    let mut available_binding = None;
    let mut available_macro_count = 0;
    for node in &nodes {
        let available_macros = &macros[..available_macro_count];
        match node {
            OrderStatement::Tag(tokens) if tokens.first().is_some_and(|t| t.name("set")) => {
                if tokens
                    .get(1)
                    .is_some_and(|token| binding.is_some_and(|name| token.name(name)))
                {
                    available_binding = binding;
                }
            }
            OrderStatement::Block { head, .. } if head.first().is_some_and(|t| t.name("macro")) => {
                if macros
                    .get(available_macro_count)
                    .is_some_and(|mac| head.get(1).is_some_and(|token| token.name(mac.name)))
                {
                    available_macro_count += 1;
                }
            }
            OrderStatement::Block {
                head,
                body,
                branches,
            } if head.first().is_some_and(|t| t.name("for")) => {
                if let Some((mut recognized, variable)) =
                    common_order_header(head, available_binding)
                {
                    if plan.is_some()
                        || !branches.is_empty()
                        || available_macros.iter().any(|mac| mac.name == variable)
                        || !order_shape_body(
                            &recognized,
                            variable,
                            body,
                            available_binding,
                            available_macros,
                            &mut literals,
                        )
                    {
                        return None;
                    }
                    if prefix {
                        recognized.layout = CommonOrderLayout::NonToolsThenTools;
                    }
                    plan = Some(recognized);
                    continue;
                }
                let mut cursor = OrderTokens::new(head);
                cursor.name("for");
                let variable = cursor.identifier()?;
                if variable != "messages"
                    && binding != Some(variable)
                    && cursor.name("in")
                    && cursor.name("messages")
                    && cursor.name("if")
                    && cursor.property(variable, "role")
                    && cursor.symbol('!')
                    && cursor.symbol('=')
                    && cursor.string("tool")
                    && cursor.done()
                {
                    if prefix
                        || plan.is_some()
                        || !branches.is_empty()
                        || !order_emitter(body, variable, available_macros, true, &mut literals)
                    {
                        return None;
                    }
                    prefix = true;
                } else if !order_unrelated(std::slice::from_ref(node), None, &mut literals) {
                    return None;
                }
            }
            _ if order_unrelated(std::slice::from_ref(node), None, &mut literals) => (),
            _ => return None,
        }
    }
    plan.filter(|_| literals.exclusive(markers))
}

fn common_order_plan(
    env: &Environment,
    default_reorders: bool,
    tool_use_reorders: bool,
    markers: &super::oai::ControlMarkers,
    protect: bool,
) -> Option<super::tool_result_order::CommonOrderPlan> {
    if protect
        && [
            "tool",
            "role",
            "tool_call_id",
            "content",
            "type",
            "text",
            "image",
            "image_url",
        ]
        .iter()
        .any(|word| markers.is_spelled_in(word, false))
    {
        return None;
    }
    let mut found = None;
    for (name, reorders) in [
        ("default", default_reorders),
        ("tool_use", tool_use_reorders),
    ] {
        if env.get_template(name).is_err() {
            continue;
        }
        if reorders {
            return None;
        }
        let candidate = recognize_common_order(env, name, markers)?;
        if found.is_some_and(|previous| previous != candidate) {
            return None;
        }
        found = Some(candidate);
    }
    found
}

fn code_orders_tool_results_by_id(tokens: &[ReadGateToken<'_>]) -> bool {
    tokens.iter().enumerate().any(|(index, token)| {
        if !token.symbol('|') {
            return false;
        }
        let Some(filter) = tokens.get(index + 1) else {
            return false;
        };
        if !(filter.name("sort") || filter.name("groupby") || filter.name("map")) {
            return false;
        }
        let Some((key, _, end)) = literal_filter_attribute(tokens, index) else {
            return false;
        };
        if filter.name("sort") {
            return key.split(',').any(|key| key.trim() == "tool_call_id");
        }
        key == "tool_call_id"
            && (filter.name("groupby") || mapped_ids_are_sorted(tokens, index, end))
    })
}

fn mapped_ids_are_sorted(tokens: &[ReadGateToken<'_>], pipe: usize, mut cursor: usize) -> bool {
    let mut groups = None;
    loop {
        if tokens.get(cursor).is_some_and(|token| token.symbol(')')) {
            let groups = groups.get_or_insert_with(|| {
                let mut groups = Vec::new();
                for (index, token) in tokens[..pipe].iter().enumerate() {
                    match token {
                        ReadGateToken::Symbol('(' | '[' | '{') => groups.push(index),
                        ReadGateToken::Symbol(')' | ']' | '}') => {
                            groups.pop();
                        }
                        _ => {}
                    }
                }
                groups
            });
            let Some(open) = groups.pop() else {
                return false;
            };
            // Only unwrap grouping, not a function argument or a tuple.
            if open > 0
                && match &tokens[open - 1] {
                    ReadGateToken::Name(name) => {
                        !matches!(*name, "in" | "if" | "else" | "and" | "or" | "not")
                    }
                    ReadGateToken::Symbol(')' | ']') => true,
                    _ => false,
                }
            {
                return false;
            }
            let mut depth = 0usize;
            for token in &tokens[open + 1..cursor] {
                match token {
                    ReadGateToken::Symbol(',') if depth == 0 => return false,
                    ReadGateToken::Symbol('(' | '[' | '{') => depth += 1,
                    ReadGateToken::Symbol(')' | ']' | '}') => depth = depth.saturating_sub(1),
                    _ => {}
                }
            }
            cursor += 1;
        } else if tokens.get(cursor).is_some_and(|token| token.symbol('|'))
            && let Some(filter) = tokens.get(cursor + 1)
        {
            if filter.name("sort") {
                return true;
            }
            if !filter.name("list") {
                return false;
            }
            cursor += 2;
            if tokens.get(cursor).is_some_and(|token| token.symbol('(')) {
                if !tokens
                    .get(cursor + 1)
                    .is_some_and(|token| token.symbol(')'))
                {
                    return false;
                }
                cursor += 2;
            }
        } else {
            return false;
        }
    }
}

fn code_reads_tool_call_id(tokens: &[ReadGateToken<'_>]) -> bool {
    let mut sort_attributes = HashSet::new();
    for (index, token) in tokens.iter().enumerate() {
        if token.symbol('|')
            && tokens
                .get(index + 1)
                .is_some_and(|token| token.name("sort"))
            && let Some((_, range, _)) = literal_filter_attribute(tokens, index)
        {
            sort_attributes.extend(range);
        }
    }
    tokens.iter().enumerate().any(|(index, token)| match token {
        ReadGateToken::Name("tool_call_id") => index > 0 && tokens[index - 1].symbol('.'),
        // Broad constants cover filters, aliases and computed-key lookups.
        // `tool_call` also covers the common 'tool_call' ~ '_id' spelling.
        ReadGateToken::String(value) => {
            matches!(value.as_str(), "tool_call_id" | "tool_call")
                && !sort_attributes.contains(&index)
        }
        _ => false,
    })
}

fn included_template_names(tokens: &[ReadGateToken<'_>]) -> Option<Vec<String>> {
    let modifier = |cursor: usize| {
        tokens
            .get(cursor)
            .is_none_or(|token| token.name("ignore") || token.name("with") || token.name("without"))
    };
    if let Some((name, end)) = string_argument(tokens, 0) {
        return modifier(end).then(|| vec![name.to_owned()]);
    }
    if !tokens.first()?.symbol('[') {
        return None;
    }
    let mut names = Vec::new();
    let mut cursor = 1;
    loop {
        if tokens.get(cursor)?.symbol(']') {
            return modifier(cursor + 1).then_some(names);
        }
        let (name, end) = string_argument(tokens, cursor)?;
        names.push(name.to_owned());
        cursor = end;
        if tokens.get(cursor)?.symbol(',') {
            cursor += 1;
        } else if !tokens.get(cursor)?.symbol(']') {
            return None;
        }
    }
}

/// Detects whether a template renders a string `reasoning_content` but not the
/// segment array (`segments[i]` precedes `tool_calls[i]`) that interleaved
/// reasoning arrives as, so `render` should join the segments first.
///
/// MiniMax-M2 and Qwen3 read `reasoning_content` only when it `is string` and
/// otherwise render an empty think block; a template that prints the field
/// as-is would emit the array's repr. The control-char sentinels survive
/// neither, while a template that reads the segments emits at least one.
/// `arguments_string` matches the tool-call arguments shape `render` sends.
fn detect_reasoning_string_requirement(
    env: &Environment,
    template_name: &str,
    tools: &Option<serde_json::Value>,
    tok: &ProbeTokens,
    arguments_string: bool,
) -> bool {
    const FIRST: &str = "\u{1}dynamo_reasoning_probe_first\u{1}";
    const LAST: &str = "\u{1}dynamo_reasoning_probe_last\u{1}";
    let Ok(template) = env.get_template(template_name) else {
        return false;
    };
    let arguments = if arguments_string {
        json!("{}")
    } else {
        json!({})
    };
    let render = |reasoning: serde_json::Value| {
        let ctx = context! {
            messages => json!([
                {"role": "user", "content": "u"},
                {"role": "assistant", "content": "", "reasoning_content": reasoning, "tool_calls": [{
                    "id": "call_probe",
                    "type": "function",
                    "function": {"name": "probe", "arguments": arguments}
                }]},
                {"role": "tool", "tool_call_id": "call_probe", "content": "r"}
            ]),
            add_generation_prompt => true,
            tools => tools,
            bos_token => tok.bos,
            eos_token => tok.eos,
            unk_token => tok.unk,
        };
        template.render(&ctx).unwrap_or_default()
    };
    if !render(json!(FIRST)).contains(FIRST) {
        return false;
    }
    let array_out = render(json!([FIRST, LAST]));
    !(array_out.contains(FIRST) || array_out.contains(LAST))
}

/// Detects if a template requires content as arrays (multimodal) vs strings (text-only).
/// Returns true if the template only works with array format.
fn detect_content_array_usage(env: &Environment) -> bool {
    let out_array = render_default_probe(
        env,
        json!([{"role": "user", "content": [{"type": "text", "text": "template_test"}]}]),
    );
    let out_string =
        render_default_probe(env, json!([{"role": "user", "content": "template_test"}]));

    // If array works but string doesn't, template requires arrays
    out_array.contains("template_test") && !out_string.contains("template_test")
}

/// Detects text-part rendering without assuming a separator. Adding an unused
/// field must not change the output: printing an array or its parts (including
/// through `tojson`) would expose that field instead of just their text.
///
/// This is conservative: templates that reject extra fields or produce changing
/// output can miss detection and retain the existing string fallback.
fn detect_native_text_array_roles(
    env: &Environment,
    template_name: &str,
    tools: &Option<serde_json::Value>,
    tok: &ProbeTokens,
    arguments_string: bool,
) -> Vec<&'static str> {
    const FIRST: &str = "dynamo_text_array_probe_first";
    const LAST: &str = "dynamo_text_array_probe_last";
    let Ok(template) = env.get_template(template_name) else {
        return Vec::new();
    };
    let arguments = if arguments_string {
        json!("{}")
    } else {
        json!({})
    };
    let render = |role: &str, content: &serde_json::Value| {
        let mut message = json!({"role": role, "content": content});
        let user = json!({"role": "user", "content": "u"});
        let messages = match role {
            "user" => json!([message]),
            "assistant" => json!([user, message, user]),
            "tool" => {
                message["tool_call_id"] = json!("call_probe");
                let call = json!({"role": "assistant", "content": "", "tool_calls": [{
                    "id": "call_probe",
                    "type": "function",
                    "function": {"name": "probe", "arguments": arguments}
                }]});
                json!([user, call, message])
            }
            _ => json!([message, user]),
        };
        let ctx = context! {
            messages => messages,
            add_generation_prompt => false,
            tools => tools,
            bos_token => tok.bos,
            eos_token => tok.eos,
            unk_token => tok.unk,
        };
        template.render(ctx)
    };
    let parts = json!([{"type": "text", "text": FIRST}, {"type": "text", "text": LAST}]);
    let mut with_metadata = parts.clone();
    for part in with_metadata.as_array_mut().unwrap() {
        part["__dynamo_probe_metadata"] = json!("unused");
    }
    ["system", "developer", "user", "assistant", "tool"]
        .into_iter()
        .filter(|role| {
            let Ok(output) = render(role, &parts) else {
                return false;
            };
            let (Some(first), Some(last)) = (output.find(FIRST), output.find(LAST)) else {
                return false;
            };
            first < last && render(role, &with_metadata).is_ok_and(|other| other == output)
        })
        .collect()
}

/// Picks an image-placeholder template by sniffing the chat template source
/// for distinctive role/end markers.
///
/// Returned string is a format with `{n}` standing in for the 1-based image
/// index (numbered Phi-3 placeholders) or just a static placeholder (LLaVA).
/// Returns `None` when we don't know a flatten strategy for this template —
/// callers leave the mixed-content array untouched in that case.
///
/// The detection is intentionally narrow: only families whose chat templates
/// concatenate `message.content` with strings (and therefore can't render a
/// content array) need this. Qwen-VL / LLaVA-NeXT iterate `content` natively
/// and don't reach the flatten path at all.
fn detect_image_placeholder_template(env: &Environment) -> Option<&'static str> {
    let src = env
        .get_template("default")
        .ok()
        .map(|t| t.source().to_string())
        .unwrap_or_default();
    // Phi-3-vision template constructs `<|user|>` at runtime via
    // `'<|' + message['role'] + '|>'`, so the literal `<|user|>` never
    // appears in the source. The literals that ARE in the source are
    // `<|end|>` (end-of-turn) and `<|assistant|>` (generation prompt).
    if src.contains("<|end|>") && src.contains("<|assistant|>") {
        return Some("<|image_{n}|>");
    }
    // LLaVA-1.5: USER:/ASSISTANT: convention with `+ message['content']`.
    if src.contains("USER:") && src.contains("ASSISTANT:") {
        return Some("<image>");
    }
    // Pure pass-through templates (e.g. NVIDIA-Nemotron-Parse's
    // `{% for message in messages %}{{ message['content'] }}{% endfor %}`)
    // emit `message.content` verbatim with no role markers or special tokens.
    // These are typically encoder-decoder document models where the image is
    // consumed by the vision encoder out-of-band and contributes NO token to
    // the decoder prompt (the prompt is just the control tokens, e.g.
    // `</s><s><predict_bbox>...`). A mixed text+image content array would
    // otherwise be JSON-serialized into the prompt by `{{ message.content }}`,
    // producing garbage. The empty placeholder makes the flatten path drop the
    // image part from the text while preserving the text parts — exactly what
    // these models expect.
    if detect_passthrough_template(env) {
        return Some("");
    }
    None
}

/// Detects a pure pass-through chat template: one that emits `message.content`
/// verbatim with no role markers, BOS/EOS, or other decoration, AND does not
/// render content arrays natively. Callers use this to pick an empty image
/// placeholder (drop images from the rendered text; the vision encoder consumes
/// them out-of-band — see Nemotron-Parse).
///
/// Two probes against the `default` template (`add_generation_prompt=false`,
/// mirroring `detect_content_array_usage`), both with a control-char sentinel
/// that cannot collide with literal template text:
///  1. string content must round-trip verbatim (the pass-through property), and
///  2. a mixed text+image array must NOT be rendered natively. A pure
///     pass-through stringifies `{{ content }}` on the array (retaining the
///     serialized dict structure); a template with a native array branch emits
///     the text value plus its own image marker. The latter handles images
///     itself, so it must keep the array (return `false` here) rather than get
///     the empty placeholder that would drop the image before its branch runs.
fn detect_passthrough_template(env: &Environment) -> bool {
    const PROBE: &str = "\u{1}dynamo_passthrough_probe\u{1}";
    // (1) String content must pass through verbatim. `.trim()` tolerates a
    // trailing newline some pass-through templates emit.
    let out_string = render_default_probe(env, json!([{"role": "user", "content": PROBE}]));
    if out_string.trim() != PROBE {
        return false;
    }
    // (2) A mixed text+image array must not be rendered natively: a pure
    // pass-through stringifies it (output keeps the `[ ... "type" ...` structure),
    // whereas a native array branch emits the text value + its own image marker.
    let out_mixed = render_default_probe(
        env,
        json!([{"role": "user", "content": [{"type": "text", "text": PROBE}, {"type": "image"}]}]),
    );
    out_mixed.contains('[') && out_mixed.contains("type")
}

/// Normalize HF extensions and Python dict method calls for minijinja.
///
/// JSON schemas commonly use an `items` key for array item definitions. In
/// minijinja, `foo.items()` can resolve `items` as a map entry before the
/// pycompat method callback sees it, causing "object is not callable" for
/// templates that iterate OpenAI tool schemas. The `items` filter gives the same
/// map iteration behavior without colliding with schema keys.
/// Only executable tags are normalized; comments, raw blocks, and quoted strings
/// can contain tag-shaped text that must remain literal.
fn normalize_jinja_syntax(template: &str) -> (String, Option<EffortTemplate>) {
    let profile = EffortTemplate::detect(template);
    let mut adapted_effort = None;
    let mut out = String::with_capacity(template.len());
    let mut i = 0;

    while i < template.len() {
        if let Some(effort) = profile
            && template[i..].starts_with('{')
            && let Some((len, tag)) = effort.guarded_tag(&template[i..])
        {
            adapted_effort = Some(effort);
            out.push_str(&tag);
            i += len;
            continue;
        }
        if template[i..].starts_with("{#") {
            let Some(end) = find_tag_end(template, i + 2, "#}") else {
                out.push_str(&template[i..]);
                break;
            };
            out.push_str(&template[i..end]);
            i = end;
        } else if template[i..].starts_with("{{") {
            let Some(end) = find_tag_end(template, i + 2, "}}") else {
                out.push_str(&template[i..]);
                break;
            };
            out.push_str("{{");
            out.push_str(&normalize_jinja_code_segment(&template[i + 2..end - 2]));
            out.push_str("}}");
            i = end;
        } else if template[i..].starts_with("{%") {
            let Some(end) = find_tag_end(template, i + 2, "%}") else {
                out.push_str(&template[i..]);
                break;
            };
            let inner = &template[i + 2..end - 2];
            if is_jinja_block_name(inner, "raw") {
                if let Some(raw_end) = find_raw_block_end(template, end) {
                    out.push_str(&template[i..raw_end]);
                    i = raw_end;
                } else {
                    out.push_str(&template[i..]);
                    break;
                }
            } else {
                out.push_str("{%");
                out.push_str(&normalize_jinja_block(inner));
                out.push_str("%}");
                i = end;
            }
        } else {
            let ch = template[i..].chars().next().expect("valid char boundary");
            out.push(ch);
            i += ch.len_utf8();
        }
    }

    (out, adapted_effort)
}

fn normalize_jinja_block(inner: &str) -> String {
    let code = inner.strip_prefix(['-', '+']).unwrap_or(inner);
    let code = code.strip_suffix(['-', '+']).unwrap_or(code).trim();
    let replacement = match code {
        // HF's AssistantTracker uses a CallBlock: render the body with local
        // variable scope, then optionally record its character offsets. Serving
        // needs the text only. A `with` block preserves that scope and, unlike
        // deleting the tags, also preserves +/- and implicit block whitespace.
        "generation" => "with",
        "endgeneration" => "endwith",
        _ => return normalize_jinja_code_segment(inner),
    };
    inner.replacen(code, replacement, 1)
}

fn find_tag_end(template: &str, start: usize, close: &str) -> Option<usize> {
    if close == "#}" {
        return template[start..]
            .find(close)
            .map(|relative| start + relative + close.len());
    }

    let mut quote = None;
    let mut escaped = false;
    let mut braces: usize = 0;
    for (offset, ch) in template[start..].char_indices() {
        if let Some(delimiter) = quote {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == delimiter {
                quote = None;
            }
        } else if braces == 0 && template[start + offset..].starts_with(close) {
            return Some(start + offset + close.len());
        } else if ch == '\'' || ch == '"' {
            quote = Some(ch);
        } else if ch == '{' {
            braces += 1;
        } else if ch == '}' {
            braces = braces.saturating_sub(1);
        }
    }
    None
}

fn find_raw_block_end(template: &str, start: usize) -> Option<usize> {
    let mut i = start;
    while let Some(relative_open) = template[i..].find("{%") {
        let open = i + relative_open;
        // Raw text can contain unmatched quotes or nested tag-shaped text.
        // Only an actual endraw tag has syntax here.
        let rest = &template[open + 2..];
        let rest = rest.strip_prefix(['-', '+']).unwrap_or(rest).trim_start();
        if let Some(rest) = rest.strip_prefix("endraw") {
            let rest = rest.trim_start();
            let rest = rest.strip_prefix(['-', '+']).unwrap_or(rest);
            if rest.starts_with("%}") {
                return Some(template.len() - rest.len() + 2);
            }
        }
        i = open + 2;
    }
    None
}

fn is_jinja_block_name(inner: &str, name: &str) -> bool {
    let code = inner.strip_prefix(['-', '+']).unwrap_or(inner);
    code.strip_suffix(['-', '+']).unwrap_or(code).trim() == name
}

fn normalize_jinja_code_segment(segment: &str) -> String {
    let mut out = String::with_capacity(segment.len());
    let mut i = 0;
    let mut quote: Option<char> = None;
    let mut escaped = false;

    while i < segment.len() {
        let ch = segment[i..].chars().next().expect("valid char boundary");

        if let Some(q) = quote {
            out.push(ch);
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == q {
                quote = None;
            }
            i += ch.len_utf8();
        } else if ch == '\'' || ch == '"' {
            quote = Some(ch);
            out.push(ch);
            i += ch.len_utf8();
        } else if segment[i..].starts_with(".items()") {
            out.push_str("|items");
            i += ".items()".len();
        } else {
            out.push(ch);
            i += ch.len_utf8();
        }
    }

    out
}

/// Detects the Gemma4 tool template shape that replays assistant thinking from
/// the upstream/vLLM-style `message.reasoning` field.
fn is_gemma4_reasoning_field_template_source(source: &str) -> bool {
    source.contains("<|channel>thought")
        && source.contains("<|tool_call>call:")
        && (source.contains("message.get('reasoning')")
            || source.contains("message.get(\"reasoning\")"))
        && !source.contains("reasoning_content")
}

/// The stock template has a single `message.reasoning` block before the
/// tool-call loop. Dynamo can carry reasoning as N+1 segments around N tool
/// calls, so the renderer patches that known template shape at load time:
/// segment i is emitted immediately before tool_call i, and the optional
/// trailing segment is emitted after the final tool call.
fn adapt_gemma4_reasoning_template_source(source: &str) -> String {
    const OLD_REASONING_BLOCK: &str = "{%- if message.get('reasoning') and loop.index0 > ns_turn.last_user_idx and message.get('tool_calls') -%}
        {{- '<|channel>thought\\n' + message['reasoning'] + '\\n<channel|>'}}
    {%- endif -%}";
    const NEW_REASONING_BLOCK: &str = "{%- set dyn_gemma4_reasoning_value = message.get('reasoning') or message.get('reasoning_content') -%}
    {%- set dyn_gemma4_reasoning_segments = [] -%}
    {%- if dyn_gemma4_reasoning_value is string -%}
        {%- set dyn_gemma4_reasoning_segments = [dyn_gemma4_reasoning_value] -%}
    {%- elif dyn_gemma4_reasoning_value is sequence -%}
        {%- set dyn_gemma4_reasoning_segments = dyn_gemma4_reasoning_value -%}
    {%- endif -%}
    {%- if dyn_gemma4_reasoning_value and not message.get('tool_calls') -%}
        {%- for dyn_gemma4_reasoning_segment in dyn_gemma4_reasoning_segments -%}
            {%- if dyn_gemma4_reasoning_segment -%}
                {{- '<|channel>thought\\n' + dyn_gemma4_reasoning_segment + '\\n<channel|>'}}
            {%- endif -%}
        {%- endfor -%}
    {%- endif -%}";
    const OLD_TOOL_LOOP_START: &str = "{%- for tool_call in message['tool_calls'] -%}
                    {%- set function = tool_call['function'] -%}";
    const NEW_TOOL_LOOP_START: &str = "{%- for tool_call in message['tool_calls'] -%}
                    {%- set dyn_gemma4_reasoning_segment = dyn_gemma4_reasoning_segments[loop.index0] | default('') -%}
                    {%- if dyn_gemma4_reasoning_segment -%}
                        {{- '<|channel>thought\\n' + dyn_gemma4_reasoning_segment + '\\n<channel|>'}}
                    {%- endif -%}
                    {%- set function = tool_call['function'] -%}";
    const OLD_TOOL_LOOP_END: &str = "{{- '}<tool_call|>' -}}
                {%- endfor -%}";
    const NEW_TOOL_LOOP_END: &str = "{{- '}<tool_call|>' -}}
                {%- endfor -%}
                {%- set dyn_gemma4_trailing_reasoning = dyn_gemma4_reasoning_segments[message['tool_calls'] | length] | default('') -%}
                {%- if dyn_gemma4_trailing_reasoning -%}
                    {{- '<|channel>thought\\n' + dyn_gemma4_trailing_reasoning + '\\n<channel|>'}}
                {%- endif -%}";

    if !source.contains(OLD_REASONING_BLOCK)
        || !source.contains(OLD_TOOL_LOOP_START)
        || !source.contains(OLD_TOOL_LOOP_END)
    {
        return source.to_string();
    }

    source
        .replace(OLD_REASONING_BLOCK, NEW_REASONING_BLOCK)
        .replace(OLD_TOOL_LOOP_START, NEW_TOOL_LOOP_START)
        .replace(OLD_TOOL_LOOP_END, NEW_TOOL_LOOP_END)
}

fn normalize_chat_template(source: &str) -> (String, Option<EffortTemplate>) {
    let (source, effort) = normalize_jinja_syntax(source);

    let source = if is_gemma4_reasoning_field_template_source(&source) {
        adapt_gemma4_reasoning_template_source(&source)
    } else if is_minimax_m2_template_source(&source) {
        adapt_minimax_m2_thinking_template_source(&source)
    } else {
        source
    };
    (source, effort)
}

#[cfg(test)]
pub(super) fn normalize_chat_template_source(source: &str) -> String {
    normalize_chat_template(source).0
}

/// Find a capability marker in executable Jinja, excluding prose, comments,
/// quoted strings and raw blocks. MiniJinja's undeclared-variable analysis
/// treats `set x = x | default(...)` as already assigned and misses this
/// template's self-defaulting `deferred_render_mode` declaration.
pub(super) fn template_references_variable(source: &str, variable: &str) -> bool {
    let mut offset = 0;
    while offset < source.len() {
        let rest = &source[offset..];
        if rest.starts_with("{#") {
            let Some(end) = rest.find("#}") else {
                return false;
            };
            offset += end + 2;
        } else if rest.starts_with("{{") || rest.starts_with("{%") {
            let block = rest.starts_with("{%");
            let Some(end) = find_tag_end(source, offset + 2, if block { "%}" } else { "}}" })
            else {
                return false;
            };
            let code = &source[offset + 2..end - 2];
            if block && is_jinja_block_name(code, "raw") {
                let Some(raw_end) = find_raw_block_end(source, end) else {
                    return false;
                };
                offset = raw_end;
                continue;
            }
            let mut chars = code.chars().peekable();
            while let Some(ch) = chars.next() {
                if ch == '\'' || ch == '"' {
                    while let Some(next) = chars.next() {
                        if next == '\\' {
                            chars.next();
                        } else if next == ch {
                            break;
                        }
                    }
                } else if ch.is_ascii_alphabetic() || ch == '_' {
                    let mut identifier = String::from(ch);
                    while chars
                        .peek()
                        .is_some_and(|next| next.is_ascii_alphanumeric() || *next == '_')
                    {
                        identifier.push(chars.next().unwrap());
                    }
                    if identifier == variable {
                        return true;
                    }
                }
            }
            offset = end;
        } else {
            offset += rest.chars().next().unwrap().len_utf8();
        }
    }
    false
}

impl JinjaEnvironment {
    fn env(self) -> Environment<'static> {
        self.env
    }
}

impl Default for JinjaEnvironment {
    fn default() -> Self {
        let mut env = Environment::new();

        env.set_lstrip_blocks(true);
        env.set_trim_blocks(true);

        JinjaEnvironment { env }
    }
}

impl HfTokenizerConfigJsonFormatter {
    #[cfg(test)]
    pub fn new(config: ChatTemplate, mixins: ContextMixins) -> anyhow::Result<Self> {
        Self::with_options(config, mixins, true)
    }

    pub fn with_options(
        config: ChatTemplate,
        mixins: ContextMixins,
        exclude_tools_when_tool_choice_none: bool,
    ) -> anyhow::Result<Self> {
        let mut env = JinjaEnvironment::default().env();

        let chat_template = config.chat_template.as_ref().ok_or(anyhow::anyhow!(
            "chat_template field is required in the tokenizer_config.json file"
        ))?;

        // Safely handle chat templates that check the length of arguments like `tools` even
        // when `tools=None` when rendered through minijinja. For example:
        // https://github.com/vllm-project/vllm/blob/d95d0f4b985f28ea381e301490f9d479b34d8980/examples/tool_chat_template_hermes.jinja#L36
        env.add_filter("length", |value: Value| -> usize {
            use minijinja::value::ValueKind;
            match value.kind() {
                ValueKind::Undefined | ValueKind::None => 0,
                _ => value.len().unwrap_or(0),
            }
        });

        // add pycompat
        // todo: should we use this: minijinja_contrib::add_to_environment(&mut env);
        env.set_unknown_method_callback(python_methods);
        env.add_filter("trim", python_trim);

        env.add_filter("tojson", tojson);
        env.add_filter("string", python_string);
        env.add_filter("format", python_format);
        env.set_formatter(python_formatter);

        // Templates that round-trip tool call `arguments` (a JSON string) back into an
        // object need this; minijinja has no builtin. Both spellings are in the wild.
        env.add_filter("fromjson", fromjson);
        env.add_filter("from_json", fromjson);

        env.add_function("raise_exception", raise_exception);
        env.add_function("strftime_now", strftime_now);

        let mut supports_add_generation_prompt = None;
        let mut default_effort_template = None;
        let mut tool_use_effort_template = None;

        match &chat_template.0 {
            Either::Left(x) => {
                if x.contains("add_generation_prompt") {
                    tracing::debug!(
                        "Chat template contains `add_generation_prompt` key. This model supports add_generation_prompt."
                    );
                    supports_add_generation_prompt = Some(true);
                }
                // Remove known non-standard tags before validation (they don't affect output)
                let (template_cleaned, effort) = normalize_chat_template(x);
                default_effort_template = effort;
                tool_use_effort_template = effort;
                env.add_template_owned("default", template_cleaned.clone())?;
                env.add_template_owned("tool_use", template_cleaned)?;
            }
            Either::Right(map) => {
                for t in map {
                    // Hugging Face saves named templates as
                    // `{"name": "default", "template": "..."}`; a
                    // `{"default": "..."}` entry also names its template.
                    let named: Vec<(&String, &String)> = match (t.get("name"), t.get("template")) {
                        (Some(name), Some(template)) if t.len() == 2 => vec![(name, template)],
                        _ => t.iter().collect(),
                    };
                    for (k, v) in named {
                        if v.contains("add_generation_prompt") {
                            match supports_add_generation_prompt {
                                Some(true) | None => {
                                    tracing::debug!(
                                        "Chat template contains `add_generation_prompt` key. This model supports add_generation_prompt."
                                    );
                                    supports_add_generation_prompt = Some(true);
                                }
                                Some(false) => {
                                    tracing::warn!(
                                        "Not all templates contain `add_generation_prompt` key. This model does not support add_generation_prompt."
                                    );
                                }
                            }
                        } else {
                            supports_add_generation_prompt = Some(false);
                        }
                        // Remove known non-standard tags before validation (they don't affect output)
                        let (template_cleaned, effort) = normalize_chat_template(v);
                        match k.as_str() {
                            "default" => default_effort_template = effort,
                            "tool_use" => tool_use_effort_template = effort,
                            _ => (),
                        }
                        env.add_template_owned(k.to_string(), template_cleaned)?;
                    }
                }
                if env.templates().count() == 0 {
                    anyhow::bail!(
                        "Chat template does not contain a `tool_use` or `default` key. Please ensure it contains at least a `default` key, although `tool_use` should be specified for using tools."
                    );
                }
            }
        }

        let default_template_may_reorder_tool_results =
            template_may_reorder_tool_results(&env, "default");
        let tool_use_template_may_reorder_tool_results =
            template_may_reorder_tool_results(&env, "tool_use");

        // Detect at model load time whether this template requires content arrays
        let requires_content_arrays = detect_content_array_usage(&env);

        // Pick a per-family placeholder for the mixed-content → string flatten
        // path. `None` is the safe default — the existing behavior in
        // `may_be_fix_msg_content` leaves mixed arrays untouched.
        let image_placeholder_template = if requires_content_arrays {
            None
        } else {
            detect_image_placeholder_template(&env)
        };

        // Detect if a given template natively handles reasoning_content (e.g.
        // Nemotron, Qwen3, or a Gemma4 tool template adapted by
        // `normalize_chat_template`). If so, we must NOT inject <think>
        // blocks for that template — it renders reasoning itself. Per-template
        // (default vs tool_use) because HF configs can register different sources
        // for each: Gemma4 adapts only its `tool_use` template to read
        // `reasoning_content`, so a global `any()` flag would wrongly suppress
        // injection on the untouched `default` path and silently drop reasoning.
        let template_handles_reasoning = |name: &str| -> bool {
            env.templates()
                .find(|(n, _)| *n == name)
                .map(|(_, tmpl)| tmpl.source().contains("reasoning_content"))
                .unwrap_or(false)
        };
        let default_template_handles_reasoning = template_handles_reasoning("default");
        let tool_use_template_handles_reasoning = template_handles_reasoning("tool_use");

        let probe_tokens = ProbeTokens {
            bos: config.bos_tok(),
            eos: config.eos_tok(),
            unk: config.unk_tok(),
        };
        let default_probe_tools = Option::<serde_json::Value>::None;
        let tool_use_probe_tools = Some(json!([{
            "type": "function",
            "function": {
                "name": "probe",
                "description": "",
                "parameters": {"type": "object", "properties": {}}
            }
        }]));
        let default_template_handles_tool_calls_arguments_string =
            detect_tool_calls_arguments_string(
                &env,
                "default",
                &default_probe_tools,
                &probe_tokens,
            );
        let tool_use_template_handles_tool_calls_arguments_string =
            detect_tool_calls_arguments_string(
                &env,
                "tool_use",
                &tool_use_probe_tools,
                &probe_tokens,
            );
        let default_native_text_array_roles = detect_native_text_array_roles(
            &env,
            "default",
            &default_probe_tools,
            &probe_tokens,
            default_template_handles_tool_calls_arguments_string,
        );
        let tool_use_native_text_array_roles = detect_native_text_array_roles(
            &env,
            "tool_use",
            &tool_use_probe_tools,
            &probe_tokens,
            tool_use_template_handles_tool_calls_arguments_string,
        );
        let mut default_system_normalization =
            detect_system_normalization(&env, "default", &default_probe_tools, &probe_tokens);
        let mut tool_use_system_normalization =
            detect_system_normalization(&env, "tool_use", &tool_use_probe_tools, &probe_tokens);
        default_system_normalization.fallback_developer = detect_developer_fallback(
            &env,
            "default",
            &default_probe_tools,
            &probe_tokens,
            requires_content_arrays,
            &default_native_text_array_roles,
            false,
        );
        default_system_normalization.fallback_developer_in_history = detect_developer_fallback(
            &env,
            "default",
            &default_probe_tools,
            &probe_tokens,
            requires_content_arrays,
            &default_native_text_array_roles,
            true,
        );
        tool_use_system_normalization.fallback_developer = detect_developer_fallback(
            &env,
            "tool_use",
            &tool_use_probe_tools,
            &probe_tokens,
            requires_content_arrays,
            &tool_use_native_text_array_roles,
            false,
        );
        tool_use_system_normalization.fallback_developer_in_history = detect_developer_fallback(
            &env,
            "tool_use",
            &tool_use_probe_tools,
            &probe_tokens,
            requires_content_arrays,
            &tool_use_native_text_array_roles,
            true,
        );
        default_system_normalization.keep_rewritten_developers_as_system();
        tool_use_system_normalization.keep_rewritten_developers_as_system();
        let default_template_requires_reasoning_string = default_template_handles_reasoning
            && detect_reasoning_string_requirement(
                &env,
                "default",
                &default_probe_tools,
                &probe_tokens,
                default_template_handles_tool_calls_arguments_string,
            );
        let tool_use_template_requires_reasoning_string = tool_use_template_handles_reasoning
            && detect_reasoning_string_requirement(
                &env,
                "tool_use",
                &tool_use_probe_tools,
                &probe_tokens,
                tool_use_template_handles_tool_calls_arguments_string,
            );

        // Detect each variant once so rendering can safely fall back to flat tools.
        let handles_native_tools = |name| {
            env.get_template(name).ok().is_some_and(|template| {
                template_references_variable(template.source(), "deferred_render_mode")
            })
        };
        let default_template_handles_native_tools = handles_native_tools("default");
        let tool_use_template_handles_native_tools = handles_native_tools("tool_use");
        let default_preserves_think_literals_with_reasoning = default_template_handles_reasoning
            && preserves_think_literals_with_reasoning(
                &env,
                "default",
                &default_probe_tools,
                &probe_tokens,
            );
        let tool_use_preserves_think_literals_with_reasoning = tool_use_template_handles_reasoning
            && preserves_think_literals_with_reasoning(
                &env,
                "tool_use",
                &tool_use_probe_tools,
                &probe_tokens,
            );
        let control_markers = super::oai::ControlMarkers::from_config(&config);
        let common_order_plan = common_order_plan(
            &env,
            default_template_may_reorder_tool_results,
            tool_use_template_may_reorder_tool_results,
            &control_markers,
            control_markers.is_harmony || config.request_control_tokens_as_text.unwrap_or(true),
        );
        let explicit_reasoning_control_markers = (default_preserves_think_literals_with_reasoning
            || tool_use_preserves_think_literals_with_reasoning)
            .then(|| control_markers.with_literal_think_markers());

        Ok(HfTokenizerConfigJsonFormatter {
            default_effort_template,
            tool_use_effort_template,
            env,
            config,
            control_markers,
            explicit_reasoning_control_markers,
            mixins: Arc::new(mixins),
            supports_add_generation_prompt: supports_add_generation_prompt.unwrap_or(false),
            content_format: ChatTemplateContentFormat::Auto,
            requires_content_arrays,
            default_native_text_array_roles,
            tool_use_native_text_array_roles,
            exclude_tools_when_tool_choice_none,
            default_template_handles_native_tools,
            tool_use_template_handles_native_tools,
            default_template_may_reorder_tool_results,
            tool_use_template_may_reorder_tool_results,
            common_order_plan,
            default_template_handles_reasoning,
            tool_use_template_handles_reasoning,
            default_template_requires_reasoning_string,
            tool_use_template_requires_reasoning_string,
            default_preserves_think_literals_with_reasoning,
            tool_use_preserves_think_literals_with_reasoning,
            image_placeholder_template,
            default_template_handles_tool_calls_arguments_string,
            tool_use_template_handles_tool_calls_arguments_string,
            default_system_normalization,
            tool_use_system_normalization,
        })
    }
}

// impl JinjaEnvironment {
//     /// Renders the template with the provided messages.
//     /// This function reuses the pre-compiled template for efficiency.
//     pub fn render(&self, template_id: &str, ctx: &dyn erased_serde::Serialize) -> Result<String> {
//         let tmpl = self.env.get_template(template_id)?;
//         Ok(tmpl.render(ctx)?)
//     }

//     // fn apply_tool_template()
// }

#[cfg(test)]
mod tests {
    use super::*;

    fn recognized_order(
        env: &Environment,
    ) -> Option<super::super::tool_result_order::CommonOrderPlan> {
        let markers = super::super::oai::ControlMarkers::from_config(&ChatTemplate::default());
        recognize_common_order(env, "default", &markers)
    }

    const ORDER_EMITTER: &str = r#"{% macro emit(m) %}{% if m.content is string %}{{ m.content }}{% else %}{% for p in m.content %}{% if p.type == 'text' %}{{ p.text }}{% elif p.type in ['image', 'image_url'] %}{{ '<|image|>' }}{% endif %}{% endfor %}{% endif %}{% endmacro %}{% set results = messages | selectattr('role', 'equalto', 'tool') | list %}"#;
    const ORDER_SORT: &str =
        "{% for m in results | sort(attribute='tool_call_id') %}{{ emit(m) }}{% endfor %}";

    #[test]
    fn common_order_recognizes_only_closed_shapes_and_layouts() {
        use super::super::tool_result_order::{CommonOrderLayout, CommonOrderShape};
        for (shape, header, body, reverse) in [
            (
                CommonOrderShape::Sort,
                "sort(attribute='tool_call_id')",
                "{{ emit(m) }}",
                false,
            ),
            (
                CommonOrderShape::Sort,
                "sort(attribute='tool_call_id') | reverse",
                "{{ emit(m) }}",
                true,
            ),
            (
                CommonOrderShape::GroupBy,
                "groupby('tool_call_id')",
                "{% for child in m.list %}{{ emit(child) }}{% endfor %}",
                false,
            ),
            (
                CommonOrderShape::MapSortLookup,
                "map(attribute='tool_call_id') | sort",
                "{% for child in results if child.tool_call_id == m %}{{ emit(child) }}{% endfor %}",
                false,
            ),
        ] {
            for (layout, prefix) in [
                (CommonOrderLayout::ToolsOnly, ""),
                (
                    CommonOrderLayout::NonToolsThenTools,
                    "{% for msg in messages if msg.role != 'tool' %}<|{{ msg.role }}|>{{ emit(msg) if msg.content else '' }}{% endfor %}",
                ),
            ] {
                let source = format!(
                    "{ORDER_EMITTER}{prefix}{{% for m in results | {header} %}}{body}{{% endfor %}}"
                );
                let env = env_with_default(&source);
                let plan = recognized_order(&env).unwrap_or_else(|| panic!("{source}"));
                assert_eq!(plan.shape, shape);
                assert_eq!(plan.layout, layout);
                assert_eq!(plan.reverse_sequence, reverse);
                assert!(!template_may_reorder_tool_results(&env, "default"));
            }
        }
    }

    #[test]
    fn common_order_rejects_unclosed_output_and_shadowing() {
        let valid = format!("{ORDER_EMITTER}{ORDER_SORT}");
        let cases = [
            valid.replace("{{ emit(m) }}", "{{ emit(m) }}{{ emit(m) }}"),
            valid.replace("{{ m.content }}", "{{ m.content }}{{ m.content }}"),
            valid.replace("{{ '<|image|>' }}", "{{ '<|image|>' }}{{ '<|image|>' }}"),
            valid.replace(
                "{{ emit(m) }}",
                "{% set x %}{{ emit(m) }}{% endset %}{{ x }}{{ x }}",
            ),
            valid.replace(
                ORDER_SORT,
                &format!("{{% if enabled %}}{ORDER_SORT}{{% endif %}}"),
            ),
            valid.replace(
                ORDER_SORT,
                &format!("{{% for x in other %}}{ORDER_SORT}{{% endfor %}}"),
            ),
            valid.replace("{{ emit(m) }}", "{{ other(m) }}"),
            valid.replace("{{ emit(m) }}", "{{ emit(m) | trim }}"),
            valid.replace(ORDER_SORT, "{% for emit in results | groupby('tool_call_id') %}{% for child in emit.list %}{{ emit(child) }}{% endfor %}{% endfor %}"),
            valid.replace(ORDER_SORT, "{% for emit in results | map(attribute='tool_call_id') | sort %}{% for child in results if child.tool_call_id == emit %}{{ emit(child) }}{% endfor %}{% endfor %}"),
            valid.replace("for m in results |", "for m in results[:] |"),
            valid.replace("{% macro emit(m) %}", "{% macro messages(m) %}"),
            format!("{{% set messages = tools %}}{valid}"),
            format!("{valid}{{% set results = tools %}}"),
            format!("{{% include 'part' %}}{valid}"),
            format!("{valid}{{{{ emit(messages[0]) }}}}"),
            format!("{valid}{{{{ '<|image|>' }}}}"),
            valid.replace("{{ emit(m) }}", "{{ '<|im' }}{{ 'age|>' }}{{ emit(m) }}"),
            format!("{valid}{{{{ '<|i' }}}}{{{{ bos_token }}}}{{{{ 'ma' }}}}{{{{ bos_token }}}}{{{{ 'ge|>' }}}}"),
            valid.replace("{{ emit(m) }}", "age|>{{ emit(m) }}<|im"),
            valid.replace(
                "{{ m.content }}",
                "{{ '<|im' }}{{ m.content }}{{ 'age|>' }}",
            ),
        ];
        for source in cases {
            assert!(
                recognized_order(&env_with_default(&source)).is_none(),
                "{source}"
            );
        }
    }

    #[test]
    fn common_order_accepts_pure_unused_code_and_literal_sort_options() {
        let source = format!(
            "{ORDER_EMITTER}{{% macro ignored() %}}{{{{ unknown(messages) }}}}{{% endmacro %}}{{% set unused = results[0].tool_call_id %}}{{{{ bos_token }}}}{ORDER_SORT}{{% if add_generation_prompt %}}<|assistant|>{{% endif %}}"
        );
        assert!(recognized_order(&env_with_default(&source)).is_some());
        let source = source.replace(
            "sort(attribute='tool_call_id')",
            "sort(case_sensitive=True, attribute='tool_call_id', reverse=false,)",
        );
        let plan = recognized_order(&env_with_default(&source)).unwrap();
        assert_eq!(plan.case_sensitive, Some(true));
        assert_eq!(plan.sort_reverse, Some(false));
        for options in [
            "reverse=enabled",
            "attribute=key",
            "default='a'",
            "attribute='tool_call_id', reverse=true, reverse=false",
        ] {
            let source = format!(
                "{ORDER_EMITTER}{{% for m in results | sort({options}) %}}{{{{ emit(m) }}}}{{% endfor %}}"
            );
            assert!(
                recognized_order(&env_with_default(&source)).is_none(),
                "{source}"
            );
        }
    }

    #[test]
    fn common_order_has_no_plan_for_bundled_templates() {
        let fixtures =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/chat_templates");
        for file in std::fs::read_dir(fixtures).unwrap() {
            let file = file.unwrap();
            if file.path().extension().is_some_and(|ext| ext == "jinja") {
                let source = std::fs::read_to_string(file.path()).unwrap();
                let config = serde_json::from_value(json!({"chat_template": source})).unwrap();
                let formatter =
                    HfTokenizerConfigJsonFormatter::new(config, ContextMixins::new(&[]))
                        .unwrap_or_else(|error| panic!("{}: {error}", file.path().display()));
                assert!(
                    formatter.common_order_plan.is_none(),
                    "{}",
                    file.path().display()
                );
            }
        }
    }

    #[test]
    fn tool_result_read_gate_covers_executable_ids_except_id_orderings() {
        for expression in [
            "m.tool_call_id",
            "m['tool_call_id']",
            "m[(('tool_call_id'))]",
            "m.get('tool_call_id', '')",
            "((m.get))('tool_call_id')",
            "m.get(('tool_' 'call_id'))",
            "results | selectattr('tool_call_id', 'defined')",
            "results | rejectattr(attribute='tool_call_id')",
            "results | map(attribute=('tool_call_id'))",
            "results | map('tool_call_id')",
            "'tool_call_id'",
            "'tool_call'",
            "['tool_call_id']",
            "m | attr('tool_call_id')",
            "m['tool_call' ~ '_id']",
            "results | unique(attribute='tool_call_id')",
            "results | selectattr('role', 'equalto', 'tool_call_id')",
            "m.get(key='tool_call_id')",
            "results | sort(attribute=m.get('tool_call_id'))",
            "results | sort(attribute=('content' if m.tool_call_id else 'role'))",
            "results | sort(attribute='content', reverse=(m | attr('tool_call_id')))",
            r#"m["tool\u005fcall_id"]"#,
        ] {
            let env = env_with_default(&format!("{{{{ {expression} }}}}"));
            assert!(
                template_may_reorder_tool_results(&env, "default"),
                "{expression}"
            );
        }
        for expression in [
            "m.content",
            "'m.tool_call_id'",
            "results | sort(attribute='tool_call_id')",
            "results | sort(attribute=(('tool_call_id')), reverse=true)",
            "results | sort(reverse=false, attribute=('tool_' 'call_id'),)",
            "results | sort(attribute='tool_call_id') | sort(attribute='tool_call_id')",
            "results | sort(attribute='tool_call')",
            "results | groupby('tool_call_id')",
            "results | sort(attribute='tool_call_id', reverse=m.get('tool_call_id'))",
            "results | sort(attribute='tool_call_id') ~ 'tool_call_id'",
            "results | map(attribute='tool_call_id') | sort",
        ] {
            let env = env_with_default(&format!("{{{{ {expression} }}}}"));
            assert!(
                !template_may_reorder_tool_results(&env, "default"),
                "{expression}"
            );
        }
    }

    #[test]
    fn tool_result_id_orderings_retain_main_root_template_classification() {
        let env = env_with_default("{# ns_chk.can_sort tc_id_exists #}{{ m.content }}");
        assert!(!template_may_reorder_tool_results(&env, "default"));
        for expression in [
            "results | sort(attribute='tool_call_id')",
            "results | sort(attribute=(('tool_' 'call_id')), reverse=m.tool_call_id)",
            "results | sort(attribute='role, tool_call_id') | reverse",
            "results | groupby('tool_call_id')",
            "results | groupby(attribute='tool_call_id')",
            "results | map(attribute='tool_call_id') | sort",
            "results | map(default=m.tool_call_id, attribute='tool_call_id') | list() | sort",
            "((results | map(attribute=(('tool_call_id'))))) | sort(reverse=true)",
        ] {
            for legacy in [false, true] {
                // This deliberately freezes main's source check, not a proof
                // that the GLM block executes or that an ID sort is supported.
                let prefix = if legacy {
                    "{# ns_chk.can_sort tc_id_exists #}"
                } else {
                    ""
                };
                let source =
                    format!("{prefix}{{% set unused = m.tool_call_id %}}{{{{ {expression} }}}}");
                let env = env_with_default(&source);
                assert_eq!(
                    template_may_reorder_tool_results(&env, "default"),
                    legacy,
                    "{expression}, legacy={legacy}"
                );
            }
        }
        for expression in [
            "['tool_call_id'] | sort",
            "results | sort(attribute=m.get('tool_call_id'))",
            "results | sort(attribute='content', reverse=m.tool_call_id)",
            "results | map(attribute='tool_call_id') ~ (other | sort)",
            "results | map(attribute='tool_call_id') | select('equalto', other | sort)",
            "f(results | map(attribute='tool_call_id')) | sort",
            "('sentinel', results | map(attribute='tool_call_id')) | sort",
            "results | map(attribute='role,tool_call_id') | sort",
            "results | groupby('role,tool_call_id')",
            "results | dictsort",
        ] {
            let env = env_with_default(&format!("{{{{ m.tool_call_id }}}}{{{{ {expression} }}}}"));
            assert!(
                template_may_reorder_tool_results(&env, "default"),
                "unrelated or unrecognized order: {expression}"
            );
        }
    }

    #[test]
    fn tool_result_id_orderings_follow_includes_without_inheriting_legacy_markers() {
        let mut env = env_with_default("{{ m.tool_call_id }}{% include 'order' %}");
        env.add_template_owned(
            "order",
            "{# ns_chk.can_sort tc_id_exists #}{{ results | groupby('tool_call_id') }}".to_owned(),
        )
        .unwrap();
        assert!(!template_may_reorder_tool_results(&env, "default"));
        env.add_template_owned(
            "tool_use",
            "{# ns_chk.can_sort tc_id_exists #}{% include 'order' %}".to_owned(),
        )
        .unwrap();
        assert!(template_may_reorder_tool_results(&env, "tool_use"));
        env.add_template_owned("dynamic", "{% include selected_template %}".to_owned())
            .unwrap();
        assert!(!template_may_reorder_tool_results(&env, "dynamic"));
    }

    #[test]
    fn tool_result_read_gate_skips_literal_template_text() {
        let env = env_with_default(concat!(
            "m.tool_call_id {# {{ m.tool_call_id }} #}",
            "{% raw %}{{ m.tool_call_id }}{% endraw %}",
            "{{ 'escaped quote \\' m.tool_call_id' }}",
        ));
        assert!(!template_may_reorder_tool_results(&env, "default"));
        let env = env_with_default("{% set key = 'tool_call_id' %}{{ m[key] }}");
        assert!(template_may_reorder_tool_results(&env, "default"));
        let env = env_with_default(concat!(
            "{{ m.tool_call_id }}{# {{ results | groupby('tool_call_id') }} #}",
            "{% raw %}{{ results | sort(attribute='tool_call_id') }}{% endraw %}",
        ));
        assert!(template_may_reorder_tool_results(&env, "default"));
    }

    #[test]
    fn tool_result_read_gate_follows_registered_includes_per_variant() {
        let mut env = env_with_default("{% include 'settings' %}");
        for (name, source) in [
            ("settings", "{% include 'cycle' %}"),
            ("cycle", "{% include 'settings' %}"),
            ("tool_use", "{% include ['missing', 'ids'] %}"),
            ("ids", "{{ m.get('tool_call_id') }}"),
            ("dynamic", "{% include selected_template %}"),
        ] {
            env.add_template_owned(name, source.to_owned()).unwrap();
        }
        assert!(!template_may_reorder_tool_results(&env, "default"));
        assert!(template_may_reorder_tool_results(&env, "tool_use"));
        assert!(template_may_reorder_tool_results(&env, "dynamic"));
        env.add_template_owned("cycle", "{% include 'ids' %}".to_owned())
            .unwrap();
        assert!(template_may_reorder_tool_results(&env, "default"));
    }

    /// Builds the same `default`-template env the production renderer uses
    /// (`JinjaEnvironment::default()`), with `src` registered as `default`.
    fn env_with_default(src: &str) -> Environment<'static> {
        let mut env = JinjaEnvironment::default().env();
        env.add_template_owned("default", src.to_string()).unwrap();
        env
    }

    #[test]
    fn text_array_probe_rejects_containers_errors_and_incomplete_text() {
        for body in [
            "{{ m.content }}",
            "{{ m.content | tojson }}",
            "{% if m.content is string %}{{ m.content }}{% else %}\
             {% for p in m.content %}{{ p }}{% endfor %}{% endif %}",
            "{{ '<user>' + m.content + '</user>' }}",
            "{{ m.content.strip() }}",
            "{% if m.content is string %}{{ m.content }}{% else %}\
             {{ m.content[0].text }}{% endif %}",
            "{% if m.content is string %}{{ m.content }}{% else %}\
             {% for p in m.content %}\
             {% if p.__dynamo_probe_metadata is defined %}{{ raise_exception('extra field') }}{% endif %}\
             {{ p.text }}{% endfor %}{% endif %}",
            "{% if m.content is string %}{{ m.content }}{% else %}\
             {% for p in m.content %}{{ p.text }}{{ p | length }}{% endfor %}{% endif %}",
        ] {
            let source = format!("{{% for m in messages %}}{body}{{% endfor %}}");
            let formatter = HfTokenizerConfigJsonFormatter::new(
                serde_json::from_value(json!({"chat_template": source})).unwrap(),
                ContextMixins::new(&[]),
            )
            .unwrap();
            assert!(
                formatter.default_native_text_array_roles.is_empty(),
                "{body}"
            );
            assert!(
                formatter.tool_use_native_text_array_roles.is_empty(),
                "{body}"
            );
        }
    }

    #[test]
    fn text_array_probe_supplies_tokens_tools_and_tool_call_history() {
        let body = concat!(
            "{% for m in messages %}",
            "{% if m.tool_calls %}",
            "{% if m.tool_calls[0].function.arguments is string %}",
            "{{ m.tool_calls[0].function.arguments }}",
            "{% else %}{{ raise_exception('arguments must be strings') }}{% endif %}",
            "{% endif %}",
            "{% if m.role == 'tool' and (m.tool_call_id != 'call_probe' or messages[-2].tool_calls[0].id != m.tool_call_id) %}",
            "{{ raise_exception('missing tool call') }}{% endif %}",
            "{% if m.content is string %}{{ m.content }}{% else %}",
            "{% for p in m.content %}{{ p.text }}{% endfor %}{% endif %}",
            "{% endfor %}{{ bos_token + eos_token + unk_token }}",
        );
        let default = format!(
            "{{% if tools is not none %}}{{{{ raise_exception('unexpected tools') }}}}{{% endif %}}{body}"
        );
        let tool_use = format!(
            "{{% if tools | length != 1 or tools[0].function.name != 'probe' %}}\
             {{{{ raise_exception('missing tools') }}}}{{% endif %}}{body}"
        );
        let formatter = HfTokenizerConfigJsonFormatter::new(
            serde_json::from_value(json!({
                "chat_template": [{"default": default}, {"tool_use": tool_use}],
                "bos_token": "<s>", "eos_token": "</s>", "unk_token": "<unk>",
            }))
            .unwrap(),
            ContextMixins::new(&[]),
        )
        .unwrap();
        let roles = ["system", "developer", "user", "assistant", "tool"];
        assert_eq!(formatter.default_native_text_array_roles, roles);
        assert_eq!(formatter.tool_use_native_text_array_roles, roles);
    }

    #[test]
    fn test_generation_tags_with_and_without_left_trim() {
        for (source, expected) in [
            ("A {% generation %} B {% endgeneration %} C", "A  B  C"),
            (
                "A \n{%- generation %}\n B \n{%- endgeneration %}\n C",
                "A B C",
            ),
            ("A {%- generation %} B {% endgeneration %} C", "A B  C"),
            ("A {% generation %} B {%- endgeneration %} C", "A  B C"),
        ] {
            let formatter = HfTokenizerConfigJsonFormatter::new(
                serde_json::from_value(json!({"chat_template": source})).unwrap(),
                ContextMixins::new(&[]),
            )
            .unwrap();
            let rendered = formatter
                .env
                .get_template("default")
                .unwrap()
                .render(context! {})
                .unwrap();
            assert_eq!(rendered, expected, "source: {source:?}");
        }
    }

    /// NVIDIA-Nemotron-Parse ships a pure pass-through chat template
    /// (`{% for message in messages %}{{ message['content'] }}{% endfor %}`).
    /// It must be detected as: (a) not requiring content arrays, and
    /// (b) using an empty image placeholder, so a mixed text+image request
    /// flattens to the text-only control-token prompt instead of being
    /// JSON-serialized into the prompt.
    #[test]
    fn test_detect_nemotron_parse_passthrough_template() {
        let env =
            env_with_default("{% for message in messages %}{{ message['content'] }}{% endfor %}");

        assert!(
            detect_passthrough_template(&env),
            "pure pass-through template should be detected"
        );
        assert!(
            !detect_content_array_usage(&env),
            "pass-through template renders string content fine, so does not require arrays"
        );
        assert_eq!(
            detect_image_placeholder_template(&env),
            Some(""),
            "pass-through template should flatten images to an empty placeholder"
        );
    }

    /// A decorated template (role markers / special tokens added around
    /// content) is NOT a pass-through and must not get the empty placeholder.
    #[test]
    fn test_decorated_template_is_not_passthrough() {
        let env = env_with_default(
            "{% for message in messages %}<|{{ message['role'] }}|>{{ message['content'] }}<|end|>{% endfor %}{% if add_generation_prompt %}<|assistant|>{% endif %}",
        );

        assert!(
            !detect_passthrough_template(&env),
            "template that wraps content in role markers is not pass-through"
        );
    }

    /// A template that passes *string* content through verbatim but also has a
    /// native *array* branch emitting an image marker must NOT be treated as
    /// pass-through: its array branch renders images itself, so flattening to an
    /// empty placeholder would drop the image before that branch runs. The
    /// mixed-array probe distinguishes it from a pure pass-through.
    #[test]
    fn test_string_passthrough_with_native_array_branch_is_not_passthrough() {
        let env = env_with_default(
            "{% for message in messages %}{% if message['content'] is string %}{{ message['content'] }}{% else %}{% for part in message['content'] %}{% if part['type'] == 'image' %}<image>{% else %}{{ part['text'] }}{% endif %}{% endfor %}{% endif %}{% endfor %}",
        );

        assert!(
            !detect_passthrough_template(&env),
            "template with a native content-array branch is not pass-through"
        );
        assert_eq!(
            detect_image_placeholder_template(&env),
            None,
            "template that natively renders image markers must keep the content array"
        );
    }

    #[test]
    fn test_normalize_dict_method_calls_rewrites_items_method() {
        let template = "{% for k, v in tool.parameters.properties.items() %}{{ k }}{% endfor %}";
        let (result, _) = normalize_jinja_syntax(template);
        assert_eq!(
            result,
            "{% for k, v in tool.parameters.properties|items %}{{ k }}{% endfor %}"
        );
    }

    #[test]
    fn test_normalize_dict_method_calls_rewrites_expression_items_method() {
        let template = "{{ tool.parameters.properties.items() }}";
        let (result, _) = normalize_jinja_syntax(template);
        assert_eq!(result, "{{ tool.parameters.properties|items }}");
    }

    #[test]
    fn test_normalize_dict_method_calls_preserves_literal_text() {
        let template = "Do not rewrite literal .items() text.";
        let (result, _) = normalize_jinja_syntax(template);
        assert_eq!(result, template);
    }

    #[test]
    fn test_normalize_dict_method_calls_preserves_comments_raw_and_strings() {
        let template = concat!(
            "{# comment .items() #}",
            "{% raw %}{{ tool.parameters.properties.items() }}{% endraw %}",
            "{{ '.items()' }}",
            "{{ \".items()\" }}",
        );
        let (result, _) = normalize_jinja_syntax(template);
        assert_eq!(result, template);
    }

    #[test]
    fn test_normalize_dict_method_calls_avoids_schema_items_collision() {
        let (template, _) = normalize_jinja_syntax(
            "{% for param_name, param_spec in tool.parameters.properties.items() %}{{ param_name }}={{ param_spec.type }};{% endfor %}",
        );

        let mut env = Environment::new();
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_template("t", &template).unwrap();

        let tool = json!({
            "parameters": {
                "properties": {
                    "items": {"type": "array", "items": {"type": "object"}},
                    "message": {"type": "string"}
                }
            }
        });

        let out = env
            .get_template("t")
            .unwrap()
            .render(context! { tool => tool })
            .unwrap();

        assert!(out.contains("items=array;"));
        assert!(out.contains("message=string;"));
    }

    #[test]
    fn test_minijinja_parses_midchain_dotted_integer_lookup() {
        let chat_template: ChatTemplate = serde_json::from_value(serde_json::json!({
            "chat_template": r#"{{ m.content.0.type }} {{ "1.5.10" }}"#,
        }))
        .unwrap();

        let formatter =
            HfTokenizerConfigJsonFormatter::new(chat_template, ContextMixins::new(&[])).unwrap();

        let result = formatter
            .env
            .get_template("default")
            .unwrap()
            .render(context! {
                m => json!({
                    "content": [
                        {
                            "type": "tool_reference"
                        }
                    ]
                })
            })
            .unwrap();

        assert_eq!(result, "tool_reference 1.5.10");
    }

    fn render_hf(template: &str, ctx: Value) -> String {
        let chat_template: ChatTemplate =
            serde_json::from_value(json!({ "chat_template": template })).unwrap();
        let formatter =
            HfTokenizerConfigJsonFormatter::new(chat_template, ContextMixins::new(&[])).unwrap();
        let template = formatter.env.get_template("default").unwrap();
        template.render(ctx).unwrap()
    }

    /// HF's `tojson` is `json.dumps`, which writes floats as Python `repr`.
    #[test]
    fn test_tojson_formats_floats_like_python() {
        let obj = json!({"a": 1e-6, "b": 0.00001, "c": 1e16, "d": 1.5e-7, "e": 0.1, "f": 1.0, "g": 123.456});
        assert_eq!(
            render_hf("{{ v | tojson }}", context! { v => obj }),
            r#"{"a": 1e-06, "b": 1e-05, "c": 1e+16, "d": 1.5e-07, "e": 0.1, "f": 1.0, "g": 123.456}"#
        );
        assert_eq!(
            render_hf(
                "{{ v | tojson(indent=2) }}",
                context! { v => json!({"a": 1e-6, "b": [1e16, 2]}) }
            ),
            "{\n  \"a\": 1e-06,\n  \"b\": [\n    1e+16,\n    2\n  ]\n}"
        );
    }

    #[test]
    fn test_string_methods_use_python_whitespace() {
        let template = "[{{ s.strip() }}][{{ s | trim }}][{{ s.lstrip() }}][{{ s.rstrip() }}]\
            [{{ s.split() | join(',') }}][{{ s.splitlines() | length }}]\
            [{% if s.isspace() %}space{% endif %}][{% if ''.isspace() %}empty{% endif %}]\
            [{{ s.strip(' ') }}][{{ s.split('n') | length }}]";
        assert_eq!(
            render_hf(template, context! { s => "\u{1c} answer \u{1f}" }),
            "[answer][answer][answer \u{1f}][\u{1c} answer][answer][2][][]\
             [\u{1c} answer \u{1f}][2]"
        );
    }

    #[test]
    fn test_strip_preserves_string_safety() {
        for (method, expected) in [
            ("strip", "<b> &|&lt;b&gt; &amp;"),
            ("lstrip", "<b> & \u{1f}|&lt;b&gt; &amp; \u{1f}"),
            ("rstrip", "\u{1c} <b> &|\u{1c} &lt;b&gt; &amp;"),
        ] {
            for args in ["", "none"] {
                let template = format!(
                    "{{{{ (s | safe).{method}({args}) | escape }}}}|\
                     {{{{ s.{method}({args}) | escape }}}}"
                );
                assert_eq!(
                    render_hf(&template, context! { s => "\u{1c} <b> & \u{1f}" }),
                    expected,
                    "{method}({args})"
                );
            }
        }
    }

    #[test]
    fn test_split_preserves_string_safety() {
        for (args, expected) in [
            ("", "[<b>][&][hi]|[&lt;b&gt;][&amp;][hi]"),
            ("none", "[<b>][&][hi]|[&lt;b&gt;][&amp;][hi]"),
            ("none, -1", "[<b>][&][hi]|[&lt;b&gt;][&amp;][hi]"),
            ("none, 1", "[<b>][& hi]|[&lt;b&gt;][&amp; hi]"),
            ("none, 0", "[<b> & hi]|[&lt;b&gt; &amp; hi]"),
            ("' '", "[<b>][&][hi]|[&lt;b&gt;][&amp;][hi]"),
        ] {
            let template = format!(
                "{{% for part in (s | safe).split({args}) %}}[{{{{ part | escape }}}}]{{% endfor %}}|\
                 {{% for part in s.split({args}) %}}[{{{{ part | escape }}}}]{{% endfor %}}"
            );
            assert_eq!(
                render_hf(&template, context! { s => "<b> & hi" }),
                expected,
                "split({args})"
            );
        }
        assert_eq!(
            render_hf(
                "{{ (s | safe).split()[0] | escape }}|{{ s.split()[0] | escape }}",
                context! { s => "\u{1c}<b>\u{1f}hi" }
            ),
            "<b>|&lt;b&gt;"
        );
    }

    #[test]
    fn test_splitlines_preserves_string_safety() {
        let template = "{% for part in (s | safe).splitlines() %}[{{ part | escape }}]{% endfor %}|\
            {% for part in s.splitlines() %}[{{ part | escape }}]{% endfor %}";
        assert_eq!(
            render_hf(template, context! { s => "<b>\r\n&\u{2028}hi" }),
            "[<b>][&][hi]|[&lt;b&gt;][&amp;][hi]"
        );
    }

    /// Python `str` of a list or dict is its `repr`, which Seed-OSS tool-call arguments and
    /// Qwen3-Coder `<type>` unions put in the prompt.
    #[test]
    fn test_output_formats_containers_like_python() {
        let v = json!([{"type": ["string", "null"]}, "it's", "a\"b'\n\u{a0}", 1e-7, true, null]);
        let expected =
            r#"[{'type': ['string', 'null']}, "it's", 'a"b\'\n\xa0', 1e-07, True, None]"#;
        assert_eq!(render_hf("{{ v }}", context! { v => v.clone() }), expected);
        assert_eq!(render_hf("{{ v | string }}", context! { v => v }), expected);
    }

    /// The Python spelling of a list or dict still goes through autoescape when it is on.
    #[test]
    fn test_output_containers_respect_autoescape() {
        let v = json!(["<tag>", {"k": "a&b"}]);
        assert_eq!(
            render_hf(
                "{% autoescape true %}{{ v }}{% endautoescape %}",
                context! { v => v.clone() }
            ),
            "[&#x27;&lt;tag&gt;&#x27;, {&#x27;k&#x27;: &#x27;a&amp;b&#x27;}]"
        );
        assert_eq!(
            render_hf(
                "{% autoescape true %}{{ ['<tag>'] }}{% endautoescape %}",
                context! {}
            ),
            "[&#x27;&lt;tag&gt;&#x27;]"
        );
        assert_eq!(
            render_hf("{{ v }}", context! { v => v }),
            "['<tag>', {'k': 'a&b'}]"
        );
    }

    /// Llama 4 replays tool-call arguments with `"%s" | format(value)`, which prints a list
    /// or dict argument as Python's `repr`; other arguments keep the builtin's conversions.
    #[test]
    fn test_format_filter_formats_containers_like_python() {
        let args = json!({"paths": ["a.py", "it's"], "opts": {"k": [1.5, false, null]}});
        assert_eq!(
            render_hf(
                r#"{% for k in args %}{{ k }}="{{ "%s" | format(args[k]) }}" {% endfor %}"#,
                context! { args => args }
            ),
            r#"paths="['a.py', "it's"]" opts="{'k': [1.5, False, None]}" "#
        );
        assert_eq!(
            render_hf(
                r#"{{ "%s|%d|%.2f|%5s" | format(true, 3, 2.5, "a") }}"#,
                context! {}
            ),
            "True|3|2.50|    a"
        );
    }

    /// Named `%(key)s` placeholders read from keyword arguments or a positional mapping,
    /// and a list or dict value they select prints as Python's `repr`.
    #[test]
    fn test_format_filter_named_placeholders() {
        assert_eq!(
            render_hf(r#"{{ "%(name)s" | format(name="Alice") }}"#, context! {}),
            "Alice"
        );
        assert_eq!(
            render_hf(
                r#"{{ "%(k)s|%(n)d" | format(m) }}"#,
                context! { m => json!({"k": "v", "n": 3}) }
            ),
            "v|3"
        );
        assert_eq!(
            render_hf(
                r#"{{ "%(a)s %(b)s" | format(a=["x", none], b={"k": 1.5}) }}"#,
                context! {}
            ),
            "['x', None] {'k': 1.5}"
        );
        assert_eq!(
            render_hf(
                r#"{{ "%(a)s" | format(m) }}"#,
                context! { m => json!({"a": {"t": [true, null]}}) }
            ),
            "{'t': [True, None]}"
        );
    }

    /// HF prints `{{ x }}` and `x | string` with Python `str`, which spells floats as `repr`.
    #[test]
    fn test_output_formats_floats_like_python() {
        let values = vec![
            Value::from(1e-6),
            Value::from(1e16),
            Value::from(f64::NAN),
            Value::from(f64::INFINITY),
            Value::from(f64::NEG_INFINITY),
            Value::from(1.0),
            Value::from(3),
            Value::from("a<b&c"),
            Value::from(true),
        ];
        for template in [
            "{% for v in vs %}{{ v }}|{% endfor %}",
            "{% for v in vs %}{{ v | string }}|{% endfor %}",
        ] {
            assert_eq!(
                render_hf(template, context! { vs => values.clone() }),
                "1e-06|1e+16|nan|inf|-inf|1.0|3|a<b&c|True|"
            );
        }
    }
}
