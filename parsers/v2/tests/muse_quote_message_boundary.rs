// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// A Muse prose quotation that crosses a message boundary (`<|eom|>` or `<|eot|>`
// followed by `<|start|>`) and closes after a later header is unmatched at the
// boundary when its closing character opens a quotation that the later message closes
// under the prose quote rules (escapes, apostrophes, one quote kind at a time), and the
// literal reading fails; markers inside a quotation are quoted text in both readings.
// Otherwise it stays literal, as on main: a quoted transcript or excerpt, one followed by
// another balanced quotation or an escaped delimiter, or a quoted header inside one
// message. Prose quotes are inert by default, so each test re-runs
// itself with `DYNAMO_PARSERS_DISABLE_QUOTE_AWARE_PARSING=0`, the compatibility
// mode where an open quote holds control markers literal.

#[path = "support/quote_policy.rs"]
mod quote_policy;

use dynamo_parsers_v2::{
    Tool, UnifiedEvent, UnifiedParserExt, assemble, create_unified_parser_for_family,
};

fn tools() -> Vec<Tool> {
    ["get_weather", "commentary"]
        .iter()
        .map(|name| Tool {
            name: (*name).to_string(),
            description: None,
            parameters: serde_json::json!({"type": "object", "properties": {"city": {"type": "string"}}}),
            strict: None,
        })
        .collect()
}

fn parse(family: &str, chunks: &[&str]) -> Vec<UnifiedEvent> {
    let mut parser = create_unified_parser_for_family(family, &tools()).unwrap();
    let mut events = Vec::new();
    for chunk in chunks {
        events.extend(parser.push(chunk).unwrap());
    }
    events.extend(parser.finish().unwrap().events);
    assemble(&events)
}

fn assert_every_chunking(family: &str, input: &str, expected: &[UnifiedEvent]) {
    assert_eq!(parse(family, &[input]), expected, "{family} whole input");
    let characters: Vec<String> = input.chars().map(String::from).collect();
    let characters: Vec<&str> = characters.iter().map(String::as_str).collect();
    assert_eq!(
        parse(family, &characters),
        expected,
        "{family} one character at a time"
    );
    for split in (1..input.len()).filter(|&at| input.is_char_boundary(at)) {
        assert_eq!(
            parse(family, &[&input[..split], &input[split..]]),
            expected,
            "{family} split at byte {split}"
        );
    }
}

fn reasoning(text: &str) -> UnifiedEvent {
    UnifiedEvent::Reasoning { text: text.into() }
}

fn text(text: &str) -> UnifiedEvent {
    UnifiedEvent::Text { text: text.into() }
}

fn call(name: &str, arguments: serde_json::Value) -> UnifiedEvent {
    UnifiedEvent::ToolCall {
        name: name.into(),
        arguments,
    }
}

fn tool_channel(name: &str, key: &str, value: &str) -> String {
    format!(
        "<|start|>assistant to={name}<|message|><atem:function_calls>\n\
         <atem:invoke name=\"{name}\">\n<atem:parameter name=\"{key}\">{value}</atem:parameter>\n\
         </atem:invoke>\n</atem:function_calls><|eom|>"
    )
}

#[test]
fn a_thought_ending_inside_an_open_quote_still_closes_at_eom() {
    if !quote_policy::quote_aware_process(
        "a_thought_ending_inside_an_open_quote_still_closes_at_eom",
    ) {
        return;
    }
    // An unmatched quote before `<|eom|>` must not hold it literal and pull the
    // following messages into the thought.
    for quote in ['`', '"'] {
        let input = format!(
            "<|start|>assistant to=self<|message|>x {quote}<|eom|>\
             <|start|>assistant to=commentary<|message|>a {quote}b{quote}<|eom|>\
             <|start|>assistant to=user<|message|>Done.<|eot|>"
        );
        assert_every_chunking(
            "muse_spark",
            &input,
            &[
                reasoning(&format!("x {quote}")),
                text(&format!("a {quote}b{quote}Done.")),
            ],
        );
    }
}

#[test]
fn an_open_quote_in_content_does_not_swallow_the_next_call() {
    if !quote_policy::quote_aware_process("an_open_quote_in_content_does_not_swallow_the_next_call")
    {
        return;
    }
    // The later backtick would close the quote: without the boundary, the call and
    // the answer's opening became literal commentary text.
    let input = format!(
        "<|start|>assistant to=commentary<|message|>Use `x<|eom|>{}\
         <|start|>assistant to=user<|message|>Said `done`<|eot|>",
        tool_channel("get_weather", "city", "Paris")
    );
    assert_every_chunking(
        "muse_spark",
        &input,
        &[
            text("Use `x"),
            call("get_weather", serde_json::json!({"city": "Paris"})),
            text("Said `done`"),
        ],
    );
}

#[test]
fn an_unmatched_quote_does_not_span_a_glimmer_message_boundary() {
    if !quote_policy::quote_aware_process(
        "an_unmatched_quote_does_not_span_a_glimmer_message_boundary",
    ) {
        return;
    }
    // A quote left open at `<|eom|>` must not pair with a quote in the next message
    // and turn that message's framing into reasoning text.
    let input = format!(
        "<|start|>assistant to=self<|message|>x `<|eom|>{}\
         <|start|>assistant to=user<|message|>a `b`<|eot|>",
        tool_channel("get_weather", "city", "`Paris`")
    );
    assert_every_chunking(
        "muse_glimmer",
        &input,
        &[
            reasoning("x `"),
            call("get_weather", serde_json::json!({"city": "`Paris`"})),
            text("a `b`"),
        ],
    );
}

#[test]
fn a_quoted_transcript_spanning_a_boundary_stays_in_reasoning() {
    if !quote_policy::quote_aware_process(
        "a_quoted_transcript_spanning_a_boundary_stays_in_reasoning",
    ) {
        return;
    }
    // A balanced quotation may hold whole messages literal: this one crosses
    // `<|eom|><|start|>` but closes after its own `<|eom|>`, so the quoted call stays
    // in the thought and no backtick leaks into the answer.
    let example = format!(
        "For example `<|eom|>{}`",
        tool_channel("get_weather", "city", "Paris")
    );
    let input = format!(
        "<|start|>assistant to=self<|message|>{example}<|eom|>\
         <|start|>assistant to=user<|message|>Done.<|eot|>"
    );
    for family in ["muse_spark", "muse_spark_open", "muse_glimmer"] {
        assert_every_chunking(family, &input, &[reasoning(&example), text("Done.")]);
    }
}

#[test]
fn a_quoted_terminator_before_a_header_stays_literal_at_every_split() {
    if !quote_policy::quote_aware_process(
        "a_quoted_terminator_before_a_header_stays_literal_at_every_split",
    ) {
        return;
    }
    // Missing-`<|eom|>` recovery with a quoted `<|eom|>`: the quote closes before any
    // `<|start|>`, so it crosses no message boundary and keeps its `<|eom|>` literal,
    // whether or not the header has arrived when the closing character does.
    let input = "<|start|>assistant to=self<|message|>I said \"<|eom|>\" now\
                 <|start|>assistant to=user<|message|>Hi<|eot|>";
    for family in ["muse_spark", "muse_glimmer"] {
        assert_every_chunking(
            family,
            input,
            &[reasoning("I said \"<|eom|>\" now"), text("Hi")],
        );
    }
}

#[test]
fn a_quoted_transcript_excerpt_ending_on_a_header_stays_in_reasoning() {
    if !quote_policy::quote_aware_process(
        "a_quoted_transcript_excerpt_ending_on_a_header_stays_in_reasoning",
    ) {
        return;
    }
    // Review P1 follow-up: the excerpt closes inside the quoted call's body, but a
    // control marker (the thought's own `<|eom|>`) follows the closing backtick, so
    // the quotation is balanced and no call is emitted.
    let call = tool_channel("get_weather", "city", "Paris");
    let example = format!(
        "Example `<|eom|>{}`",
        call.strip_suffix("<|eom|>")
            .expect("tool channel terminator")
    );
    let input = format!(
        "<|start|>assistant to=self<|message|>{example}<|eom|>\
         <|start|>assistant to=user<|message|>Done.<|eot|>"
    );
    for family in ["muse_spark", "muse_spark_open", "muse_glimmer"] {
        assert_every_chunking(family, &input, &[reasoning(&example), text("Done.")]);
    }
}

#[test]
fn a_quoted_header_inside_one_message_stays_in_reasoning() {
    if !quote_policy::quote_aware_process("a_quoted_header_inside_one_message_stays_in_reasoning") {
        return;
    }
    // Up to its closing character this has the shape of an unmatched quote, but the
    // text after it reaches `<|eom|>` without another `"`, so the quotation is balanced
    // and the quoted framing stays in the thought.
    let thought = "The framing is \"<|eom|><|start|>assistant to=user<|message|>\" between turns.";
    let input = format!(
        "<|start|>assistant to=self<|message|>{thought}<|eom|>\
         <|start|>assistant to=user<|message|>Hi<|eot|>"
    );
    for family in ["muse_spark", "muse_spark_open", "muse_glimmer"] {
        assert_every_chunking(family, &input, &[reasoning(thought), text("Hi")]);
    }
}

#[test]
fn a_quoted_excerpt_followed_by_another_quotation_stays_in_reasoning() {
    if !quote_policy::quote_aware_process(
        "a_quoted_excerpt_followed_by_another_quotation_stays_in_reasoning",
    ) {
        return;
    }
    // Review P1 follow-up: a second balanced quotation after the excerpt puts two more
    // backticks before the thought's `<|eom|>`, an even count, so the excerpt stays
    // quoted and no call is emitted.
    let call = tool_channel("get_weather", "city", "Paris");
    let thought = format!(
        "Example `<|eom|>{}` and `another example`",
        call.strip_suffix("<|eom|>")
            .expect("tool channel terminator")
    );
    let input = format!(
        "<|start|>assistant to=self<|message|>{thought}<|eom|>\
         <|start|>assistant to=user<|message|>Done.<|eot|>"
    );
    for family in ["muse_spark", "muse_spark_open", "muse_glimmer"] {
        assert_every_chunking(family, &input, &[reasoning(&thought), text("Done.")]);
    }
}

#[test]
fn a_single_quote_that_both_readings_accept_stays_literal() {
    if !quote_policy::quote_aware_process("a_single_quote_that_both_readings_accept_stays_literal")
    {
        return;
    }
    // After `a '`, the text `b'` reads as a closing quote if `a '` opened one, and as an
    // apostrophe if it did not, so both readings are plausible and the quotation stays
    // literal, as on main.
    let input = "<|start|>assistant to=self<|message|>x '<|eom|>\
                 <|start|>assistant to=commentary<|message|>a 'b'<|eom|>\
                 <|start|>assistant to=user<|message|>Done.<|eot|>";
    for family in ["muse_spark", "muse_glimmer"] {
        assert_every_chunking(
            family,
            input,
            &[
                reasoning("x '<|eom|><|start|>assistant to=commentary<|message|>a 'b'"),
                text("Done."),
            ],
        );
    }
}

#[test]
fn a_quoted_excerpt_followed_by_an_escaped_delimiter_stays_in_reasoning() {
    if !quote_policy::quote_aware_process(
        "a_quoted_excerpt_followed_by_an_escaped_delimiter_stays_in_reasoning",
    ) {
        return;
    }
    // Review P1 follow-up: an escaped backtick after the excerpt is not a delimiter
    // under the prose quote rules, so it cannot pair with the closing backtick, and the
    // excerpt stays quoted.
    let call = tool_channel("get_weather", "city", "Paris");
    let thought = format!(
        "Example `<|eom|>{}` and a literal \\`",
        call.strip_suffix("<|eom|>")
            .expect("tool channel terminator")
    );
    let input = format!(
        "<|start|>assistant to=self<|message|>{thought}<|eom|>\
         <|start|>assistant to=user<|message|>Done.<|eot|>"
    );
    for family in ["muse_spark", "muse_spark_open", "muse_glimmer"] {
        assert_every_chunking(family, &input, &[reasoning(&thought), text("Done.")]);
    }
}

#[test]
fn mixed_quote_kinds_after_the_close_follow_the_prose_rules() {
    if !quote_policy::quote_aware_process(
        "mixed_quote_kinds_after_the_close_follow_the_prose_rules",
    ) {
        return;
    }
    // The later message closes the backtick, then holds a balanced double-quoted span:
    // read with the prose rules it is balanced, so the first backtick was unmatched.
    let input = "<|start|>assistant to=self<|message|>x `<|eom|>\
                 <|start|>assistant to=user<|message|>a `b` and \"c`d\"<|eot|>";
    for family in ["muse_spark", "muse_glimmer"] {
        assert_every_chunking(
            family,
            input,
            &[reasoning("x `"), text("a `b` and \"c`d\"")],
        );
    }
}

#[test]
fn a_framed_header_inside_a_second_balanced_quotation_stays_in_reasoning() {
    if !quote_policy::quote_aware_process(
        "a_framed_header_inside_a_second_balanced_quotation_stays_in_reasoning",
    ) {
        return;
    }
    // Review follow-up: the second quotation frames a whole header. It closes before the
    // thought's own `<|eom|>`, so the literal reading holds and the excerpt stays quoted.
    let call = tool_channel("get_weather", "city", "Paris");
    let thought = format!(
        "Example `<|eom|>{}` and `<|eom|><|start|>assistant to=user<|message|>example`",
        call.strip_suffix("<|eom|>")
            .expect("tool channel terminator")
    );
    let input = format!(
        "<|start|>assistant to=self<|message|>{thought}<|eom|>\
         <|start|>assistant to=user<|message|>Done.<|eot|>"
    );
    for family in ["muse_spark", "muse_spark_open", "muse_glimmer"] {
        assert_every_chunking(family, &input, &[reasoning(&thought), text("Done.")]);
    }
}

#[test]
fn a_marker_inside_a_second_balanced_quotation_stays_in_reasoning() {
    if !quote_policy::quote_aware_process(
        "a_marker_inside_a_second_balanced_quotation_stays_in_reasoning",
    ) {
        return;
    }
    // Review P1 follow-up: the second quotation holds `<|eom|>`. Read either way, every
    // quotation closes before the thought's own `<|eom|>`, so both readings are
    // plausible and the excerpt stays quoted.
    let call = tool_channel("get_weather", "city", "Paris");
    let thought = format!(
        "Example `<|eom|>{}` and `a literal <|eom|> marker`",
        call.strip_suffix("<|eom|>")
            .expect("tool channel terminator")
    );
    let input = format!(
        "<|start|>assistant to=self<|message|>{thought}<|eom|>\
         <|start|>assistant to=user<|message|>Done.<|eot|>"
    );
    for family in ["muse_spark", "muse_spark_open", "muse_glimmer"] {
        assert_every_chunking(family, &input, &[reasoning(&thought), text("Done.")]);
    }
}
