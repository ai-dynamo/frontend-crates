mod preserve_special_tokens_parity;

#[test]
fn deepseekv41_alias_parses_multiple_calls() {
    use dynamo_parsers_v2::{
        UnifiedEvent, UnifiedParserEvent, UnifiedParserExt, assemble, builtin_unified_families,
        canonical_unified_family, create_unified_parser_for_family,
        structural_tag_builder_for_family,
    };
    use serde_json::json;

    let input = concat!(
        "<｜DSML｜ calls>",
        "<｜DSML｜ invoke name=\"get_weather\">",
        "<｜DSML｜ parameter name=\"city\" string=\"true\">Paris</｜DSML｜ parameter>",
        "</｜DSML｜ invoke>",
        "<｜DSML｜ invoke name=\"get_weather\">",
        "<｜DSML｜ parameter name=\"city\" string=\"true\">Rome</｜DSML｜ parameter>",
        "</｜DSML｜ invoke></｜DSML｜ calls>",
    );
    let expected = ["Paris", "Rome"].map(|city| UnifiedEvent::ToolCall {
        name: "get_weather".into(),
        arguments: json!({"city": city}),
    });

    let canonical_builder = structural_tag_builder_for_family("deepseek_v41")
        .expect("deepseek_v41 should expose a structural-tag builder");

    for family in ["deepseek_v41", "deepseekv41"] {
        assert_eq!(canonical_unified_family(family), Some("deepseek_v41"));
        assert!(builtin_unified_families().contains(&family));
        let builder = structural_tag_builder_for_family(family)
            .unwrap_or_else(|| panic!("{family} should resolve structural-tag builder"));
        assert!(
            std::ptr::eq(builder, canonical_builder),
            "{family} should reuse deepseek_v41's structural-tag builder"
        );
        for width in [1, 3, 7, input.chars().count()] {
            let mut parser = create_unified_parser_for_family(family, &[]).unwrap();
            let mut events = Vec::new();
            for chunk in input.chars().collect::<Vec<_>>().chunks(width) {
                events.extend(parser.push(&chunk.iter().collect::<String>()).unwrap());
            }
            events.extend(parser.finish().unwrap().events);
            assert_eq!(assemble(&events), expected, "{family} width={width}");
            let indices: Vec<_> = events
                .iter()
                .filter_map(|event| match event {
                    UnifiedParserEvent::ToolCall(call) if call.complete => Some(call.tool_index),
                    _ => None,
                })
                .collect();
            assert_eq!(indices, [0, 1], "{family} width={width}");
        }
    }
}
