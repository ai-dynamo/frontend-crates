# Numeric conformance follow-ups

This log records historical parser measurements. Use the Unified YAML corpus for current qualification. The legacy tool-stream and jail results below were measured before their corpus and recorders were retired.

The rows below preserve numeric failures measured in historical captures, including parser v0.7.14 and v0.7.21. PR #339 fixes exact numeric conversion and Gemma exponent scanning in v2. Historical Dynamo v1 jail failures remain recorded and are not claimed fixed. The Unified report compares exact argument JSON, including nested numbers; parser tests also check emitted argument text. Captures retain that JSON text so YAML conversion cannot round the numbers. The report groups integral `7-14` cases under `7-17`, fractional-string `7-14` cases under `7-19`, and fractional-number `7-15` cases under `7-18`. Bare Unified IDs `7-14` and `7-15` are separate reference-schema cases.

## TODO NUM-1: preserve decimal values through argument parsing

Status: PR #339 fixes this conversion path in v2. The original `0.7.14` qualification capture below records the historical rounding failures. Historical Unified captures retain their recorded assembled `serde_json::Value` projections. Current report comparisons preserve exact argument JSON. The latest pre-fix tool-stream capture is from `0.7.21`; historical Dynamo v1 jail results are also listed below. This TODO keeps those output paths distinct.

- Affected Unified families in the original capture: `deepseek_v4`, `deepseek_v41`, `glm47`, `kimi_k2`, and `muse_glimmer` each round all six values below; `gemma4` rounds five and drops the exponent argument, which is tracked separately under NUM-2. This is 35 failing Unified family/case results: five families round all six values, and Gemma rounds five.
- Affected tool-stream families in the original capture: `deepseek_v4`, `glm47`, `harmony`, `harmony_text`, `kimi_k2`, `minimax_m3`, and `muse_glimmer` each round all six values below; `gemma4` rounds five and drops the exponent argument, which is tracked separately under NUM-2. This is 47 failing stream family/case results: seven families round all six values, and Gemma rounds five.
- Case IDs: the `round_down`, `round_up`, `quarter`, `exponent`, `small`, and `negative` leaves in the `7-15` family for Unified and tool-stream.
- Historical Dynamo v1 jail captures also round all six values for `deepseek_v4`, `glm47`, `harmony_text`, `kimi_k2`, `kimi_k3`, `minimax_m2`, `minimax_m3`, and `qwen3_coder`, and round five values for `gemma4`, in each of `dynamo_v1-9.1.0`, `dynamo_v1-9.2.4`, and `dynamo_v1-9.2.8`: 159 additional rounding failures. Gemma's exponent drop is tracked separately under NUM-2.
- Input: one native tool call with arguments `{"value":<token>}` and schema `{"type":"object","properties":{"value":{"type":"number"}}}`; the request does not declare `required`.
- Expected and actual argument values from the original qualification source `9e4fe9e4c383e3ce54024c8c571add4bff8e3bd9`, crate `dynamo-parsers-v2 0.7.14`, source SHA-256 `9886568549f43124587e6a508130dd270f875800efe8875236d8f513255cf2af`:

| Case suffix | Input token | Expected JSON argument | Actual JSON argument in rounding failures |
|---|---|---|---|
| `round_down` | `9007199254740992.5` | `{"value":9007199254740992.5}` | `{"value":9007199254740992.0}` |
| `round_up` | `9007199254740993.1` | `{"value":9007199254740993.1}` | `{"value":9007199254740994.0}` |
| `quarter` | `9007199254740993.25` | `{"value":9007199254740993.25}` | `{"value":9007199254740994.0}` |
| `exponent` | `9.0071992547409925e15` | `{"value":9.0071992547409925e15}` | `{"value":9007199254740992.0}` |
| `small` | `0.10000000000000000001` | `{"value":0.10000000000000000001}` | `{"value":0.1}` |
| `negative` | `-9007199254740992.5` | `{"value":-9007199254740992.5}` | `{"value":-9007199254740992.0}` |

- Reproduce the current Unified checks with `cargo test --locked -p dynamo-conformance-fixtures-v2 --test unified_render`. These checks compare exact raw arguments, verify JSON/YAML round trips, and reject stale packaged captures. Regenerate the displayed report with `bash conformance/utils/regenerate_unified.sh`.
- [Unified numeric cases](CONFORMANCE_v2.html).

## TODO NUM-2: Gemma drops exponent-form arguments

Status: PR #339 fixes exponent scanning and conversion in v2. The original `0.7.14` captures below record the historical empty-argument result for `gemma4` in both interfaces.

- Affected family and IDs: `gemma4`, `UNIFIED.7-15.exponent`, and `TOOLCALLING.streamv1.7-15.exponent`.
- Unified input: `<|tool_call>call:get_weather{value:9.0071992547409925e15}<tool_call|>`. Stream input uses the same Gemma native call syntax, with schema `{"type":"object","properties":{"value":{"type":"number"}}}` and no `required` field.
- Expected: `{"value":9.0071992547409925e15}`. Actual: `{}` in both original captures.
- Source identity: candidate commit `9e4fe9e4c383e3ce54024c8c571add4bff8e3bd9`, crate `dynamo-parsers-v2 0.7.14`, source SHA-256 `9886568549f43124587e6a508130dd270f875800efe8875236d8f513255cf2af`.
- To run the current Gemma Unified checks, use the `unified_render` command under NUM-1.
- The historical Dynamo v1 jail also drops this argument for `TOOLCALLING.streamv1.7-15.exponent` in `dynamo_v1-9.1.0`, `dynamo_v1-9.2.4`, and `dynamo_v1-9.2.8`; expected `{"value":9.0071992547409925e15}`, actual `{}`.

## TODO NUM-3: convert integral decimal and exponent tokens in Dynamo v1 jail

The Dynamo v1 jail leaves integral decimal and exponent tokens as JSON strings for the Qwen3-Coder and MiniMax-M2 schemas. The v2 contract now emits mathematically integral values as JSON numbers, including literal constraints and integer-or-string schemas. Three fractional fallback cases passed in those historical runs.

- Affected families: `qwen3_coder` and `minimax_m2` in each of `dynamo_v1-9.1.0`, `dynamo_v1-9.2.4`, and `dynamo_v1-9.2.8`, for 54 failing family/case/version results (18 per source version).
- Case IDs: `TOOLCALLING.streamv1.7-14.const_decimal`, `TOOLCALLING.streamv1.7-14.const_exponent`, `TOOLCALLING.streamv1.7-14.enum_decimal`, `TOOLCALLING.streamv1.7-14.enum_exponent`, `TOOLCALLING.streamv1.7-14.large_decimal`, `TOOLCALLING.streamv1.7-14.large_exponent`, `TOOLCALLING.streamv1.7-14.negative`, `TOOLCALLING.streamv1.7-14.negative_exponent`, and `TOOLCALLING.streamv1.7-14.zero_underflow`.
- Concrete case: Qwen3-Coder input token `42.0` with schema `{"type":["integer","null"],"const":42}`; expected `{"value":42}`, actual `{"value":"42.0"}`. The exponent form `4.2e1` has the same expected value and is returned as `{"value":"4.2e1"}`. Integer-or-string cases use schema `{"type":["integer","string"]}`.
- Source identities: Dynamo v1 crate `9.1.0`, commit `23bdc23bca16bb14974303ae73fd97d19b0be84d`; crate `9.2.4`, commit `8ff9a8127941a04ba5cd4a0b33678fb2f1045649`; crate `9.2.8`, commit `47ef952237deefe0643f94025272a558f249687d`.

## TODO NUM-4: preserve Muse Glimmer numeric calls in Dynamo v1 jail

The Dynamo v1 jail emits no tool call for any fractional numeric case in Muse Glimmer, so no argument value reaches the caller. This is separate from the number-rounding failures in NUM-1.

- Affected family: `muse_glimmer` in each of `dynamo_v1-9.1.0`, `dynamo_v1-9.2.4`, and `dynamo_v1-9.2.8`, for 21 failing family/case/version results (seven per source version).
- Case IDs: `TOOLCALLING.streamv1.7-15.ordinary`, `TOOLCALLING.streamv1.7-15.round_down`, `TOOLCALLING.streamv1.7-15.round_up`, `TOOLCALLING.streamv1.7-15.quarter`, `TOOLCALLING.streamv1.7-15.exponent`, `TOOLCALLING.streamv1.7-15.small`, and `TOOLCALLING.streamv1.7-15.negative`.
- Concrete case: Muse Glimmer's native numeric call for `{"value":42.5}` with schema `{"type":"object","properties":{"value":{"type":"number"}}}`; expected `{"value":42.5}`, actual assembled calls `[]`.
- The three source commits are listed under NUM-3.

## TODO NUM-5: emit numbers for integer-only GLM schemas

Status: PR #339 fixes this conversion in v2. The original v0.7.21 GLM captures below preserve the historical string results for integer-only schemas. GLM string preference under an integer/string union is separate: the new integral-number probes use integer-only schemas, and the three fractional-string probes retain the union.

- Historical concrete input: bare argument text `42.0` under `{"type":["integer","null"],"const":42}`. Expected `{"value":42.0}`; actual in v0.7.21 was `{"value":"42.0"}`.
- Affected historical Unified cases: all nine integral leaves in the `7-14` family, shown under report alias `7-17`. The v0.7.21 source-backed captures record the string-versus-number differences; candidate tests use an independent decimal oracle to keep the expected values exact.

## Historical captures that could not be measured

These are missing source captures, not parser failures. No result from a different parser build was substituted.

- Unified `dynamo_v2-0.7.7` for `glm47`: the original qualification could not reproduce the recorded source fingerprint. This applicability expansion recovered the matching producer for newly added cases; original unavailable observations remain unchanged.
- Unified `dynamo_v2-0.7.10` for `qwen3`: the recorded producer commit was unavailable locally.
- Stream `dynamo_v2-0.1.11.patch1` for `deepseek_v4`, `harmony`, `harmony_text`, and `qwen3_coder`: the archive retained no producer source identity; the added cases could not be measured.
- Stream `dynamo_v2-0.3.4+current`, `dynamo_v2-0.7.9`, and `dynamo_v2-0.7.16`: the packaging source resolver could not certify these historical producers. The added cases could not be measured.
- Stream `dynamo_v2-0.1.11` and `dynamo_v2-0.7.14`: original archive source fingerprints differ from the released-tag producers. No released build was substituted for the unavailable original build.
- Stream v1 `dynamo_v1-3.0.0` has applicable numeric families but no numeric cases. The archived release result identifies source commit `5ad6b709` and records no `JailedStream`/recorder; the archive also retains no producer identity. The historical capture audit therefore could not run a numeric back-capture, and this release is missing evidence rather than a measured pass or failure.
- Older parser versions with no Unified interface remain outside Unified applicability.

Numeric applicability: the nine integer-valued probes and seven fractional-number probes cover every supported numeric grammar. The three fractional-string probes cover Qwen3-Coder, MiniMax M2, GLM, and MiniMax M3 in legacy streaming, and Beam, GLM, Nemotron v3, and Qwen3-Coder in Unified. Preserve previously authored Qwen/M2 schemas; new GLM/M3 integral-number probes require integer-only schemas when a string-permitting union would select strings. A source-qualified capture records the actual output, including a failure; missing evidence is never a passing result or a reason to exclude an applicable family.
