# Model-bound token parser contracts

`ergo.json` is independently authored evidence for the admitted-piece interface,
which accepts exact bytes released by the frontend's decoder and stop filter.
Ordinary token IDs in these fixtures are opaque; ID 35791 is the actual `boxes`
token, admitted as `b` after a stop inside that token. Framing IDs come from the
BriskGlade checkpoint's validated SentencePiece CONTROL pieces. The fixture does
not contain a tokenizer or model weights.

The normal Unified report's text fixtures cannot express this interface: decoding
Ergo CONTROL IDs loses the boundaries, while encoding their literal spellings
does not produce CONTROL IDs. These cases therefore run in the named Ergo token
contract integration test and are not represented as measured report columns.
The context-free family registry deliberately cannot construct an Ergo parser.

Applicability was checked against every registered family: DeepSeek V4/V4.1,
Gemma4, GLM47, Hermes, Qwen3/Nemotron V3, MiniMax M3, Muse Glimmer/Spark, Beam,
Kimi K2/K3, Mistral4, and Harmony. The first fourteen use other native framing and
have no admitted-piece interface; Harmony uses its own fixed token vocabulary
and does not expose this model-bound CONTROL protocol. Their existing shared
Unified cases remain the evidence for ordinary reasoning, calls and EOF recovery.
These Ergo-specific IDs test the identity/byte seam, rather than introducing new
shared behavior or claiming missing peer captures.

| ID | Contract |
| --- | --- |
| `ergo-token-control-vs-literal` | Only CONTROL identities switch channels; printable marker text stays visible, in order. |
| `ergo-token-stop-inside-token` | Already-trimmed bytes cannot be reconstructed by decoding a retained full token ID. |
| `ergo-token-complete-call` | A closed call becomes one validated call and the interaction close stays hidden. |
| `ergo-token-disabled-tools` | Disabled tool parsing exposes the payload as ordinary text. |
| `ergo-token-incomplete-call-eof` | EOF exposes the incomplete payload without invented framing. |
| `ergo-token-literal-replacement-character` | A valid U+FFFD is visible immediately, independently of native parser buffering. |
