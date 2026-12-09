# mock-ergo

A small synthetic SentencePiece BPE tokenizer for `ErgoTokenizer` tests. It is
trained from the few ASCII and Unicode strings in `generate_ergo_fixture.py`.
Its vocabulary and IDs are synthetic; it contains no checkpoint vocabulary or
model weights.

The 400-piece fixture uses identity normalization, byte fallback, and six Ergo
CONTROL symbols. Tests cover literal marker text, trusted control segments,
special tokens, whitespace, and incremental Unicode decoding.

Regenerate with Python `sentencepiece==0.2.0`:

```bash
python tokenizers/tests/data/sample-models/mock-ergo/generate_ergo_fixture.py
```

The committed fixture lets Rust tests run without Python or model downloads.
This directory is included in the crate package because unit tests embed
`tokenizer.model` with `include_bytes!`.
