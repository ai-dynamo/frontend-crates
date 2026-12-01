# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regenerate the small synthetic SentencePiece fixture; no checkpoint required.

Requires Python sentencepiece==0.2.0. Run from any directory. The fixture models
the tokenizer mechanics only; its vocabulary and IDs are unrelated to BriskGlade.
"""

from io import BytesIO
from pathlib import Path

import sentencepiece as spm

corpus = [
    "hello world boxes café � Unicode 中文 😀",
    "Assistant User System Tool function arguments name city weather",
    " spaces  tabs\t punctuation: {} [] <ctrl3> \\\"-0123456789",
] * 64
output = BytesIO()
spm.SentencePieceTrainer.train(
    sentence_iterator=iter(corpus),
    model_writer=output,
    model_type="bpe",
    vocab_size=400,
    normalization_rule_name="identity",
    add_dummy_prefix=False,
    remove_extra_whitespaces=False,
    byte_fallback=True,
    hard_vocab_limit=False,
    unk_id=3,
    bos_id=2,
    eos_id=1,
    eos_piece="<eos>",
    pad_id=0,
    control_symbols=["<ctrl0>", "<ctrl1>", "<ctrl2>", "<ctrl3>", "<ctrl4>", "<ctrl100>"],
)
Path(__file__).with_name("ergo.model").write_bytes(output.getvalue())
