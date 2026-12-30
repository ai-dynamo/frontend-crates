<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Third-Party Attributions

This file lists third-party open-source code that has been incorporated into the crates in this repository, along with the upstream copyright and license terms required for redistribution.

The attributions below are mandatory under the licenses of the upstream projects. They are reproduced here in addition to the inline attribution notices in the affected source files (see e.g. [`protocols/src/lib.rs`](protocols/src/lib.rs) and [`protocols/Cargo.toml`](protocols/Cargo.toml)).

For all *transitive* third-party crates pulled in as `Cargo.toml` `[dependencies]` but not vendored into this repository, license metadata is published as part of each crate's release metadata on crates.io and the standard Cargo-ecosystem tools (`cargo about`, `cargo deny`, `cargo license`) can enumerate them locally. Only code physically present in this tree appears below.

---

## `dynamo-multimodal` — GLM image processing adapted from SGLang

`multimodal/src/models/glm5_next/image.rs`,
`multimodal/src/image/decode/smart.rs`, and the GLM pixel parity tests and
fixtures are adapted from [SGLang PR #46563](https://github.com/sgl-project/sglang/pull/46563)
at commit `916577f5450a0475807c3a07b0b5b8377708935c`, authored by Kan Wu
and Zhihan Guo. The image path mirrors transformers' `Glm5NextImageProcessor`
and SGLang's `smart_to_rgb`. SGLang and transformers are distributed under
Apache License, Version 2.0, reproduced in this repository's `LICENSE`.

---

## `dynamo-multimodal` — the parity image corpus adapted from SGLang

The image recipes of `multimodal/tests/fixtures/mm_parity/corpus.py` for the
files that SGLang's corpus has at the commits below are adapted from SGLang's
`rust/sglang-processor/tests/scripts/generate_mm_parity.py`: the format corpus
at commit `a2ffd214696ea7144d3c237133a15df3315d900b`, and the transparent GIF,
the PNG with an EXIF text profile and the BMP with an alpha bitmask at
[SGLang PR #46563](https://github.com/sgl-project/sglang/pull/46563) commit
`916577f5450a0475807c3a07b0b5b8377708935c`. SGLang is distributed under
Apache License, Version 2.0, reproduced in this repository's `LICENSE`.

---

## `dynamo-multimodal` — Kimi-K3 image processing adapted from SGLang

The composite, normalize and patchify code in
`multimodal/src/models/kimi_k3.rs` is adapted from
[SGLang PR #34188](https://github.com/sgl-project/sglang/pull/34188) at commit
`bd09a3d36c2f306773e459bfe6d74c02045ac3a6`, authored by Kan Wu. The Kimi-K3
adapters of `multimodal/tests/fixtures/mm_parity/families/kimi_k3.py` (the
`KimiK3ImageProcessor` CPU path and the size header's `text_table`) are
adapted from SGLang's
`rust/sglang-processor/tests/scripts/generate_mm_parity.py` at commit
`a2ffd214696ea7144d3c237133a15df3315d900b`. The image path mirrors the
Kimi-K3 checkpoint's `kimi_k3_vision_processing.py` and `media_utils.py`.
SGLang is distributed under Apache License, Version 2.0, reproduced in this
repository's `LICENSE`.

---

## `dynamo-multimodal` — DSV4.1 geometry adapted from SGLang

The geometry math in `multimodal/src/models/deepseek_v41.rs` is adapted from
SGLang's `python/sglang/srt/multimodal/deepseek_v41_image_processing.py` at
commit `ffac53d779c08dcdab2d07e5e2a41dba83f0e65c`.

- **Project**: [SGLang](https://github.com/sgl-project/sglang)
- **Source**: [Pinned image processor](https://github.com/sgl-project/sglang/blob/ffac53d779c08dcdab2d07e5e2a41dba83f0e65c/python/sglang/srt/multimodal/deepseek_v41_image_processing.py)
- **License**: [Apache License, Version 2.0](https://github.com/sgl-project/sglang/blob/ffac53d779c08dcdab2d07e5e2a41dba83f0e65c/LICENSE), also reproduced in this repository's `LICENSE`.

The Rust adaptation adds configuration and input validation, checked output
dimensions, typed geometry results, and Python-derived parity fixtures.

---

## `dynamo-multimodal` — split-four RGB resize adapted from llm-multimodal

The split-four width pass in `multimodal/src/image/resize/split_four.rs` is
adapted from `avx2::h_split_fours` in llm-multimodal 2.0.2
(`crates/multimodal/src/vision/transforms.rs` at commit
`d0fcf33def93327e270066723add8d1ba8faa71c`).

- **Project**: [smg](https://github.com/smg-project/smg)
- **Source**: [Pinned transforms](https://github.com/smg-project/smg/blob/d0fcf33def93327e270066723add8d1ba8faa71c/crates/multimodal/src/vision/transforms.rs)
- **License**: Apache License, Version 2.0, reproduced in this repository's `LICENSE`.

The Rust adaptation keeps this crate's resize bounds, 22-bit coefficients and
the u8 rounding between the two passes.

---

## `dynamo-multimodal` — Nemotron size math adapted from SGLang, vLLM and the model's processor

The tile size math in `multimodal/src/models/nemotron_vl.rs` is adapted from
SGLang's `python/sglang/srt/multimodal/internvl_utils.py` at commit
`a2ffd214696ea7144d3c237133a15df3315d900b` (`tile_rule = native_round`), and from
`image_processing_nemotron_h_omni.py` of
`nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16` at revision
`fb0ee0bc6b3f70342afd8d84cb80dbadbaa8a1fe` (`tile_rule = closest_patch`). The strict request
budget and the inline video prompt (Nemotron 3 Nano Omni) are adapted from vLLM's
`vllm/transformers_utils/processors/nano_nemotron_vl.py` at `v0.34.0`
(commit `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`). `evs_retained_tokens` in
`multimodal/src/video.rs` is adapted from `compute_retained_tokens_count`, which
that file calls.

- **Project**: [SGLang](https://github.com/sgl-project/sglang)
- **Source**: [Pinned size helpers](https://github.com/sgl-project/sglang/blob/a2ffd214696ea7144d3c237133a15df3315d900b/python/sglang/srt/multimodal/internvl_utils.py)
- **License**: [Apache License, Version 2.0](https://github.com/sgl-project/sglang/blob/a2ffd214696ea7144d3c237133a15df3315d900b/LICENSE), also reproduced in this repository's `LICENSE`.

- **Project**: [NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16)
- **Source**: [Pinned image processor](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16/blob/fb0ee0bc6b3f70342afd8d84cb80dbadbaa8a1fe/image_processing_nemotron_h_omni.py)
- **License**: Apache License, Version 2.0, as the header of that file states; also reproduced in this repository's `LICENSE`.

- **Project**: [vLLM](https://github.com/vllm-project/vllm)
- **Source**: [Pinned dynamic-resolution tiler](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/transformers_utils/processors/nano_nemotron_vl.py)
- **License**: [Apache License, Version 2.0](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/LICENSE), also reproduced in this repository's `LICENSE`.

The Rust adaptation adds spec validation, checked output dimensions, a
fail-closed limit where Python's integer division is not an `f64` division,
and Python-derived parity fixtures.

---

## `dynamo-protocols` — based on `async-openai`

The `dynamo-protocols` crate is a derivative work of [`async-openai`](https://github.com/64bit/async-openai) by Himanshu Neema. The OpenAI request/response type hierarchy in this crate originated from that project and has been extended and modified for inference-serving use cases.

### Upstream Project

- **Project**: `async-openai`
- **Source**: https://github.com/64bit/async-openai
- **Version originated from**: 0.34
- **Original Copyright**: Copyright (c) 2022 Himanshu Neema
- **License**: MIT

### Upstream License Text

```
MIT License

Copyright (c) 2022 Himanshu Neema

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### NVIDIA Modifications

NVIDIA's modifications are licensed under the Apache License, Version 2.0. They include, but are not limited to:

- Inference-serving extensions (`nvext` request/response fields, agent-context metadata, streaming control hooks).
- Anthropic Messages API request/response types.
- Additional impls for serialization, validation, and error handling tailored to multi-backend inference serving.

The resulting `dynamo-protocols` crate is therefore distributed under the dual license **Apache-2.0 AND MIT** — Apache-2.0 covers the NVIDIA-authored modifications, and MIT covers the portions derived from `async-openai`.

---

## Other Crates

`dynamo-tokenizers` and `dynamo-parsers` are NVIDIA-authored and contain no vendored third-party source. All third-party code consumed by these crates is loaded at build time as standard Cargo dependencies and is governed solely by those upstream crates' own licenses (recorded in each crate's `Cargo.toml` metadata).
