# Qwen3-Omni-30B-A3B-Instruct

[All models](../PARITY.md). `report.py` writes this page from `qwen3-omni.json` and `notes/qwen3-omni.toml`. Do not edit it.

`Qwen/Qwen3-Omni-30B-A3B-Instruct` at revision `26291f7938`, 15 cases. Each framework runs each case from the image bytes. Its output is compared with the baseline (HF): `Qwen3OmniMoeProcessor`, transformers 5.19.0, `torchvision` backend.

Provenance: Regenerated on corpus images at revision `26291f79` (transformers 5.19.0, Pillow 12.3.0, `torchvision` backend). The M-RoPE values come from the thinker's `get_rope_index` on the meta device. The table has no SGLang or vLLM column.

| framework | same as HF | differs | cannot run |
| --- | ---: | ---: | ---: |
| dynamo-multimodal | 13 | 2 | 0 |
| llm-multimodal | 0 | 0 | 15 |

The crate gives the same result as HF in 13 of 15 cases; 2 cases are known gaps.

## Why each framework differs from HF

| framework | difference | cases | why |
| --- | --- | --- | --- |
| llm-multimodal | n/a | all 15 | The llm-multimodal harness reads `tokenizer.json`, which the Qwen3-Omni checkpoint does not have, so no case runs. |

Fields: `ids` the expanded prompt, `offsets` the feature spans, `grid` the
patch grid, `shapes` and `features` the pixel values, `mrope` the M-RoPE
positions and delta. `omits`: the framework does not give the field.
`rejects`: the framework refuses an input that HF accepts. `accepts`: the
framework accepts an input that HF refuses. `n/a`: the framework cannot run the
case. Cases: the cases with the difference, of those where it can occur (the
framework runs the case, and HF or the framework gives a value for the field).

## Known gaps of the crate

| cases | why |
| --- | --- |
| `exif_orientation6_64x48.jpg` | Dynamo's Qwen-VL decode is decode_rgb, which keeps the stored orientation, as SGLang does; transformers' load_image and vLLM apply the EXIF orientation |
| `bmp16_565_50x40.bmp` | Dynamo's decode rounds the 5-bit and 6-bit fields; Pillow truncates them |

<details><summary>Case by case</summary>

| case | dynamo-multimodal |
| --- | --- |
| rgb_96x80.png | = |
| rgb_333x251.jpg | = |
| large_800x600.jpg | = |
| rgba_80x60.png | = |
| palette_transparency_70x50.png | = |
| exif_orientation6_64x48.jpg | gap |
| tall_10x1100.png | = |
| wide_300x24.png | = |
| gray_64x64.png | = |
| lossy_90x70.webp | = |
| bmp16_565_50x40.bmp | gap |
| animated_lossless_blend_48x40.webp | = |
| tight bounds | = |
| upscale | = |
| two images | = |

Not shown, because they run no case: llm-multimodal.  
A cell lists the differences that are not in its column's note. A blank cell has only the note's differences. `=`: the same as HF. `gap`: a known gap of the crate.

</details>

<details><summary>Versions and code paths</summary>

| framework | version | libraries | source | omits |
| --- | --- | --- | --- | --- |
| HF | 5.19.0 | transformers 5.19.0, torch 2.14.1+cu130, torchvision 0.29.1+cu130, pillow 12.3.0, numpy 2.3.5 | AutoProcessor(text, images=load_image(bytes)), and the get_rope_index of Qwen3OmniMoeThinkerForConditionalGeneration on the meta device | - |
| llm-multimodal | 1.15.0 | llm-multimodal 1.15.0, harness_sha256 6e1b5768a99780bdd2fa29fe6a065a9323b4a2ad2944f3c00cbb478f5a53d441 | llm-multimodal ModelRegistry (setup failed) | mrope_sha256, mrope_delta |
| dynamo-multimodal | 0.2.25 | - | tests/mm_parity.rs through the public API | - |

</details>
