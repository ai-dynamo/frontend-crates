# Qwen3-Omni-30B-A3B-Instruct

[All models](../PARITY.md). `report.py` writes this page from `qwen3-omni.json` and `notes/qwen3-omni.toml`. Do not edit it.

`Qwen/Qwen3-Omni-30B-A3B-Instruct` at revision `26291f7938`, 13 cases. Each framework runs each case from the image bytes. Its output is compared with the baseline (HF): `Qwen3OmniMoeProcessor`, transformers 5.19.0, `torchvision` backend.

| framework | same as HF | differs | cannot run |
| --- | ---: | ---: | ---: |
| dynamo-multimodal | 12 | 1 | 0 |
| llm-multimodal | 0 | 0 | 13 |

The crate gives the same result as HF in 12 of 13 cases; 1 case is a known gap.

## Why each framework differs from HF

| framework | difference | cases | why |
| --- | --- | --- | --- |
| llm-multimodal | n/a | all 13 | The llm-multimodal harness reads `tokenizer.json`, which the Qwen3-Omni checkpoint does not have, so no case runs. |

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
| llm-multimodal | 1.15.0 | llm-multimodal 1.15.0, harness_sha256 b5ae4f91ba1c36009d85235f9cddd2d8f02eee00bd1a4be91c68675966925286 | llm-multimodal ModelRegistry (setup failed) | mrope_sha256, mrope_delta |
| dynamo-multimodal | 0.2.24 | - | tests/mm_parity.rs through the public API | - |

</details>
