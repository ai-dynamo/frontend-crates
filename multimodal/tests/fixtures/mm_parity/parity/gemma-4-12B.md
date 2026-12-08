# gemma-4-12B

[All models](../PARITY.md). `report.py` writes this page from `gemma-4-12B.json` and `notes/gemma-4-12B.toml`. Do not edit it.

`google/gemma-4-12B` at revision `1a2c772939`, 49 cases. Each framework runs each case from the image bytes. Its output is compared with the baseline (HF): `Gemma4UnifiedProcessor`, transformers 5.19.0, `torchvision` backend.

Provenance: Generated on corpus images (transformers 5.19.0, torch 2.14.1). The cases are those of `gemma-4-31B-it.json` without the PIL cases. `google/gemma-4-12B-it` ships the same `processor_config.json` (equal SHA-256) and token ids in `config.json`, resolves to the same spec, and gives the same HF values on all 49 cases.

| framework | same as HF | differs | cannot run |
| --- | ---: | ---: | ---: |
| dynamo-multimodal | 49 | 0 | 0 |
| vLLM | 39 | 10 | 0 |
| llm-multimodal | 3 | 46 | 0 |

The crate gives the same result as HF in 49 of 49 cases.

## Why each framework differs from HF

| framework | difference | cases | why |
| --- | --- | --- | --- |
| vLLM | features | 10 of 46 | On an image with transparency, vLLM puts the image over white when it decodes, where HF's `load_image` drops alpha. |
| llm-multimodal | features, shapes, positions | all 46 | llm-multimodal gives Gemma 4 12B the 16-pixel patches of Gemma 4 31B (`[1, 2520, 768]`), where HF's `Gemma4UnifiedImageProcessor` merges each 3x3 group into one 48-pixel patch (`[1, 280, 6912]`). |
| llm-multimodal | omits mrope | all 46 | llm-multimodal has no position code, so it gives no M-RoPE fields; Gemma 4 has none. |

Fields: `ids` the expanded prompt, `offsets` the feature spans, `grid` the
patch grid, `shapes` and `features` the pixel values, `mrope` the M-RoPE
positions and delta. `omits`: the framework does not give the field.
`rejects`: the framework refuses an input that HF accepts. `accepts`: the
framework accepts an input that HF refuses. `n/a`: the framework cannot run the
case. Cases: the cases with the difference, of those where it can occur (the
framework runs the case, and HF or the framework gives a value for the field).

<details><summary>Case by case</summary>

| case | dynamo-multimodal | vLLM | llm-multimodal ¹ |
| --- | --- | --- | --- |
| rgb_96x80.png | = | = | features |
| rgb_333x251.jpg | = | = | features |
| rgb_444_120x90.jpg | = | = | features |
| progressive_200x150.jpg | = | = | features |
| cmyk_80x64.jpg | = | = | features |
| exif_orientation6_64x48.jpg | = | = | features |
| rgba_raw_exif6_56x48.png | = | features | features |
| gray_64x64.png | = | = | features |
| gray_90x70.jpg | = | = | features |
| la_40x30.png | = | features | features |
| gray_alpha_noise_84x60.png | = | features | features |
| palette_64x48.png | = | = | features |
| palette_transparency_70x50.png | = | features | features |
| rgba_80x60.png | = | features | features |
| alpha_noise_84x60.png | = | features | features |
| gray16_40x30.png | = | = | features |
| rgb48_40x30.png | = | = | features |
| rgba64_40x30.png | = | features | features |
| animated_48x40.gif | = | = | features |
| transparent_56x56.gif | = | features | features |
| lossy_90x70.webp | = | = | features |
| lossless_alpha_60x40.webp | = | features | features |
| rgb_50x40.bmp | = | = | features |
| rgba_bitfields_56x56.bmp | = | features | features |
| one_1x1.png | = | = |  |
| rgb_3x5.png | = | = | features |
| tiny_10x10.png | = | = | features |
| rgb_300x200.png | = | = | features |
| on_tile_512x512.png | = | = | features |
| large_800x600.jpg | = | = | features |
| rgb_2048x1536.png | = | = | features |
| wide_300x24.png | = | = | features |
| tall_10x1100.png | = | = | features |
| thin_640x3.png | = | = | features |
| tall_2x1000.png | = | = | features |
| thin_3080x1.png | = | = | features |
| aspect_201_4020x20.png | = | = | features |
| two images | = | = | features |
| rgb_2048x1536.png max_soft_tokens 70 | = | = | features |
| rgb_2048x1536.png max_soft_tokens 140 | = | = | features |
| rgb_2048x1536.png max_soft_tokens 560 | = | = | features |
| rgb_2048x1536.png max_soft_tokens 1120 | = | = | features |
| large_800x600.jpg max_soft_tokens 1120 | = | = | features |
| rgb_96x80.png max_soft_tokens 70 | = | = | features |
| thin_3080x1.png max_soft_tokens 70 | = | = | features |
| thin_3080x1.png max_soft_tokens 1120 | = | = | features |
| rgb_96x80.png max_soft_tokens 100 | = | = | = |
| truncated_96x80.png | = | = | = |
| garbage.bin | = | = | = |

¹ llm-multimodal: `shapes, positions, omits mrope` in every case where it can occur.  
A cell lists the differences that are not in its column's note. A blank cell has only the note's differences. `=`: the same as HF. `gap`: a known gap of the crate.

</details>

<details><summary>Versions and code paths</summary>

| framework | version | libraries | source | omits |
| --- | --- | --- | --- | --- |
| HF | 5.19.0 | transformers 5.19.0, torch 2.14.1+cu130, torchvision 0.29.2+cu132, pillow 12.3.0, numpy 2.3.5 | AutoProcessor(text, images=load_image(bytes)), the prompt without added special tokens; each image's slice of pixel_values and image_position_ids | - |
| vLLM | 0.34.0rc1.dev156+g4e3463c87 | transformers 5.22.2, torch 2.14.0+cu130, torchvision 0.29.0+cu130, pillow 13.0.0, numpy 2.3.5 | vLLM MediaConnector.fetch_image (ImageMediaIO) on base64 data URLs, then MULTIMODAL_REGISTRY.create_processor(ModelConfig(dtype=float32, mm_device_do_normalize=False)).apply on the token prompt with per-request mm_processor_kwargs (pil backend: use_fast=False), then the model class's get_mrope_input_positions | - |
| llm-multimodal | 1.15.0 | llm-multimodal 1.15.0, harness_sha256 6e1b5768a99780bdd2fa29fe6a065a9323b4a2ad2944f3c00cbb478f5a53d441 | ModelRegistry::lookup -> gemma4.vision_processor(image processor config + image_kwargs) -> MediaConnector::fetch_image(InlineBytes, KeepAlpha) -> ImageFrame::image -> preprocess -> prompt_replacements_for + placeholder splice; gemma4 uses resize_bicubic_torch_aa for every backend; JPEG via image crate (no libturbojpeg.so.0), WebP via libwebp 1.3.2 | mrope_sha256, mrope_delta |
| dynamo-multimodal | 0.2.39 | - | tests/mm_parity.rs through the public API | - |

</details>
