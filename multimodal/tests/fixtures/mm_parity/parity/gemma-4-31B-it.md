# gemma-4-31B-it

[All models](../PARITY.md). `report.py` writes this page from `gemma-4-31B-it.json` and `notes/gemma-4-31B-it.toml`. Do not edit it.

`google/gemma-4-31B-it` at revision `842da3794e`, 59 cases. Each framework runs each case from the image bytes. Its output is compared with the baseline (HF): `Gemma4Processor`, transformers 5.19.0, `torchvision` backend.

Provenance: Generated on corpus images (transformers 5.19.0, torch 2.14.1). `google/gemma-4-31B`, `google/gemma-4-26B-A4B`, `google/gemma-4-26B-A4B-it`, `google/gemma-4-E2B`, `google/gemma-4-E4B` and their `-it` checkpoints ship the same `processor_config.json` (equal SHA-256) and the same image, start and end token ids in `config.json`, resolve to the same spec, and give the same HF values on all 59 cases.

| framework | same as HF | differs | cannot run |
| --- | ---: | ---: | ---: |
| dynamo-multimodal | 59 | 0 | 0 |
| vLLM | 48 | 11 | 0 |
| llm-multimodal | 3 | 56 | 0 |

The crate gives the same result as HF in 59 of 59 cases.

## Why each framework differs from HF

| framework | difference | cases | why |
| --- | --- | --- | --- |
| vLLM | features | 11 of 56 | On an image with transparency, vLLM puts the image over white when it decodes, where HF's `load_image` drops alpha. |
| llm-multimodal | omits mrope | all 56 | llm-multimodal has no position code, so it gives no M-RoPE fields; Gemma 4 has none. |
| llm-multimodal | features | 19 of 56 | llm-multimodal decodes JPEG with the image crate (the run found no `libturbojpeg.so.0`) where HF's Pillow uses libjpeg-turbo, runs HF's torchvision path also for HF's PIL cases, and does not rotate a PNG whose EXIF orientation is in a text chunk. |
| llm-multimodal | positions | 1 of 56 | On a PNG that keeps its EXIF orientation in a text chunk, HF rotates the image, but llm-multimodal does not read that chunk, so the patch grid is transposed. |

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
| rgb_96x80.png | = | = |  |
| rgb_333x251.jpg | = | = | features |
| rgb_444_120x90.jpg | = | = | features |
| progressive_200x150.jpg | = | = | features |
| cmyk_80x64.jpg | = | = | features |
| exif_orientation6_64x48.jpg | = | = | features |
| rgba_raw_exif6_56x48.png | = | features | features, positions |
| gray_64x64.png | = | = |  |
| gray_90x70.jpg | = | = | features |
| la_40x30.png | = | features |  |
| gray_alpha_noise_84x60.png | = | features |  |
| palette_64x48.png | = | = |  |
| palette_transparency_70x50.png | = | features |  |
| rgba_80x60.png | = | features |  |
| alpha_noise_84x60.png | = | features |  |
| gray16_40x30.png | = | = |  |
| rgb48_40x30.png | = | = |  |
| rgba64_40x30.png | = | features |  |
| animated_48x40.gif | = | = |  |
| transparent_56x56.gif | = | features |  |
| lossy_90x70.webp | = | = |  |
| lossless_alpha_60x40.webp | = | features |  |
| rgb_50x40.bmp | = | = |  |
| rgba_bitfields_56x56.bmp | = | features |  |
| one_1x1.png | = | = |  |
| rgb_3x5.png | = | = |  |
| tiny_10x10.png | = | = |  |
| rgb_300x200.png | = | = |  |
| on_tile_512x512.png | = | = |  |
| large_800x600.jpg | = | = | features |
| rgb_2048x1536.png | = | = |  |
| wide_300x24.png | = | = |  |
| tall_10x1100.png | = | = |  |
| thin_640x3.png | = | = |  |
| tall_2x1000.png | = | = |  |
| thin_3080x1.png | = | = |  |
| aspect_201_4020x20.png | = | = |  |
| two images | = | = |  |
| rgb_2048x1536.png max_soft_tokens 70 | = | = |  |
| rgb_2048x1536.png max_soft_tokens 140 | = | = |  |
| rgb_2048x1536.png max_soft_tokens 560 | = | = |  |
| rgb_2048x1536.png max_soft_tokens 1120 | = | = |  |
| large_800x600.jpg max_soft_tokens 1120 | = | = | features |
| rgb_96x80.png max_soft_tokens 70 | = | = |  |
| thin_3080x1.png max_soft_tokens 70 | = | = |  |
| thin_3080x1.png max_soft_tokens 1120 | = | = |  |
| rgb_96x80.png max_soft_tokens 100 | = | = | = |
| rgb_333x251.jpg pil | = | = | features |
| rgba_80x60.png pil | = | features | features |
| gray16_40x30.png pil | = | = | features |
| one_1x1.png pil | = | = | features |
| large_800x600.jpg pil | = | = | features |
| rgb_2048x1536.png pil | = | = | features |
| tall_10x1100.png pil | = | = | features |
| thin_3080x1.png pil | = | = | features |
| two images pil | = | = | features |
| rgb_2048x1536.png pil max_soft_tokens 1120 | = | = | features |
| truncated_96x80.png | = | = | = |
| garbage.bin | = | = | = |

¹ llm-multimodal: `omits mrope` in every case where it can occur.  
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
