# GLM-5.3-Flash

[All models](../PARITY.md). `report.py` writes this page from `glm-5.3-flash.json` and `notes/glm-5.3-flash.toml`. Do not edit it.

`zai-org/GLM-5.3-Flash` at revision `46a050bec1`, 26 cases. Each framework runs each case from the image bytes. Its output is compared with the baseline (HF): `Glm5NextProcessor`, transformers 5.19.0, `torchvision` backend.

Provenance: SGLang's values of every case are byte-identical to `rust/sglang-processor/tests/fixtures/mm_parity/glm-5.3-flash.json` of SGLang PR #46563 at `916577f5`. `generate.py` reproduces them at SGLang `a2ffd21469`.

| framework | same as HF | differs | cannot run |
| --- | ---: | ---: | ---: |
| dynamo-multimodal | 0 | 26 | 0 |
| SGLang | 0 | 26 | 0 |
| vLLM | 19 | 7 | 0 |
| llm-multimodal | 0 | 26 | 0 |

The crate gives the same result as SGLang in 26 of 26 cases.

## Why each framework differs from HF

| framework | difference | cases | why |
| --- | --- | --- | --- |
| dynamo-multimodal | mrope | all 26 | The crate gives M-RoPE positions by GLM-4V's rule, but the model reads 1-D positions, so these positions have no effect. |
| dynamo-multimodal | features | 7 of 26 | On an image with transparency, the crate puts the image over dark gray, light gray or white, chosen from the edge pixels, where HF's `load_image` drops alpha. |
| SGLang | mrope | all 26 | SGLang gives M-RoPE positions by GLM-4V's rule, but the model reads 1-D positions, so these positions have no effect. |
| SGLang | features | 7 of 26 | On an image with transparency, SGLang puts the image over dark gray, light gray or white, chosen from the edge pixels, where HF's `load_image` drops alpha. |
| vLLM | features | 7 of 26 | On an image with transparency, vLLM puts the image over white when it decodes, where HF's `load_image` drops alpha. |
| llm-multimodal | features | 22 of 25 | llm-multimodal resizes with a PIL-style bicubic and normalizes in one step on both backends, where HF resizes with torch by default and normalizes in two steps on its PIL backend. |
| llm-multimodal | omits mrope | all 25 | llm-multimodal has no position code, so it gives no M-RoPE fields. |
| llm-multimodal | grid | 1 of 25 | On a PNG that keeps its EXIF orientation in a text chunk, HF rotates the image, but llm-multimodal does not read that chunk. |
| llm-multimodal | rejects | 1 of 26 | llm-multimodal refuses an aspect ratio above 200:1, a limit from Qwen's smart_resize that HF's GLM processor does not have. |

Fields: `ids` the expanded prompt, `offsets` the feature spans, `grid` the
patch grid, `shapes` and `features` the pixel values, `mrope` the M-RoPE
positions and delta. `omits`: the framework does not give the field.
`rejects`: the framework refuses an input that HF accepts. `accepts`: the
framework accepts an input that HF refuses. `n/a`: the framework cannot run the
case. Cases: the cases with the difference, of those where it can occur (the
framework runs the case, and HF or the framework gives a value for the field).

<details><summary>Case by case</summary>

| case | dynamo-multimodal ¹ | SGLang ² | vLLM | llm-multimodal ³ |
| --- | --- | --- | --- | --- |
| rgb_96x80.png |  |  | = | features |
| rgb_333x251.jpg |  |  | = | features |
| rgb_444_120x90.jpg |  |  | = | features |
| progressive_200x150.jpg |  |  | = | features |
| cmyk_80x64.jpg |  |  | = | features |
| exif_orientation6_64x48.jpg |  |  | = | features |
| gray_64x64.png |  |  | = | features |
| rgba_80x60.png | features | features | features | features |
| palette_transparency_70x50.png | features | features | features |  |
| gray16_40x30.png |  |  | = | features |
| animated_48x40.gif |  |  | = | features |
| lossy_90x70.webp |  |  | = | features |
| lossless_alpha_60x40.webp | features | features | features | features |
| transparent_56x56.gif | features | features | features |  |
| rgba_raw_exif6_56x48.png | features | features | features | features, grid |
| rgb_50x40.bmp |  |  | = | features |
| rgba_bitfields_56x56.bmp | features | features | features |  |
| tiny_10x10.png |  |  | = | features |
| large_800x600.jpg |  |  | = | features |
| aspect_201_4020x20.png |  |  | = | rejects |
| tiny_10x10.png pil |  |  | = | features |
| rgb_333x251.jpg pil |  |  | = | features |
| rgba_80x60.png pil | features | features | features | features |
| large_800x600.jpg pil |  |  | = | features |
| two images |  |  | = | features |
| pixel overrides |  |  | = | features |

¹ dynamo-multimodal: `mrope` in every case where it can occur.  
² SGLang: `mrope` in every case where it can occur.  
³ llm-multimodal: `omits mrope` in every case where it can occur.  
A cell lists the differences that are not in its column's note. A blank cell has only the note's differences. `=`: the same as HF. `gap`: a known gap of the crate.

</details>

<details><summary>Versions and code paths</summary>

| framework | version | libraries | source | omits |
| --- | --- | --- | --- | --- |
| HF | 5.19.0 | transformers 5.19.0, torch 2.14.1+cu130, torchvision 0.29.2+cu132, pillow 12.3.0, numpy 2.3.5 | AutoProcessor(text, images=load_image(bytes)), and Qwen2-VL's get_rope_index when config.json has an mrope_section | - |
| SGLang | 0.5.24.dev1101+ga2ffd2146 (a2ffd21469) | transformers 5.19.0, torch 2.14.1+cu130, torchvision 0.29.2+cu132, pillow 12.3.0, numpy 2.3.5 | process_mm_data_async(image bytes, token ids) on the CPU, PIL decode | - |
| vLLM | 0.34.0rc1.dev156+g4e3463c87 | transformers 5.22.2, torch 2.14.0+cu130, torchvision 0.29.0+cu130, pillow 13.0.0, numpy 2.3.5 | vLLM MediaConnector.fetch_image (ImageMediaIO) on base64 data URLs, then MULTIMODAL_REGISTRY.create_processor(ModelConfig(dtype=float32, mm_device_do_normalize=False)).apply on the token prompt with per-request mm_processor_kwargs (pil backend: use_fast=False), then the model class's get_mrope_input_positions | - |
| llm-multimodal | 1.15.0 | llm-multimodal 1.15.0, harness_sha256 6e1b5768a99780bdd2fa29fe6a065a9323b4a2ad2944f3c00cbb478f5a53d441 | ModelRegistry::lookup -> glm53_flash.vision_processor(image processor config + image_kwargs) -> MediaConnector::fetch_image(InlineBytes, KeepAlpha) -> ImageFrame::image -> preprocess -> prompt_replacements_for + placeholder splice; glm53_flash uses resize_bicubic_pil_rgb for every backend; JPEG via image crate (no libturbojpeg.so.0), WebP via libwebp 1.3.2 | mrope_sha256, mrope_delta |
| dynamo-multimodal | 0.2.22 | - | tests/mm_parity.rs through the public API | - |

</details>
