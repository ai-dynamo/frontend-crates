# Qwen2-VL-2B-Instruct

[All models](../PARITY.md). `report.py` writes this page from `qwen2-vl.json` and `notes/qwen2-vl.toml`. Do not edit it.

`Qwen/Qwen2-VL-2B-Instruct` at revision `895c3a49bc`, 5 cases. Each framework runs each case from the image bytes. Its output is compared with the baseline (HF): `Qwen2VLProcessor`, transformers 5.19.0, `torchvision` backend.

Provenance: Each digest is the SHA-256 of the former `tests/fixtures/qwen_vl/` golden file (transformers 5.12.1). `aten_upscale` uses `rgb_40x40.png` from `aten_multi`, so its pixel values are regenerated.

| framework | same as HF | differs | cannot run |
| --- | ---: | ---: | ---: |
| dynamo-multimodal | 5 | 0 | 0 |
| SGLang | 5 | 0 | 0 |
| vLLM | 5 | 0 | 0 |
| llm-multimodal | 0 | 5 | 0 |

The crate gives the same result as HF in 5 of 5 cases.

## Why each framework differs from HF

| framework | difference | cases | why |
| --- | --- | --- | --- |
| llm-multimodal | omits mrope | all 5 | llm-multimodal has no position code, so it gives no M-RoPE fields. |
| llm-multimodal | features | 2 of 5 | On HF's PIL backend, HF resizes with PIL's bicubic and normalizes in two steps, but llm-multimodal resizes with torch's antialiased bicubic and normalizes in one step. |

Fields: `ids` the expanded prompt, `offsets` the feature spans, `grid` the
patch grid, `shapes` and `features` the pixel values, `mrope` the M-RoPE
positions and delta. `omits`: the framework does not give the field.
`rejects`: the framework refuses an input that HF accepts. `accepts`: the
framework accepts an input that HF refuses. `n/a`: the framework cannot run the
case. Cases: the cases with the difference, of those where it can occur (the
framework runs the case, and HF or the framework gives a value for the field).

<details><summary>Case by case</summary>

| case | dynamo-multimodal | SGLang | vLLM | llm-multimodal ¹ |
| --- | --- | --- | --- | --- |
| aten_downscale | = | = | = |  |
| aten_multi | = | = | = |  |
| aten_upscale | = | = | = |  |
| pil_round | = | = | = | features |
| pil_tall | = | = | = | features |

¹ llm-multimodal: `omits mrope` in every case where it can occur.  
A cell lists the differences that are not in its column's note. A blank cell has only the note's differences. `=`: the same as HF. `gap`: a known gap of the crate.

</details>

<details><summary>Versions and code paths</summary>

| framework | version | libraries | source | omits |
| --- | --- | --- | --- | --- |
| HF | 5.19.0 | transformers 5.19.0, torch 2.14.1+cu130, torchvision 0.29.2+cu132, pillow 12.3.0, numpy 2.3.5 | AutoProcessor(text, images=load_image(bytes)), and Qwen2-VL's get_rope_index when config.json has an mrope_section | - |
| SGLang | 0.5.24.dev1101+ga2ffd2146 (a2ffd21469) | transformers 5.19.0, torch 2.14.1+cu130, torchvision 0.29.2+cu132, pillow 12.3.0, numpy 2.3.5 | process_mm_data_async(image bytes, token ids) on the CPU, PIL decode | - |
| vLLM | 0.34.0rc1.dev156+g4e3463c87 | transformers 5.22.2, torch 2.14.0+cu130, torchvision 0.29.0+cu130, pillow 13.0.0, numpy 2.3.5 | vLLM MediaConnector.fetch_image (ImageMediaIO) on base64 data URLs, then MULTIMODAL_REGISTRY.create_processor(ModelConfig(dtype=float32, mm_device_do_normalize=False)).apply on the token prompt with per-request mm_processor_kwargs (pil backend: use_fast=False), then the model class's get_mrope_input_positions | - |
| llm-multimodal | 1.15.0 | llm-multimodal 1.15.0, harness_sha256 6e1b5768a99780bdd2fa29fe6a065a9323b4a2ad2944f3c00cbb478f5a53d441 | ModelRegistry::lookup -> qwen_vl.vision_processor(image processor config + image_kwargs) -> MediaConnector::fetch_image(InlineBytes, KeepAlpha) -> ImageFrame::image -> preprocess -> prompt_replacements_for + placeholder splice; qwen_vl uses resize_bicubic_torch_aa for every backend; JPEG via image crate (no libturbojpeg.so.0), WebP via libwebp 1.3.2 | mrope_sha256, mrope_delta |
| dynamo-multimodal | 0.2.12 | - | tests/mm_parity.rs through the public API | - |

</details>
