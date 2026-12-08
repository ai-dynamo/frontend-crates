# Mistral-Large-4-1T-A52B

[All models](../PARITY.md). `report.py` writes this page from `mistral-large-4.json` and `notes/mistral-large-4.toml`. Do not edit it.

`mistralai/Mistral-Large-4-1T-A52B` at revision `af26e7869a`, 41 cases. Each framework runs each case from the image bytes. Its output is compared with the baseline (HF): `PixtralProcessor`, transformers 5.19.0, `torchvision` backend.

Provenance: Regenerated on corpus images from the former `tests/fixtures/pixtral/` cases (transformers 5.19.0). The HF adapter gives that fixture's values on its own inputs, except the EXIF image: `load_image` applies the orientation, which the former loader did not. The `vllm` column runs vLLM's HF `PixtralProcessor` path; vLLM's mistral-common mode, which gives other grids for some sizes, is not in the table.

| framework | same as HF | differs | cannot run |
| --- | ---: | ---: | ---: |
| dynamo-multimodal | 38 | 3 | 0 |
| SGLang | 0 | 0 | 41 |
| vLLM | 32 | 9 | 0 |
| llm-multimodal | 0 | 0 | 41 |

The crate gives the same result as HF in 38 of 41 cases; 3 cases are known gaps.

## Why each framework differs from HF

| framework | difference | cases | why |
| --- | --- | --- | --- |
| SGLang | n/a | all 41 | SGLang reads the config with transformers 5.19.0, which does not know the model type `mistral_large4`. |
| vLLM | features | 8 of 37 | On an image with transparency, vLLM puts the image over white when it decodes, where HF's `load_image` drops alpha. |
| vLLM | rejects | 1 of 38 | With two images and one `[IMG]`, vLLM refuses the request, where HF expands the one `[IMG]` and returns the pixels of both. |
| llm-multimodal | n/a | all 41 | llm-multimodal 1.15.0 has no Pixtral or Mistral spec in its model registry. |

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
| `exif_orientation6_64x48.jpg`, `rgba_raw_exif6_56x48.png` | Dynamo's Pixtral decode is decode_rgb, which keeps the stored orientation; transformers' load_image applies the EXIF orientation |
| `two images, one [IMG]` | Dynamo refuses a prompt with fewer [IMG] than images |

<details><summary>Case by case</summary>

| case | dynamo-multimodal | vLLM |
| --- | --- | --- |
| rgb_96x80.png | = | = |
| rgb_333x251.jpg | = | = |
| rgb_444_120x90.jpg | = | = |
| progressive_200x150.jpg | = | = |
| cmyk_80x64.jpg | = | = |
| exif_orientation6_64x48.jpg | gap | = |
| gray_64x64.png | = | = |
| rgba_80x60.png | = | features |
| palette_transparency_70x50.png | = | features |
| gray16_40x30.png | = | = |
| animated_48x40.gif | = | = |
| lossy_90x70.webp | = | = |
| lossless_alpha_60x40.webp | = | features |
| transparent_56x56.gif | = | features |
| rgba_raw_exif6_56x48.png | gap | features |
| rgb_50x40.bmp | = | = |
| rgba_bitfields_56x56.bmp | = | features |
| tiny_10x10.png | = | = |
| large_800x600.jpg | = | = |
| aspect_201_4020x20.png | = | = |
| gray_alpha_noise_84x60.png | = | features |
| rgb_56x56.png | = | = |
| rgb_2048x1536.png | = | = |
| thin_640x3.png | = | = |
| tiny_10x10.png pil | = | = |
| rgb_56x56.png pil | = | = |
| rgb_96x80.png pil | = | = |
| rgb_333x251.jpg pil | = | = |
| rgba_80x60.png pil | = | features |
| large_800x600.jpg pil | = | = |
| aspect_201_4020x20.png pil | = | = |
| rgb_2048x1536.png pil | = | = |
| thin_640x3.png pil | = | = |
| two images | = | = |
| two images pil | = | = |
| three one-row images | = | = |
| three one-row images pil | = | = |
| two images, one [IMG] | gap | rejects |
| truncated_96x80.png | = | = |
| garbage.bin | = | = |
| thin_3080x1.png | = | = |

Not shown, because they run no case: SGLang, llm-multimodal.  
A cell lists the differences that are not in its column's note. A blank cell has only the note's differences. `=`: the same as HF. `gap`: a known gap of the crate.

</details>

<details><summary>Versions and code paths</summary>

| framework | version | libraries | source | omits |
| --- | --- | --- | --- | --- |
| HF | 5.19.0 | transformers 5.19.0, torch 2.14.1+cu130, torchvision 0.29.2+cu132, pillow 12.3.0, numpy 2.3.5 | AutoProcessor(text, images=load_image(bytes)), and Qwen2-VL's get_rope_index when config.json has an mrope_section | - |
| SGLang | 0.5.24.dev1101+ga2ffd2146 (a2ffd21469) | transformers 5.19.0, torch 2.14.1+cu130, torchvision 0.29.2+cu132, pillow 12.3.0, numpy 2.3.5 | process_mm_data_async(image bytes, token ids) on the CPU, PIL decode | - |
| vLLM | 0.34.0rc1.dev156+g4e3463c87 | transformers 5.22.2, torch 2.14.0+cu130, torchvision 0.29.0+cu130, pillow 13.0.0, numpy 2.3.5 | vLLM MediaConnector.fetch_image (ImageMediaIO) on base64 data URLs, then MULTIMODAL_REGISTRY.create_processor(ModelConfig(dtype=float32, mm_device_do_normalize=False)).apply on the token prompt with per-request mm_processor_kwargs (pil backend: use_fast=False), then the model class's get_mrope_input_positions | - |
| llm-multimodal | 1.15.0 | llm-multimodal 1.15.0, harness_sha256 6e1b5768a99780bdd2fa29fe6a065a9323b4a2ad2944f3c00cbb478f5a53d441 | llm-multimodal ModelRegistry (setup failed) | mrope_sha256, mrope_delta |
| dynamo-multimodal | 0.2.22 | - | tests/mm_parity.rs through the public API | - |

</details>
