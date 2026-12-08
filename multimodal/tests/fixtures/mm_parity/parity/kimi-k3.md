# Kimi-K3

[All models](../PARITY.md). `report.py` writes this page from `kimi-k3.json` and `notes/kimi-k3.toml`. Do not edit it.

`moonshotai/Kimi-K3` at revision `f831ab6681`, 66 cases. Each framework runs each case from the image bytes. Its output is compared with the baseline (HF): `KimiK3Processor`, transformers 5.19.0, `KimiK3VisionProcessor` backend.

Provenance: Each value is byte-identical to the former `tests/fixtures/kimi_k3/cases.json`, but for the cases of `transparent_56x56.gif`, `rgba_bitfields_56x56.bmp` and `truncated_96x80.png`, which are other files than the former ones, and for the case `gray16_40x30.png one patch`, which is new. Kimi-K3.1-Pro gives the same cases; `../../kimi_k3/generate.py` checks it.

| framework | same as HF | differs | cannot run |
| --- | ---: | ---: | ---: |
| dynamo-multimodal | 57 | 9 | 0 |
| SGLang | 66 | 0 | 0 |
| vLLM | 10 | 14 | 42 |
| llm-multimodal | 0 | 0 | 66 |

The crate gives the same result as SGLang in 57 of 66 cases; 9 cases are known gaps.

## Why each framework differs from HF

| framework | difference | cases | why |
| --- | --- | --- | --- |
| vLLM | features | 13 of 22 | On an image with transparency, vLLM puts the image over white when it decodes, where HF's Kimi-K3 processor keeps alpha and fills it with a chessboard after the resize. |
| vLLM | n/a | 42 of 66 | vLLM's Kimi-K3 processor reads `media_proc_cfg` only from the checkpoint, so it cannot run the cases that override it. |
| vLLM | accepts | 1 of 2 | With two placeholders and one image, vLLM expands one placeholder and leaves the other as text, where HF refuses the prompt. |
| llm-multimodal | n/a | all 66 | The llm-multimodal harness reads `tokenizer.json`, which the Kimi-K3 checkpoint does not have, so no case runs. |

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
| `cmyk_80x64.jpg small`, `palette_transparency_70x50.png small`, `animated_48x40.gif small`, `gray_trns_64x48.png small`, `palette_64x48.png small`, `bilevel_64x48.png small`, `bilevel_trns_64x48.png small`, `transparent_56x56.gif small`, `gray16_40x30.png one patch` | Dynamo refuses a palette, 1-bit, L with tRNS, 16-bit gray or CMYK source that needs a resize; Pillow resizes it in its native mode |

<details><summary>Case by case</summary>

| case | dynamo-multimodal | SGLang | vLLM |
| --- | --- | --- | --- |
| rgb_96x80.png | = | = | = |
| rgba_80x60.png | = | = | features |
| palette_transparency_70x50.png | = | = | = |
| gray16_40x30.png | = | = | = |
| lossless_alpha_60x40.webp | = | = | features |
| tiny_10x10.png | = | = | = |
| aspect_201_4020x20.png | = | = | = |
| alpha_noise_84x60.png | = | = | features |
| gray_alpha_noise_84x60.png | = | = | features |
| rgb_trns_64x48.png | = | = | features |
| gray_trns_64x48.png | = | = | features |
| bilevel_trns_64x48.png | = | = | features |
| transparent_56x56.gif | = | = | features |
| lossy_alpha_60x40.webp | = | = | features |
| rgba_bitfields_56x56.bmp | = | = | features |
| wide_300x24.png | = | = | = |
| wide_alpha_300x24.png | = | = | features |
| tall_2x1000.png | = | = | = |
| tall_alpha_3x700.png | = | = | features |
| one_1x1.png | = | = | = |
| rgb_3x5.png | = | = | = |
| truncated_96x80.png | = | = | = |
| rgb_96x80.png small | = | = | n/a |
| rgb_333x251.jpg small | = | = | n/a |
| rgb_444_120x90.jpg small | = | = | n/a |
| progressive_200x150.jpg small | = | = | n/a |
| cmyk_80x64.jpg small | gap | = | n/a |
| exif_orientation6_64x48.jpg small | = | = | n/a |
| gray_64x64.png small | = | = | n/a |
| rgba_80x60.png small | = | = | n/a |
| palette_transparency_70x50.png small | gap | = | n/a |
| animated_48x40.gif small | gap | = | n/a |
| lossy_90x70.webp small | = | = | n/a |
| lossless_alpha_60x40.webp small | = | = | n/a |
| rgb_50x40.bmp small | = | = | n/a |
| large_800x600.jpg small | = | = | n/a |
| aspect_201_4020x20.png small | = | = | n/a |
| alpha_noise_84x60.png small | = | = | n/a |
| gray_alpha_noise_84x60.png small | = | = | n/a |
| rgb_trns_64x48.png small | = | = | n/a |
| gray_trns_64x48.png small | gap | = | n/a |
| palette_64x48.png small | gap | = | n/a |
| bilevel_64x48.png small | gap | = | n/a |
| bilevel_trns_64x48.png small | gap | = | n/a |
| gray4_64x48.png small | = | = | n/a |
| transparent_56x56.gif small | gap | = | n/a |
| lossy_alpha_60x40.webp small | = | = | n/a |
| rgbx_56x40.bmp small | = | = | n/a |
| rgba_bitfields_56x56.bmp small | = | = | n/a |
| gray_90x70.jpg small | = | = | n/a |
| wide_300x24.png small | = | = | n/a |
| wide_alpha_300x24.png small | = | = | n/a |
| tall_2x1000.png small | = | = | n/a |
| tall_alpha_3x700.png small | = | = | n/a |
| libvpx_filter_above63_96x80.webp small | = | = | n/a |
| libvpx_filter_in_range_96x80.webp small | = | = | n/a |
| gray16_40x30.png one patch | gap | = | n/a |
| gray_alpha_noise_84x60.png medium | = | = | n/a |
| side cap | = | = | n/a |
| tall | = | = | n/a |
| two images | = | = | features |
| two images medium | = | = | n/a |
| background | = | = | n/a |
| clip normalize | = | = | n/a |
| odd side limit | = | = | n/a |
| two placeholders one image | = | = | accepts |

Not shown, because they run no case: llm-multimodal.  
A cell lists the differences that are not in its column's note. A blank cell has only the note's differences. `=`: the same as HF. `gap`: a known gap of the crate.

</details>

<details><summary>Versions and code paths</summary>

| framework | version | libraries | source | omits |
| --- | --- | --- | --- | --- |
| HF | 5.19.0 | transformers 5.19.0, torch 2.14.1+cu130, torchvision 0.29.2+cu132, pillow 12.3.0, numpy 2.3.5 | KimiK3Processor(medias=[image bytes], text) with media_proc_cfg overrides, each <|media_pad|> expanded to media_tokens_calculator | - |
| SGLang | 0.5.24.dev1101+ga2ffd2146 (a2ffd21469) | transformers 5.19.0, torch 2.14.1+cu130, torchvision 0.29.2+cu132, pillow 12.3.0, numpy 2.3.5 | process_mm_data_async(image bytes, token ids) on the CPU, PIL decode | - |
| vLLM | 0.34.0rc1.dev156+g4e3463c87 | transformers 5.22.2, torch 2.14.0+cu130, torchvision 0.29.0+cu130, pillow 13.0.0, numpy 2.3.5 | vLLM MediaConnector.fetch_image (ImageMediaIO) on base64 data URLs, then MULTIMODAL_REGISTRY.create_processor(ModelConfig(dtype=float32, mm_device_do_normalize=False)).apply on the token prompt with per-request mm_processor_kwargs (pil backend: use_fast=False), then the model class's get_mrope_input_positions | - |
| llm-multimodal | 1.15.0 | llm-multimodal 1.15.0, harness_sha256 6e1b5768a99780bdd2fa29fe6a065a9323b4a2ad2944f3c00cbb478f5a53d441 | llm-multimodal ModelRegistry (setup failed) | mrope_sha256, mrope_delta |
| dynamo-multimodal | 0.2.26 | - | tests/mm_parity.rs through the public API | - |

</details>
