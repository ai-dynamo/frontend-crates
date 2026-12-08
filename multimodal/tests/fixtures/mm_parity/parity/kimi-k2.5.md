# Kimi-K2.5

[All models](../PARITY.md). `report.py` writes this page from `kimi-k2.5.json` and `notes/kimi-k2.5.toml`. Do not edit it.

`moonshotai/Kimi-K2.5` at revision `94b44e57fb`, 64 cases. Each framework runs each case from the image bytes. Its output is compared with the baseline (HF): `KimiK25Processor`, transformers 5.19.0, `KimiK25VisionProcessor` backend.

Provenance: Recorded on corpus images (transformers 5.19.0, Pillow 12.3.0, the checkpoint's PIL code). `moonshotai/Kimi-K2.6` ships byte-identical processor files and `tiktoken.model`, and its tokenizer gives the same ids for the table's prompts.

| framework | same as HF | differs | cannot run |
| --- | ---: | ---: | ---: |
| dynamo-multimodal | 64 | 0 | 0 |
| llm-multimodal | 0 | 0 | 64 |

The crate gives the same result as HF in 64 of 64 cases.

## Why each framework differs from HF

| framework | difference | cases | why |
| --- | --- | --- | --- |
| llm-multimodal | n/a | all 64 | The llm-multimodal harness reads `tokenizer.json`, which the Kimi-K2.5 checkpoint does not have, so no case runs. |

Fields: `ids` the expanded prompt, `offsets` the feature spans, `grid` the
patch grid, `shapes` and `features` the pixel values, `mrope` the M-RoPE
positions and delta. `omits`: the framework does not give the field.
`rejects`: the framework refuses an input that HF accepts. `accepts`: the
framework accepts an input that HF refuses. `n/a`: the framework cannot run the
case. Cases: the cases with the difference, of those where it can occur (the
framework runs the case, and HF or the framework gives a value for the field).

<details><summary>Case by case</summary>

| case | dynamo-multimodal |
| --- | --- |
| rgb_96x80.png | = |
| rgba_80x60.png | = |
| palette_transparency_70x50.png | = |
| gray16_40x30.png | = |
| lossless_alpha_60x40.webp | = |
| tiny_10x10.png | = |
| aspect_201_4020x20.png | = |
| alpha_noise_84x60.png | = |
| gray_alpha_noise_84x60.png | = |
| rgb_trns_64x48.png | = |
| gray_trns_64x48.png | = |
| bilevel_trns_64x48.png | = |
| transparent_56x56.gif | = |
| lossy_alpha_60x40.webp | = |
| rgba_bitfields_56x56.bmp | = |
| rgba_raw_exif6_56x48.png | = |
| wide_300x24.png | = |
| wide_alpha_300x24.png | = |
| tall_2x1000.png | = |
| tall_alpha_3x700.png | = |
| one_1x1.png | = |
| rgb_3x5.png | = |
| truncated_96x80.png | = |
| rgb_96x80.png small | = |
| rgb_333x251.jpg small | = |
| rgb_444_120x90.jpg small | = |
| progressive_200x150.jpg small | = |
| cmyk_80x64.jpg small | = |
| exif_orientation6_64x48.jpg small | = |
| gray_64x64.png small | = |
| rgba_80x60.png small | = |
| palette_transparency_70x50.png small | = |
| animated_48x40.gif small | = |
| lossy_90x70.webp small | = |
| lossless_alpha_60x40.webp small | = |
| rgb_50x40.bmp small | = |
| large_800x600.jpg small | = |
| aspect_201_4020x20.png small | = |
| alpha_noise_84x60.png small | = |
| gray_alpha_noise_84x60.png small | = |
| rgb_trns_64x48.png small | = |
| gray_trns_64x48.png small | = |
| palette_64x48.png small | = |
| bilevel_64x48.png small | = |
| bilevel_trns_64x48.png small | = |
| gray4_64x48.png small | = |
| transparent_56x56.gif small | = |
| lossy_alpha_60x40.webp small | = |
| rgbx_56x40.bmp small | = |
| rgba_bitfields_56x56.bmp small | = |
| gray_90x70.jpg small | = |
| wide_300x24.png small | = |
| wide_alpha_300x24.png small | = |
| tall_2x1000.png small | = |
| tall_alpha_3x700.png small | = |
| libvpx_filter_above63_96x80.webp small | = |
| libvpx_filter_in_range_96x80.webp small | = |
| gray_alpha_noise_84x60.png medium | = |
| side cap | = |
| tall | = |
| two images | = |
| two images medium | = |
| clip normalize | = |
| odd side limit | = |

Not shown, because they run no case: llm-multimodal.  
A cell lists the differences that are not in its column's note. A blank cell has only the note's differences. `=`: the same as HF. `gap`: a known gap of the crate.

</details>

<details><summary>Versions and code paths</summary>

| framework | version | libraries | source | omits |
| --- | --- | --- | --- | --- |
| HF | 5.19.0 | transformers 5.19.0, torch 2.14.1+cu130, torchvision 0.29.1+cu130, pillow 12.3.0, numpy 2.3.5 | KimiK25Processor(medias=[image bytes], text) with media_proc_cfg overrides, each <|media_pad|> expanded to media_tokens_calculator | - |
| llm-multimodal | 1.15.0 | llm-multimodal 1.15.0, harness_sha256 6e1b5768a99780bdd2fa29fe6a065a9323b4a2ad2944f3c00cbb478f5a53d441 | llm-multimodal ModelRegistry (setup failed) | mrope_sha256, mrope_delta |
| dynamo-multimodal | 0.2.27 | - | tests/mm_parity.rs through the public API | - |

</details>
