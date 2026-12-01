# DeepSeek-V4.1-Flash

[All models](../PARITY.md). `report.py` writes this page from `deepseek-v4.1-flash.json` and `notes/deepseek-v4.1-flash.toml`. Do not edit it.

`deepseek-ai/DeepSeek-V4.1-Flash` at revision `314113f8a7`, 32 cases. Each framework runs each case from the image bytes. Its output is compared with the baseline (HF): `inference/image_processor.py prepare_vl_inputs`, transformers none: the checkpoint's own code at the table's revision, `PIL` backend.

| framework | same as HF | differs | cannot run |
| --- | ---: | ---: | ---: |
| dynamo-multimodal | 31 | 1 | 0 |
| SGLang | 32 | 0 | 0 |

The crate gives the same result as HF in 31 of 32 cases; 1 case is a known gap.

## Why each framework differs from HF

| framework | difference | cases | why |
| --- | --- | --- | --- |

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
| `gray16_40x30.png` | Dynamo rejects 16-bit samples, which PIL's convert('RGB') clips |

<details><summary>Case by case</summary>

| case | dynamo-multimodal | SGLang |
| --- | --- | --- |
| rgb_96x80.png | = | = |
| rgb_333x251.jpg | = | = |
| rgb_444_120x90.jpg | = | = |
| progressive_200x150.jpg | = | = |
| cmyk_80x64.jpg | = | = |
| exif_orientation6_64x48.jpg | = | = |
| gray_64x64.png | = | = |
| rgba_80x60.png | = | = |
| palette_transparency_70x50.png | = | = |
| gray16_40x30.png | gap | = |
| animated_48x40.gif | = | = |
| lossy_90x70.webp | = | = |
| lossless_alpha_60x40.webp | = | = |
| transparent_56x56.gif | = | = |
| rgba_raw_exif6_56x48.png | = | = |
| rgb_50x40.bmp | = | = |
| rgba_bitfields_56x56.bmp | = | = |
| truncated_96x80.png | = | = |
| one_1x1.png | = | = |
| large_800x600.jpg | = | = |
| rgb_2048x1536.png | = | = |
| thin_3080x1.png | = | = |
| wide_300x24.png | = | = |
| tall_10x1100.png | = | = |
| rgb_56x56.png no minimum | = | = |
| wide_300x24.png width cap | = | = |
| rgb_333x251.jpg width cap | = | = |
| large_800x600.jpg budget 64 | = | = |
| tall_10x1100.png budget 64 | = | = |
| thin_3080x1.png budget 64 | = | = |
| two images | = | = |
| two placeholders one image | = | = |

A cell lists the differences that are not in its column's note. A blank cell has only the note's differences. `=`: the same as HF. `gap`: a known gap of the crate.

</details>

<details><summary>Versions and code paths</summary>

| framework | version | libraries | source | omits |
| --- | --- | --- | --- | --- |
| HF | none: the checkpoint's own code at the table's revision | transformers 5.19.0, torch 2.14.1+cu130, torchvision 0.29.2+cu132, pillow 12.3.0, numpy 2.3.5 | prepare_vl_inputs(prompt ids, [image bytes], args from inference/config.json with the case's vision overrides) on the CPU | - |
| SGLang | 0.5.24.dev732+g5629a8f60 (a8f2d96a8f) | transformers 5.19.0, torch 2.14.1+cu130, torchvision 0.29.2+cu132, pillow 12.3.0, numpy 2.3.5 | DeepseekV41ImageProcessor.process_mm_data_async(image bytes, token ids) on the CPU, PIL decode, --image-processor-backend pil, the case's vision overrides on hf_config | - |
| dynamo-multimodal | 0.2.22 | - | tests/mm_parity.rs through the public API | - |

</details>
