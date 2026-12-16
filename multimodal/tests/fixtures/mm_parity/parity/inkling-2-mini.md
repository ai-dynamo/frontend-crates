# Inkling-2-Mini

[All models](../PARITY.md). `report.py` writes this page from `inkling-2-mini.json` and `notes/inkling-2-mini.toml`. Do not edit it.

`thinkingmachines/Inkling-2-Mini` at revision `fcd43a4241`, 31 cases. Each framework runs each case from the image bytes. Its output is compared with the baseline (HF): `Inkling2Processor`, transformers 5.27.0, `torchvision` backend.

| framework | same as HF | differs | cannot run |
| --- | ---: | ---: | ---: |
| dynamo-multimodal | 31 | 0 | 0 |

The crate gives the same result as HF in 31 of 31 cases.

## Why each framework differs from HF

No framework differs from HF.

<details><summary>Case by case</summary>

| case | dynamo-multimodal |
| --- | --- |
| rgb_96x80.png | = |
| rgb_333x251.jpg | = |
| progressive_200x150.jpg | = |
| cmyk_80x64.jpg | = |
| exif_orientation6_64x48.jpg | = |
| gray_64x64.png | = |
| rgba_80x60.png | = |
| palette_transparency_70x50.png | = |
| gray16_40x30.png | = |
| animated_48x40.gif | = |
| lossy_90x70.webp | = |
| lossless_alpha_60x40.webp | = |
| transparent_56x56.gif | = |
| rgba_raw_exif6_56x48.png | = |
| rgb_50x40.bmp | = |
| rgba_bitfields_56x56.bmp | = |
| one_1x1.png | = |
| tiny_10x10.png | = |
| rgb_40x40.png | = |
| rgb_100x76.png | = |
| large_800x600.jpg | = |
| tall_10x1100.png | = |
| wide_300x24.png | = |
| thin_3080x1.png | = |
| aspect_201_4020x20.png | = |
| rgb_2048x1536.png | = |
| size override 20x80 | = |
| exif_orientation6_64x48.jpg, size override 20x80 | = |
| two images | = |
| truncated_96x80.png | = |
| two placeholders, one image | = |

A cell lists the differences that are not in its column's note. A blank cell has only the note's differences. `=`: the same as HF. `gap`: a known gap of the crate.

</details>

<details><summary>Versions and code paths</summary>

| framework | version | libraries | source | omits |
| --- | --- | --- | --- | --- |
| HF | 5.27.0 | transformers 5.27.0, torch 2.14.1+cu130, torchvision 0.29.2+cu132, pillow 12.3.0, numpy 2.3.5 | AutoProcessor(text, images=load_image(bytes)), and Qwen2-VL's get_rope_index when config.json has an mrope_section | - |
| dynamo-multimodal | 0.2.43 | - | tests/mm_parity.rs through the public API | - |

</details>
