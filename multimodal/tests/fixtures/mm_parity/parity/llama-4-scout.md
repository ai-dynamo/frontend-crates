# Llama-4-Scout-17B-16E-Instruct

[All models](../PARITY.md). `report.py` writes this page from `llama-4-scout.json` and `notes/llama-4-scout.toml`. Do not edit it.

`meta-llama/Llama-4-Scout-17B-16E-Instruct` at revision `92f3b1597a`, 38 cases. Each framework runs each case from the image bytes. Its output is compared with the baseline (HF): `Llama4Processor`, transformers 5.19.0, `Llama4ImageProcessor` backend.

Provenance: Generated on corpus images (transformers 5.19.0, torch 2.14.1). The features are bfloat16.

| framework | same as HF | differs | cannot run |
| --- | ---: | ---: | ---: |
| dynamo-multimodal | 38 | 0 | 0 |

The crate gives the same result as HF in 38 of 38 cases.

## Why each framework differs from HF

No framework differs from HF.

<details><summary>Case by case</summary>

| case | dynamo-multimodal |
| --- | --- |
| rgb_96x80.png | = |
| rgb_333x251.jpg | = |
| rgb_444_120x90.jpg | = |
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
| tiny_10x10.png | = |
| large_800x600.jpg | = |
| aspect_201_4020x20.png | = |
| gray_alpha_noise_84x60.png | = |
| one_1x1.png | = |
| rgb_3x5.png | = |
| rgb_300x200.png | = |
| on_tile_512x512.png | = |
| rgb_2048x1536.png | = |
| wide_300x24.png | = |
| tall_10x1100.png | = |
| thin_640x3.png | = |
| tall_2x1000.png | = |
| thin_3080x1.png | = |
| two images | = |
| rgb_2048x1536.png max_patches 4 | = |
| large_800x600.jpg max_patches 4 | = |
| rgb_333x251.jpg max canvas | = |
| rgb_96x80.png max canvas | = |
| truncated_96x80.png | = |
| garbage.bin | = |

A cell lists the differences that are not in its column's note. A blank cell has only the note's differences. `=`: the same as HF. `gap`: a known gap of the crate.

</details>

<details><summary>Versions and code paths</summary>

| framework | version | libraries | source | omits |
| --- | --- | --- | --- | --- |
| HF | 5.19.0 | transformers 5.19.0, torch 2.14.1+cu130, torchvision 0.29.2+cu132, pillow 12.3.0, numpy 2.3.5 | Llama4Processor(text, images=load_image(bytes)), the prompt without added special tokens | - |
| dynamo-multimodal | 0.2.28 | - | tests/mm_parity.rs through the public API | - |

</details>
