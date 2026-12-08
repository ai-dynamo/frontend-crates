# llava-1.5-7b-hf

[All models](../PARITY.md). `report.py` writes this page from `llava-1.5.json` and `notes/llava-1.5.toml`. Do not edit it.

`llava-hf/llava-1.5-7b-hf` at revision `b234b804b1`, 47 cases. Each framework runs each case from the image bytes. Its output is compared with the baseline (HF): `LlavaProcessor`, transformers 5.19.0, `torchvision` backend.

Provenance: Generated on corpus images (transformers 5.19.0). `llava-hf/llava-1.5-13b-hf@5dda2880` ships the same `preprocessor_config.json`, `processor_config.json` and tokenizer files (equal SHA-256), so the table holds for it.

| framework | same as HF | differs | cannot run |
| --- | ---: | ---: | ---: |
| dynamo-multimodal | 46 | 1 | 0 |

The crate gives the same result as HF in 46 of 47 cases; 1 case is a known gap.

## Why each framework differs from HF

No framework differs from HF outside the known gaps of the crate.

## Known gaps of the crate

| cases | why |
| --- | --- |
| `thin_3080x1.png` | Dynamo refuses a resize to more than 178,956,970 pixels (336 x 1,034,880 here); transformers allocates it |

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
| rgb_2048x1536.png | = |
| tall_10x1100.png | = |
| thin_640x3.png | = |
| thin_3080x1.png | gap |
| one_1x1.png pil | = |
| rgb_3x5.png pil | = |
| tiny_10x10.png pil | = |
| rgb_96x80.png pil | = |
| rgb_333x251.jpg pil | = |
| large_800x600.jpg pil | = |
| rgb_2048x1536.png pil | = |
| aspect_201_4020x20.png pil | = |
| tall_10x1100.png pil | = |
| thin_640x3.png pil | = |
| two images | = |
| two images pil | = |
| odd padding row | = |
| odd padding row pil | = |
| 224x336 crop | = |
| 224x336 crop pil | = |
| no resize, 200x200 crop | = |
| no resize, 200x200 crop pil | = |
| truncated_96x80.png | = |
| garbage.bin | = |

A cell lists the differences that are not in its column's note. A blank cell has only the note's differences. `=`: the same as HF. `gap`: a known gap of the crate.

</details>

<details><summary>Versions and code paths</summary>

| framework | version | libraries | source | omits |
| --- | --- | --- | --- | --- |
| HF | 5.19.0 | transformers 5.19.0, torch 2.14.1+cu130, torchvision 0.29.2+cu132, pillow 12.3.0, numpy 2.3.5 | AutoProcessor(text, images=load_image(bytes)), and Qwen2-VL's get_rope_index when config.json has an mrope_section | - |
| dynamo-multimodal | 0.2.28 | - | tests/mm_parity.rs through the public API | - |

</details>
