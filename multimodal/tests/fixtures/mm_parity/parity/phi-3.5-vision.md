# Phi-3.5-vision-instruct

[All models](../PARITY.md). `report.py` writes this page from `phi-3.5-vision.json` and `notes/phi-3.5-vision.toml`. Do not edit it.

`microsoft/Phi-3.5-vision-instruct` at revision `12b77fb40b`, 34 cases. Each framework runs each case from the image bytes. Its output is compared with the baseline (HF): `Phi3VProcessor`, transformers 5.19.0, `Phi3VImageProcessor` backend.

Provenance: Generated on corpus images (transformers 5.19.0, torch 2.14.1 on its AVX2 CPU dispatch). `microsoft/Phi-3-vision-128k-instruct` ships the same image processor code with 16 crops; the table's 16-crop cases cover that setting.

| framework | same as HF | differs | cannot run |
| --- | ---: | ---: | ---: |
| dynamo-multimodal | 34 | 0 | 0 |

The crate gives the same result as HF in 34 of 34 cases.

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
| rgb_2048x1536.png | = |
| tall_10x1100.png | = |
| thin_640x3.png | = |
| tall_2x1000.png | = |
| two images | = |
| rgb_333x251.jpg 16 crops | = |
| large_800x600.jpg 16 crops | = |
| rgb_2048x1536.png 16 crops | = |
| truncated_96x80.png | = |
| garbage.bin | = |
| thin_3080x1.png | = |

A cell lists the differences that are not in its column's note. A blank cell has only the note's differences. `=`: the same as HF. `gap`: a known gap of the crate.

</details>

<details><summary>Versions and code paths</summary>

| framework | version | libraries | source | omits |
| --- | --- | --- | --- | --- |
| HF | 5.19.0 | transformers 5.19.0, torch 2.14.1+cu130, torchvision 0.29.2+cu132, pillow 12.3.0, numpy 2.3.5 | the checkpoint's remote-code Phi3VProcessor(text, images=load_image(bytes)) | - |
| dynamo-multimodal | 0.2.32 | - | tests/mm_parity.rs through the public API | - |

</details>
