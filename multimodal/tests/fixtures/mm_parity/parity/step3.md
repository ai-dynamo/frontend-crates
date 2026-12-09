# step3

[All models](../PARITY.md). `report.py` writes this page from `step3.json` and `notes/step3.toml`. Do not edit it.

`stepfun-ai/step3` at revision `e2d67fc936`, 37 cases. Each framework runs each case from the image bytes. Its output is compared with the baseline (HF): `Step3VLProcessor`, transformers 5.19.0, `Step3VisionProcessor` backend.

| framework | same as HF | differs | cannot run |
| --- | ---: | ---: | ---: |
| dynamo-multimodal | 37 | 0 | 0 |
| vLLM | 26 | 11 | 0 |

The crate gives the same result as HF in 37 of 37 cases.

## Why each framework differs from HF

| framework | difference | cases | why |
| --- | --- | --- | --- |
| vLLM | features | 11 of 35 | vLLM's pixels differ from HF's for three reasons: vLLM puts an image with transparency over white when it decodes, where HF's `load_image` drops alpha; vLLM cuts 504-pixel crops from an image whose long side is exactly 728 and whose aspect ratio is at most 4, where the checkpoint's processor cuts crops of the short side or none; and vLLM's environment has Pillow 13.0.0, which orders the two passes of a resize by other rules than Pillow 12.3.0, so its stretch of 800x600 to 1008x504 gives other bytes. |
| vLLM | ids, offsets, grid | 1 of 35 | vLLM tests `long < 728` where the checkpoint's processor tests `long <= 728`, so vLLM gives the 728x20 image, which pads to 728x728, four 504-pixel crops and their tokens, where HF gives it none. |

Fields: `ids` the expanded prompt, `offsets` the feature spans, `grid` the
patch grid, `shapes` and `features` the pixel values, `mrope` the M-RoPE
positions and delta. `omits`: the framework does not give the field.
`rejects`: the framework refuses an input that HF accepts. `accepts`: the
framework accepts an input that HF refuses. `n/a`: the framework cannot run the
case. Cases: the cases with the difference, of those where it can occur (the
framework runs the case, and HF or the framework gives a value for the field).

<details><summary>Case by case</summary>

| case | dynamo-multimodal | vLLM |
| --- | --- | --- |
| rgb_96x80.png | = | = |
| rgb_333x251.jpg | = | = |
| rgb_444_120x90.jpg | = | = |
| progressive_200x150.jpg | = | = |
| cmyk_80x64.jpg | = | = |
| exif_orientation6_64x48.jpg | = | = |
| gray_64x64.png | = | = |
| rgba_80x60.png | = | features |
| palette_transparency_70x50.png | = | features |
| gray16_40x30.png | = | = |
| animated_48x40.gif | = | = |
| lossy_90x70.webp | = | = |
| lossless_alpha_60x40.webp | = | features |
| transparent_56x56.gif | = | features |
| rgba_raw_exif6_56x48.png | = | features |
| rgb_50x40.bmp | = | = |
| rgba_bitfields_56x56.bmp | = | features |
| gray_alpha_noise_84x60.png | = | features |
| one_1x1.png | = | = |
| tiny_10x10.png | = | = |
| on_tile_512x512.png | = | = |
| rgb_3x5.png | = | = |
| rgb_300x200.png | = | = |
| wide_728x400.png | = | features |
| wide_728x20.png | = | ids, offsets, grid, features |
| large_800x600.jpg | = | features |
| wide_1000x300.png | = | = |
| wide_1000x200.png | = | = |
| rgb_2048x1536.png | = | = |
| tall_10x1100.png | = | = |
| thin_640x3.png | = | = |
| thin_3080x1.png | = | = |
| rgb_6048x1001.png | = | = |
| exif_orientation6_1000x600.jpg | = | = |
| two images | = | features |
| truncated_96x80.png | = | = |
| garbage.bin | = | = |

A cell lists the differences that are not in its column's note. A blank cell has only the note's differences. `=`: the same as HF. `gap`: a known gap of the crate.

</details>

<details><summary>Versions and code paths</summary>

| framework | version | libraries | source | omits |
| --- | --- | --- | --- | --- |
| HF | 5.19.0 | transformers 5.19.0, torch 2.14.1+cu130, torchvision 0.29.2+cu132, pillow 12.3.0, numpy 2.3.5 | the checkpoint's remote-code Step3VLProcessor(text, images=load_image(bytes)) | - |
| vLLM | 0.34.0rc1.dev156+g4e3463c87 | transformers 5.22.2, torch 2.14.0+cu130, torchvision 0.29.0+cu130, pillow 13.0.0, numpy 2.3.5 | vLLM MediaConnector.fetch_image (ImageMediaIO) on base64 data URLs, then MULTIMODAL_REGISTRY.create_processor(ModelConfig(dtype=float32, mm_device_do_normalize=False)).apply on the token prompt with per-request mm_processor_kwargs (pil backend: use_fast=False), then the model class's get_mrope_input_positions | - |
| dynamo-multimodal | 0.2.43 | - | tests/mm_parity.rs through the public API | - |

</details>
