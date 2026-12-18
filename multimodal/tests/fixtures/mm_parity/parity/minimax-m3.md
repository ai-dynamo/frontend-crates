# MiniMax-M3

[All models](../PARITY.md). `report.py` writes this page from `minimax-m3.json` and `notes/minimax-m3.toml`. Do not edit it.

`MiniMaxAI/MiniMax-M3` at revision `8f11016727`, 36 cases. Each framework runs each case from the image bytes. Its output is compared with the baseline (HF): `MiniMaxVLProcessor`, transformers 5.19.0, `torchvision` backend.

| framework | same as HF | differs | cannot run |
| --- | ---: | ---: | ---: |
| dynamo-multimodal | 36 | 0 | 0 |
| SGLang | 12 | 24 | 0 |
| vLLM | 3 | 33 | 0 |

The crate gives the same result as HF in 36 of 36 cases.

## Why each framework differs from HF

| framework | difference | cases | why |
| --- | --- | --- | --- |
| SGLang | ids, offsets | 24 of 32 | SGLang sizes an image with its own rule unless the server sets an image max_pixels and the item sets no max_long_side_pixel: it rounds each side to a multiple of 28 as smart_resize does, but it has no area cap, shrinks the long side to at most 2016 and enlarges a short side under 112, so its count equals HF's only where both rules give the same size. |
| vLLM | ids, offsets | 31 of 32 | vLLM sizes an image with its own rule, not smart_resize: it enlarges the image to at least 168 pixels on the short side, aligns each side up to a multiple of 28 and caps the long side at 2016, so its count equals HF's only where both rules give the same size. |
| vLLM | accepts | 2 of 4 | vLLM ignores a max_pixels override, so it keeps a side that HF floors to 0, and it expands one placeholder per image, so it keeps an extra placeholder as a plain token where HF fails. |

Fields: `ids` the expanded prompt, `offsets` the feature spans, `grid` the
patch grid, `shapes` and `features` the pixel values, `mrope` the M-RoPE
positions and delta. `omits`: the framework does not give the field.
`rejects`: the framework refuses an input that HF accepts. `accepts`: the
framework accepts an input that HF refuses. `n/a`: the framework cannot run the
case. Cases: the cases with the difference, of those where it can occur (the
framework runs the case, and HF or the framework gives a value for the field).

<details><summary>Case by case</summary>

| case | dynamo-multimodal | SGLang | vLLM |
| --- | --- | --- | --- |
| rgb_96x80.png | = | ids, offsets | ids, offsets |
| rgb_333x251.jpg | = | = | = |
| progressive_200x150.jpg | = | = | ids, offsets |
| cmyk_80x64.jpg | = | ids, offsets | ids, offsets |
| exif_orientation6_64x48.jpg | = | ids, offsets | ids, offsets |
| gray_64x64.png | = | ids, offsets | ids, offsets |
| rgba_80x60.png | = | ids, offsets | ids, offsets |
| palette_transparency_70x50.png | = | ids, offsets | ids, offsets |
| gray16_40x30.png | = | ids, offsets | ids, offsets |
| animated_48x40.gif | = | ids, offsets | ids, offsets |
| lossy_90x70.webp | = | ids, offsets | ids, offsets |
| lossless_alpha_60x40.webp | = | ids, offsets | ids, offsets |
| transparent_56x56.gif | = | ids, offsets | ids, offsets |
| rgba_raw_exif6_56x48.png | = | ids, offsets | ids, offsets |
| rgb_50x40.bmp | = | ids, offsets | ids, offsets |
| rgba_bitfields_56x56.bmp | = | ids, offsets | ids, offsets |
| one_1x1.png | = | ids, offsets | ids, offsets |
| tiny_10x10.png | = | ids, offsets | ids, offsets |
| rgb_40x40.png | = | ids, offsets | ids, offsets |
| rgb_56x56.png | = | ids, offsets | ids, offsets |
| rgb_100x76.png | = | ids, offsets | ids, offsets |
| rgb_300x200.png | = | = | ids, offsets |
| on_tile_512x512.png | = | = | ids, offsets |
| large_800x600.jpg | = | ids, offsets | ids, offsets |
| rgb_2048x1536.png | = | ids, offsets | ids, offsets |
| tall_10x1100.png | = | ids, offsets | ids, offsets |
| wide_300x24.png | = | ids, offsets | ids, offsets |
| aspect_201_4020x20.png | = | = | = |
| max_pixels 60368, rgb_300x200.png | = | = | ids, offsets |
| max_pixels 60367, rgb_300x200.png | = | = | ids, offsets |
| max_pixels 200704, large_800x600.jpg | = | = | ids, offsets |
| max_pixels 1003520, rgb_2048x1536.png | = | = | ids, offsets |
| max_pixels 3136, wide_300x24.png | = | = | accepts |
| two images | = | ids, offsets | ids, offsets |
| truncated_96x80.png | = | = | = |
| two placeholders, one image | = | = | accepts |

A cell lists the differences that are not in its column's note. A blank cell has only the note's differences. `=`: the same as HF. `gap`: a known gap of the crate.

</details>

<details><summary>Versions and code paths</summary>

| framework | version | libraries | source | omits |
| --- | --- | --- | --- | --- |
| HF | 5.19.0 | transformers 5.19.0, torch 2.14.1+cu130, torchvision 0.29.2+cu132, pillow 12.3.0, numpy 2.3.5 | AutoProcessor(trust_remote_code=True)(text, images=load_image(bytes)) | - |
| SGLang | 0.0.0.dev1+gdaba845f5 (daba845f5e) | transformers 5.19.0, torch 2.14.1+cu130, torchvision 0.29.2+cu132, pillow 12.3.0, numpy 2.3.5 | process_mm_data_async(image bytes, token ids) on the CPU, PIL decode | - |
| vLLM | 0.34.0rc1.dev156+g4e3463c87 | transformers 5.22.2, torch 2.14.0+cu130, torchvision 0.29.0+cu130, pillow 13.0.0, numpy 2.3.5 | vLLM MediaConnector.fetch_image (ImageMediaIO) on base64 data URLs, then MULTIMODAL_REGISTRY.create_processor(ModelConfig(dtype=float32, mm_device_do_normalize=False)).apply on the token prompt with per-request mm_processor_kwargs (pil backend: use_fast=False), then the model class's get_mrope_input_positions | - |
| dynamo-multimodal | 0.2.50 | - | tests/mm_parity.rs through the public API | - |

</details>
