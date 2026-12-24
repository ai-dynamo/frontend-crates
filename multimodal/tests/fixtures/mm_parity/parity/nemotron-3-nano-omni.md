# Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16

[All models](../PARITY.md). `report.py` writes this page from `nemotron-3-nano-omni.json` and `notes/nemotron-3-nano-omni.toml`. Do not edit it.

`nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16` at revision `e5e9932441`, 36 cases. Each framework runs each case from the image bytes. Its output is compared with the baseline (HF): `NemotronH_Nano_Omni_Reasoning_V3Processor`, transformers 5.19.0, `torchvision` backend.

| framework | same as HF | differs | cannot run |
| --- | ---: | ---: | ---: |
| dynamo-multimodal | 4 | 32 | 0 |
| vLLM | 3 | 33 | 0 |

The crate gives the same result as vLLM in 34 of 36 cases; 2 cases are known gaps.

## Why each framework differs from HF

| framework | difference | cases | why |
| --- | --- | --- | --- |
| dynamo-multimodal | features | all 30 | The crate follows vLLM: it puts an image with transparency over white, resizes with torch's float32 antialiased bicubic and rounds the normalized pixels to bfloat16, where HF drops the alpha and keeps float32. |
| dynamo-multimodal | shapes, imgs_sizes, ids, offsets | 3 of 31 | With `request_budget = strict`, the crate shrinks all images together toward the context less 4 tokens, but to no less than `min_num_patches / 4` tokens per image, where HF gives each image the same patch limit and shrinks no image for the others. |
| dynamo-multimodal | rejects | 1 of 32 | The crate refuses a prompt whose `<image>` count differs from the image count, which HF's processor does not check. |
| vLLM | features | all 30 | vLLM puts an image with transparency over white and rounds the normalized pixels to the checkpoint's bfloat16, where HF's `convert("RGB")` drops the alpha and HF keeps float32. |
| vLLM | shapes, imgs_sizes, ids | 3 of 32 | When the images do not fit in the context less 4 tokens, vLLM shrinks all images together toward that budget, where HF sizes each image alone against the whole context. |
| vLLM | offsets | 4 of 31 | vLLM shrinks the images when they do not fit in the context, and it gives a lone `<image>` id no span when the request has no image. |
| vLLM | accepts | 1 of 3 | With two `<image>` placeholders and one image, vLLM expands one placeholder and leaves the other as text, where HF fails with an IndexError. |
| vLLM | rejects | 1 of 33 | vLLM refuses a prompt that has no placeholder for an image, where HF's processor returns the pixels. |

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
| `reject two placeholders one image`, `reject one placeholder no image` | vLLM keeps an <image> placeholder that has no image as text; the crate refuses a prompt whose placeholder count differs from its image count |

<details><summary>Case by case</summary>

| case | dynamo-multimodal ¹ | vLLM ² |
| --- | --- | --- |
| rgb_96x80.png |  |  |
| rgb_333x251.jpg |  |  |
| rgb_444_120x90.jpg |  |  |
| progressive_200x150.jpg |  |  |
| cmyk_80x64.jpg |  |  |
| exif_orientation6_64x48.jpg |  |  |
| gray_64x64.png |  |  |
| rgba_80x60.png |  |  |
| palette_transparency_70x50.png |  |  |
| gray16_40x30.png |  |  |
| animated_48x40.gif |  |  |
| lossy_90x70.webp |  |  |
| lossless_alpha_60x40.webp |  |  |
| transparent_56x56.gif |  |  |
| rgba_raw_exif6_56x48.png |  |  |
| rgb_50x40.bmp |  |  |
| rgba_bitfields_56x56.bmp |  |  |
| tiny_10x10.png |  |  |
| large_800x600.jpg |  |  |
| aspect_201_4020x20.png |  |  |
| la_40x30.png |  |  |
| huge_palette_14000x13000.png | = | = |
| on_tile_512x512.png |  |  |
| tall_10x1100.png |  |  |
| rgb_2048x1536.png |  |  |
| lone image ctx 256 |  |  |
| text between images ctx 1024 | shapes, imgs_sizes, ids, offsets | shapes, imgs_sizes, ids, offsets |
| text longer than context | shapes, imgs_sizes, ids, offsets | shapes, imgs_sizes, ids, offsets |
| minimum per image | shapes, imgs_sizes, ids, offsets | shapes, imgs_sizes, ids, offsets |
| two large images ctx 4096 |  |  |
| no image | = | = |
| reject two placeholders one image | gap | accepts |
| reject no placeholder one image | rejects | rejects |
| reject one placeholder no image | gap | offsets |
| reject corrupt bytes | = | = |
| two images one size |  |  |

¹ dynamo-multimodal: `features` in every case where it can occur.  
² vLLM: `features` in every case where it can occur.  
A cell lists the differences that are not in its column's note. A blank cell has only the note's differences. `=`: the same as HF. `gap`: a known gap of the crate.

</details>

<details><summary>Versions and code paths</summary>

| framework | version | libraries | source | omits |
| --- | --- | --- | --- | --- |
| HF | 5.19.0 | transformers 5.19.0, torch 2.14.1+cpu, torchvision 0.29.2+cpu, pillow 12.3.0, numpy 2.3.5 | AutoProcessor(trust_remote_code=True)(text, images=load_image(bytes)), with the image processor's max_model_len set to the case's; each pixel_values tile rearranged c (py yy) (px xx) -> (py px) (c yy xx); 1-D positions | - |
| vLLM | 0.34.0 | transformers 5.22.2, torch 2.14.0+cu130, torchvision 0.29.0+cu130, pillow 12.3.0, numpy 2.3.5 | vLLM MediaConnector.fetch_image (ImageMediaIO) on base64 data URLs, then MULTIMODAL_REGISTRY.create_processor(ModelConfig(dtype=float32, mm_device_do_normalize=False)).apply on the token prompt with per-request mm_processor_kwargs (pil backend: use_fast=False), then the model class's get_mrope_input_positions; each item's pixel_values_flat through DynamicResolutionImageTiler.stack, as the model reads it | - |
| dynamo-multimodal | 0.2.50 | - | tests/mm_parity.rs through the public API | - |

</details>
