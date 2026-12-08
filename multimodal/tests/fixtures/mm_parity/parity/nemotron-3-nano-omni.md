# Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16

[All models](../PARITY.md). `report.py` writes this page from `nemotron-3-nano-omni.json` and `notes/nemotron-3-nano-omni.toml`. Do not edit it.

`nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16` at revision `e5e9932441`, 35 cases. Each framework runs each case from the image bytes. Its output is compared with the baseline (HF): `NemotronH_Nano_Omni_Reasoning_V3Processor`, transformers 5.19.0, `torchvision` backend.

Provenance: Recorded with vLLM 0.34.0, the release that Dynamo serves this model on, where the other tables use `4e3463c87`. The crate has no pixel path for vLLM's sizing, so the table records ids and offsets, and the replay plans from image sizes (`replay: metadata`). The FP8 and NVFP4 checkpoints have the same `config.json` geometry and tokenizer, so they resolve to the same spec; their HF processor is an InternVL tile path that vLLM does not run. The `sglang` and `llm-multimodal` columns are not run. The table `nano_omni` of `families/nemotron_vl.py` also writes `tests/fixtures/nemotron_vl/nano_omni_sizes.json`, vLLM's tiler on sizes alone, for `tests/nemotron_vl_planning.rs`.

| framework | same as HF | differs | cannot run |
| --- | ---: | ---: | ---: |
| dynamo-multimodal | 30 | 5 | 0 |
| vLLM | 29 | 6 | 0 |

The crate gives the same result as vLLM in 33 of 35 cases; 2 cases are known gaps.

## Why each framework differs from HF

| framework | difference | cases | why |
| --- | --- | --- | --- |
| dynamo-multimodal | ids, offsets | 3 of 30 | With `sizing = vllm`, the crate shrinks all images together toward the context less 4 tokens, as vLLM does, where HF sizes each image alone against the whole context. |
| dynamo-multimodal | rejects | 1 of 31 | The crate refuses a prompt whose `<image>` count differs from the image count, which HF's processor does not check. |
| vLLM | ids | 3 of 31 | When the images do not fit in the context less 4 tokens, vLLM shrinks all images together toward that budget, where HF sizes each image alone against the whole context. |
| vLLM | offsets | 4 of 30 | vLLM shrinks the images when they do not fit in the context, and it gives a lone `<image>` id no span when the request has no image. |
| vLLM | accepts | 1 of 3 | With two `<image>` placeholders and one image, vLLM expands one placeholder and leaves the other as text, where HF fails with an IndexError. |
| vLLM | rejects | 1 of 32 | vLLM refuses a prompt that has no placeholder for an image, where HF's processor returns the pixels. |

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

| case | dynamo-multimodal | vLLM |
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
| gray16_40x30.png | = | = |
| animated_48x40.gif | = | = |
| lossy_90x70.webp | = | = |
| lossless_alpha_60x40.webp | = | = |
| transparent_56x56.gif | = | = |
| rgba_raw_exif6_56x48.png | = | = |
| rgb_50x40.bmp | = | = |
| rgba_bitfields_56x56.bmp | = | = |
| tiny_10x10.png | = | = |
| large_800x600.jpg | = | = |
| aspect_201_4020x20.png | = | = |
| la_40x30.png | = | = |
| huge_palette_14000x13000.png | = | = |
| on_tile_512x512.png | = | = |
| tall_10x1100.png | = | = |
| rgb_2048x1536.png | = | = |
| lone image ctx 256 | = | = |
| text between images ctx 1024 | ids, offsets | ids, offsets |
| text longer than context | ids, offsets | ids, offsets |
| minimum per image | ids, offsets | ids, offsets |
| two large images ctx 4096 | = | = |
| no image | = | = |
| reject two placeholders one image | gap | accepts |
| reject no placeholder one image | rejects | rejects |
| reject one placeholder no image | gap | offsets |
| reject corrupt bytes | = | = |

A cell lists the differences that are not in its column's note. A blank cell has only the note's differences. `=`: the same as HF. `gap`: a known gap of the crate.

</details>

<details><summary>Versions and code paths</summary>

| framework | version | libraries | source | omits |
| --- | --- | --- | --- | --- |
| HF | 5.19.0 | transformers 5.19.0, torch 2.14.1+cpu, torchvision 0.29.2+cpu, pillow 12.3.0, numpy 2.3.5 | AutoProcessor(trust_remote_code=True)(text, images=load_image(bytes)), with the image processor's max_model_len set to the case's; 1-D positions | - |
| vLLM | 0.34.0 | transformers 5.22.2, torch 2.14.0+cu130, torchvision 0.29.0+cu130, pillow 13.0.0, numpy 2.3.5 | vLLM MediaConnector.fetch_image (ImageMediaIO) on base64 data URLs, then MULTIMODAL_REGISTRY.create_processor(ModelConfig(dtype=float32, mm_device_do_normalize=False)).apply on the token prompt with per-request mm_processor_kwargs (pil backend: use_fast=False), then the model class's get_mrope_input_positions | - |
| dynamo-multimodal | 0.2.37 | - | tests/mm_parity.rs through the public API | - |

</details>
