# Step-3.7-Flash

[All models](../PARITY.md). `report.py` writes this page from `step-3.7-flash.json` and `notes/step-3.7-flash.toml`. Do not edit it.

`stepfun-ai/Step-3.7-Flash` at revision `5f6244077a`, 20 cases. Each framework runs each case from the image bytes. Its output is compared with the baseline (HF): `Step3VLProcessor`, transformers 5.19.0, `Step3VisionProcessor` backend.

| framework | same as HF | differs | cannot run |
| --- | ---: | ---: | ---: |
| dynamo-multimodal | 17 | 3 | 0 |
| vLLM | 17 | 3 | 0 |

The crate gives the same result as vLLM in 20 of 20 cases.

## Why each framework differs from HF

| framework | difference | cases | why |
| --- | --- | --- | --- |
| dynamo-multimodal | features | 3 of 18 | With `sizing = vllm`, the crate cuts 504-pixel crops from an image whose long side is exactly 728 and whose aspect ratio is at most 4, as vLLM does, where the checkpoint's processor cuts crops of the short side or none, and with `enable_patch = false` it cuts no crops, which the checkpoint's processor has no option for. |
| dynamo-multimodal | ids, offsets, grid | 2 of 18 | With `sizing = vllm`, the crate gives the 728x20 image, which pads to 728x728, four 504-pixel crops and their tokens, as vLLM does, where HF gives it none, and with `enable_patch = false` it gives the 800x600 image no crops, where HF gives it two. |
| vLLM | features | 3 of 18 | vLLM cuts 504-pixel crops from an image whose long side is exactly 728 and whose aspect ratio is at most 4, where the checkpoint's processor cuts crops of the short side or none, and it cuts no crops when the request sets `enable_patch` to false, which the checkpoint's processor ignores. |
| vLLM | ids, offsets, grid | 2 of 18 | vLLM tests `long < 728` where the checkpoint's processor tests `long <= 728`, so it gives the 728x20 image, which pads to 728x728, four 504-pixel crops and their tokens, where HF gives it none, and a request that sets `enable_patch` to false gets no crops and no crop tokens. |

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
| one_1x1.png | = | = |
| tiny_10x10.png | = | = |
| on_tile_512x512.png | = | = |
| rgb_3x5.png | = | = |
| rgb_300x200.png | = | = |
| wide_728x400.png | features | features |
| wide_728x20.png | ids, offsets, grid, features | ids, offsets, grid, features |
| large_800x600.jpg | = | = |
| wide_1000x300.png | = | = |
| wide_1000x200.png | = | = |
| rgb_2048x1536.png | = | = |
| tall_10x1100.png | = | = |
| thin_640x3.png | = | = |
| thin_3080x1.png | = | = |
| rgb_6048x1001.png | = | = |
| exif_orientation6_1000x600.jpg | = | = |
| two images | = | = |
| no patches | ids, offsets, grid, features | ids, offsets, grid, features |
| truncated_96x80.png | = | = |
| garbage.bin | = | = |

A cell lists the differences that are not in its column's note. A blank cell has only the note's differences. `=`: the same as HF. `gap`: a known gap of the crate.

</details>

<details><summary>Versions and code paths</summary>

| framework | version | libraries | source | omits |
| --- | --- | --- | --- | --- |
| HF | 5.19.0 | transformers 5.19.0, torch 2.14.1+cu130, torchvision 0.29.2+cu132, pillow 12.3.0, numpy 2.3.5 | the checkpoint's remote-code Step3VLProcessor(text, images=load_image(bytes)) | - |
| vLLM | 0.34.0rc1.dev156+g4e3463c87 | transformers 5.22.2, torch 2.14.0+cu130, torchvision 0.29.0+cu130, pillow 12.3.0, numpy 2.3.5 | vLLM MediaConnector.fetch_image (ImageMediaIO) on base64 data URLs, then MULTIMODAL_REGISTRY.create_processor(ModelConfig(dtype=float32, mm_device_do_normalize=False)).apply on the token prompt with per-request mm_processor_kwargs (pil backend: use_fast=False), then the model class's get_mrope_input_positions | - |
| dynamo-multimodal | 0.2.47 | - | tests/mm_parity.rs through the public API | - |

</details>
