# NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16

[All models](../PARITY.md). `report.py` writes this page from `nemotron-3.5-super-vl.json` and `notes/nemotron-3.5-super-vl.toml`. Do not edit it.

`nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16` at revision `fb0ee0bc6b`, 33 cases. Each framework runs each case from the image bytes. Its output is compared with the baseline (HF): `NemotronH_Omni_Reasoning_V3Processor`, transformers 5.19.0, `torchvision` backend.

Provenance: SGLang's values of the 26 cases on the former inputs of `tests/fixtures/nemotron_vl/` (SGLang `a2ffd21469`) are byte-identical to that fixture. The other 7 cases use corpus images in place of generated ones, so their values are regenerated. `families/nemotron_vl.py` also writes `tests/fixtures/nemotron_vl/sizes.json`, the sizes-only SGLang requests and sweeps of `tests/nemotron_vl_planning.rs`.

| framework | same as HF | differs | cannot run |
| --- | ---: | ---: | ---: |
| dynamo-multimodal | 4 | 29 | 0 |
| SGLang | 3 | 30 | 0 |
| vLLM | 3 | 30 | 0 |
| llm-multimodal | 0 | 0 | 33 |

The crate gives the same result as SGLang in 32 of 33 cases; 1 case is a known gap.

## Why each framework differs from HF

| framework | difference | cases | why |
| --- | --- | --- | --- |
| dynamo-multimodal | features | all 27 | In the `sizing = sglang` mode that this table checks, the crate resizes 8-bit pixels with PIL's bicubic and gives bfloat16, where HF resizes in float32 with torch's antialiased bicubic. |
| dynamo-multimodal | shapes, ids, offsets | 16 of 28 | In that mode, the crate sizes all images together against the context less the text, where HF sizes each image alone; the `sizing = hf` mode gives HF's sizes and token counts. |
| dynamo-multimodal | rejects | 2 of 30 | The crate refuses a prompt whose `<image>` count differs from the image count, which HF's processor does not check. |
| SGLang | features | all 27 | SGLang resizes 8-bit pixels with PIL's bicubic and sends bfloat16, where HF resizes in float32 with torch's antialiased bicubic and keeps float32. |
| SGLang | shapes, ids, offsets | 16 of 28 | SGLang picks the tile sizes by its own formula and sizes all images together against the context less the text, where HF sizes each image alone. |
| SGLang | accepts | 1 of 3 | SGLang turns off Pillow's decompression-bomb limit, so it accepts a 182-megapixel image that HF refuses. |
| SGLang | rejects | 2 of 30 | SGLang refuses a prompt whose `<image>` count differs from the image count, which HF's processor does not check. |
| vLLM | features | all 27 | vLLM's Nemotron processor rounds the pixel values to bfloat16, the checkpoint's dtype, before the worker turns them back into float32, where HF keeps full float32 values. |
| vLLM | shapes, ids | 3 of 29 | When the text and images do not fit in the context, vLLM shrinks all images together toward the context less the text, where HF gives each image the whole context. |
| vLLM | offsets | 4 of 28 | vLLM shrinks the images when the text and images do not fit in the context, and it gives a lone `<image>` id no span when the request has no image. |
| vLLM | accepts | 1 of 3 | With two `<image>` placeholders and one image, vLLM expands one placeholder and leaves the other as text, where HF fails with an IndexError. |
| vLLM | rejects | 1 of 30 | vLLM refuses a prompt that has no placeholder for an image, where HF's processor returns the pixels. |
| llm-multimodal | n/a | all 33 | llm-multimodal's Nemotron spec matches only the model type `NemotronH_Nano_Omni_Reasoning_V3`, and this checkpoint's type is `nemotron_h_omni`. |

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
| `huge_palette_14000x13000.png` | the crate's PNG, WebP and BMP decoder refuses a decoded buffer above 512 MiB; SGLang turns PIL's decompression-bomb check off |

<details><summary>Case by case</summary>

| case | dynamo-multimodal ¹ | SGLang ² | vLLM ³ |
| --- | --- | --- | --- |
| rgb_96x80.png | shapes, ids, offsets | shapes, ids, offsets |  |
| rgb_333x251.jpg | shapes, ids, offsets | shapes, ids, offsets |  |
| rgb_444_120x90.jpg |  |  |  |
| progressive_200x150.jpg | shapes, ids, offsets | shapes, ids, offsets |  |
| cmyk_80x64.jpg | shapes, ids, offsets | shapes, ids, offsets |  |
| exif_orientation6_64x48.jpg |  |  |  |
| gray_64x64.png |  |  |  |
| rgba_80x60.png | shapes, ids, offsets | shapes, ids, offsets |  |
| palette_transparency_70x50.png | shapes, ids, offsets | shapes, ids, offsets |  |
| gray16_40x30.png | shapes, ids, offsets | shapes, ids, offsets |  |
| animated_48x40.gif | shapes, ids, offsets | shapes, ids, offsets |  |
| lossy_90x70.webp | shapes, ids, offsets | shapes, ids, offsets |  |
| lossless_alpha_60x40.webp | shapes, ids, offsets | shapes, ids, offsets |  |
| transparent_56x56.gif |  |  |  |
| rgba_raw_exif6_56x48.png |  |  |  |
| rgb_50x40.bmp | shapes, ids, offsets | shapes, ids, offsets |  |
| rgba_bitfields_56x56.bmp |  |  |  |
| tiny_10x10.png |  |  |  |
| large_800x600.jpg |  |  |  |
| aspect_201_4020x20.png |  |  |  |
| la_40x30.png | shapes, ids, offsets | shapes, ids, offsets |  |
| huge_palette_14000x13000.png | gap | accepts | = |
| on_tile_512x512.png |  |  |  |
| tall_10x1100.png | shapes, ids, offsets | shapes, ids, offsets |  |
| lone image ctx 256 |  |  |  |
| text between images ctx 1024 | shapes, ids, offsets | shapes, ids, offsets | shapes, ids, offsets |
| text longer than context | shapes, ids, offsets | shapes, ids, offsets | shapes, ids, offsets |
| served over budget | shapes, ids, offsets | shapes, ids, offsets | shapes, ids, offsets |
| no image | = | = | = |
| reject two placeholders one image | = | = | accepts |
| reject no placeholder one image | rejects | rejects | rejects |
| reject one placeholder no image | rejects | rejects | offsets |
| reject corrupt bytes | = | = | = |

¹ dynamo-multimodal: `features` in every case where it can occur.  
² SGLang: `features` in every case where it can occur.  
³ vLLM: `features` in every case where it can occur.  
Not shown, because they run no case: llm-multimodal.  
A cell lists the differences that are not in its column's note. A blank cell has only the note's differences. `=`: the same as HF. `gap`: a known gap of the crate.

</details>

<details><summary>Versions and code paths</summary>

| framework | version | libraries | source | omits |
| --- | --- | --- | --- | --- |
| HF | 5.19.0 | transformers 5.19.0, torch 2.14.1+cu130, torchvision 0.29.2+cu132, pillow 12.3.0, numpy 2.3.5 | AutoProcessor(trust_remote_code=True)(text, images=load_image(bytes)), with the image processor's max_model_len set to the case's; 1-D positions | - |
| SGLang | 0.5.24.dev1101+ga2ffd2146 (a2ffd21469) | transformers 5.19.0, torch 2.14.1+cu130, torchvision 0.29.2+cu132, pillow 12.3.0, numpy 2.3.5 | NanoNemotronVLImageProcessor.process_mm_data_async(image bytes, token ids) on the CPU, PIL decode, ServerArgs(context_length=the case's max_model_len) | - |
| vLLM | 0.34.0rc1.dev156+g4e3463c87 | transformers 5.22.2, torch 2.14.0+cu130, torchvision 0.29.0+cu130, pillow 13.0.0, numpy 2.3.5 | vLLM MediaConnector.fetch_image (ImageMediaIO) on base64 data URLs, then MULTIMODAL_REGISTRY.create_processor(ModelConfig(dtype=float32, mm_device_do_normalize=False)).apply on the token prompt with per-request mm_processor_kwargs (pil backend: use_fast=False), then the model class's get_mrope_input_positions | - |
| llm-multimodal | 1.15.0 | llm-multimodal 1.15.0, harness_sha256 6e1b5768a99780bdd2fa29fe6a065a9323b4a2ad2944f3c00cbb478f5a53d441 | llm-multimodal ModelRegistry (setup failed) | mrope_sha256, mrope_delta |
| dynamo-multimodal | 0.2.22 | - | tests/mm_parity.rs through the public API | - |

</details>
