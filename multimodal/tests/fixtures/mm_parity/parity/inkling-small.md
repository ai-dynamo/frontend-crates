# Inkling-Small

[All models](../PARITY.md). `report.py` writes this page from `inkling-small.json` and `notes/inkling-small.toml`. Do not edit it.

`thinkingmachines/Inkling-Small` at revision `8cc5877b44`, 27 cases. Each framework runs each case from the image bytes. Its output is compared with the baseline (HF): `InklingProcessor`, transformers 5.19.0, `torchvision` backend.

Provenance: Recorded at SGLang `a8f2d96a8f` (main). The `sglang` column runs the default sglang-mm kernel; its PIL and numba path (`SGLANG_INKLING_RS_MM_PREPROCESS=0`) gives the same table. The `vllm` and `llm-multimodal` columns are not run. `families/inkling.py` also writes `tests/fixtures/inkling/checkpoint.json` for `tests/inkling_planning.rs`. The `config.json` of `thinkingmachines/Inkling` differs only in `vision_config.decoder_dmodel`, which the resolver reads only as set or unset, so it resolves to the same spec.

| framework | same as HF | differs | cannot run |
| --- | ---: | ---: | ---: |
| dynamo-multimodal | 2 | 25 | 0 |
| SGLang | 2 | 25 | 0 |

The crate gives the same result as SGLang in 27 of 27 cases.

## Why each framework differs from HF

| framework | difference | cases | why |
| --- | --- | --- | --- |
| dynamo-multimodal | features | all 25 | The crate gives SGLang's bfloat16 patches of the image that PIL's Lanczos scaled, where HF gives float32 patches of the decoded image. |
| dynamo-multimodal | shapes, ids, offsets | 20 of 25 | The crate scales the long edge by 2, up to 2048 pixels, and keeps the stored EXIF orientation, as SGLang does, so the image gets another number of patches; HF's default keeps the decoded size and applies the orientation. |
| SGLang | features | all 25 | SGLang gives bfloat16 patches of the image that PIL's Lanczos scaled, where HF gives float32 patches of the decoded image. |
| SGLang | shapes, ids, offsets | 20 of 25 | SGLang scales the long edge by 2, up to 2048 pixels, and keeps the stored EXIF orientation, so the image gets another number of patches; HF's default keeps the decoded size and applies the orientation. |

Fields: `ids` the expanded prompt, `offsets` the feature spans, `grid` the
patch grid, `shapes` and `features` the pixel values, `mrope` the M-RoPE
positions and delta. `omits`: the framework does not give the field.
`rejects`: the framework refuses an input that HF accepts. `accepts`: the
framework accepts an input that HF refuses. `n/a`: the framework cannot run the
case. Cases: the cases with the difference, of those where it can occur (the
framework runs the case, and HF or the framework gives a value for the field).

<details><summary>Case by case</summary>

| case | dynamo-multimodal ¹ | SGLang ² |
| --- | --- | --- |
| rgb_96x80.png | shapes, ids, offsets | shapes, ids, offsets |
| rgb_333x251.jpg | shapes, ids, offsets | shapes, ids, offsets |
| rgb_444_120x90.jpg | shapes, ids, offsets | shapes, ids, offsets |
| progressive_200x150.jpg | shapes, ids, offsets | shapes, ids, offsets |
| cmyk_80x64.jpg | shapes, ids, offsets | shapes, ids, offsets |
| exif_orientation6_64x48.jpg | shapes, ids, offsets | shapes, ids, offsets |
| gray_64x64.png | shapes, ids, offsets | shapes, ids, offsets |
| rgba_80x60.png | shapes, ids, offsets | shapes, ids, offsets |
| palette_transparency_70x50.png | shapes, ids, offsets | shapes, ids, offsets |
| gray16_40x30.png | shapes, ids, offsets | shapes, ids, offsets |
| animated_48x40.gif | shapes, ids, offsets | shapes, ids, offsets |
| lossy_90x70.webp | shapes, ids, offsets | shapes, ids, offsets |
| lossless_alpha_60x40.webp | shapes, ids, offsets | shapes, ids, offsets |
| transparent_56x56.gif | shapes, ids, offsets | shapes, ids, offsets |
| rgba_raw_exif6_56x48.png | shapes, ids, offsets | shapes, ids, offsets |
| rgb_50x40.bmp | shapes, ids, offsets | shapes, ids, offsets |
| rgba_bitfields_56x56.bmp | shapes, ids, offsets | shapes, ids, offsets |
| one_1x1.png |  |  |
| tiny_10x10.png |  |  |
| large_800x600.jpg | shapes, ids, offsets | shapes, ids, offsets |
| tall_10x1100.png | shapes, ids, offsets | shapes, ids, offsets |
| rgb_2048x1536.png |  |  |
| aspect_201_4020x20.png |  |  |
| thin_3080x1.png |  |  |
| two images | shapes, ids, offsets | shapes, ids, offsets |
| truncated_96x80.png | = | = |
| two placeholders, one image | = | = |

¹ dynamo-multimodal: `features` in every case where it can occur.  
² SGLang: `features` in every case where it can occur.  
A cell lists the differences that are not in its column's note. A blank cell has only the note's differences. `=`: the same as HF. `gap`: a known gap of the crate.

</details>

<details><summary>Versions and code paths</summary>

| framework | version | libraries | source | omits |
| --- | --- | --- | --- | --- |
| HF | 5.19.0 | transformers 5.19.0, torch 2.14.1+cu130, torchvision 0.29.2+cu132, pillow 12.3.0, numpy 2.3.5 | AutoProcessor(text, images=load_image(bytes)) | - |
| SGLang | 0.5.24.dev2541+ga8f2d96a8 (a8f2d96a8f) | transformers 5.19.0, torch 2.14.1+cu130, torchvision 0.29.2+cu132, pillow 12.3.0, numpy 2.3.5 | process_mm_data_async(image bytes, token ids) on the CPU, PIL decode | - |
| dynamo-multimodal | 0.2.26 | - | tests/mm_parity.rs through the public API | - |

</details>
