# Hy4

[All models](../PARITY.md). `report.py` writes this page from `hy4.json` and `notes/hy4.toml`. Do not edit it.

`tencent/Hy4` at revision `d5189e504c`, 71 cases. Each framework runs each case from the image bytes. Its output is compared with the baseline (HF): `HYV4VLProcessor`, transformers 5.27.0, `torchvision` backend.

| framework | same as HF | differs | cannot run |
| --- | ---: | ---: | ---: |
| dynamo-multimodal | 40 | 31 | 0 |
| vLLM | 48 | 23 | 0 |

The crate gives the same result as vLLM in 63 of 71 cases; 8 cases are known gaps.

## Why each framework differs from HF

| framework | difference | cases | why |
| --- | --- | --- | --- |
| dynamo-multimodal | features | 23 of 57 | The crate follows vLLM: it puts an image with an alpha band over white, makes the tRNS gray of the 16-bit gray PNG white, and gives the PIL cases the torchvision values. |
| dynamo-multimodal | shapes, grid, ids, mrope, offsets | 5 of 57 | The crate follows vLLM, which replaces a request's `size` with the checkpoint's `min_pixels` and `max_pixels`, so the pixel bounds of a request do not change the resize. |
| vLLM | features | 23 of 65 | vLLM puts an image with an alpha band over white when it decodes, where HF's `load_image` drops the band, and it makes the tRNS gray of the 16-bit gray PNG white, where HF matches no pixel. vLLM's own image processor has no PIL backend, so the PIL cases get the torchvision values. |
| vLLM | shapes, grid, ids, mrope, offsets | 5 of 65 | vLLM's image processor replaces the request's `size` with the checkpoint's `min_pixels` and `max_pixels`, so the pixel bounds of a request do not change the resize. |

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
| `bmp16_555_50x40.bmp`, `bmp16_565_50x40.bmp`, `bmp16_alpha_mask_50x40.bmp`, `palette_64x48.bmp`, `rle8_gap_40x30.bmp`, `two_color_8bit_40x30.bmp` | Dynamo refuses palette, RLE and 16-bit BMP; Pillow reads their pixels in its own way |
| `local_ramp_table_40x30.gif` | Dynamo refuses a gray-ramp local color table beside a global table; Pillow paints the frame with the global table |
| `interlace_text_1x32.png` | Dynamo refuses a text chunk named interlace before IDAT; Pillow reads the keyword back as its deinterlace switch |

<details><summary>Case by case</summary>

| case | dynamo-multimodal | vLLM |
| --- | --- | --- |
| rgb_96x80.png | = | = |
| rgb_333x251.jpg | = | = |
| rgb_444_120x90.jpg | = | = |
| progressive_200x150.jpg | = | = |
| cmyk_80x64.jpg | = | = |
| exif_orientation6_64x48.jpg | = | = |
| rgba_raw_exif6_56x48.png | features | features |
| gray_64x64.png | = | = |
| gray_90x70.jpg | = | = |
| la_40x30.png | features | features |
| gray_alpha_noise_84x60.png | features | features |
| palette_64x48.png | = | = |
| palette_transparency_70x50.png | = | = |
| rgba_80x60.png | features | features |
| alpha_noise_84x60.png | features | features |
| gray16_40x30.png | = | = |
| rgb48_40x30.png | = | = |
| rgba64_40x30.png | features | features |
| animated_48x40.gif | = | = |
| transparent_56x56.gif | = | = |
| lossy_90x70.webp | = | = |
| lossless_alpha_60x40.webp | features | features |
| rgb_50x40.bmp | = | = |
| rgba_bitfields_56x56.bmp | features | features |
| gray_trns_64x48.png | = | = |
| gray4_trns_64x48.png | = | = |
| bilevel_trns_64x48.png | = | = |
| gray16_trns_40x30.png | features | features |
| rgb_trns_64x48.png | = | = |
| rgb48_trns_40x30.png | = | = |
| palette_trns_newline_40x30.png | = | = |
| two_controls_40x30.gif | = | = |
| bmp16_555_50x40.bmp | gap | = |
| bmp16_565_50x40.bmp | gap | = |
| bmp16_alpha_mask_50x40.bmp | gap | = |
| palette_64x48.bmp | gap | = |
| rle8_gap_40x30.bmp | gap | = |
| two_color_8bit_40x30.bmp | gap | = |
| local_ramp_table_40x30.gif | gap | = |
| interlace_text_1x32.png | gap | = |
| one_1x1.png | = | = |
| rgb_3x5.png | = | = |
| tiny_10x10.png | = | = |
| rgb_300x200.png | = | = |
| on_tile_512x512.png | = | = |
| large_800x600.jpg | = | = |
| rgb_2048x1536.png | = | = |
| wide_300x24.png | = | = |
| tall_10x1100.png | = | = |
| thin_640x3.png | = | = |
| tall_2x1000.png | = | = |
| thin_3080x1.png | = | = |
| aspect_201_4020x20.png | = | = |
| two images | = | = |
| large_800x600.jpg max_pixels 65536 | features, shapes, grid, ids, mrope, offsets | features, shapes, grid, ids, mrope, offsets |
| rgb_2048x1536.png max_pixels 1003520 | features, shapes, grid, ids, mrope, offsets | features, shapes, grid, ids, mrope, offsets |
| wide_300x24.png max_pixels 4096 | features, shapes, grid, ids, mrope, offsets | features, shapes, grid, ids, mrope, offsets |
| rgb_96x80.png min_pixels 262144 | features, shapes, grid, ids, mrope, offsets | features, shapes, grid, ids, mrope, offsets |
| large_800x600.jpg pixel keys 65536 | = | = |
| rgb_333x251.jpg pil | features | features |
| rgba_80x60.png pil | features | features |
| transparent_56x56.gif pil | features | features |
| gray16_40x30.png pil | features | features |
| one_1x1.png pil | features | features |
| large_800x600.jpg pil | features | features |
| rgb_2048x1536.png pil | features | features |
| tall_10x1100.png pil | features | features |
| two images pil | features | features |
| large_800x600.jpg pil max_pixels 65536 | features, shapes, grid, ids, mrope, offsets | features, shapes, grid, ids, mrope, offsets |
| truncated_96x80.png | = | = |
| garbage.bin | = | = |

A cell lists the differences that are not in its column's note. A blank cell has only the note's differences. `=`: the same as HF. `gap`: a known gap of the crate.

</details>

<details><summary>Versions and code paths</summary>

| framework | version | libraries | source | omits |
| --- | --- | --- | --- | --- |
| HF | 5.27.0 | transformers 5.27.0, torch 2.14.1+cu130, torchvision 0.29.2+cu132, pillow 12.3.0, numpy 2.3.5 | AutoProcessor(text, images=load_image(bytes)), the prompt without added special tokens, and HYV4VLModel.get_rope_index on the meta device | - |
| vLLM | 0.35.0 | transformers 5.25.1, torch 2.14.0+cu130, torchvision 0.29.2+cu132, pillow 12.3.0, numpy 2.3.5 | vLLM MediaConnector.fetch_image (ImageMediaIO) on base64 data URLs, then MULTIMODAL_REGISTRY.create_processor(ModelConfig(dtype=float32, mm_device_do_normalize=False)).apply on the token prompt with per-request mm_processor_kwargs (pil backend: use_fast=False), then the model class's get_mrope_input_positions | - |
| dynamo-multimodal | 0.2.43 | - | tests/mm_parity.rs through the public API | - |

</details>
