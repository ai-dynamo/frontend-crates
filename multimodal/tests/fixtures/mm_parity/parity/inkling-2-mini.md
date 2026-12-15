# Inkling-2-Mini

[All models](../PARITY.md). `report.py` writes this page from `inkling-2-mini.json` and `notes/inkling-2-mini.toml`. Do not edit it.

`thinkingmachines/Inkling-2-Mini` at revision `fcd43a4241`, 84 cases. Each framework runs each case from the image bytes. Its output is compared with the baseline (HF): `Inkling2Processor`, transformers 5.27.0, `torchvision` backend.

| framework | same as HF | differs | cannot run |
| --- | ---: | ---: | ---: |
| dynamo-multimodal | 54 | 30 | 0 |
| vLLM | 62 | 22 | 0 |

The crate gives the same result as vLLM in 74 of 84 cases; 10 cases are known gaps.

## Why each framework differs from HF

| framework | difference | cases | why |
| --- | --- | --- | --- |
| dynamo-multimodal | features | 21 of 70 | The crate follows vLLM: it puts an image with an alpha band, and a 1-bit or 16-bit gray PNG with a tRNS key, over the 8-pixel 204/153 checkerboard, and it applies no EXIF orientation. |
| dynamo-multimodal | grid | 3 of 70 | The crate follows vLLM, which applies no EXIF orientation and ignores a request's `size`: the 1000 x 600 image with an EXIF turn keeps 15 rows of 25 cells, and the cells of an override stay 40 x 40. |
| dynamo-multimodal | shapes, ids, offsets | 2 of 70 | The crate follows vLLM, which ignores a request's `size`, so the cells of an override stay 40 x 40. |
| vLLM | features | 21 of 79 | vLLM puts an image with an alpha band over the 8-pixel 204/153 checkerboard, where HF's `load_image` drops the band. HF keeps the tRNS key of a 1-bit or 16-bit gray PNG as one integer when `load_image` converts the image to RGB, and no pixel of the RGB image matches that key, where vLLM makes the key pixels transparent. vLLM applies no EXIF orientation, where `load_image` turns the image. |
| vLLM | grid | 3 of 79 | vLLM applies no EXIF orientation, so the 1000 x 600 image with an EXIF turn keeps 15 rows of 25 cells, and it ignores a request's `size`, so the cells of an override stay 40 x 40. |
| vLLM | shapes, ids, offsets | 2 of 79 | vLLM's processor reads no request kwargs, so it ignores a request's `size` and keeps cells of 40 x 40. |
| vLLM | accepts | 1 of 5 | vLLM replaces the first `<|content_image|>` of the prompt with the one image and keeps the second as text, where HF refuses a prompt with more image placeholders than images. |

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
| `rgb_32x24.tiff` | Dynamo decodes JPEG, PNG, GIF, WebP and BMP only |
| `bmp16_555_50x40.bmp`, `bmp16_565_50x40.bmp`, `bmp16_alpha_mask_50x40.bmp`, `palette_64x48.bmp`, `rle8_gap_40x30.bmp`, `two_color_8bit_40x30.bmp` | Dynamo refuses palette, RLE and 16-bit BMP; Pillow reads their pixels in its own way |
| `local_ramp_table_40x30.gif` | Dynamo refuses a gray-ramp local color table beside a global table; Pillow paints the frame with the global table |
| `interlace_text_1x32.png` | Dynamo refuses a text chunk named interlace before IDAT; Pillow reads the keyword back as its deinterlace switch |
| `two placeholders, one image` | vLLM expands the first <|content_image|> and keeps the second as text; the crate refuses a prompt whose placeholders and images differ in count |

<details><summary>Case by case</summary>

| case | dynamo-multimodal | vLLM |
| --- | --- | --- |
| rgb_96x80.png | = | = |
| rgb_333x251.jpg | = | = |
| progressive_200x150.jpg | = | = |
| rgb_444_120x90.jpg | = | = |
| cmyk_80x64.jpg | = | = |
| gray_90x70.jpg | = | = |
| gray_64x64.png | = | = |
| gray4_64x48.png | = | = |
| bilevel_64x48.png | = | = |
| gray16_40x30.png | = | = |
| rgb48_40x30.png | = | = |
| palette_64x48.png | = | = |
| animated_48x40.gif | = | = |
| animated_48x40.webp | = | = |
| lossy_90x70.webp | = | = |
| libvpx_filter_below0_96x80.webp | = | = |
| libvpx_filter_above63_96x80.webp | = | = |
| libvpx_filter_in_range_96x80.webp | = | = |
| rgb_50x40.bmp | = | = |
| rgbx_56x40.bmp | = | = |
| rgb_32x24.tiff | gap | = |
| rgba_80x60.png | features | features |
| rgba64_40x30.png | features | features |
| la_40x30.png | features | features |
| la16_40x30.png | features | features |
| alpha_noise_84x60.png | features | features |
| gray_alpha_noise_84x60.png | features | features |
| palette_transparency_70x50.png | = | = |
| palette_trns_newline_40x30.png | = | = |
| gray_trns_64x48.png | = | = |
| gray4_trns_64x48.png | = | = |
| bilevel_trns_64x48.png | features | features |
| bilevel_trns2_64x48.png | features | features |
| gray16_trns_40x30.png | features | features |
| rgb_trns_64x48.png | = | = |
| rgb48_trns_40x30.png | = | = |
| transparent_56x56.gif | = | = |
| two_controls_40x30.gif | = | = |
| lossless_alpha_60x40.webp | features | features |
| lossy_alpha_60x40.webp | features | features |
| vp8x_unflagged_alpha_60x40.webp | = | = |
| animated_alpha_blend_48x40.webp | features | features |
| animated_lossless_blend_48x40.webp | = | = |
| rgba_bitfields_56x56.bmp | features | features |
| tall_alpha_3x700.png | features | features |
| wide_alpha_300x24.png | features | features |
| exif_orientation6_64x48.jpg | features | features |
| exif_orientation6_1000x600.jpg | features, grid | features, grid |
| rgba_raw_exif6_56x48.png | features | features |
| one_1x1.png | = | = |
| rgb_3x5.png | = | = |
| tiny_10x10.png | = | = |
| rgb_40x40.png | = | = |
| rgb_56x56.png | = | = |
| rgb_100x76.png | = | = |
| rgb_300x200.png | = | = |
| on_tile_512x512.png | = | = |
| large_800x600.jpg | = | = |
| tall_10x1100.png | = | = |
| tall_2x1000.png | = | = |
| wide_300x24.png | = | = |
| wide_728x20.png | = | = |
| thin_640x3.png | = | = |
| thin_3080x1.png | = | = |
| aspect_201_4020x20.png | = | = |
| rgb_2048x1536.png | = | = |
| rgb_6048x1001.png | = | = |
| truncated_96x80.png | = | = |
| corrupt.png | = | = |
| garbage.bin | = | = |
| huge_palette_14000x13000.png | = | = |
| bmp16_555_50x40.bmp | gap | = |
| bmp16_565_50x40.bmp | gap | = |
| bmp16_alpha_mask_50x40.bmp | gap | = |
| palette_64x48.bmp | gap | = |
| rle8_gap_40x30.bmp | gap | = |
| two_color_8bit_40x30.bmp | gap | = |
| local_ramp_table_40x30.gif | gap | = |
| interlace_text_1x32.png | gap | = |
| size override 20x80 | features, shapes, grid, ids, offsets | features, shapes, grid, ids, offsets |
| exif_orientation6_64x48.jpg, size override 20x80 | features, shapes, grid | features, shapes, grid |
| two images | = | = |
| two images, alpha and EXIF | features | features |
| two placeholders, one image | gap | accepts |

A cell lists the differences that are not in its column's note. A blank cell has only the note's differences. `=`: the same as HF. `gap`: a known gap of the crate.

</details>

<details><summary>Versions and code paths</summary>

| framework | version | libraries | source | omits |
| --- | --- | --- | --- | --- |
| HF | 5.27.0 | transformers 5.27.0, torch 2.14.1+cu130, torchvision 0.29.2+cu132, pillow 12.3.0, numpy 2.3.5 | AutoProcessor(text, images=load_image(bytes), do_rescale=False, do_normalize=False); the defaults give the processor's rescale and normalize of it | - |
| vLLM | 0.35.0 | transformers 5.25.1, torch 2.14.0+cu130, torchvision 0.29.2+cu132, pillow 12.3.0, numpy 2.3.5 | vLLM MediaConnector.fetch_image on base64 data URLs, then MULTIMODAL_REGISTRY.create_processor(ModelConfig).apply on the renderer's prompt (one <|content_image|> per image); vision_pixels (bfloat16) and vision_grid_thw | - |
| dynamo-multimodal | 0.2.50 | - | tests/mm_parity.rs through the public API | - |

</details>
