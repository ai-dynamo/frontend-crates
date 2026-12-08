# Multimodal parity tables

Each `<model>.json` holds the cases of one model, the values of the
checkpoint's own Hugging Face processor (the baseline), and one cell per
framework against it. `tests/mm_parity.rs` replays every table through the
crate's public API. `PARITY.md` lists the models. `parity/<model>.md` gives
the provenance of the table and each difference from the baseline, with its
sentence.

`generate.py --help` gives the commands, the reference environment and the cell
contract. `report.py --help` gives the format of `notes/<model>.toml`.
People write those sentences. No script writes them.

## The image corpus

`images/` holds the images of the parity tables and of `decode.json`. The
decode tests in `src/image/decode.rs` also read `tests/fixtures/decode/`.
Each file in `images/` tests one idea: a format, a mode, a transparency form,
an EXIF form, or a form whose decode differs from Pillow. A file that SGLang's
corpus (`rust/sglang-processor/tests/fixtures/mm_parity/images/`) also has
keeps SGLang's name and bytes. Other names are `<idea>_<w>x<h>.<ext>`.

A workspace build has every decoder of the `image` crate, because another crate
turns on its default features. A build of this crate alone does not.

## Add an image preprocessor

Follow the `Multimodal` section of the root `AGENTS.md`.

## Credit

`generate.py` and `tests/mm_parity.rs` adapt SGLang's
`rust/sglang-processor/tests/scripts/generate_mm_parity.py` and
`rust/sglang-processor/tests/mm_parity.rs`. The original generator and
image-pipeline authors are Kan Wu and Zhihan Guo. SGLang is licensed under
Apache-2.0.
