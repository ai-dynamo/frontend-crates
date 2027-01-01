# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Build the files of `decode_channels/` and the table `decode_channels.json`.

Usage:
    python decode_channels.py [--check]

The table holds, for each file, what Pillow gives for the two columns of
`image::decode::decode_channels`:

- `decode_channels`: `channels(Image.open(f))`
- `decode_channels_exif`: `channels(ImageOps.exif_transpose(Image.open(f)))`

`channels` is the rule of `decode_channels`, stated once, here: the loaded
image in its own mode when the mode is one of the crate's four pixel formats,
else a named Pillow conversion (`RULES`). The script also checks, for each
file, that an image rebuilt from the cell gives a loader the pixels that the
file gives it (`loaders_agree`).

The rows are the files of `images/` (which `corpus.py` builds), the image files
of `../decode/`, and the files of `decode_channels/`, which `FILES` builds.
The cases where the crate differs are in `REJECTED` (both refuse), `ACCEPTED`
(the crate decodes what Pillow refuses), `KNOWN_GAPS` (the crate refuses what
Pillow decodes) and `DIVERGES` (the crate decodes other pixels, other channels
or another size). The script never runs the crate.

`--check` writes nothing and fails when a committed file differs.

Needs Pillow 12.3 and numpy.
"""

import argparse
import hashlib
import io
import json
import re
import struct
import zlib
from pathlib import Path

import numpy as np
import PIL
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
OWN = HERE / "decode_channels"
# Directory (relative to this one) -> the suffixes of its image files.
SHARED = {
    "images": None,
    "../decode": {".jpg", ".png", ".gif"},
}

# Pillow mode -> (the mode of the cell, Pillow expression), for each mode that
# a file of the table opens in. `keyed` is a mode with a `transparency` entry
# in `info`: a tRNS chunk of a PNG, or the transparent index of a GIF. The
# four formats have no place for a key but the alpha channel, so Pillow's own
# promotion of the key to alpha applies.
FORMATS = {"L": "L8", "LA": "La8", "RGB": "Rgb8", "RGBA": "Rgba8"}
RULES = {
    "L": ("L", "im.tobytes()"),
    "LA": ("LA", "im.tobytes()"),
    "RGB": ("RGB", "im.tobytes()"),
    "RGBA": ("RGBA", "im.tobytes()"),
    "P": ("RGB", 'im.convert("RGB").tobytes()'),
    "1": ("L", 'im.convert("L").tobytes()'),
    "I;16": ("L", 'im.convert("L").tobytes()'),
    "I": ("L", 'im.convert("L").tobytes()'),
    "F": ("L", 'im.convert("L").tobytes()'),
    "CMYK": ("RGB", 'im.convert("RGB").tobytes()'),
    "keyed L": ("LA", 'im.convert("LA").tobytes()'),
    "keyed 1": ("LA", 'im.convert("LA").tobytes()'),
    "keyed I;16": ("LA", 'im.convert("LA").tobytes()'),
    "keyed RGB": ("RGBA", 'im.convert("RGBA").tobytes()'),
    "keyed P": ("RGBA", 'im.convert("RGBA").tobytes()'),
}


def held(image):
    """The image that a loader works on. Pillow reports a GIF frame whose own
    color table is the gray ramp as mode L. When the file has a global table
    of colors, Pillow paints the frame with that table as it loads the
    pixels: the image holds a palette image then, `tobytes()` gives its
    indices and every conversion its colors. A copy, which `exif_transpose`
    returns too, has the mode P of what the image holds."""
    image.load()
    return image.copy() if (image.mode, image.im.mode) == ("L", "P") else image


def rule(image):
    """The key of `RULES` for a loaded image."""
    keyed = "transparency" in image.info
    return f"keyed {image.mode}" if keyed else image.mode


def channels(image):
    """`decode_channels`: the image in one of the four pixel formats."""
    image = held(image)
    mode, _ = RULES[rule(image)]
    return image if image.mode == mode and "transparency" not in image.info else image.convert(mode)


def on_background(image, background=(255, 255, 255)):
    """vLLM 0.35.0 `convert_image_mode(image, "RGB")` (`vllm/multimodal/image.py`):
    a mode with alpha or a `transparency` entry converts to RGBA and pastes on
    the background color; any other mode converts to RGB."""
    if image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info:
        rgba = image if image.mode == "RGBA" else image.convert("RGBA")
        converted = Image.new("RGB", image.size, background)
        converted.paste(rgba, mask=rgba.split()[3])
        return converted
    return image if image.mode == "RGB" else image.convert("RGB")


def loaders_agree(source, cell_image):
    """Whether a loader that starts from the cell gets what it gets from the
    file: `convert("RGB")` (the `load_image` of transformers), and vLLM's
    paste on a background, on white and on a color. vLLM pastes the image
    that `exif_transpose` returns, which is a copy."""
    rebuilt = Image.frombytes(cell_image.mode, cell_image.size, cell_image.tobytes())
    same = source.convert("RGB").tobytes() == rebuilt.convert("RGB").tobytes()
    for background in ((255, 255, 255), (10, 200, 90)):
        ours = on_background(rebuilt, background).tobytes()
        same = same and on_background(held(source), background).tobytes() == ours
    return same


# ---------------------------------------------------------------- the files


def gradient(width, height, seed=0, channels=3, noise=24):
    """The pixel recipe of `corpus.py`."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:height, 0:width]
    base = np.stack(
        [
            x * 255 / max(width - 1, 1),
            y * 255 / max(height - 1, 1),
            (x * 13 + y * 29) % 256,
            (x * 37 + y * 11) % 256,
        ],
        axis=-1,
    )[..., :channels]
    return np.clip(base + rng.integers(0, noise + 1, base.shape), 0, 255).astype(np.uint8)


def picture(mode, width=12, height=8, seed=0):
    """A small image of `mode` with alpha values 0, 255 and between."""
    bands = {"L": 1, "LA": 2, "RGB": 3, "RGBA": 4}[mode]
    px = gradient(width, height, seed, channels=4)
    if bands == 1:
        return Image.fromarray(px[..., 0])
    if bands == 2:
        return Image.fromarray(px[..., [0, 3]])
    return Image.fromarray(px[..., :bands])


def encode(image, fmt, **options):
    buffer = io.BytesIO()
    image.save(buffer, format=fmt, **options)
    return buffer.getvalue()


def png_chunk(tag, data):
    crc = zlib.crc32(tag + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)


ADAM7 = [(0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2)]


def png(samples, depth, color_type, interlace=False, before=(), after=()):
    """A PNG of `samples` (height, width, bands), with the chunks `before`
    and `after` the pixel data. Pillow writes no interlaced PNG, no 16-bit
    color and no tRNS on a gray PNG under 8 bits."""
    samples = np.asarray(samples)
    height, width, bands = samples.shape

    def rows(block):
        if depth == 16:
            return b"".join(b"\x00" + row.astype(">u2").tobytes() for row in block)
        if depth == 8:
            return b"".join(b"\x00" + row.astype(np.uint8).tobytes() for row in block)
        bits = np.unpackbits(block.astype(np.uint8)[..., None], axis=-1)[..., -depth:]
        packed = np.packbits(bits.reshape(block.shape[0], -1), axis=-1)
        return b"".join(b"\x00" + row.tobytes() for row in packed)

    if interlace:
        passes = [samples[y0::dy, x0::dx] for x0, y0, dx, dy in ADAM7]
        raw = b"".join(rows(block) for block in passes if block.size)
    else:
        raw = rows(samples)
    header = struct.pack(">IIBBBBB", width, height, depth, color_type, 0, 0, int(interlace))
    return (
        b"\x89PNG\r\n\x1a\n"
        + png_chunk(b"IHDR", header)
        + b"".join(png_chunk(tag, data) for tag, data in before)
        + png_chunk(b"IDAT", zlib.compress(raw))
        + b"".join(png_chunk(tag, data) for tag, data in after)
        + png_chunk(b"IEND", b"")
    )


def noise16(width, height, bands, seed):
    """16-bit samples whose two bytes both vary (`corpus.py`, `png16`)."""
    rng = np.random.default_rng(seed)
    shape = (height, width, bands)
    return rng.integers(0, 1 << 16, shape) >> rng.integers(0, 9, shape)


def low_depth(width, height, depth, seed):
    return np.random.default_rng(seed).integers(0, 1 << depth, (height, width, 1))


def palette_png(depth, seed, trns=None, interlace=False):
    """An indexed PNG of `depth` bits, with the alpha table `trns`."""
    colors = 1 << depth
    table = gradient(colors, 1, seed).tobytes()
    before = [(b"PLTE", table)]
    if trns is not None:
        before.append((b"tRNS", bytes(trns)))
    return png(low_depth(12, 8, depth, seed), depth, 3, interlace, before)


def late_trns_png(before=(), after=()):
    """An indexed 2-bit PNG with the alpha tables `before` ahead of the pixel
    data and the alpha tables `after` behind it. Pillow reads the last one."""
    chunks = [(b"PLTE", gradient(4, 1, 59).tobytes())] + [(b"tRNS", bytes(table)) for table in before]
    return png(low_depth(12, 8, 2, 59), 2, 3, before=chunks, after=[(b"tRNS", bytes(table)) for table in after])


def tiff_exif(orientation, big_endian=False, tag=0x0112):
    """A TIFF block with the Orientation tag alone, or with `tag` in its place."""
    order = ">" if big_endian else "<"
    head = (b"MM\x00*" if big_endian else b"II*\x00") + struct.pack(order + "I", 8)
    entry = struct.pack(order + "HHHIHH", 1, tag, 3, 1, orientation, 0)
    return head + entry + struct.pack(order + "I", 0)


def exif_entries(*entries):
    """Little-endian TIFF data whose one directory holds an Orientation entry
    per item: its type, its count and the bytes of its values. Values of more
    than four bytes follow the directory."""
    table, extra = struct.pack("<H", len(entries)), b""
    after = 8 + 2 + 12 * len(entries) + 4
    for kind, count, values in entries:
        field = values.ljust(4, b"\x00")
        if len(values) > 4:
            field, extra = struct.pack("<I", after + len(extra)), extra + values
        table += struct.pack("<HHI", 0x0112, kind, count) + field
    return b"II*\x00" + struct.pack("<I", 8) + table + struct.pack("<I", 0) + extra


def xmp(orientation):
    return (
        '<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF '
        'xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description '
        f'xmlns:tiff="http://ns.adobe.com/tiff/1.0/" tiff:Orientation="{orientation}"/>'
        "</rdf:RDF></x:xmpmeta>"
    ).encode()


XMP_SEGMENT = b"http://ns.adobe.com/xap/1.0/\x00"
# EXIF data whose one entry is ImageWidth, so it holds no orientation.
NO_ORIENTATION = tiff_exif(13, tag=0x0100)


def xmp_text(packet, compress=False):
    """The data of a PNG iTXt chunk that holds an XMP packet."""
    text = zlib.compress(packet) if compress else packet
    return b"XML:com.adobe.xmp\x00" + bytes([compress, 0]) + b"\x00\x00" + text


def jpeg(mode="RGB", segments=(), seed=1, **options):
    """A 13x9 JPEG with the APP1 `segments` after its first marker."""
    data = encode(picture(mode, 13, 9, seed), "JPEG", quality=90, **options)
    assert data[:2] == b"\xff\xd8"
    app1 = b"".join(b"\xff\xe1" + struct.pack(">H", len(s) + 2) + s for s in segments)
    return data[:2] + app1 + data[2:]


def jpeg_stray(data, marker=b"\xff\xd9", stray=bytes(16)):
    """The JPEG `data` with `stray` before the last `marker` of its pixel data."""
    at = data.rindex(marker)
    assert at > data.index(b"\xff\xda")
    return data[:at] + stray + data[at:]


def jpeg_cut(data, keep):
    """The JPEG `data` with only the part `keep` of its pixel data, then its end marker."""
    start = data.index(b"\xff\xda")
    assert data[-2:] == b"\xff\xd9"
    return data[: start + int((len(data) - 2 - start) * keep)] + data[-2:]


def exif_segment(orientation, big_endian=False):
    return b"Exif\x00\x00" + tiff_exif(orientation, big_endian)


def exif_png(orientation, mode="RGB", late=False, both=None):
    """An 8-bit PNG with an eXIf chunk before the pixel data or after it
    (`late`), or with one of orientation `both` before and one after."""
    px = np.asarray(picture(mode, 12, 8, 3))
    px = px[..., None] if px.ndim == 2 else px
    color_type = {"L": 0, "LA": 4, "RGB": 2, "RGBA": 6}[mode]
    chunk = [(b"eXIf", tiff_exif(orientation))]
    if both is not None:
        return png(px, 8, color_type, before=[(b"eXIf", tiff_exif(both))], after=chunk)
    return png(px, 8, color_type, before=() if late else chunk, after=chunk if late else ())


def ico_of_png(data, width, height):
    """An ICO with one entry, the PNG `data` of 24 bits per pixel."""
    entry = struct.pack("<BBBBHHII", width, height, 0, 0, 1, 24, len(data), 22)
    return struct.pack("<HHH", 0, 1, 1) + entry + data


def ico_of_bmp32(bits):
    """An ICO with one 16x16 bitmap of 32 bits per pixel, whose directory
    entry names `bits` per pixel. The alpha of the pixels runs through 0, 60,
    100, 127, 128, 200, 254 and 255, and the 1-bit mask after the pixels
    clears the pixels whose alpha is up to 127, as `icotool` writes it.
    Pillow reads the alpha of the pixels when the entry says 32 bits, and the
    mask otherwise."""
    px = gradient(16, 16, 71, channels=4)
    px[..., 3] = np.array([0, 60, 100, 127, 128, 200, 254, 255], dtype=np.uint8)[np.arange(256) % 8].reshape(16, 16)
    header = struct.pack("<IiiHHIIiiII", 40, 16, 32, 1, 32, 0, 0, 0, 0, 0, 0)
    rows = px[::-1, :, [2, 1, 0, 3]].tobytes()
    mask = b"".join(np.packbits(row).tobytes() + bytes(2) for row in (px[::-1, :, 3] <= 127))
    data = header + rows + mask
    entry = struct.pack("<BBBBHHII", 16, 16, 0, 0, 1, bits, len(data), 22)
    return struct.pack("<HHH", 0, 1, 1) + entry + data


def animated_png(between=(), after=()):
    """An animated PNG of two frames, with the chunks `between` the pixel
    data and the second frame, and the chunks `after` the frames. Pillow
    reads the chunks of the first frame up to the second frame."""
    def frame(sequence):
        return png_chunk(b"fcTL", struct.pack(">IIIIIHHBB", sequence, 12, 8, 0, 0, 1, 10, 0, 0))

    def rows(seed):
        return zlib.compress(b"".join(b"\x00" + row.tobytes() for row in gradient(12, 8, seed)))

    return (
        b"\x89PNG\r\n\x1a\n"
        + png_chunk(b"IHDR", struct.pack(">IIBBBBB", 12, 8, 8, 2, 0, 0, 0))
        + png_chunk(b"acTL", struct.pack(">II", 2, 0))
        + frame(0)
        + png_chunk(b"IDAT", rows(81))
        + b"".join(png_chunk(tag, data) for tag, data in between)
        + frame(1)
        + png_chunk(b"fdAT", struct.pack(">I", 2) + rows(82))
        + b"".join(png_chunk(tag, data) for tag, data in after)
        + png_chunk(b"IEND", b"")
    )


def riff_chunk(tag, data):
    return tag + struct.pack("<I", len(data)) + data + bytes(len(data) & 1)


def webp_with(still, exif=None, xmp_packet=None):
    """A still WebP (lossless or lossy, no alpha) in the extended container
    with an EXIF and an XMP chunk, as the container specification orders them."""
    image = Image.open(io.BytesIO(still))
    assert still[12:16] in (b"VP8 ", b"VP8L") and image.mode == "RGB"
    width, height = image.size
    flags = (0x08 if exif is not None else 0) | (0x04 if xmp_packet is not None else 0)
    size = struct.pack("<I", width - 1)[:3] + struct.pack("<I", height - 1)[:3]
    body = b"WEBP" + riff_chunk(b"VP8X", bytes([flags, 0, 0, 0]) + size) + still[12:]
    if exif is not None:
        body += riff_chunk(b"EXIF", exif)
    if xmp_packet is not None:
        body += riff_chunk(b"XMP ", xmp_packet)
    return b"RIFF" + struct.pack("<I", len(body)) + body


def lossless_webp(seed=5):
    return encode(picture("RGB", 12, 8, seed), "WEBP", lossless=True)


def gray_gif(transparency=None, **options):
    """Pillow writes mode L with the gray ramp as the global color table, and
    reads such a file back as mode L."""
    gray = Image.fromarray(gradient(12, 8, 6)[..., 0] // 8 * 8)
    if transparency is not None:
        options["transparency"] = int(np.asarray(gray)[0, 0])
    data = encode(gray, "GIF", optimize=False, **options)
    ramp = bytes(value for value in range(256) for _ in range(3))
    assert data[10] & 0x87 == 0x87 and data[13:781] == ramp
    return data


def gif_image_at(data, at):
    """The offset of the first image descriptor of a GIF, from the end `at`
    of its screen descriptor and global color table."""
    while data[at] == 0x21:
        at += 2
        while data[at]:
            at += 1 + data[at]
        at += 1
    assert data[at] == 0x2C
    return at


def local_ramp_gif(global_colors, transparency=None):
    """The gray ramp as the color table of the frame itself, beside a global
    table of colors or beside none. Pillow reports mode L for both. With the
    global table, it paints the frame with those colors."""
    data = gray_gif(transparency)
    at = gif_image_at(data, 781)
    assert not data[at + 9] & 0x80
    colors = gradient(256, 1, 67).tobytes()
    head = data[:13] + colors if global_colors else data[:10] + bytes([data[10] & 0x78]) + data[11:13]
    return head + data[781 : at + 9] + bytes([data[at + 9] | 0x87]) + data[13:781] + data[at + 10 :]


def no_table_gif():
    """The gray ramp file without its color table: a frame with no table at all."""
    data = gray_gif()
    return data[:10] + bytes([data[10] & 0x78]) + data[11:13] + data[781:]


def animated_gif(transparent):
    """Two frames; the second is smaller than the screen. With `transparent`,
    the first frame has a transparent index that its pixels use."""
    first = picture("RGB", 12, 8, 7).convert("P")
    second = picture("RGB", 12, 8, 8).convert("P")
    options = {"save_all": True, "append_images": [second], "duration": 100}
    if transparent:
        options["transparency"] = int(np.asarray(first)[0, 0])
        options["disposal"] = 2
    return encode(first, "GIF", **options)


def bmp_file(width, height, bits, rows, palette=b"", colors=0, top_down=False):
    """A BMP with the 40-byte header, as `corpus.py` writes it."""
    signed = -height if top_down else height
    fields = (40, width, signed, 1, bits, 0, len(rows), 2835, 2835, colors, 0)
    header = struct.pack("<IiiHHIIiiII", *fields)
    offset = 14 + len(header) + len(palette)
    return b"BM" + struct.pack("<IHHI", offset + len(rows), 0, 0, offset) + header + palette + rows


def palette_bmp(bits, seed, gray=False, colors=None, size=(12, 8)):
    """A palette BMP of `bits` per pixel. `gray` makes entry `i` the gray `i`
    (or black and white for 2 colors), which Pillow reads as mode L (or 1)."""
    colors = colors or 1 << bits
    width, height = size
    index = np.random.default_rng(seed).integers(0, colors, (height, width), dtype=np.uint8)
    if gray:
        values = [0, 255] if colors == 2 else range(colors)
        table = b"".join(bytes([v, v, v, 0]) for v in values)
    else:
        table = gradient(colors, 1, seed, channels=4)
        table[..., 3] = 0
        table = table.tobytes()
    bit_rows = np.unpackbits(index[..., None], axis=-1)[..., -bits:].reshape(height, -1)
    packed = np.packbits(bit_rows, axis=-1)
    rows = b"".join(row.tobytes() + bytes(-len(row.tobytes()) % 4) for row in packed[::-1])
    return bmp_file(width, height, bits, rows, palette=table, colors=colors)


def top_down_bmp():
    px = gradient(12, 8, 9)
    rows = b"".join(row[:, ::-1].tobytes() + bytes(-row.size % 4) for row in px)
    return bmp_file(12, 8, 24, rows, top_down=True)


def qoi(mode):
    """One QOI_OP_RGB or QOI_OP_RGBA per pixel."""
    px = np.asarray(picture(mode, 12, 8, 10))
    bands = px.shape[-1]
    op = b"\xfe" if bands == 3 else b"\xff"
    body = b"".join(op + bytes(pixel) for pixel in px.reshape(-1, bands))
    return b"qoif" + struct.pack(">IIBB", 12, 8, bands, 0) + body + bytes(7) + b"\x01"


def pnm(magic, width, height, maxval, samples):
    head = f"{magic}\n{width} {height}\n".encode()
    if maxval is not None:
        head += f"{maxval}\n".encode()
    return head + samples


def pbm():
    bits = np.random.default_rng(11).integers(0, 2, (8, 12), dtype=np.uint8)
    return pnm("P4", 12, 8, None, np.packbits(bits, axis=-1).tobytes())


def farbfeld():
    px = noise16(4, 3, 4, 12).astype(">u2").tobytes()
    return b"farbfeld" + struct.pack(">II", 4, 3) + px


def radiance_hdr():
    return b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 1 +X 2\n" + bytes([128, 64, 32, 129, 10, 200, 90, 128])


def tiff(mode, seed=13, **options):
    source = {
        "1": lambda: picture("L", 12, 8, seed).convert("1"),
        "P": lambda: picture("RGB", 12, 8, seed).convert("P"),
        "CMYK": lambda: picture("RGB", 12, 8, seed).convert("CMYK"),
        "I;16": lambda: Image.fromarray(noise16(12, 8, 1, seed)[..., 0].astype(np.uint16)),
        "F": lambda: Image.fromarray((gradient(12, 8, seed)[..., 0] * 1.5 - 20).astype(np.float32)),
    }.get(mode, lambda: picture(mode, 12, 8, seed))()
    assert source.mode == mode, (source.mode, mode)
    return encode(source, "TIFF", **options)


def tiff_rgb48():
    """16-bit RGB, which Pillow reads and does not write: strips by hand."""
    px = noise16(12, 8, 3, 14).astype("<u2").tobytes()
    entries = [
        (256, 3, 1, 12), (257, 3, 1, 8), (258, 3, 3, None), (259, 3, 1, 1), (262, 3, 1, 2),
        (273, 4, 1, None), (277, 3, 1, 3), (278, 3, 1, 8), (279, 4, 1, len(px)),
    ]
    start = 8 + 2 + 12 * len(entries) + 4
    bits_at, pixels_at = start, start + 6
    body = b"II*\x00" + struct.pack("<I", 8) + struct.pack("<H", len(entries))
    for tag, kind, count, value in entries:
        value = {258: bits_at, 273: pixels_at}.get(tag, value)
        packed = struct.pack("<I", value) if kind == 4 or count > 1 else struct.pack("<HH", value, 0)
        body += struct.pack("<HHI", tag, kind, count) + packed
    return body + struct.pack("<I", 0) + struct.pack("<3H", 16, 16, 16) + px


# name -> bytes. One file per form that `images/` and `../decode/` lack.
FILES = {
    # PNG: interlaced, the low depths, a palette at each depth, keys at the
    # edges of Pillow's rule.
    "interlaced_rgb_12x8.png": lambda: png(gradient(12, 8, 20), 8, 2, interlace=True),
    "interlaced_rgba_12x8.png": lambda: png(gradient(12, 8, 21, channels=4), 8, 6, interlace=True),
    "interlaced_gray16_12x8.png": lambda: png(noise16(12, 8, 1, 22), 16, 0, interlace=True),
    "interlaced_rgb48_12x8.png": lambda: png(noise16(12, 8, 3, 23), 16, 2, interlace=True),
    "interlaced_gray2_12x8.png": lambda: png(low_depth(12, 8, 2, 24), 2, 0, interlace=True),
    "interlaced_palette_trns_12x8.png": lambda: palette_png(4, 25, trns=[0, 128, 255, 7], interlace=True),
    "gray2_12x8.png": lambda: png(low_depth(12, 8, 2, 26), 2, 0),
    "gray2_trns_12x8.png": lambda: png(low_depth(12, 8, 2, 27), 2, 0, before=[(b"tRNS", b"\x00\x03")]),
    "bilevel_trns0_12x8.png": lambda: png(low_depth(12, 8, 1, 28), 1, 0, before=[(b"tRNS", b"\x00\x00")]),
    "palette1_12x8.png": lambda: palette_png(1, 29),
    "palette2_12x8.png": lambda: palette_png(2, 30),
    "palette4_12x8.png": lambda: palette_png(4, 31),
    "palette2_trns_12x8.png": lambda: palette_png(2, 32, trns=[255, 0, 90]),
    "palette8_alpha_table_12x8.png": lambda: palette_png(8, 33, trns=list(range(0, 256, 2))),
    # A key whose high byte is not zero on 8-bit samples: Pillow compares the low byte.
    "gray_trns_high_byte_12x8.png": lambda: png(
        np.full((8, 12, 1), 7) + (np.arange(12)[None, :, None] % 2) * 40, 8, 0, before=[(b"tRNS", b"\x01\x07")]
    ),
    "rgb_trns_12x8.png": lambda: png(
        gradient(12, 8, 34) // 128 * 128, 8, 2, before=[(b"tRNS", struct.pack(">3H", 128, 0, 128))]
    ),
    "rgb_trns_after_idat_12x8.png": lambda: png(
        gradient(12, 8, 34) // 128 * 128, 8, 2, after=[(b"tRNS", struct.pack(">3H", 128, 0, 128))]
    ),
    "palette_trns_after_idat_12x8.png": lambda: png(
        low_depth(12, 8, 2, 59), 2, 3, before=[(b"PLTE", gradient(4, 1, 59).tobytes())],
        after=[(b"tRNS", bytes([255, 0, 90]))],
    ),
    # The last tRNS chunk of a palette wins: one before the pixel data and one
    # after, two before, and an empty one after, which leaves every entry opaque.
    "palette_trns_before_and_after_idat_12x8.png": lambda: late_trns_png([[0, 255]], [[255, 0, 90]]),
    "palette_trns_twice_before_idat_12x8.png": lambda: late_trns_png([[0, 255], [255, 0, 90]]),
    "palette_trns_then_empty_after_idat_12x8.png": lambda: late_trns_png([[255, 0, 90]], [[]]),
    # Five alpha values for a palette of four entries, after the pixel data
    # and before it; an empty table before it; the table before the palette;
    # a palette of three entries under indices of two bits; and 257 alpha
    # values, which Pillow fails to load.
    "palette_trns_long_after_idat_12x8.png": lambda: late_trns_png(after=[[255, 0, 90, 7, 3]]),
    "palette_trns_long_12x8.png": lambda: late_trns_png([[255, 0, 90, 7, 3]]),
    "palette_trns_empty_12x8.png": lambda: late_trns_png([[]]),
    "palette_trns_before_plte_12x8.png": lambda: png(
        low_depth(12, 8, 2, 59), 2, 3, before=[(b"tRNS", bytes([255, 0, 90])), (b"PLTE", gradient(4, 1, 59).tobytes())]
    ),
    "palette_short_12x8.png": lambda: png(
        low_depth(12, 8, 2, 59), 2, 3, before=[(b"PLTE", gradient(4, 1, 59).tobytes()[:9])]
    ),
    "palette_trns_257_12x8.png": lambda: png(
        low_depth(12, 8, 8, 69), 8, 3, before=[(b"PLTE", gradient(256, 1, 69).tobytes()), (b"tRNS", bytes([7] * 257))]
    ),
    # Palette alpha FF* 00 FF* 0A, which Pillow reads as one transparent entry:
    # 00 0A before the pixel data and FF 00 FF 0A after it. 00 0A 0A is not
    # that form.
    "palette_trns_zero_newline_12x8.png": lambda: late_trns_png([[0, 10]]),
    "palette_trns_newline_after_idat_12x8.png": lambda: late_trns_png(after=[[255, 0, 255, 10]]),
    "palette_trns_two_newlines_12x8.png": lambda: late_trns_png([[0, 10, 10]]),
    # A text chunk with the keyword `interlace` in a file whose rows are not
    # interlaced: before the pixel data, there with an empty text, and after
    # the pixel data. The pixels are those of interlaced_rgb_12x8.png.
    "interlace_text_12x8.png": lambda: png(gradient(12, 8, 20), 8, 2, before=[(b"tEXt", b"interlace\x001")]),
    "interlace_text_empty_12x8.png": lambda: png(gradient(12, 8, 20), 8, 2, before=[(b"tEXt", b"interlace\x00")]),
    "interlace_text_after_idat_12x8.png": lambda: png(
        gradient(12, 8, 20), 8, 2, after=[(b"tEXt", b"interlace\x001")]
    ),
    # 16-bit samples at the edges of the narrowing: 0, 255, 256, 30000, 65535.
    "gray16_edges_5x1.png": lambda: png([[[0], [255], [256], [30000], [65535]]], 16, 0),
    "gray16_trns_edges_3x1.png": lambda: png(
        [[[30000], [200], [65535]]], 16, 0, before=[(b"tRNS", struct.pack(">H", 200))]
    ),
    # The key is 300: its low byte is 44, and 300 clips to 255.
    "gray16_trns_low_byte_3x1.png": lambda: png(
        [[[44], [300], [255]]], 16, 0, before=[(b"tRNS", struct.pack(">H", 300))]
    ),
    "gray16_trns_key0_2x1.png": lambda: png([[[100], [0]]], 16, 0, before=[(b"tRNS", struct.pack(">H", 0))]),
    "la16_edges_3x1.png": lambda: png([[[30000, 0], [200, 65535], [256, 32768]]], 16, 4),
    "rgb48_edges_2x1.png": lambda: png([[[511, 65280, 255], [60000, 32767, 128]]], 16, 2),
    "rgba64_edges_2x1.png": lambda: png(
        [[[511, 65280, 255, 32768], [60000, 32767, 128, 65535]]], 16, 6
    ),
    # GIF: the gray ramp table (mode L), with and without a transparent index;
    # interlaced rows; an animation whose first frame has a transparent index.
    "gray_ramp_12x8.gif": gray_gif,
    "gray_ramp_transparent_12x8.gif": lambda: gray_gif(transparency=True),
    "interlaced_24x20.gif": lambda: encode(picture("RGB", 24, 20, 35).convert("P"), "GIF", interlace=True),
    "animated_transparent_12x8.gif": lambda: animated_gif(True),
    "animated_opaque_12x8.gif": lambda: animated_gif(False),
    "no_color_table_12x8.gif": no_table_gif,
    # The gray ramp as the frame's own color table: beside a global table of
    # colors, with a transparent index (the form of local_ramp_table_40x30.gif
    # of images/, with the index), and beside no global table.
    "local_ramp_transparent_12x8.gif": lambda: local_ramp_gif(True, transparency=True),
    "local_ramp_no_global_12x8.gif": lambda: local_ramp_gif(False),
    # WebP: lossless without alpha, and EXIF and XMP in the extended container.
    "lossless_12x8.webp": lossless_webp,
    "exif6_lossless_12x8.webp": lambda: webp_with(lossless_webp(), exif=tiff_exif(6)),
    "exif6_prefixed_12x8.webp": lambda: webp_with(lossless_webp(), exif=exif_segment(6)),
    "exif5_big_endian_12x8.webp": lambda: webp_with(lossless_webp(), exif=tiff_exif(5, True)),
    "exif8_lossy_12x8.webp": lambda: webp_with(
        encode(picture("RGB", 12, 8, 36), "WEBP", quality=80), exif=tiff_exif(8)
    ),
    "exif6_lossy_alpha_12x8.webp": lambda: encode(
        picture("RGBA", 12, 8, 37), "WEBP", quality=80, exif=tiff_exif(6)
    ),
    "xmp6_12x8.webp": lambda: webp_with(lossless_webp(), xmp_packet=xmp(6)),
    # XMP in a WebP: beside EXIF data with an orientation, and in a file
    # whose VP8X chunk does not flag XMP (byte 20 holds the flags).
    "xmp6_exif3_12x8.webp": lambda: webp_with(lossless_webp(), exif=tiff_exif(3), xmp_packet=xmp(6)),
    "xmp6_unflagged_12x8.webp": lambda: (lambda data: data[:20] + bytes([data[20] & ~0x04]) + data[21:])(
        webp_with(lossless_webp(), xmp_packet=xmp(6))
    ),
    # BMP: the forms Pillow reads as mode L, 1 and P, and rows from the top.
    "gray_palette_12x8.bmp": lambda: palette_bmp(8, 38, gray=True),
    "black_white_1bit_12x8.bmp": lambda: palette_bmp(1, 39, gray=True),
    "two_color_1bit_12x8.bmp": lambda: palette_bmp(1, 40),
    "palette4_12x8.bmp": lambda: palette_bmp(4, 41),
    "gray_palette4_12x8.bmp": lambda: palette_bmp(4, 42, gray=True),
    # Three pixels in a row of four bytes: long enough for Pillow's decoder
    # of a byte per pixel, which then reads two pixels as one.
    "gray_palette4_3x2.bmp": lambda: palette_bmp(4, 68, gray=True, size=(3, 2)),
    "top_down_12x8.bmp": top_down_bmp,
    # JPEG EXIF: each orientation, both byte orders, two segments, XMP, and
    # the gray and CMYK color spaces.
    **{f"exif{tag}_13x9.jpg": (lambda tag=tag: jpeg(segments=[exif_segment(tag)])) for tag in range(1, 9)},
    "exif6_big_endian_13x9.jpg": lambda: jpeg(segments=[exif_segment(6, True)]),
    "exif_6_then_3_13x9.jpg": lambda: jpeg(segments=[exif_segment(6), exif_segment(3)]),
    "exif_3_then_6_13x9.jpg": lambda: jpeg(segments=[exif_segment(3), exif_segment(6)]),
    "exif_empty_then_6_13x9.jpg": lambda: jpeg(segments=[b"Exif\x00\x00", exif_segment(6)]),
    "exif_tag0_13x9.jpg": lambda: jpeg(segments=[exif_segment(0)]),
    "exif_tag9_13x9.jpg": lambda: jpeg(segments=[exif_segment(9)]),
    "xmp6_13x9.jpg": lambda: jpeg(segments=[b"http://ns.adobe.com/xap/1.0/\x00" + xmp(6)]),
    "xmp6_exif3_13x9.jpg": lambda: jpeg(
        segments=[b"http://ns.adobe.com/xap/1.0/\x00" + xmp(6), exif_segment(3)]
    ),
    # XMP: the orientation as an element, two packets (the last one counts),
    # and beside EXIF data that holds no Orientation entry, an entry that is
    # no orientation (9), no data at all, and bytes that are not TIFF data.
    "xmp6_element_13x9.jpg": lambda: jpeg(
        segments=[XMP_SEGMENT + b"<x:xmpmeta><tiff:Orientation>6</tiff:Orientation></x:xmpmeta>"]
    ),
    "xmp_6_then_8_13x9.jpg": lambda: jpeg(segments=[XMP_SEGMENT + xmp(6), XMP_SEGMENT + xmp(8)]),
    "xmp6_exif_no_orientation_13x9.jpg": lambda: jpeg(
        segments=[b"Exif\x00\x00" + NO_ORIENTATION, XMP_SEGMENT + xmp(6)]
    ),
    "xmp6_exif_tag9_13x9.jpg": lambda: jpeg(segments=[exif_segment(9), XMP_SEGMENT + xmp(6)]),
    "xmp6_exif_empty_13x9.jpg": lambda: jpeg(segments=[b"Exif\x00\x00", XMP_SEGMENT + xmp(6)]),
    "xmp6_exif_not_tiff_13x9.jpg": lambda: jpeg(
        segments=[b"Exif\x00\x00not TIFF data", XMP_SEGMENT + xmp(6)]
    ),
    # The Orientation entry as Pillow reads its value: a LONG, the first of
    # two SHORT values, a rational, the last of two entries, and a BYTE,
    # which is no number for Pillow.
    "exif_long6_13x9.jpg": lambda: jpeg(segments=[b"Exif\x00\x00" + exif_entries((4, 1, struct.pack("<I", 6)))]),
    "exif_two_values_6_3_13x9.jpg": lambda: jpeg(
        segments=[b"Exif\x00\x00" + exif_entries((3, 2, struct.pack("<HH", 6, 3)))]
    ),
    "exif_rational6_13x9.jpg": lambda: jpeg(
        segments=[b"Exif\x00\x00" + exif_entries((5, 1, struct.pack("<II", 12, 2)))]
    ),
    "exif_entries_3_then_6_13x9.jpg": lambda: jpeg(
        segments=[b"Exif\x00\x00" + exif_entries((3, 1, struct.pack("<H", 3)), (3, 1, struct.pack("<H", 6)))]
    ),
    "exif_byte6_13x9.jpg": lambda: jpeg(segments=[b"Exif\x00\x00" + exif_entries((1, 1, b"\x06"))]),
    "exif6_gray_13x9.jpg": lambda: jpeg("L", segments=[exif_segment(6)]),
    # libjpeg warnings. Pillow keeps the pixels of each but the last.
    "stray16_before_eoi_13x9.jpg": lambda: jpeg_stray(jpeg()),
    "stray16_before_eoi_progressive_13x9.jpg": lambda: jpeg_stray(jpeg(progressive=True)),
    "stray16_before_eoi_gray_13x9.jpg": lambda: jpeg_stray(jpeg("L")),
    "stray16_before_eoi_exif6_13x9.jpg": lambda: jpeg_stray(jpeg(segments=[exif_segment(6)])),
    "stray16_before_restart_13x9.jpg": lambda: jpeg_stray(
        jpeg(subsampling=0, restart_marker_blocks=1), b"\xff\xd0"
    ),
    "cut_scan_13x9.jpg": lambda: jpeg_cut(jpeg(subsampling=0), 0.5),
    "no_end_marker_13x9.jpg": lambda: jpeg()[:-2],
    "exif6_cmyk_13x9.jpg": lambda: (
        lambda data: data[:2] + b"\xff\xe1" + struct.pack(">H", len(exif_segment(6)) + 2) + exif_segment(6) + data[2:]
    )(encode(picture("RGB", 13, 9, 2).convert("CMYK"), "JPEG", quality=90)),
    # PNG EXIF: the eXIf chunk before the pixel data, after it, and both; in
    # each channel layout; and XMP alone.
    "exif6_12x8.png": lambda: exif_png(6),
    "exif6_after_idat_12x8.png": lambda: exif_png(6, late=True),
    # The chunk starts with the `Exif\0\0` of a JPEG segment.
    "exif6_prefixed_12x8.png": lambda: png(
        gradient(12, 8, 60), 8, 2, before=[(b"eXIf", exif_segment(6))]
    ),
    "exif3_then_6_after_idat_12x8.png": lambda: exif_png(6, both=3),
    "exif5_gray_12x8.png": lambda: exif_png(5, "L"),
    "exif7_gray_alpha_12x8.png": lambda: exif_png(7, "LA"),
    "exif8_rgba_12x8.png": lambda: exif_png(8, "RGBA"),
    "exif6_palette_trns_12x8.png": lambda: (
        lambda data: data[:33] + png_chunk(b"eXIf", tiff_exif(6)) + data[33:]
    )(palette_png(4, 43, trns=[0, 128])),
    "exif6_gray16_trns_12x8.png": lambda: png(
        noise16(12, 8, 1, 44), 16, 0, before=[(b"tRNS", struct.pack(">H", 77)), (b"eXIf", tiff_exif(6))]
    ),
    "xmp6_12x8.png": lambda: png(
        gradient(12, 8, 45), 8, 2, before=[(b"iTXt", b"XML:com.adobe.xmp\x00\x00\x00\x00\x00" + xmp(6))]
    ),
    # XMP in a PNG: after the pixel data, in a tEXt chunk, beside an eXIf
    # chunk with no Orientation entry after the pixel data, and compressed.
    "xmp8_after_idat_12x8.png": lambda: png(gradient(12, 8, 63), 8, 2, after=[(b"iTXt", xmp_text(xmp(8)))]),
    "xmp6_text_12x8.png": lambda: png(
        gradient(12, 8, 64), 8, 2, before=[(b"tEXt", b"XML:com.adobe.xmp\x00" + xmp(6))]
    ),
    "xmp6_exif_no_orientation_12x8.png": lambda: png(
        gradient(12, 8, 65), 8, 2, before=[(b"iTXt", xmp_text(xmp(6)))], after=[(b"eXIf", NO_ORIENTATION)]
    ),
    "xmp6_compressed_12x8.png": lambda: png(
        gradient(12, 8, 66), 8, 2, before=[(b"iTXt", xmp_text(xmp(6), compress=True))]
    ),
    # An animated PNG: an eXIf chunk between the pixel data and the second
    # frame, which Pillow reads, and an eXIf chunk and an XMP packet after
    # the frames, which it does not read.
    "animated_exif6_before_second_frame_12x8.png": lambda: animated_png(between=[(b"eXIf", tiff_exif(6))]),
    "animated_exif6_after_frames_12x8.png": lambda: animated_png(after=[(b"eXIf", tiff_exif(6))]),
    "animated_xmp8_after_frames_12x8.png": lambda: animated_png(after=[(b"iTXt", xmp_text(xmp(8)))]),
    # TIFF, ICO and PNM, which the crate decodes as its `decode_rgb` functions
    # do, and QOI, which it does not decode.
    "gray_12x8.tiff": lambda: tiff("L"),
    "bilevel_12x8.tiff": lambda: tiff("1"),
    "gray_alpha_12x8.tiff": lambda: tiff("LA"),
    "palette_12x8.tiff": lambda: tiff("P"),
    "rgba_12x8.tiff": lambda: tiff("RGBA"),
    "cmyk_12x8.tiff": lambda: tiff("CMYK"),
    "gray16_12x8.tiff": lambda: tiff("I;16"),
    "rgb48_12x8.tiff": tiff_rgb48,
    "float_12x8.tiff": lambda: tiff("F"),
    "lzw_12x8.tiff": lambda: tiff("RGB", compression="tiff_lzw"),
    "deflate_12x8.tiff": lambda: tiff("RGB", compression="tiff_adobe_deflate"),
    "orientation6_12x8.tiff": lambda: tiff("RGB", tiffinfo={274: 6}),
    "orientation3_gray_12x8.tiff": lambda: tiff("L", tiffinfo={274: 3}),
    # No Orientation tag, and an XMP tag whose packet names an orientation.
    "xmp6_12x8.tiff": lambda: tiff("RGB", tiffinfo={700: xmp(6)}),
    "png_entry_16x16.ico": lambda: encode(picture("RGBA", 16, 16, 46), "ICO", sizes=[(16, 16)]),
    "bmp_entry_16x16.ico": lambda: encode(
        picture("RGBA", 16, 16, 47), "ICO", sizes=[(16, 16)], bitmap_format="bmp"
    ),
    # Pillow keeps no EXIF of an icon: the entry is a PNG with an eXIf chunk.
    "png_entry_exif6_12x8.ico": lambda: ico_of_png(exif_png(6), 12, 8),
    # It keeps no transparency entry either: a PNG entry with palette alpha,
    # with an RGB key and with a gray key.
    "png_entry_palette_trns_12x8.ico": lambda: ico_of_png(palette_png(4, 72, trns=[0, 128, 255, 7]), 12, 8),
    "png_entry_rgb_key_12x8.ico": lambda: ico_of_png(
        png(gradient(12, 8, 34) // 128 * 128, 8, 2, before=[(b"tRNS", struct.pack(">3H", 128, 0, 128))]), 12, 8
    ),
    "png_entry_gray_key_12x8.ico": lambda: ico_of_png(
        png(np.full((8, 12, 1), 7) + (np.arange(12)[None, :, None] % 2) * 40, 8, 0, before=[(b"tRNS", b"\x00\x07")]),
        12,
        8,
    ),
    # A 32-bit bitmap entry with alpha in its pixels and in its mask.
    "bmp32_entry_mask_16x16.ico": lambda: ico_of_bmp32(32),
    "bmp32_entry_mask_24_bits_16x16.ico": lambda: ico_of_bmp32(24),
    "bilevel_12x8.pbm": pbm,
    "gray_12x8.pgm": lambda: pnm("P5", 12, 8, 255, gradient(12, 8, 48)[..., 0].tobytes()),
    "gray16_12x8.pgm": lambda: pnm("P5", 12, 8, 65535, noise16(12, 8, 1, 49).astype(">u2").tobytes()),
    "gray_maxval15_12x8.pgm": lambda: pnm("P5", 12, 8, 15, (gradient(12, 8, 50)[..., 0] // 16).tobytes()),
    "rgb_12x8.ppm": lambda: pnm("P6", 12, 8, 255, gradient(12, 8, 51).tobytes()),
    "rgb48_12x8.ppm": lambda: pnm("P6", 12, 8, 65535, noise16(12, 8, 3, 52).astype(">u2").tobytes()),
    "gray_maxval1023_12x8.pgm": lambda: pnm(
        "P5", 12, 8, 1023, (noise16(12, 8, 1, 61) >> 6).astype(">u2").tobytes()
    ),
    "rgb_maxval1023_12x8.ppm": lambda: pnm(
        "P6", 12, 8, 1023, (noise16(12, 8, 3, 62) >> 6).astype(">u2").tobytes()
    ),
    "plain_rgb_3x2.ppm": lambda: b"P3\n3 2\n255\n" + b" ".join(
        str(v).encode() for v in gradient(3, 2, 53).ravel()
    ) + b"\n",
    "rgb_12x8.qoi": lambda: qoi("RGB"),
    "rgba_12x8.qoi": lambda: qoi("RGBA"),
    "rgb_dxt1_12x8.dds": lambda: encode(picture("RGB", 12, 8, 54), "DDS", pixel_format="DXT1"),
    "rgba_dxt5_12x8.dds": lambda: encode(picture("RGBA", 12, 8, 55), "DDS", pixel_format="DXT5"),
    "rgba_uncompressed_12x8.dds": lambda: encode(picture("RGBA", 12, 8, 56), "DDS"),
    # Formats that the first bytes name and Pillow does not open.
    "rgba_4x3.ff": farbfeld,
    "rgbe_2x1.hdr": radiance_hdr,
    "magic_only.exr": lambda: b"\x76\x2f\x31\x01\x02\x00\x00\x00" + bytes(8),
    # Formats that Pillow opens and the crate does not decode.
    "rgb_12x8.tga": lambda: encode(picture("RGB", 12, 8, 57), "TGA"),
    "rgb_12x8.avif": lambda: encode(picture("RGB", 12, 8, 58), "AVIF", quality=80),
}

# ------------------------------------------------- where the crate differs

# Pillow and the crate both refuse these; the crate's error kind.
REJECTED = {
    "images/corrupt.png": "InvalidInput",
    "images/garbage.bin": "InvalidInput",
    "images/truncated_96x80.png": "InvalidInput",
    # Over Pillow's decompression-bomb limit, and over the crate's output cap.
    "images/huge_palette_14000x13000.png": "LimitExceeded",
    # Pillow reads the text chunk named interlace as its deinterlace switch,
    # and then finds no interlaced rows in the pixel data.
    "decode_channels/interlace_text_12x8.png": "Unsupported",
    # Pillow opens a 4-bit BMP with the gray ramp in mode L and sets up a
    # decoder that takes a byte per pixel, which the rows are too short for.
    "decode_channels/gray_palette4_12x8.bmp": "Unsupported",
    # Pillow fails to load a palette whose tRNS chunk names entry 257.
    "decode_channels/palette_trns_257_12x8.png": "InvalidInput",
    # Pillow fails to load a JPEG that ends before its end marker.
    "decode_channels/no_end_marker_13x9.jpg": "InvalidInput",
    # Formats that the first bytes name and Pillow does not open.
    "decode_channels/rgba_4x3.ff": "Unsupported",
    "decode_channels/rgbe_2x1.hdr": "Unsupported",
    "decode_channels/magic_only.exr": "Unsupported",
}

# Pillow refuses and the crate decodes: file -> reason.
ACCEPTED = {}

PLAIN, EXIF = "decode_channels", "decode_channels_exif"
BOTH = [PLAIN, EXIF]

# Pillow decodes and the crate refuses: file -> (error kind, reason), or
# (error kind, reason, [columns]) for a refusal in a part of the columns.
KNOWN_GAPS = {
    "decode_channels/stray16_before_restart_13x9.jpg": (
        "InvalidInput",
        "libjpeg warns of stray bytes before a restart marker, and the crate keeps that warning "
        "before the end marker only",
    ),
    "decode_channels/cut_scan_13x9.jpg": (
        "InvalidInput",
        "libjpeg warns that the pixel data ends early, which is not a warning that the crate keeps",
    ),
    "decode_channels/float_12x8.tiff": (
        "Unsupported",
        "the image crate's TIFF decoder refuses 32-bit float gray, which Pillow opens as mode F",
    ),
    "decode_channels/gray_alpha_12x8.tiff": (
        "Unsupported",
        "the image crate's TIFF decoder refuses gray with alpha, which Pillow opens as mode LA",
    ),
    "decode_channels/palette_12x8.tiff": (
        "Unsupported",
        "the image crate's TIFF decoder refuses a palette, which Pillow opens as mode P",
    ),
    "decode_channels/cmyk_12x8.tiff": (
        "Unsupported",
        "the crate refuses a CMYK TIFF, as its decode_rgb functions do: the image crate converts it "
        "other than Pillow",
    ),
    **dict.fromkeys(
        [
            "decode_channels/gray16_12x8.pgm",
            "decode_channels/gray_maxval15_12x8.pgm",
            "decode_channels/gray_maxval1023_12x8.pgm",
            "decode_channels/rgb48_12x8.ppm",
            "decode_channels/rgb_maxval1023_12x8.ppm",
        ],
        (
            "Unsupported",
            "the crate refuses a PNM whose maxval is not 255, as its decode_rgb functions do: the image "
            "crate scales such samples with other rounding than Pillow",
        ),
    ),
    **dict.fromkeys(
        ["decode_channels/rgb_12x8.qoi", "decode_channels/rgba_12x8.qoi"],
        ("Unsupported", "the crate does not decode QOI, and neither do its decode_rgb functions"),
    ),
    **dict.fromkeys(
        [
            "decode_channels/rgb_dxt1_12x8.dds",
            "decode_channels/rgba_dxt5_12x8.dds",
            "decode_channels/rgba_uncompressed_12x8.dds",
        ],
        (
            "Unsupported",
            "the crate does not decode DDS: the image crate's decoder gives RGB for DXT1, which Pillow "
            "opens as RGBA, other colors for DXT5, and refuses an uncompressed file",
        ),
    ),
    "decode_channels/rgb_12x8.avif": ("Unsupported", "the crate has no AVIF decoder"),
    "decode_channels/rgb_12x8.tga": (
        "InvalidInput",
        "the crate has no TGA decoder, and the first bytes of a TGA file name no format",
    ),
    "decode_channels/no_color_table_12x8.gif": (
        "InvalidInput",
        "the gif crate refuses a frame with no color table, which Pillow opens as mode L",
    ),
    "images/interlace_text_1x32.png": (
        "Unsupported",
        "Pillow reads a text chunk named interlace back as its deinterlace switch, and reads the rows of "
        "this plain file in Adam7 order; the crate refuses a PNG with such a chunk before IDAT",
    ),
    "decode_channels/interlace_text_empty_12x8.png": (
        "Unsupported",
        "the crate refuses every PNG with a text chunk named interlace before IDAT; Pillow reads an empty "
        "text as no switch, and decodes this file",
    ),
    "decode_channels/gray_palette4_3x2.bmp": (
        "Unsupported",
        "the crate refuses a 4-bit BMP whose palette is the gray ramp; Pillow reads a byte per pixel from "
        "it, so two pixels as one, where its rows are long enough for that",
    ),
    "decode_channels/xmp6_compressed_12x8.png": (
        "Unsupported",
        "the crate does not inflate a compressed XMP text chunk, from which Pillow takes tiff:Orientation",
        [EXIF],
    ),
}

# The crate decodes other pixels or other channels than Pillow, with no error:
# file -> ([columns], reason).
DIVERGES = {
    "images/bmp16_555_50x40.bmp": (BOTH, "the image crate rounds 5-bit fields where Pillow truncates"),
    "images/bmp16_565_50x40.bmp": (
        BOTH,
        "the image crate rounds 5-bit and 6-bit fields where Pillow truncates",
    ),
    "images/bmp16_alpha_mask_50x40.bmp": (
        BOTH,
        "the image crate reads an alpha mask that Pillow ignores, and rounds 5-bit fields where Pillow truncates",
    ),
    "images/rle8_gap_40x30.bmp": (BOTH, "Pillow fills RLE gaps with palette entry 0"),
    "images/two_color_8bit_40x30.bmp": (
        BOTH,
        "Pillow reads an 8-bit BMP with a black and white palette as mode 1, one bit per pixel",
    ),
    "decode_channels/xmp6_12x8.tiff": (
        BOTH,
        "Pillow turns a TIFF with no Orientation tag by the tiff:Orientation of its XMP tag; the crate reads "
        "the Orientation tag alone, as its decode_rgb functions do",
    ),
}

# A loader gets other pixels from the cell than from the file: file -> reason.
LOADERS_DISAGREE = {}

COLUMNS = {
    "decode_channels": lambda image: channels(image),
    "decode_channels_exif": lambda image: channels(ImageOps.exif_transpose(image)),
}


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def pillow_cell(data, column):
    """Pillow's output for one column and the facts of the row, or its error."""
    try:
        source = Image.open(io.BytesIO(data))
        source.load()
        facts = {"mode": held(source).mode, "rule": rule(held(source))}
        image = COLUMNS[column](source)
        if column == "decode_channels":
            facts["loaders_agree"] = loaders_agree(source, image)
    except Exception as error:  # noqa: BLE001 -- the refusal is the recorded result
        return None, None, re.sub(r" at 0x[0-9a-f]+", "", f"{type(error).__name__}: {error}")
    cell = {
        "format": FORMATS[image.mode],
        "sha256": sha256(image.tobytes()),
        "width": image.width,
        "height": image.height,
    }
    return cell, facts, None


def decode_row(name, data):
    row = {}
    for column in COLUMNS:
        cell, facts, error = pillow_cell(data, column)
        gap = KNOWN_GAPS.get(name)
        gap = gap if gap and column in (*gap, BOTH)[2] else None
        diverges = DIVERGES.get(name)
        diverges = diverges if diverges and column in diverges[0] else None
        if error is not None and name in ACCEPTED:
            row[column] = {"accepted": ACCEPTED[name], "pillow_error": error}
            continue
        if error is not None:
            assert name in REJECTED and not gap and not diverges, f"{name} {column}: {error}"
            row[column] = {"rejected": REJECTED[name], "pillow_error": error}
            continue
        assert name not in REJECTED, f"{name} {column}: Pillow decodes"
        row.setdefault("mode", facts["mode"])
        row.setdefault("rule", facts["rule"])
        if "loaders_agree" in facts:
            assert facts["loaders_agree"] != (name in LOADERS_DISAGREE), f"{name}: loaders"
            if name in LOADERS_DISAGREE:
                row["loaders_disagree"] = LOADERS_DISAGREE[name]
        if gap:
            assert not diverges, (name, column)
            row[column] = {"rejected": gap[0], "known_gap": gap[1]}
        elif diverges:
            row[column] = {"diverges": diverges[1], **cell}
        else:
            row[column] = cell
    # The facts first, then the columns.
    return {key: row[key] for key in ("mode", "rule", "loaders_disagree", *COLUMNS) if key in row}


def dump(table):
    """The table's fields one per line, and each row on one line."""
    lines = [f"  {json.dumps(key)}: {json.dumps(value)}" for key, value in table.items() if key != "images"]
    images = ",\n".join(f"    {json.dumps(name)}: {json.dumps(row)}" for name, row in table["images"].items())
    return "{\n" + ",\n".join(lines) + ',\n  "images": {\n' + images + "\n  }\n}\n"


def own_bytes(name, check):
    path = OWN / name
    data = FILES[name]()
    if check:
        assert path.read_bytes() == data, f"decode_channels/{name} differs"
    else:
        path.write_bytes(data)
    return data


def rows(check):
    files = {}
    for directory, suffixes in SHARED.items():
        for path in sorted((HERE / directory).iterdir()):
            if suffixes is None or path.suffix in suffixes:
                files[f"{directory}/{path.name}"] = path.read_bytes()
    OWN.mkdir(exist_ok=True)
    extra = {path.name for path in OWN.iterdir()} - set(FILES)
    assert not extra, f"files not in FILES: {sorted(extra)}"
    for name in sorted(FILES):
        files[f"decode_channels/{name}"] = own_bytes(name, check)
    return files


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    assert PIL.__version__.startswith("12.3."), "the crate mirrors Pillow 12.3"
    files = rows(args.check)
    for table in (REJECTED, ACCEPTED, KNOWN_GAPS, DIVERGES, LOADERS_DISAGREE):
        assert set(table) <= set(files), set(table) - set(files)
    table = {
        "pillow": PIL.__version__,
        "versions": {"numpy": np.__version__},
        "columns": {
            "decode_channels": "channels(Image.open(f))",
            "decode_channels_exif": "channels(ImageOps.exif_transpose(Image.open(f)))",
        },
        "rules": {key: {"format": FORMATS[mode], "pillow": text} for key, (mode, text) in RULES.items()},
        "images": {name: decode_row(name, data) for name, data in files.items()},
    }
    text = dump(table)
    if args.check:
        assert (HERE / "decode_channels.json").read_text() == text, "decode_channels.json differs"
        print(f"checked {len(files)} files and decode_channels.json")
        return
    (HERE / "decode_channels.json").write_text(text)
    print(f"wrote {len(files)} files and decode_channels.json")


if __name__ == "__main__":
    main()
