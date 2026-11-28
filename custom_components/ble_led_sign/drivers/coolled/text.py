"""Build CoolLED text/image transfer packets."""

from __future__ import annotations

import json
import os
import re
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from ...const import (
    CMD_ANIMATE,
    CMD_DRAW,
    CMD_TEXT,
    COLOR_TYPE_SINGLE,
    MAX_ANIMATION_FRAMES,
    TEXT_CHUNK_SIZE,
)
from .colors import luminance, resolve_color
from .protocol import build_frame, xor_checksum

_HAS_CYRILLIC = re.compile(r"[\u0400-\u04FF]")  # Cyrillic Unicode block


def _get_system_font_path(font_name: str) -> str | None:
    """Find system font file path by name (case-insensitive)."""
    system_font_dirs = [
        r"C:\Windows\Fonts",  # Windows
        "/usr/share/fonts",   # Linux
        "/usr/local/share/fonts",
        "/System/Library/Fonts",  # macOS
        "/Library/Fonts",
        os.path.expanduser("~/Library/Fonts"),
    ]
    for font_dir in system_font_dirs:
        if os.path.isdir(font_dir):
            # Direct match
            sys_path = os.path.join(font_dir, font_name)
            if os.path.exists(sys_path):
                return sys_path
            # Case-insensitive search
            for fname in os.listdir(font_dir):
                if fname.lower() == font_name.lower():
                    return os.path.join(font_dir, fname)
    return None


def _encode_column_plane(
    pixels,
    columns: int,
    rows: int,
    channel: int | None,
    threshold: int,
    invert: bool,
) -> list[int]:
    """Pack one graffiti bitplane (column-major).

    Layout depends on matrix height:
    - Up to 12 rows: 8+4 layout (upper byte rows 0-7, lower byte bits 3-0 for rows 8-11)
    - 13-16 rows: 8+8 layout (upper byte rows 0-7, lower byte bits 7-0 for rows 8-15)
    """
    result: list[int] = []
    use_8plus8 = rows > 12
    for col in range(columns):
        upper = 0
        lower = 0
        # Upper byte: rows 0-7 (MSB = row 0)
        for row in range(min(8, rows)):
            r, g, b = pixels[col, row]
            lit = _pixel_lit(r, g, b, channel, threshold, invert)
            if lit:
                upper |= 1 << (7 - row)
        # Lower byte: rows 8-11 (4 bits) or 8-15 (8 bits)
        if use_8plus8:
            # 8+8 layout for 13-16 row matrices: MSB = row 8
            for row in range(8, min(16, rows)):
                r, g, b = pixels[col, row]
                lit = _pixel_lit(r, g, b, channel, threshold, invert)
                if lit:
                    lower |= 1 << (15 - row)
        else:
            # 8+4 layout for up to 12 row matrices: LSB = row 11
            for row in range(8, min(12, rows)):
                r, g, b = pixels[col, row]
                lit = _pixel_lit(r, g, b, channel, threshold, invert)
                if lit:
                    lower |= 1 << (11 - row)
            lower &= 0x0F  # Only lower 4 bits used
        result.extend([upper, lower])
    return result


def _pixel_lit(
    r: int,
    g: int,
    b: int,
    channel: int | None,
    threshold: int,
    invert: bool,
) -> bool:
    if channel is None:
        lit = luminance(r, g, b) >= threshold
        return not lit if invert else lit
    return (r, g, b)[channel] >= threshold


def _glyph_column_bytes(pixels, width: int, height: int) -> list[int]:
    """Encode a 1-bit character glyph into column-major bytes.

    Layout depends on matrix height:
    - Up to 12 rows: 8+4 layout (upper byte rows 0-7, lower byte bits 3-0 for rows 8-11)
    - 13-16 rows: 8+8 layout (upper byte rows 0-7, lower byte bits 7-0 for rows 8-15)
    """
    row_bytes: list[int] = []
    use_8plus8 = height > 12
    for col in range(width):
        upper = 0
        lower = 0
        # Upper byte: rows 0-7 (MSB = row 0)
        for row in range(min(8, height)):
            if pixels[row * width + col]:
                upper |= 1 << (7 - row)
        # Lower byte: rows 8-11 (4 bits) or 8-15 (8 bits)
        if use_8plus8:
            # 8+8 layout for 13-16 row matrices: MSB = row 8
            for row in range(8, min(16, height)):
                if pixels[row * width + col]:
                    lower |= 1 << (15 - row)
        else:
            # 8+4 layout for up to 12 row matrices: LSB = row 11
            for row in range(8, min(12, height)):
                if pixels[row * width + col]:
                    lower |= 1 << (11 - row)
            lower &= 0x0F  # Only lower 4 bits used
        row_bytes.extend([upper, lower])
    return row_bytes


def build_chunked_frames(command: int, payload_body: list[int]) -> list[bytes]:
    """Split a payload into checksummed BLE frames for text/draw/animation."""
    chunks: list[list[int]] = []
    for offset in range(0, len(payload_body), TEXT_CHUNK_SIZE):
        chunks.append(payload_body[offset : offset + TEXT_CHUNK_SIZE])

    total_len = len(payload_body)
    frames: list[bytes] = []
    for index, chunk in enumerate(chunks):
        header: list[int] = [0x00]
        header.extend([(total_len >> 8) & 0xFF, total_len & 0xFF])
        header.extend([(index >> 8) & 0xFF, index & 0xFF])
        header.append(len(chunk) & 0xFF)
        packet = header + chunk
        packet.append(xor_checksum(packet))
        frames.append(build_frame([command, *packet]))
    return frames


def _render_text_bitmap(
    text: str,
    height: int,
    color_type: int = COLOR_TYPE_SINGLE,
    text_color: tuple[int, int, int] = (255, 255, 255),
) -> tuple[list[int], list[int]]:
    """Render text into per-character widths (in columns) and dot-matrix bytes.

    For RGB matrices (color_type >= 2): produces 3 sequential planes (R, G, B)
    matching Arduino LED1248 protocol: Plane → Column → Byte.
    For mono/7-color: single plane.
    """
    if not text:
        text = " "

    # Detect Cyrillic to choose appropriate font
    has_cyrillic = bool(_HAS_CYRILLIC.search(text))

    # Use bundled Galmuri font (Latin pixel-perfect), fallback to system font for Cyrillic
    font_size = max(10, int(height * 0.85))
    if has_cyrillic:
        # System font with Cyrillic support (Arial, DejaVu Sans, etc.)
        font_path = _get_system_font_path("arial.ttf")
        if font_path:
            try:
                font = ImageFont.truetype(font_path, font_size)
            except OSError:
                font = ImageFont.load_default()
        else:
            font = ImageFont.load_default()
    else:
        # Bundled Galmuri font (Latin pixel-perfect)
        font_path = Path(__file__).resolve().parents[2] / "fonts" / "galmuri" / "Galmuri14.ttf"
        try:
            font = ImageFont.truetype(str(font_path), font_size)
        except OSError:
            font = ImageFont.load_default()

    dummy = Image.new("1", (1, 1))
    draw = ImageDraw.Draw(dummy)
    char_widths: list[int] = []  # widths in COLUMNS (not bytes)

    # Collect 1-bit glyph masks for all characters
    glyph_masks: list[tuple[list[int], int]] = []  # (mask_data, width)
    total_width = 0

    for char in text:
        # Get accurate bbox for this character
        bbox = draw.textbbox((0, 0), char, font=font)
        left, top, right, bottom = bbox
        width = max(1, right - left)  # character width in COLUMNS

        # Create glyph image at exact bbox size, draw at offset to handle bearing
        glyph_img = Image.new("1", (width, font_size), 0)
        # Draw at (-left, -top) to align glyph origin to (0,0) of glyph_img
        ImageDraw.Draw(glyph_img).text((-left, -top), char, font=font, fill=1)

        # Center vertically in full matrix height
        img = Image.new("1", (width, height), 0)
        y_offset = (height - font_size) // 2
        img.paste(glyph_img, (0, max(0, y_offset)))

        # Store 1-bit mask data (flat list of 0/1)
        mask_data = list(img.getdata())
        glyph_masks.append((mask_data, width))
        char_widths.append(width)
        total_width += width

    # Encode glyph masks to column-major bytes
    # For RGB: 3 sequential planes (R, G, B), each plane = total_width * 2 bytes
    # For mono: 1 plane
    is_rgb = color_type >= 2

    matrix: list[int] = []

    if is_rgb:
        # RGB: encode each plane separately using text_color channels
        # Plane order: R (channel 0), G (channel 1), B (channel 2) - matches Arduino LED1248
        for channel in range(3):
            plane_bytes: list[int] = []
            for mask_data, width in glyph_masks:
                # Create a temporary pixel accessor for _encode_column_plane
                # We need to simulate pixels[width][height] where each pixel is either text_color or black
                class MaskPixels:
                    def __init__(self, mask, w, h, color, ch):
                        self.mask = mask
                        self.w = w
                        self.h = h
                        self.color = color
                        self.ch = ch
                    def __getitem__(self, pos):
                        col, row = pos
                        idx = row * self.w + col
                        if self.mask[idx]:
                            return self.color
                        return (0, 0, 0)

                mask_pixels = MaskPixels(mask_data, width, height, text_color, channel)
                plane_bytes.extend(_encode_column_plane(mask_pixels, width, height, channel, 128, False))
            matrix.extend(plane_bytes)
    else:
        # Mono/7-color: single plane (luminance of text_color)
        plane_bytes: list[int] = []
        for mask_data, width in glyph_masks:
            class MaskPixels:
                def __init__(self, mask, w, h):
                    self.mask = mask
                    self.w = w
                    self.h = h
                def __getitem__(self, pos):
                    col, row = pos
                    idx = row * self.w + col
                    return (255, 255, 255) if self.mask[idx] else (0, 0, 0)

            mask_pixels = MaskPixels(mask_data, width, height)
            plane_bytes.extend(_encode_column_plane(mask_pixels, width, height, None, 128, False))
        matrix.extend(plane_bytes)

    return char_widths, matrix


def render_text_to_image(
    text: str,
    height: int,
    text_color: tuple[int, int, int] = (255, 255, 255),
    background: tuple[int, int, int] = (0, 0, 0),
) -> Image.Image:
    """Render text to a PIL RGB image for draw command (0x03).

    Used for RGB matrices where text command (0x02) doesn't support color.
    """
    if not text:
        text = " "

    # Use bundled Galmuri font (has Cyrillic + Latin, pixel-perfect)
    font_size = max(10, int(height * 0.85))
    font_path = Path(__file__).resolve().parents[2] / "fonts" / "galmuri" / "Galmuri14.ttf"
    try:
        font = ImageFont.truetype(str(font_path), font_size)
    except OSError:
        font = ImageFont.load_default()

    dummy = Image.new("1", (1, 1))
    draw = ImageDraw.Draw(dummy)

    # First pass: measure total width
    total_width = 0
    char_images = []
    for char in text:
        bbox = draw.textbbox((0, 0), char, font=font)
        left, top, right, bottom = bbox
        width = max(1, right - left)

        # Create glyph image
        glyph_img = Image.new("1", (width, font_size), 0)
        ImageDraw.Draw(glyph_img).text((-left, -top), char, font=font, fill=1)
        char_images.append((glyph_img, width))
        total_width += width

    # Create full image
    img = Image.new("RGB", (total_width, height), background)
    y_offset = (height - font_size) // 2

    x_pos = 0
    for glyph_img, width in char_images:
        # Convert 1-bit glyph to RGB
        glyph_rgb = Image.new("RGB", (width, font_size), background)
        glyph_pixels = glyph_img.load()
        rgb_pixels = glyph_rgb.load()
        for gx in range(width):
            for gy in range(font_size):
                if glyph_pixels[gx, gy]:
                    rgb_pixels[gx, gy] = text_color

        # Paste centered vertically
        img.paste(glyph_rgb, (x_pos, max(0, y_offset)))
        x_pos += width

    return img


def build_text_frames(
    text: str,
    rows: int = 12,
    color_type: int = COLOR_TYPE_SINGLE,
    text_color: tuple[int, int, int] = (255, 255, 255),
) -> list[bytes]:
    """Build framed text packets for CoolLED 1248 protocol."""
    char_widths, matrix = _render_text_bitmap(
        text, rows, color_type=color_type, text_color=text_color
    )
    while len(char_widths) < 80:
        char_widths.append(0)

    payload_body: list[int] = [0x00] * 24
    payload_body.append(len(text) & 0xFF)
    payload_body.extend(char_widths[:80])
    data_len = len(matrix)
    payload_body.extend([(data_len >> 8) & 0xFF, data_len & 0xFF])
    payload_body.extend(matrix)
    return build_chunked_frames(CMD_TEXT, payload_body)


def build_draw_frames(bitmap: list[int]) -> list[bytes]:
    """Build framed draw/graffiti packets (0x03)."""
    data_len = len(bitmap)
    payload_body: list[int] = [0x00] * 24
    payload_body.extend([(data_len >> 8) & 0xFF, data_len & 0xFF])
    payload_body.extend(bitmap)
    return build_chunked_frames(CMD_DRAW, payload_body)


def build_animation_frames(
    frame_data: list[int], frame_count: int, speed_ms: int
) -> list[bytes]:
    """Build framed animation packets (0x04)."""
    payload_body: list[int] = [0x00] * 24
    payload_body.append(frame_count & 0xFF)
    payload_body.extend([(speed_ms >> 8) & 0xFF, speed_ms & 0xFF])
    payload_body.extend(frame_data)
    return build_chunked_frames(CMD_ANIMATE, payload_body)


def image_to_draw_bytes(
    image: Image.Image,
    columns: int,
    rows: int,
    threshold: int = 128,
    invert: bool = False,
    color_type: int = 0,
) -> list[int]:
    """Convert a PIL image to CoolLED graffiti/draw bytes."""
    img = image.convert("RGB").resize((columns, rows), Image.LANCZOS)
    pixels = img.load()

    if color_type == COLOR_TYPE_SINGLE:
        return _encode_column_plane(pixels, columns, rows, None, threshold, invert)

    red = _encode_column_plane(pixels, columns, rows, 0, threshold, False)
    green = _encode_column_plane(pixels, columns, rows, 1, threshold, False)
    blue = _encode_column_plane(pixels, columns, rows, 2, threshold, False)
    return red + green + blue


def images_to_animation_bytes(
    images: list[Image.Image],
    columns: int,
    rows: int,
    threshold: int = 128,
    invert: bool = False,
    color_type: int = 0,
) -> list[int]:
    """Encode each animation frame and concatenate."""
    result: list[int] = []
    for image in images:
        result.extend(
            image_to_draw_bytes(
                image,
                columns,
                rows,
                threshold=threshold,
                invert=invert,
                color_type=color_type,
            )
        )
    return result


def load_animated_images(
    path: str, columns: int, rows: int
) -> tuple[list[Image.Image], int]:
    """Load GIF/APNG frames resized to the device resolution."""
    anim = Image.open(path)
    frame_count = getattr(anim, "n_frames", 1)
    if frame_count < 2:
        raise ValueError("Image is not animated")

    if frame_count > MAX_ANIMATION_FRAMES:
        raise ValueError(f"Animation has more than {MAX_ANIMATION_FRAMES} frames")

    frames: list[Image.Image] = []
    durations: list[int] = []
    for index in range(frame_count):
        anim.seek(index)
        frames.append(anim.convert("RGB").resize((columns, rows), Image.LANCZOS))
        durations.append(int(anim.info.get("duration", 500) or 500))

    speed_ms = max(50, min(2000, int(sum(durations) / len(durations))))
    return frames, speed_ms


def parse_jt_file(path: str) -> tuple[int, list[int], int, int]:
    """Parse a JT program file.

    Returns (command_byte, payload_body, frame_count, speed_ms).
    """
    with open(path, encoding="utf-8") as handle:
        document = json.load(handle)

    entry = document[0] if isinstance(document, list) else document
    data = entry.get("data", entry)

    payload_body: list[int] = [0x00] * 24

    if "graffitiData" in data:
        pixel_bits = [int(value) & 0xFF for value in data["graffitiData"]]
        payload_body.extend([(len(pixel_bits) >> 8) & 0xFF, len(pixel_bits) & 0xFF])
        payload_body.extend(pixel_bits)
        return CMD_DRAW, payload_body, 1, 0

    if "aniData" in data:
        pixel_bits = [int(value) & 0xFF for value in data["aniData"]]
        frame_count = int(data.get("frameNum", 1))
        delays = data.get("delays", 500)
        if isinstance(delays, list):
            speed_ms = int(delays[0]) if delays else 500
        else:
            speed_ms = int(delays)
        payload_body.append(frame_count & 0xFF)
        payload_body.extend([(speed_ms >> 8) & 0xFF, speed_ms & 0xFF])
        payload_body.extend(pixel_bits)
        return CMD_ANIMATE, payload_body, frame_count, speed_ms

    raise ValueError("JT file must contain graffitiData or aniData")


def resolve_text_color(color: str | None, color_type: int) -> tuple[int, int, int]:
    """Map a service color name to an RGB tuple for text rendering."""
    if not color:
        return (255, 255, 255)
    rgba = resolve_color(color, color_type)
    if rgba is None:
        return (255, 255, 255)
    return rgba[0], rgba[1], rgba[2]


def image_file_to_png_bytes(image: Image.Image) -> bytes:
    buf = BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()
