"""Procedural conference slides. One small texture, regenerated every few seconds."""

from __future__ import annotations

import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

SLIDE_W = 640
SLIDE_H = 360

_TITLES = (
    "Opening Remarks",
    "Today's Agenda",
    "Quarter Review",
    "Key Results",
    "Product Roadmap",
    "Audience Notes",
    "Workshop Brief",
    "Next Steps",
    "Case Study",
    "Budget Outlook",
)

_BACKGROUNDS = (
    (18, 42, 84),
    (24, 64, 58),
    (72, 32, 48),
    (38, 40, 52),
    (16, 56, 78),
    (48, 36, 22),
)


def _font(size: int) -> ImageFont.ImageFont:
    candidates = (
        Path(r"C:\Windows\Fonts\arialbd.ttf"),
        Path(r"C:\Windows\Fonts\arial.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    )
    for path in candidates:
        if path.is_file():
            try:
                return ImageFont.truetype(str(path), size)
            except OSError:
                continue
    return ImageFont.load_default()


def make_slide(rng: random.Random | None = None) -> bytes:
    """Return a GL-ordered RGB buffer (bottom row first) at SLIDE_W x SLIDE_H."""
    rng = rng or random
    image = Image.new("RGB", (SLIDE_W, SLIDE_H), rng.choice(_BACKGROUNDS))
    draw = ImageDraw.Draw(image)
    title_font = _font(32)
    label_font = _font(16)
    value_font = _font(26)

    accent = (
        rng.randint(180, 255),
        rng.randint(140, 220),
        rng.randint(60, 140),
    )
    draw.rectangle((0, 0, SLIDE_W, 8), fill=accent)
    draw.rectangle((0, 8, SLIDE_W, 78), fill=(255, 255, 255))
    title = rng.choice(_TITLES)
    draw.text((28, 22), title, fill=(20, 24, 32), font=title_font)

    chart_left = 36
    chart_bottom = 320
    bar_count = rng.randint(4, 7)
    gap = 18
    bar_w = int((280 - gap * (bar_count - 1)) / bar_count)
    for i in range(bar_count):
        height = rng.randint(40, 170)
        x = chart_left + i * (bar_w + gap)
        y = chart_bottom - height
        color = (
            rng.randint(80, 255),
            rng.randint(90, 230),
            rng.randint(90, 230),
        )
        draw.rectangle((x, y, x + bar_w, chart_bottom), fill=color)
    draw.line((chart_left, chart_bottom, chart_left + 280, chart_bottom), fill=(230, 230, 230), width=2)

    card_x = 360
    for i in range(3):
        y = 102 + i * 82
        draw.rectangle((card_x, y, 608, y + 70), fill=(255, 255, 255))
        value = rng.choice(
            (
                f"{rng.randint(12, 98)}%",
                f"{rng.randint(2, 40)}.{rng.randint(0, 9)}k",
                f"Q{rng.randint(1, 4)}",
                f"{rng.randint(3, 18)} pts",
            )
        )
        label = rng.choice(("Growth", "Reach", "Sessions", "Score", "Adoption", "NPS"))
        draw.text((card_x + 16, y + 8), label, fill=(90, 96, 110), font=label_font)
        draw.text((card_x + 16, y + 32), value, fill=accent, font=value_font)

    # OpenGL textures start at the bottom row.
    image = image.transpose(Image.FLIP_TOP_BOTTOM)
    return image.tobytes()
