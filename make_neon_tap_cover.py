"""Create the 630x500 store cover for Neon Tap from the main menu splash art.

Crops the character-side of assets/neon_tap_title.png (like the Apex Rush cover
crops its splash art) and overlays the italic, outlined game title across the top.
"""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "assets" / "neon_tap_title.png"
OUTPUT = ROOT / "assets" / "neon_tap_cover.png"

SIZE = (630, 500)
# Keep the character, headphones and skyline; drop the empty sky at far left.
CROP = (300, 55, 1422, 945)
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-BoldOblique.ttf"

OUTLINE = (10, 6, 28)
SHADOW = (245, 19, 151)
WORDS = (("NEON ", (255, 255, 255)), ("TAP", (65, 245, 255)))


def build():
    art = Image.open(SOURCE).convert("RGB").crop(CROP).resize(SIZE, Image.LANCZOS)

    # Draw the title at 2x so the outline and shadow edges stay smooth.
    scale = 2
    layer = Image.new("RGBA", (SIZE[0] * scale, SIZE[1] * scale), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    font = ImageFont.truetype(FONT, 150)
    text = "".join(word for word, _ in WORDS)
    left, top, right, bottom = draw.textbbox((0, 0), text, font=font, stroke_width=16)
    # Fit the title to ~88% of the width and pin it near the top.
    target_width = SIZE[0] * 0.88 * scale
    font = ImageFont.truetype(FONT, round(150 * target_width / (right - left)))
    stroke = round(150 * target_width / (right - left) * 0.055)
    left, top, right, bottom = draw.textbbox((0, 0), text, font=font, stroke_width=stroke)
    x = (SIZE[0] * scale - (right - left)) // 2 - left
    y = 14 * scale - top
    offset = (round(5 * scale / 2), round(6 * scale / 2))

    # Magenta drop shadow, then dark outline, then the coloured letters.
    cursor = x
    for word, _ in WORDS:
        draw.text((cursor + offset[0], y + offset[1]), word, font=font, fill=SHADOW,
                  stroke_width=stroke, stroke_fill=SHADOW)
        cursor += draw.textlength(word, font=font)
    cursor = x
    for word, _ in WORDS:
        draw.text((cursor, y), word, font=font, fill=OUTLINE,
                  stroke_width=stroke, stroke_fill=OUTLINE)
        cursor += draw.textlength(word, font=font)
    cursor = x
    for word, color in WORDS:
        draw.text((cursor, y), word, font=font, fill=color)
        cursor += draw.textlength(word, font=font)

    layer = layer.resize(SIZE, Image.LANCZOS)
    art.paste(layer, (0, 0), layer)
    OUTPUT.parent.mkdir(exist_ok=True)
    art.save(OUTPUT, optimize=True)
    print(f"Wrote {OUTPUT} ({art.width}x{art.height})")


if __name__ == "__main__":
    build()
