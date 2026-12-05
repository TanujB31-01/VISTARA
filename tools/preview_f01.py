

from pathlib import Path
from PIL import Image, ImageDraw
import math

ROOT = Path(__file__).resolve().parent.parent

IMAGE_DIR = ROOT / "dataset" / "images" / "F01"
OUTPUT = ROOT / "dataset" / "images" / "F01_contact_sheet.png"

files = sorted(
    path for path in IMAGE_DIR.glob("*.png")
    if path.name != OUTPUT.name
)

if not files:
    raise ValueError("No F01 images found.")

thumb_width = 512
thumb_height = 384
label_height = 40
columns = min(2, len(files))
rows = math.ceil(len(files) / columns)

sheet = Image.new(
    "RGB",
    (columns * thumb_width, rows * (thumb_height + label_height)),
    "white"
)

draw = ImageDraw.Draw(sheet)

for index, path in enumerate(files):
    with Image.open(path) as source:
        image = source.convert("RGB")
        image.thumbnail((thumb_width, thumb_height))

    x = (index % columns) * thumb_width
    y = (index // columns) * (thumb_height + label_height)

    sheet.paste(image, (x, y))

    draw.text(
        (x + 8, y + thumb_height + 8),
        path.stem,
        fill="black"
    )

sheet.save(OUTPUT)

print("F01 CONTACT SHEET CREATED")
print("Images:", len(files))
print("Output:", OUTPUT)

