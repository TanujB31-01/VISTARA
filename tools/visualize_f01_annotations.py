
import json
from pathlib import Path
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent

image_path = ROOT / "dataset/images/F01/F01_S01_V0.png"
json_path = ROOT / "dataset/annotations/F01/F01_S01_V0.json"
output_path = ROOT / "dataset/images/F01/F01_S01_V0_annotated.png"

image = Image.open(image_path).convert("RGB")
draw = ImageDraw.Draw(image)

with open(json_path, "r", encoding="utf-8") as file:
    data = json.load(file)

for obj in data["objects"]:
    x1, y1, x2, y2 = obj["bbox"]
    label = obj["class"]

    draw.rectangle(
        (x1, y1, x2, y2),
        outline="red",
        width=3
    )

    draw.text(
        (x1, max(0, y1 - 18)),
        label,
        fill="red"
    )

image.save(output_path)

print("ANNOTATION VISUALIZATION CREATED")
print("Output:", output_path)
print("Bounding boxes:", len(data["objects"]))
