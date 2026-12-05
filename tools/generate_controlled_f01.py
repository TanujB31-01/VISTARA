
import json
from pathlib import Path
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent

IMAGE_DIR = ROOT / "dataset" / "images" / "F01"
ANNOTATION_DIR = ROOT / "dataset" / "annotations" / "F01"

IMAGE_DIR.mkdir(parents=True, exist_ok=True)
ANNOTATION_DIR.mkdir(parents=True, exist_ok=True)

WIDTH, HEIGHT = 1024, 768
image = Image.new("RGB", (WIDTH, HEIGHT), "#e8edf2")
draw = ImageDraw.Draw(image)

# Hospital room background
draw.rectangle((0, 0, WIDTH, 430), fill="#dce5eb")
draw.rectangle((0, 430, WIDTH, HEIGHT), fill="#b9c5ce")
draw.rectangle((0, 420, WIDTH, 440), fill="#8796a1")

# Emergency cart
draw.rounded_rectangle(
    (130, 220, 900, 650),
    radius=20,
    fill="#245a91",
    outline="#183c60",
    width=8
)

# Cart top
draw.rectangle((110, 195, 920, 235), fill="#aebbc5", outline="#536574", width=5)

# Drawers
for y in (280, 380, 480):
    draw.rounded_rectangle(
        (170, y, 860, y + 75),
        radius=8,
        fill="#3279b5",
        outline="#163d60",
        width=4
    )
    draw.rounded_rectangle(
        (430, y + 25, 600, y + 38),
        radius=5,
        fill="#d8e0e6"
    )

# Wheels
for x in (220, 790):
    draw.ellipse((x, 635, x + 65, 700), fill="#303b45")
    draw.ellipse((x + 18, 653, x + 47, 682), fill="#aab4bc")

objects = []

def add_object(class_name, box, color, shape="rect"):
    x1, y1, x2, y2 = box

    if shape == "mask":
        draw.ellipse(box, fill=color, outline="#244b58", width=4)
        draw.arc(
            (x1 - 12, y1 + 8, x2 + 12, y2 + 15),
            180, 360, fill="#244b58", width=4
        )
    elif shape == "syringe":
        draw.rounded_rectangle(box, radius=7, fill=color, outline="#333333", width=3)
        draw.line((x1 - 15, (y1+y2)//2, x1, (y1+y2)//2), fill="#333333", width=4)
    elif shape == "gloves":
        draw.ellipse(box, fill=color, outline="#245080", width=3)
    else:
        draw.rounded_rectangle(box, radius=8, fill=color, outline="#555555", width=3)

    objects.append({
        "class": class_name,
        "bbox": [x1, y1, x2, y2],
        "bbox_normalized": [
            round(x1 / WIDTH, 6),
            round(y1 / HEIGHT, 6),
            round(x2 / WIDTH, 6),
            round(y2 / HEIGHT, 6)
        ],
        "visibility": "visible"
    })

# Three oxygen masks
add_object("oxygen_mask", (210, 120, 275, 185), "#77d6d0", "mask")
add_object("oxygen_mask", (315, 120, 380, 185), "#77d6d0", "mask")
add_object("oxygen_mask", (420, 120, 485, 185), "#77d6d0", "mask")

# Two syringes
add_object("syringe", (550, 135, 660, 155), "#eeeeee", "syringe")
add_object("syringe", (550, 170, 660, 190), "#eeeeee", "syringe")

# One bandage roll
add_object("bandage_roll", (720, 120, 775, 190), "#f4eee2")

# One pair of gloves
add_object("gloves", (820, 125, 890, 190), "#3c9fe8", "gloves")

image_id = "F01_S01_V0"

image_path = IMAGE_DIR / f"{image_id}.png"
annotation_path = ANNOTATION_DIR / f"{image_id}.json"

image.save(image_path)

annotation = {
    "image_id": image_id,
    "family": "F01",
    "scene_id": "F01_S01",
    "version": "V0",
    "image_properties": {
        "style": "synthetic_illustration",
        "width": WIDTH,
        "height": HEIGHT
    },
    "objects": objects,
    "object_counts": {
        "oxygen_mask": 3,
        "syringe": 2,
        "bandage_roll": 1,
        "gloves": 1
    },
    "verification": {
    "ground_truth_verified": False,
    "notes": "Controlled prototype; requires independent visual verification."
    }
}

with open(annotation_path, "w", encoding="utf-8") as file:
    json.dump(annotation, file, indent=2)

print("CONTROLLED F01 IMAGE CREATED")
print("Image:", image_path)
print("Annotation:", annotation_path)
print("Objects:", len(objects))
print("Counts:", annotation["object_counts"])
