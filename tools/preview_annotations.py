
import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent

ANNOTATIONS_DIR = ROOT / "dataset" / "annotations"
IMAGES_DIR = ROOT / "dataset" / "images"
OUTPUT_DIR = ROOT / "dataset" / "annotation_previews"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    files = sorted(ANNOTATIONS_DIR.glob("*.json"))

    print("=" * 55)
    print("VISTARA VISUAL ANNOTATION PREVIEW")
    print("=" * 55)

    if not files:
        print("No annotation files found.")
        return

    for annotation_file in files:

        with open(annotation_file, "r", encoding="utf-8") as file:
            data = json.load(file)

        image_id = data["image_id"]
        image_path = IMAGES_DIR / f"{image_id}.png"

        if not image_path.exists():
            print(f"SKIPPED: {image_id} - Image not found")
            continue

        image = Image.open(image_path).convert("RGB")
        draw = ImageDraw.Draw(image)

        width, height = image.size

        try:
            font = ImageFont.truetype("arial.ttf", 18)
        except OSError:
            font = ImageFont.load_default()

        for obj in data.get("objects", []):

            bbox = obj.get("bbox")

            if not isinstance(bbox, list) or len(bbox) != 4:
                continue

            x1 = int(bbox[0] * width)
            y1 = int(bbox[1] * height)
            x2 = int(bbox[2] * width)
            y2 = int(bbox[3] * height)

            label = f'{obj["class"]} ({obj["count"]})'

            draw.rectangle(
                [x1, y1, x2, y2],
                outline="red",
                width=3
            )

            text_box = draw.textbbox(
                (x1, max(0, y1 - 25)),
                label,
                font=font
            )

            draw.rectangle(text_box, fill="yellow")

            draw.text(
                (x1, max(0, y1 - 25)),
                label,
                fill="black",
                font=font
            )

        output_path = OUTPUT_DIR / f"{image_id}_preview.png"

        image.save(output_path)

        print(f"Generated: {output_path.name}")

    print("=" * 55)
    print("PREVIEW GENERATION COMPLETED")
    print("=" * 55)


if __name__ == "__main__":
    main()
