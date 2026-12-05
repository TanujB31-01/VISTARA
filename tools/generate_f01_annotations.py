
import json
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
IMAGE_DIR = ROOT / "dataset" / "images" / "F01"
ANNOTATION_DIR = ROOT / "dataset" / "annotations"
ANNOTATION_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_DATA = {
    "F01_S01_V0": {
        "scene_id": "F01_S01",
        "version": "V0",
        "expected_objects": ["oxygen_mask"]
    },
    "F01_S01_V1": {
        "scene_id": "F01_S01",
        "version": "V1",
        "expected_objects": ["oxygen_mask"]
    },
    "F01_S01_V2": {
        "scene_id": "F01_S01",
        "version": "V2",
        "expected_objects": ["oxygen_mask"]
    },
    "F01_S02_V0": {
        "scene_id": "F01_S02",
        "version": "V0",
        "expected_objects": ["syringe"]
    },
    "F01_S02_V1": {
        "scene_id": "F01_S02",
        "version": "V1",
        "expected_objects": ["syringe"]
    }
}

for image_id, details in IMAGE_DATA.items():
    image_path = IMAGE_DIR / f"{image_id}.png"

    if not image_path.exists():
        print(f"MISSING: {image_id}")
        continue

    with Image.open(image_path) as image:
        width, height = image.size

    annotation = {
        "image_id": image_id,
        "family": "F01",
        "scene_id": details["scene_id"],
        "version": details["version"],
        "image_properties": {
            "style": "photorealistic",
            "resolution": f"{width}x{height}"
        },
        "objects": [],
        "expected_classes_for_visual_review": details["expected_objects"],
        "verification": {
            "ground_truth_verified": False,
            "verified_by": "",
            "notes": "Template only. Object counts, positions and bounding boxes require visual annotation."
        }
    }

    output = ANNOTATION_DIR / f"{image_id}.json"

    with open(output, "w", encoding="utf-8") as file:
        json.dump(annotation, file, indent=2)

    print(f"Created: {output.name}")

print("\nF01 ANNOTATION TEMPLATES CREATED")
