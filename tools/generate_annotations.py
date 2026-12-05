
import json
from pathlib import Path
from PIL import Image

# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

IMAGES_DIR = ROOT / "dataset" / "images"
OUT_DIR = ROOT / "dataset" / "annotations"

OUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# IMAGE DIMENSIONS
# --------------------------------------------------

def get_image_dimensions(image_id):
    image_path = IMAGES_DIR / f"{image_id}.png"

    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    with Image.open(image_path) as image:
        return image.size


# --------------------------------------------------
# BOUNDING BOX NORMALIZATION
# Format: [x_min, y_min, x_max, y_max]
# Coordinates are normalized between 0 and 1.
# --------------------------------------------------

def box(x1, y1, x2, y2, width, height):

    if not (0 <= x1 < x2 <= width):
        raise ValueError("Invalid horizontal bounding box")

    if not (0 <= y1 < y2 <= height):
        raise ValueError("Invalid vertical bounding box")

    return [
        round(x1 / width, 4),
        round(y1 / height, 4),
        round(x2 / width, 4),
        round(y2 / height, 4)
    ]


# --------------------------------------------------
# OBJECT ANNOTATION
# --------------------------------------------------

def obj(cls, count, position, bbox):

    return {
        "class": cls,
        "count": count,
        "visibility": "visible",
        "position": position,
        "bbox": bbox
    }


# --------------------------------------------------
# GENERATE ANNOTATIONS
# Existing pixel coordinates are retained as
# approximate coordinates for the 1448x1086 pilot.
# --------------------------------------------------

SCENES = {

    "EC001": {
        "version": "V0",
        "note": "Baseline: one oxygen mask.",
        "objects": [
            ("patient_monitor", 1, "upper_left",
             (298, 85, 775, 445)),

            ("medical_supplies_container", 1, "upper_right",
             (800, 210, 1140, 462)),

            ("oxygen_mask", 1, "middle_left",
             (222, 412, 628, 638)),

            ("bandage_roll", 1, "middle_right",
             (988, 432, 1222, 592)),

            ("medical_glove", 2, "lower_right",
             (730, 522, 1215, 720)),

            ("syringe", 1, "lower_middle",
             (418, 612, 747, 685))
        ]
    },

    "EC002": {
        "version": "V1",
        "note": "Oxygen mask removed compared with EC001.",
        "objects": [
            ("patient_monitor", 1, "upper_left",
             (298, 85, 775, 445)),

            ("medical_supplies_container", 1, "upper_right",
             (800, 210, 1140, 462)),

            ("bandage_roll", 1, "middle_right",
             (988, 432, 1222, 592)),

            ("medical_glove", 2, "lower_right",
             (730, 522, 1215, 720)),

            ("syringe", 1, "lower_middle",
             (418, 612, 747, 685))
        ]
    },

    "EC003": {
        "version": "V2",
        "note": "Two oxygen masks side by side.",
        "objects": [
            ("patient_monitor", 1, "upper_left",
             (298, 85, 775, 445)),

            ("medical_supplies_container", 1, "upper_right",
             (800, 210, 1140, 462)),

            ("oxygen_mask", 2, "middle_left",
             (178, 442, 732, 645)),

            ("bandage_roll", 1, "middle_right",
             (988, 432, 1222, 592)),

            ("medical_glove", 2, "lower_right",
             (730, 522, 1215, 720)),

            ("syringe", 1, "lower_middle",
             (418, 612, 747, 685))
        ]
    },

    "EC004": {
        "version": "V3",
        "note": "Two masks; syringe moved right; gloves shifted left. "
                "Verify overlap and exact positions visually.",
        "objects": [
            ("patient_monitor", 1, "upper_left",
             (298, 85, 775, 445)),

            ("medical_supplies_container", 1, "upper_right",
             (800, 210, 1140, 462)),

            ("oxygen_mask", 2, "middle_left",
             (183, 450, 688, 642)),

            ("bandage_roll", 1, "middle_right",
             (988, 432, 1222, 592)),

            ("medical_glove", 2, "lower_middle",
             (632, 577, 1128, 735)),

            ("syringe", 1, "middle_right",
             (790, 502, 1085, 605))
        ]
    },

    "EC005": {
        "version": "V4",
        "note": "Two masks; bandage roll removed; syringe moved "
                "towards upper right. Verify visually.",
        "objects": [
            ("patient_monitor", 1, "upper_left",
             (298, 85, 775, 445)),

            ("medical_supplies_container", 1, "upper_right",
             (800, 210, 1140, 462)),

            ("oxygen_mask", 2, "middle_left",
             (183, 450, 688, 642)),

            ("medical_glove", 2, "lower_middle",
             (705, 562, 1215, 725)),

            ("syringe", 1, "middle_right",
             (835, 485, 1145, 562))
        ]
    }
}


# --------------------------------------------------
# MAIN GENERATION PROCESS
# --------------------------------------------------

def main():

    print("=" * 60)
    print("VISTARA ANNOTATION GENERATOR")
    print("=" * 60)

    for image_id, scene in SCENES.items():

        width, height = get_image_dimensions(image_id)

        objects = []

        for class_name, count, position, coordinates in scene["objects"]:

            normalized_box = box(
                *coordinates,
                width,
                height
            )

            objects.append(
                obj(
                    class_name,
                    count,
                    position,
                    normalized_box
                )
            )

        data = {
            "image_id": image_id,
            "family": "F01",
            "scene_id": "PILOT_EC",
            "version": scene["version"],

            "image_properties": {
                "style": "photorealistic",
                "background": "hospital",
                "camera_view": "front_view",
                "resolution": f"{width}x{height}"
            },

            "objects": objects,

            "verification": {
                "ground_truth_verified": False,
                "verified_by": "",
                "notes": (
                    scene["note"]
                    + " Bounding boxes are approximate "
                    + "and require human verification."
                )
            }
        }

        output_path = OUT_DIR / f"{image_id}.json"

        with open(output_path, "w", encoding="utf-8") as file:
            json.dump(data, file, indent=2)

        print(
            f"Wrote {image_id}.json | "
            f"{len(objects)} object entries | "
            f"{width}x{height}"
        )

    print("=" * 60)
    print("ANNOTATION GENERATION COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()
