
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "dataset" / "scene_plan.json"

FAMILIES = {
    "F01": {
        "name": "Object Identification and Counting",
        "scenes": [
            ("S01", "Oxygen mask counting",
             ["oxygen_mask", "patient_monitor", "medical_glove"]),
            ("S02", "Syringe identification and counting",
             ["syringe", "medical_tray", "bandage_roll"]),
            ("S03", "Gloves and bandages",
             ["medical_glove", "bandage_roll", "gauze_pack"]),
            ("S04", "Mixed equipment identification",
             ["oxygen_mask", "syringe", "stethoscope",
              "bandage_roll", "medical_glove"])
        ]
    },
    "F02": {
        "name": "Missing and Extra Objects",
        "scenes": [
            ("S01", "Missing oxygen mask",
             ["oxygen_mask", "syringe", "bandage_roll"]),
            ("S02", "Missing bandage roll",
             ["bandage_roll", "medical_glove", "gauze_pack"]),
            ("S03", "Extra medical gloves",
             ["medical_glove", "oxygen_mask", "syringe"]),
            ("S04", "Multiple missing and extra objects",
             ["oxygen_mask", "bandage_roll", "syringe",
              "medical_glove"])
        ]
    },
    "F03": {
        "name": "Spatial Reasoning",
        "scenes": [
            ("S01", "Left and right relationships",
             ["oxygen_mask", "syringe", "bandage_roll"]),
            ("S02", "Above and below relationships",
             ["patient_monitor", "gauze_pack", "syringe"]),
            ("S03", "Front and back relationships",
             ["medical_tray", "oxygen_mask", "medical_glove"]),
            ("S04", "Overlap and proximity",
             ["syringe", "bandage_roll", "medical_glove"])
        ]
    },
    "F04": {
        "name": "Image Comparison",
        "scenes": [
            ("S01", "Object count changes",
             ["oxygen_mask", "syringe", "medical_glove"]),
            ("S02", "Equipment relocation",
             ["syringe", "bandage_roll", "medical_tray"]),
            ("S03", "Added and removed equipment",
             ["oxygen_mask", "gauze_pack", "bandage_roll"]),
            ("S04", "Multiple scene changes",
             ["oxygen_mask", "syringe", "medical_glove",
              "bandage_roll"])
        ]
    },
    "F05": {
        "name": "Ambiguity and Hallucination",
        "scenes": [
            ("S01", "Partially obscured equipment",
             ["oxygen_mask", "syringe", "bandage_roll"]),
            ("S02", "Similar-looking equipment",
             ["gauze_pack", "bandage_roll", "medical_glove"]),
            ("S03", "Cluttered equipment cart",
             ["oxygen_mask", "syringe", "stethoscope",
              "medical_glove", "bandage_roll"]),
            ("S04", "Unidentifiable equipment",
             ["medical_container", "wrapped_supply",
              "covered_equipment"])
        ]
    }
}

BACKGROUNDS = [
    "hospital_emergency_room",
    "hospital_equipment_room",
    "clinical_supply_room",
    "hospital_corridor",
    "emergency_preparation_area"
]

CAMERAS = [
    "front_view",
    "left_oblique_view",
    "right_oblique_view",
    "elevated_view",
    "side_view"
]

VERSIONS = [
    {
        "version": "V0",
        "variation": "baseline",
        "difficulty": "easy"
    },
    {
        "version": "V1",
        "variation": "single controlled object change",
        "difficulty": "easy"
    },
    {
        "version": "V2",
        "variation": "different object count or position change",
        "difficulty": "medium"
    },
    {
        "version": "V3",
        "variation": "multiple controlled visual changes",
        "difficulty": "medium"
    },
    {
        "version": "V4",
        "variation": "challenging visual presentation",
        "difficulty": "hard"
    }
]

def build_plan():
    scenes = []

    for family_id, family in FAMILIES.items():
        for scene_id, title, objects in family["scenes"]:
            full_scene_id = f"{family_id}_{scene_id}"

            for version in VERSIONS:
                image_id = f"{full_scene_id}_{version['version']}"

                scenes.append({
                    "image_id": image_id,
                    "family_id": family_id,
                    "family_name": family["name"],
                    "scene_id": full_scene_id,
                    "scene_title": title,
                    "version": version["version"],
                    "image_filename": f"{image_id}.png",
                    "style": "photorealistic",
                    "background": "mixed",
                    "camera_view": "mixed",
                    "resolution_target": "1024x1024",
                    "difficulty": version["difficulty"],
                    "task_focus": title,
                    "expected_object_classes": objects,
                    "variation_type": version["variation"],
                    "ground_truth_verified": False,
                    "generation_status": "planned",
                    "annotation_status": "pending"
                })

    return {
        "project": "VISTARA",
        "level": 2,
        "description": "Visual Reasoning Evaluation for Hospital Equipment Readiness",
        "dataset_type": "synthetic",
        "total_families": 5,
        "total_base_scenes": 20,
        "versions_per_scene": 5,
        "total_images": len(scenes),
        "target_questions": 500,
        "background_options": BACKGROUNDS,
        "camera_options": CAMERAS,
        "images": scenes
    }


def main():
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    plan = build_plan()

    with open(OUTPUT, "w", encoding="utf-8") as file:
        json.dump(plan, file, indent=2)

    print("=" * 55)
    print("VISTARA LEVEL 2 SCENE REGISTRY")
    print("=" * 55)
    print(f"Families      : {plan['total_families']}")
    print(f"Base scenes   : {plan['total_base_scenes']}")
    print(f"Images planned: {plan['total_images']}")
    print(f"Questions     : {plan['target_questions']}")
    print(f"Output        : {OUTPUT}")
    print("=" * 55)


if __name__ == "__main__":
    main()
