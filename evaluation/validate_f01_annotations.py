
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ANNOTATION_DIR = ROOT / "dataset" / "annotations"

expected_ids = [
    "F01_S01_V0",
    "F01_S01_V1",
    "F01_S01_V2",
    "F01_S02_V0",
    "F01_S02_V1"
]

errors = 0

print("=" * 55)
print("VISTARA F01 ANNOTATION VALIDATION")
print("=" * 55)

for image_id in expected_ids:
    path = ANNOTATION_DIR / f"{image_id}.json"

    try:
        with open(path, "r", encoding="utf-8") as file:
            data = json.load(file)

        checks = {
            "image_id": data.get("image_id") == image_id,
            "family": data.get("family") == "F01",
            "scene_id": bool(data.get("scene_id")),
            "objects": isinstance(data.get("objects"), list),
            "verification": data.get("verification", {}).get(
                "ground_truth_verified"
            ) is False
        }

        failed = [name for name, passed in checks.items() if not passed]

        if failed:
            print(f"INVALID: {image_id} | {failed}")
            errors += 1
        else:
            print(f"VALID: {image_id} | Template unverified")

    except Exception as error:
        print(f"ERROR: {image_id} | {error}")
        errors += 1

print("-" * 55)
print("Files checked:", len(expected_ids))
print("Errors:", errors)
print("ANNOTATION TEMPLATE VALIDATION", "PASSED" if errors == 0 else "FAILED")
