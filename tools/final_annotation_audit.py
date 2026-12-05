
import json
from pathlib import Path
from collections import Counter

families = ["F01", "F02", "F03", "F04"]
errors = []
total = 0

for family in families:
    folder = Path(f"dataset/annotations/{family}/candidates")
    image_folder = Path(f"dataset/images/{family}/candidates")

    files = sorted(folder.glob("*.json"))
    print(f"\n{family}: {len(files)} annotation files")

    for path in files:
        total += 1

        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            image_id = path.stem

            if data.get("image_id") != image_id:
                errors.append(f"{image_id}: incorrect image_id")

            if not (image_folder / f"{image_id}.png").exists():
                errors.append(f"{image_id}: image file missing")

            if data.get("verification", {}).get(
                "ground_truth_verified"
            ) is not True:
                errors.append(f"{image_id}: not verified")

            actual_counts = Counter(
                obj["class"] for obj in data.get("objects", [])
            )

            recorded_counts = data.get("object_counts", {})

            if dict(actual_counts) != recorded_counts:
                errors.append(f"{image_id}: object_counts mismatch")

        except Exception as error:
            errors.append(f"{path.name}: {error}")

print("\n========== FINAL AUDIT ==========")
print("Annotation files:", total)
print("Expected:", 40)
print("Issues:", len(errors))

for error in errors:
    print("ERROR:", error)

if total == 40 and not errors:
    print("\nFINAL AUDIT: PASSED")
else:
    print("\nFINAL AUDIT: NEEDS ATTENTION")
