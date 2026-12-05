
import json
from pathlib import Path

base = Path("dataset/annotations/F01/candidates")

files = [
    "F01_S02_V1",
    "F01_S03_V0"
]

for image_id in files:
    path = base / f"{image_id}.json"

    with open(path, "r", encoding="utf-8") as file:
        data = json.load(file)

    old_id = data["image_id"]
    data["image_id"] = image_id

    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4)

    print(f"{image_id}: {old_id} -> {image_id}")

print("\nF01 IMAGE IDs CORRECTED")
