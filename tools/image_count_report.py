
import json
from pathlib import Path

files = sorted(
    Path("dataset/annotations").glob("F*/candidates/*.json")
)

for path in files:
    data = json.loads(path.read_text(encoding="utf-8"))

    print(f"\n{data['image_id']}")

    for class_name, count in data["object_counts"].items():
        print(f"  {class_name}: {count}")

    print("  Total objects:", len(data["objects"]))
