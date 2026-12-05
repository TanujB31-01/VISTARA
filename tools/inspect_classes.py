
import json
from pathlib import Path

families = ["F01", "F02", "F03", "F04"]

files = sorted(
    Path("dataset/annotations").glob("F*/candidates/*.json")
)

verified_count = 0

print("\n========== ANNOTATION INVENTORY ==========")
print("Total annotation files:", len(files))

for family in families:
    family_files = [
        p for p in files
        if p.parent.parent.name == family
    ]

    classes = set()

    for path in family_files:
        data = json.loads(path.read_text(encoding="utf-8"))

        if data.get("verification", {}).get(
            "ground_truth_verified"
        ) is True:
            verified_count += 1

        for obj in data.get("objects", []):
            classes.add(obj["class"])

    print(f"\n{family}")
    print("Files:", len(family_files))
    print("Classes:", ", ".join(sorted(classes)))

print("\nVerified annotation files:", verified_count)
print("==========================================")
