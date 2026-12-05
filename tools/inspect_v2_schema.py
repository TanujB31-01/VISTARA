
import json
from pathlib import Path

root = Path(__file__).resolve().parent.parent

# Inspect Level 2 questions
questions_path = root / "dataset" / "questions_level2.json"

with open(questions_path, encoding="utf-8") as f:
    questions = json.load(f)

print("\n========== QUESTION EXAMPLES ==========")

for category in [
    "object_identification",
    "object_counting",
    "presence_absence",
    "spatial_reasoning",
    "missing_item_detection",
    "visual_comparison",
]:
    item = next(
        (q for q in questions if q.get("category") == category),
        None
    )
    print(f"\nCATEGORY: {category}")
    print(json.dumps(item, indent=2))

# Inspect one annotation
annotation_path = (
    root / "dataset" / "annotations" / "F01" /
    "candidates" / "F01_S01_V1.json"
)

with open(annotation_path, encoding="utf-8") as f:
    annotation = json.load(f)

print("\n========== ANNOTATION EXAMPLE ==========")
print(json.dumps(annotation, indent=2))
