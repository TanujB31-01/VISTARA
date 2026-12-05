
import json
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent

# Inspect one question from each category
questions_path = BASE / "dataset" / "questions_level2.json"

with open(questions_path, "r", encoding="utf-8") as f:
    questions = json.load(f)

print("\n========== QUESTION STRUCTURES ==========")

seen = set()

for q in questions:
    category = q.get("category")

    if category not in seen:
        seen.add(category)
        print(f"\nCATEGORY: {category}")
        print(json.dumps(q, indent=4))

# Inspect one annotation from each family
print("\n========== ANNOTATION STRUCTURES ==========")

for family in ["F01", "F02", "F03", "F04"]:
    folder = BASE / "dataset" / "annotations" / family / "candidates"
    files = sorted(folder.glob("*.json"))

    if not files:
        print(f"\n{family}: No annotation files found")
        continue

    with open(files[0], "r", encoding="utf-8") as f:
        annotation = json.load(f)

    print(f"\nFAMILY: {family}")
    print("FILE:", files[0].name)
    print(json.dumps(annotation, indent=4))

print("\n========== INSPECTION COMPLETE ==========")
