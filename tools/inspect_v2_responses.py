
import json
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent

with open(BASE / "evaluation" / "level2_model_responses.json",
          "r", encoding="utf-8") as f:
    responses = json.load(f)

targets = {
    "object_counting": "QL2-041",
    "presence_absence": "QL2-091",
    "spatial_reasoning": "QL2-131",
    "missing_item_detection": "QL2-161",
    "visual_comparison": "QL2-181"
}

print("========== V2 RESPONSE INSPECTION ==========")

for category, question_id in targets.items():
    record = next(
        (r for r in responses if r.get("question_id") == question_id),
        None
    )

    print(f"\nCATEGORY: {category}")

    if record:
        print(json.dumps(record, indent=4))
    else:
        print("Response not found:", question_id)

print("\n========== INSPECTION COMPLETE ==========")
