
import json
from pathlib import Path
path = Path("evaluation/level2_v3_2_scored_results.json")


with open(path, "r", encoding="utf-8") as f:
    records = json.load(f)

for category in ["spatial_reasoning", "visual_comparison"]:
    print("\n" + "=" * 65)
    print("CATEGORY:", category)
    print("=" * 65)

    selected = [
        r for r in records
        if r.get("category") == category
    ]

    for r in selected:
        evaluation = r.get("evaluation", {})

        print("\nQuestion:", r.get("question_id"))
        print("Question text:", r.get("question"))
        print("Ground truth:", r.get("ground_truth"))
        print("Model answer:", r.get("model_answer"))
        print("Score:", evaluation.get("score"))
        print("Classification:", evaluation.get("classification"))
        print("Review note:", evaluation.get("review_note"))
        print("-" * 55)
