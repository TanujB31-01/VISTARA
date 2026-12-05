import json
from pathlib import Path

path = Path("evaluation/level2_v3_3_scored_results.json")

data = json.loads(path.read_text(encoding="utf-8"))

for category in ["spatial_reasoning", "visual_comparison"]:
    print("\n" + "=" * 65)
    print(category.upper())
    print("=" * 65)

    for item in data:
        if item.get("category") != category:
            continue

        evaluation = item.get("evaluation", {})

        print("\nQuestion:", item.get("question_id"))
        print("Question:", item.get("question_text"))
        print("Ground truth:", item.get("ground_truth"))
        print("Model answer:", item.get("model_answer"))
        print("Score:", evaluation.get("score"))
        print("Classification:", evaluation.get("classification"))
        print("Review note:", evaluation.get("review_note"))
        print("-" * 60)