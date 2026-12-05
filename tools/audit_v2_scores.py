
import json
from collections import Counter, defaultdict

INPUT_FILE = "evaluation/level2_v2_scored_results.json"

with open(INPUT_FILE, "r", encoding="utf-8") as f:
    records = json.load(f)

categories = defaultdict(list)

for record in records:
    categories[record.get("category", "unknown")].append(record)

for category, items in categories.items():
    print("\n" + "=" * 65)
    print("CATEGORY:", category)
    print("TOTAL:", len(items))

    print(
        "CLASSIFICATIONS:",
        dict(Counter(
            r.get("evaluation", {}).get("classification", "missing")
            for r in items
        ))
    )

    selected = items if category == "presence_absence" else items[:8]

    for r in selected:
        evaluation = r.get("evaluation", {})

        print("\nQuestion:", r.get("question_id"))
        print("Answer:", r.get("model_answer"))
        print("Ground truth:", r.get("ground_truth"))
        print("Score:", evaluation.get("score"))
        print("Classification:", evaluation.get("classification"))
        print("Review note:", evaluation.get("review_note"))

print("\nAUDIT COMPLETE")
