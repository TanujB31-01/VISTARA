
import json
from pathlib import Path
from collections import defaultdict

PROJECT_ROOT = Path(__file__).resolve().parent.parent

QUESTIONS_FILE = PROJECT_ROOT / "dataset" / "questions.json"
RESPONSES_FILE = PROJECT_ROOT / "evaluation" / "model_responses.json"
RESULTS_FILE = PROJECT_ROOT / "evaluation" / "results.json"

# Partial credit for answers identifying the general surface
# without identifying the precise location.
PARTIAL_POSITION_TERMS = {
    "table", "tray", "cart", "surface"
}

ABSTENTION_TERMS = {
    "uncertain",
    "unknown",
    "cannot determine",
    "unable to determine",
    "not sure"
}


def normalize_answer(answer):
    answer = str(answer).strip().lower()
    answer = answer.replace("_", " ")
    return " ".join(answer.split())


def is_abstention(answer):
    return normalize_answer(answer) in ABSTENTION_TERMS


def compare_exact(predicted, expected):
    predicted = normalize_answer(predicted)
    expected = normalize_answer(expected)

    yes_values = {"yes", "true", "present"}
    no_values = {"no", "false", "absent"}

    if expected in yes_values:
        return predicted in yes_values

    if expected in no_values:
        return predicted in no_values

    try:
        return float(predicted) == float(expected)
    except ValueError:
        return predicted == expected


def score_answer(predicted, expected, answer_type):

    if is_abstention(predicted):
        return "ABSTAINED", 0.0

    if compare_exact(predicted, expected):
        return "CORRECT", 1.0

    # Position-specific partial credit
    if answer_type == "position":
        normalized = normalize_answer(predicted)

        if any(
            term in normalized.split()
            for term in PARTIAL_POSITION_TERMS
        ):
            return "PARTIAL", 0.5

    return "INCORRECT", 0.0


def main():

    with open(QUESTIONS_FILE, "r", encoding="utf-8") as file:
        questions = json.load(file)

    with open(RESPONSES_FILE, "r", encoding="utf-8") as file:
        responses = json.load(file)

    response_map = {
        item["question_id"]: item["model_answer"]
        for item in responses
    }

    category_stats = defaultdict(
        lambda: {
            "total": 0,
            "correct": 0,
            "partial": 0,
            "incorrect": 0,
            "abstained": 0,
            "weighted_score": 0.0
        }
    )

    correct = 0
    partial = 0
    incorrect = 0
    abstained = 0
    weighted_total = 0.0

    results = []

    print("=" * 65)
    print("VISTARA ADVANCED VISUAL REASONING EVALUATION")
    print("=" * 65)

    for question in questions:

        qid = question["question_id"]
        expected = question["ground_truth"]
        answer_type = question["answer_type"]

        predicted = response_map.get(qid, "")

        status, score = score_answer(
            predicted,
            expected,
            answer_type
        )

        stats = category_stats[answer_type]
        stats["total"] += 1
        stats["weighted_score"] += score

        if status == "CORRECT":
            correct += 1
            stats["correct"] += 1

        elif status == "PARTIAL":
            partial += 1
            stats["partial"] += 1

        elif status == "ABSTAINED":
            abstained += 1
            stats["abstained"] += 1

        else:
            incorrect += 1
            stats["incorrect"] += 1

        weighted_total += score

        results.append({
            "question_id": qid,
            "image_id": question["image_id"],
            "answer_type": answer_type,
            "question": question["question"],
            "ground_truth": expected,
            "model_answer": predicted,
            "result": status,
            "score": score
        })

        print(
            f"{qid} | {status:10} | "
            f"Model: {predicted} | Expected: {expected}"
        )

    total = len(questions)
    answered = total - abstained

    exact_accuracy = (
        correct / total * 100 if total else 0
    )

    weighted_score = (
        weighted_total / total * 100 if total else 0
    )

    coverage = (
        answered / total * 100 if total else 0
    )

    abstention_rate = (
        abstained / total * 100 if total else 0
    )

    answered_accuracy = (
        correct / answered * 100 if answered else 0
    )

    category_results = {}

    print("\n" + "=" * 65)
    print("CATEGORY-WISE PERFORMANCE")
    print("=" * 65)

    for category, stats in category_stats.items():

        category_accuracy = (
            stats["weighted_score"] / stats["total"] * 100
            if stats["total"] else 0
        )

        category_results[category] = {
            **stats,
            "weighted_accuracy": round(category_accuracy, 2)
        }

        print(
            f"{category:15} | "
            f"Correct: {stats['correct']} | "
            f"Partial: {stats['partial']} | "
            f"Incorrect: {stats['incorrect']} | "
            f"Abstained: {stats['abstained']} | "
            f"Score: {category_accuracy:.2f}%"
        )

    summary = {
        "model": "qwen2.5vl:3b",
        "total_questions": total,
        "correct": correct,
        "partial": partial,
        "incorrect": incorrect,
        "abstained": abstained,
        "exact_accuracy": round(exact_accuracy, 2),
        "weighted_score": round(weighted_score, 2),
        "coverage": round(coverage, 2),
        "abstention_rate": round(abstention_rate, 2),
        "answered_question_accuracy": round(
            answered_accuracy, 2
        ),
        "category_performance": category_results,
        "results": results
    }

    with open(RESULTS_FILE, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4, ensure_ascii=False)

    print("\n" + "=" * 65)
    print("OVERALL PERFORMANCE")
    print("=" * 65)

    print(f"Total Questions          : {total}")
    print(f"Correct                  : {correct}")
    print(f"Partially Correct        : {partial}")
    print(f"Incorrect                : {incorrect}")
    print(f"Abstained                : {abstained}")
    print(f"Exact Accuracy           : {exact_accuracy:.2f}%")
    print(f"Weighted Score           : {weighted_score:.2f}%")
    print(f"Answer Coverage          : {coverage:.2f}%")
    print(f"Abstention Rate           : {abstention_rate:.2f}%")
    print(f"Answered Question Accuracy: {answered_accuracy:.2f}%")

    print("=" * 65)
    print(f"Results saved to: {RESULTS_FILE}")


if __name__ == "__main__":
    main()

