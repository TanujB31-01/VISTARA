
import json
import re
from pathlib import Path
from collections import Counter, defaultdict

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = BASE_DIR / "evaluation" / "level2_model_responses.json"
OUTPUT_FILE = BASE_DIR / "evaluation" / "level2_scored_results.json"
SUMMARY_FILE = BASE_DIR / "evaluation" / "level2_summary.json"

# Normalize common names used by the model to dataset class names.
ALIASES = {
    "oxygen mask": "oxygen_mask",
    "medical mask": "oxygen_mask",
    "mask": "oxygen_mask",
    "bandage": "bandage_roll",
    "bandages": "bandage_roll",
    "roll of gauze": "bandage_roll",
    "gauze": "gauze_pad",
    "sterile pads": "gauze_pad",
    "sterile cloths": "gauze_pad",
    "tweezers": "forceps",
    "forceps": "forceps",
    "scissor": "scissors",
    "surgical scissors": "scissors",
    "glove": "gloves",
    "pair of gloves": "gloves",
    "oxygen tube": "oxygen_tubing_coil",
    "oxygen tubing": "oxygen_tubing_coil",
    "oxygen tank": "portable_oxygen_cylinder",
    "oxygen cylinder": "portable_oxygen_cylinder",
    "nebulizer": "nebulizer_cup",
    "tape": "medical_tape_roll",
    "medical tape": "medical_tape_roll",
}

def normalize_text(value):
    value = str(value).lower().replace("-", " ")
    return re.sub(r"[^a-z0-9 ]", " ", value).strip()

def extract_uncertainty(answer):
    text = normalize_text(answer)
    return text in {
        "uncertain",
        "i am uncertain",
        "not sure",
        "cannot determine",
        "unable to determine",
    }

def normalize_class_name(name):
    key = normalize_text(name)
    key = re.sub(r"\s+", " ", key)
    return ALIASES.get(key, key.replace(" ", "_"))

def extract_list_predictions(answer):
    text = normalize_text(answer)

    # Split common list separators.
    parts = re.split(r",|;|\band\b|\n", text)
    predictions = set()

    for part in parts:
        part = part.strip()
        if not part:
            continue

        # Remove numbering and common filler words.
        part = re.sub(r"^\d+\s*", "", part)
        part = re.sub(
            r"^(the|a|an|one|two|three|four|five|six)\s+",
            "",
            part
        )

        normalized = normalize_class_name(part)
        if normalized:
            predictions.add(normalized)

    return predictions

def score_identification(record):
    expected = {
        normalize_class_name(x)
        for x in record["ground_truth"]
    }

    predicted = extract_list_predictions(record["model_answer"])

    # Exact category matching after normalization.
    true_positive = len(expected & predicted)
    false_positive = len(predicted - expected)
    false_negative = len(expected - predicted)

    if not expected:
        return None, "manual_review", "Empty ground truth"

    precision = (
        true_positive / len(predicted)
        if predicted else 0.0
    )
    recall = true_positive / len(expected)

    if precision == 1 and recall == 1:
        return 1.0, "correct", "All categories matched"

    if true_positive > 0:
        return recall, "partial", (
            f"Matched {true_positive}/{len(expected)} expected categories; "
            f"{false_positive} unsupported categories"
        )

    return 0.0, "incorrect", "No expected categories matched"

def extract_yes_no(answer):
    text = normalize_text(answer)

    if re.search(r"\b(yes|present|visible)\b", text):
        return True

    if re.search(r"\b(no|absent|not visible)\b", text):
        return False

    return None

def score_presence(record):
    expected = record["ground_truth"]

    if isinstance(expected, bool):
        expected_bool = expected
    elif str(expected).lower() in {"yes", "true", "present"}:
        expected_bool = True
    elif str(expected).lower() in {"no", "false", "absent"}:
        expected_bool = False
    else:
        return None, "manual_review", "Unrecognized ground truth"

    predicted = extract_yes_no(record["model_answer"])

    if predicted is None:
        return None, "manual_review", "Could not parse Yes/No answer"

    if predicted == expected_bool:
        return 1.0, "correct", "Presence answer matched"

    return 0.0, "incorrect", "Presence answer did not match"

def score_counting(record):
    answer = normalize_text(record["model_answer"])
    match = re.search(r"\b(\d+)\b", answer)

    if not match:
        return None, "manual_review", "No numeric answer found"

    predicted = int(match.group(1))

    try:
        expected = int(record["ground_truth"])
    except (ValueError, TypeError):
        return None, "manual_review", "Ground truth is not a single number"

    if predicted == expected:
        return 1.0, "correct", "Count matched"

    return 0.0, "incorrect", f"Expected {expected}, got {predicted}"

def score_spatial(record):
    return None, "manual_review", (
        "Free-text spatial answer requires annotation-based review"
    )

def score_comparison(record):
    return None, "manual_review", (
        "Comparison answer requires structured count and change extraction"
    )

def score_record(record):
    answer = record.get("model_answer", "")

    if extract_uncertainty(answer):
        return {
            "score": 0.0,
            "classification": "uncertain",
            "review_required": False,
            "review_note": "Model explicitly expressed uncertainty",
        }

    category = record.get("category")

    scorers = {
        "object_identification": score_identification,
        "object_counting": score_counting,
        "presence_absence": score_presence,
        "missing_item_detection": score_presence,
        "spatial_reasoning": score_spatial,
        "visual_comparison": score_comparison,
    }

    scorer = scorers.get(category)

    if scorer is None:
        score, classification, note = (
            None, "manual_review", "Unknown category"
        )
    else:
        score, classification, note = scorer(record)

    return {
        "score": score,
        "classification": classification,
        "review_required": classification == "manual_review",
        "review_note": note,
    }

def main():
    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        records = json.load(file)

    scored_records = []
    category_stats = defaultdict(Counter)
    overall = Counter()

    for record in records:
        result = score_record(record)

        scored = dict(record)
        scored["evaluation"] = result
        scored_records.append(scored)

        category = record.get("category", "unknown")
        classification = result["classification"]

        category_stats[category][classification] += 1
        overall[classification] += 1

    # Only fully automatic, non-review cases contribute to
    # this preliminary automatic accuracy.
    automatic = [
        item for item in scored_records
        if not item["evaluation"]["review_required"]
        and item["evaluation"]["classification"] != "uncertain"
    ]

    automatic_scores = [
        item["evaluation"]["score"]
        for item in automatic
        if item["evaluation"]["score"] is not None
    ]

    automatic_accuracy = (
        sum(automatic_scores) / len(automatic_scores) * 100
        if automatic_scores else None
    )

    summary = {
        "model": records[0].get("model_name") if records else None,
        "total_questions": len(records),
        "overall_classification": dict(overall),
        "uncertainty_percentage": (
            overall["uncertain"] / len(records) * 100
            if records else 0
        ),
        "automatic_scored_questions": len(automatic_scores),
        "automatic_accuracy_percentage": automatic_accuracy,
        "manual_review_required": overall["manual_review"],
        "category_breakdown": {
            category: dict(stats)
            for category, stats in category_stats.items()
        },
        "note": (
            "Preliminary automatic scores only. Spatial reasoning and "
            "visual comparison require manual review. Unsupported object "
            "claims should be checked against annotations."
        ),
    }

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(scored_records, file, indent=4)

    with open(SUMMARY_FILE, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    print("\n========== VISTARA SCORING SUMMARY ==========")
    print("Total questions:", len(records))
    print("Correct:", overall["correct"])
    print("Partial:", overall["partial"])
    print("Incorrect:", overall["incorrect"])
    print("Uncertain:", overall["uncertain"])
    print("Manual review:", overall["manual_review"])
    print(f"Uncertainty: {summary['uncertainty_percentage']:.2f}%")

    if automatic_accuracy is not None:
        print(
            f"Preliminary automatic accuracy: "
            f"{automatic_accuracy:.2f}%"
        )
    else:
        print("Preliminary automatic accuracy: Not available")

    print("\nSaved:", OUTPUT_FILE)
    print("Saved:", SUMMARY_FILE)

if __name__ == "__main__":
    main()
