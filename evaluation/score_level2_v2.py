
import json
import re
from pathlib import Path
from collections import Counter, defaultdict

# ============================================================
# VISTARA LEVEL 2 - SCORING ENGINE V2
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

QUESTIONS_FILE = BASE_DIR / "dataset" / "questions_level2.json"
RESPONSES_FILE = BASE_DIR / "evaluation" / "level2_model_responses.json"
ANNOTATIONS_DIR = BASE_DIR / "dataset" / "annotations"

OUTPUT_FILE = (
    BASE_DIR / "evaluation" / "level2_v2_scored_results.json"
)
SUMMARY_FILE = (
    BASE_DIR / "evaluation" / "level2_v2_summary.json"
)

ANNOTATIONS = {}

NUMBER_WORDS = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
}

CLASS_ALIASES = {
    "oxygen_mask": [
        "oxygen masks", "oxygen mask", "medical masks",
        "medical mask", "masks", "mask"
    ],
    "syringe": [
        "syringes", "syringe"
    ],
    "bandage_roll": [
        "bandage rolls", "bandage roll",
        "rolls of bandage", "roll of bandage",
        "bandages", "bandage"
    ],
    "gloves": [
        "pairs of gloves", "pair of gloves",
        "gloves pair", "gloves", "glove"
    ],
    "gauze_pack": [
        "gauze packs", "gauze pack",
        "gauze packets", "gauze packet"
    ],
    "gauze_pad": [
        "gauze pads", "gauze pad",
        "sterile pads", "sterile pad"
    ],
    "medical_tape_roll": [
        "medical tape rolls", "medical tape roll",
        "rolls of medical tape", "roll of medical tape",
        "tape rolls", "tape roll",
        "medical tapes", "medical tape"
    ],
    "oxygen_tubing_coil": [
        "oxygen tubing coils", "oxygen tubing coil",
        "oxygen tubing", "oxygen tubes", "oxygen tube"
    ],
    "nebulizer_cup": [
        "nebulizer cups", "nebulizer cup", "nebulizers",
        "nebulizer"
    ],
    "portable_oxygen_cylinder": [
        "portable oxygen cylinders",
        "portable oxygen cylinder",
        "oxygen cylinders", "oxygen cylinder",
        "oxygen tanks", "oxygen tank"
    ],
    "scissors": [
        "surgical scissors", "scissors", "scissor"
    ],
    "forceps": [
        "tweezers", "forceps"
    ],
}

# Known unsupported equipment claims.
# These are not classes in the current VISTARA dataset.
UNSUPPORTED_TERMS = [
    "ventilator",
    "iv stand",
    "iv line",
    "intravenous line",
    "monitor",
    "patient monitor",
    "defibrillator",
    "stethoscope",
    "sutures",
    "suture kit",
    "surgical mask",
    "thermometer",
    "blood pressure monitor",
]


# ============================================================
# TEXT UTILITIES
# ============================================================

def normalize_text(value):
    value = str(value).lower()
    value = value.replace("_", " ")
    value = value.replace("-", " ")
    value = re.sub(r"[^a-z0-9 ]", " ", value)
    return " ".join(value.split())


def extract_uncertainty(answer):
    text = normalize_text(answer)

    phrases = [
        "uncertain",
        "i am uncertain",
        "not sure",
        "cannot determine",
        "unable to determine",
        "cannot identify",
        "unable to identify",
    ]

    return any(
        re.search(r"\b" + re.escape(p) + r"\b", text)
        for p in phrases
    )


def number_value(token):
    token = normalize_text(token)

    if token.isdigit():
        return int(token)

    return NUMBER_WORDS.get(token)


def aliases_for(class_name):
    return CLASS_ALIASES.get(
        class_name,
        [class_name.replace("_", " ")]
    )


def alias_pattern(alias):
    words = normalize_text(alias).split()
    return r"\b" + r"\s+".join(
        re.escape(word) for word in words
    ) + r"\b"


def find_class_mentions(text, classes):
    """
    Find known class names in text.
    Returns canonical class names.
    """
    text = normalize_text(text)
    found = set()

    for class_name in classes:
        aliases = sorted(
            aliases_for(class_name),
            key=len,
            reverse=True
        )

        for alias in aliases:
            if re.search(alias_pattern(alias), text):
                found.add(class_name)
                break

    return found


def resolve_question_class(question, available_classes):
    """
    Identify the object class asked about in a question.
    Uses the longest matching alias.
    """
    text = normalize_text(question)
    matches = []

    for class_name in available_classes:
        for alias in aliases_for(class_name):
            if re.search(alias_pattern(alias), text):
                matches.append((len(alias), class_name))

    if not matches:
        return None

    matches.sort(reverse=True)
    return matches[0][1]


# ============================================================
# ANNOTATION LOADING
# ============================================================

def load_annotations():
    annotation_map = {}

    files = list(
        ANNOTATIONS_DIR.glob("* / candidates / *.json")
    )

    # Use the correct Windows-independent directory pattern.
    files = list(
        ANNOTATIONS_DIR.glob("*/*/*.json")
    )

    for path in files:
        try:
            with open(path, "r", encoding="utf-8") as file:
                annotation = json.load(file)

            image_id = annotation.get("image_id")

            if image_id:
                annotation_map[image_id] = annotation

        except (OSError, json.JSONDecodeError) as error:
            print("Could not load annotation:", path, error)

    return annotation_map


def annotation_is_verified(image_id):
    annotation = ANNOTATIONS.get(image_id)

    if not annotation:
        return False

    return (
        annotation.get("verification", {})
        .get("ground_truth_verified", False)
    )


def get_annotation_counts(image_id):
    annotation = ANNOTATIONS.get(image_id)

    if not annotation:
        return None

    counts = Counter()

    for obj in annotation.get("objects", []):
        if obj.get("visibility") != "visible":
            continue

        class_name = obj.get("class")

        if class_name:
            counts[class_name] += 1

    return dict(counts)


# ============================================================
# OBJECT IDENTIFICATION
# ============================================================

def score_identification(record):
    expected = set(record.get("ground_truth", []))
    answer = normalize_text(record.get("model_answer", ""))

    if not expected:
        return None, "manual_review", "Empty identification ground truth"

    predicted = find_class_mentions(answer, CLASS_ALIASES.keys())

    unsupported = set()

    for term in UNSUPPORTED_TERMS:
        if re.search(alias_pattern(term), answer):
            unsupported.add(term)

    # Unsupported object claims count as false positives.
    false_positive_count = (
        len(predicted - expected) + len(unsupported)
    )

    true_positive = len(predicted & expected)
    false_negative = len(expected - predicted)

    if not predicted and not unsupported:
        return None, "manual_review", "No recognizable object categories"

    precision_denominator = true_positive + false_positive_count

    precision = (
        true_positive / precision_denominator
        if precision_denominator else 0
    )

    recall = true_positive / len(expected)

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    if false_positive_count == 0 and false_negative == 0:
        return 1.0, "correct", "All expected categories identified without unsupported claims"

    if true_positive > 0:
        return round(f1, 4), "partial", (
            f"Matched {true_positive}/{len(expected)} expected classes; "
            f"{false_positive_count} unsupported claims; "
            f"{false_negative} missed classes"
        )

    return 0.0, "incorrect", (
        "No expected categories matched; "
        f"unsupported claims: {sorted(unsupported)}"
    )


# ============================================================
# COUNTING
# ============================================================

def extract_count_for_class(answer, target_class):
    text = normalize_text(answer)

    aliases = sorted(
        aliases_for(target_class),
        key=len,
        reverse=True
    )

    matches = []

    for alias in aliases:
        pattern = alias_pattern(alias)

        for match in re.finditer(pattern, text):
            prefix = text[max(0, match.start() - 35):match.start()]

            number_matches = list(
                re.finditer(
                    r"\b(\d+|zero|one|two|three|four|five|"
                    r"six|seven|eight|nine|ten)\b"
                    r"(?:\s+pieces?)?(?:\s+of)?\s*$",
                    prefix
                )
            )

            if number_matches:
                token = number_matches[-1].group(1)
                value = number_value(token)

                if value is not None:
                    matches.append(value)

    if not matches:
        # Accept a bare numerical answer such as "2".
        bare = re.fullmatch(
            r"\s*(\d+|zero|one|two|three|four|five|six|"
            r"seven|eight|nine|ten)\s*",
            text
        )

        if bare:
            return number_value(bare.group(1))

        return None

    unique = set(matches)

    if len(unique) == 1:
        return unique.pop()

    return None


def score_counting(record):
    question = record.get("question", "")
    answer = record.get("model_answer", "")

    target_class = resolve_question_class(
        question,
        CLASS_ALIASES.keys()
    )

    if not target_class:
        return None, "manual_review", "Could not identify requested object class"

    predicted = extract_count_for_class(answer, target_class)

    if predicted is None:
        return None, "manual_review", (
            f"Could not reliably extract count for {target_class}"
        )

    try:
        expected = int(record.get("ground_truth"))
    except (ValueError, TypeError):
        return None, "manual_review", "Invalid numeric ground truth"

    if predicted == expected:
        return 1.0, "correct", f"{target_class}: count matched ({expected})"

    return 0.0, "incorrect", (
        f"{target_class}: expected {expected}, model reported {predicted}"
    )


# ============================================================
# PRESENCE / ABSENCE
# ============================================================

def extract_yes_no(answer):
    text = normalize_text(answer)

    negative_patterns = [
        r"\bnot visible\b",
        r"\bnot present\b",
        r"\bno\b",
        r"\babsent\b",
        r"\bcannot see\b",
        r"\bcan't see\b",
        r"\bisn t visible\b",
        r"\bdoes not appear\b",
    ]

    positive_patterns = [
        r"\byes\b",
        r"\bpresent\b",
        r"\bvisible\b",
        r"\bcan see\b",
        r"\bappears\b",
    ]

    for pattern in negative_patterns:
        if re.search(pattern, text):
            return False

    for pattern in positive_patterns:
        if re.search(pattern, text):
            return True

    return None


def score_presence(record):
    expected = record.get("ground_truth")

    if not isinstance(expected, bool):
        return None, "manual_review", "Ground truth is not boolean"

    predicted = extract_yes_no(record.get("model_answer", ""))

    if predicted is None:
        return None, "manual_review", "Could not determine Yes/No response"

    if predicted == expected:
        return 1.0, "correct", "Presence/absence answer matched"

    return 0.0, "incorrect", (
        f"Expected {expected}, model answered {predicted}"
    )


# ============================================================
# SPATIAL REASONING
# ============================================================

def get_spatial_region(image_id, target_class):
    annotation = ANNOTATIONS.get(image_id)

    if not annotation:
        return None

    properties = annotation.get("image_properties", {})

    width = properties.get("width")
    height = properties.get("height")

    if not width or not height:
        return None

    matching_objects = []

    for obj in annotation.get("objects", []):

        if obj.get("class") != target_class:
            continue

        if obj.get("visibility") != "visible":
            continue

        bbox = obj.get("bbox")

        if not bbox or len(bbox) != 4:
            continue

        x1, y1, x2, y2 = bbox

        center_x = ((x1 + x2) / 2) / width
        center_y = ((y1 + y2) / 2) / height

        distance = (
            center_x ** 2 + center_y ** 2
        ) ** 0.5

        matching_objects.append(
            (distance, center_x, center_y)
        )

    if not matching_objects:
        return None

    _, x, y = min(matching_objects)

    if x < 1 / 3:
        col = "left"
    elif x < 2 / 3:
        col = "middle"
    else:
        col = "right"

    if y < 1 / 3:
        row = "top"
    elif y < 2 / 3:
        row = "middle"
    else:
        row = "bottom"

    if row == "middle" and col == "middle":
        return "middle_center"

    return f"{row}_{col}"


def extract_spatial_region(answer):
    text = normalize_text(answer)

    # Remove wording copied from the question.
    text = re.sub(
        r"closest to the upper left corner",
        " ",
        text
    )

    text = re.sub(
        r"object closest to the upper left",
        " ",
        text
    )

    region_patterns = {
        "top_left": [
            r"\btop left\b",
            r"\bupper left\b",
            r"\btop left corner\b",
        ],
        "top_center": [
            r"\btop center\b",
            r"\bupper center\b",
            r"\btop middle\b",
        ],
        "top_right": [
            r"\btop right\b",
            r"\bupper right\b",
        ],
        "middle_left": [
            r"\bmiddle left\b",
            r"\bcenter left\b",
            r"\bleft middle\b",
        ],
        "middle_center": [
            r"\bmiddle center\b",
            r"\bcenter of the image\b",
            r"\bcentre of the image\b",
            r"\bcenter\b",
            r"\bcentre\b",
            r"\bmiddle of the image\b",
        ],
        "middle_right": [
            r"\bmiddle right\b",
            r"\bcenter right\b",
            r"\bright middle\b",
        ],
        "bottom_left": [
            r"\bbottom left\b",
            r"\blower left\b",
        ],
        "bottom_center": [
            r"\bbottom center\b",
            r"\blower center\b",
            r"\bbottom middle\b",
        ],
        "bottom_right": [
            r"\bbottom right\b",
            r"\blower right\b",
        ],
    }

    found = set()

    for region, patterns in region_patterns.items():
        if any(re.search(pattern, text) for pattern in patterns):
            found.add(region)

    if len(found) == 1:
        return found.pop()

    return None


def score_spatial(record):
    image_id = record.get("image_id")
    question = record.get("question", "")
    answer = record.get("model_answer", "")

    target_class = resolve_question_class(
        question,
        CLASS_ALIASES.keys()
    )

    if not target_class:
        return None, "manual_review", "Could not identify spatial target class"

    if not annotation_is_verified(image_id):
        return None, "manual_review", "Annotation is missing or unverified"

    expected_from_annotation = get_spatial_region(
        image_id,
        target_class
    )

    expected_from_question = record.get("ground_truth")

    if not expected_from_annotation:
        return None, "manual_review", "Could not calculate region from annotation"

    if expected_from_annotation != expected_from_question:
        return None, "manual_review", (
            "Annotation-derived region does not match stored ground truth: "
            f"{expected_from_annotation} vs {expected_from_question}"
        )

    predicted = extract_spatial_region(answer)

    if predicted is None:
        return None, "manual_review", "Spatial answer is ambiguous or unparseable"

    if predicted == expected_from_annotation:
        return 1.0, "correct", f"Region matched: {predicted}"

    return 0.0, "incorrect", (
        f"Expected {expected_from_annotation}, model reported {predicted}"
    )


# ============================================================
# VISUAL COMPARISON
# ============================================================

def extract_comparison_status(answer):
    text = normalize_text(answer)

    same_patterns = [
        r"\bdid not change\b",
        r"\bno change\b",
        r"\bunchanged\b",
        r"\bremain the same\b",
        r"\bremained the same\b",
        r"\bsame counts\b",
        r"\bcounts are the same\b",
    ]

    changed_patterns = [
        r"\bcounts changed\b",
        r"\bhas changed\b",
        r"\bhave changed\b",
        r"\bdifferent counts\b",
        r"\bthere is a change\b",
        r"\bchanges between\b",
    ]

    for pattern in same_patterns:
        if re.search(pattern, text):
            return "same"

    for pattern in changed_patterns:
        if re.search(pattern, text):
            return "changed"

    return None


def split_comparison_sections(answer):
    text = normalize_text(answer)

    first_pattern = r"\bfirst image\b"
    second_pattern = r"\bsecond image\b"

    first_match = re.search(first_pattern, text)
    second_match = re.search(second_pattern, text)

    if not first_match or not second_match:
        return None, None

    if first_match.start() < second_match.start():
        first_text = text[
            first_match.end():second_match.start()
        ]
        second_text = text[second_match.end():]
    else:
        return None, None

    if not first_text.strip() or not second_text.strip():
        return None, None

    return first_text, second_text


def extract_section_count(section, target_class):
    return extract_count_for_class(section, target_class)


def score_comparison(record):
    ground_truth = record.get("ground_truth", {})
    answer = record.get("model_answer", "")

    expected_status = ground_truth.get("status")
    expected_counts = ground_truth.get("counts", {})

    reported_status = extract_comparison_status(answer)

    if not expected_counts:
        return None, "manual_review", "Comparison ground truth has no counts"

    if not reported_status:
        return None, "manual_review", "Could not determine comparison status"

    if reported_status != expected_status:
        return 0.0, "incorrect", (
            f"Expected status {expected_status}, "
            f"model reported {reported_status}"
        )

    first_text, second_text = split_comparison_sections(answer)

    if first_text is None or second_text is None:
        return 0.5, "partial", (
            "Comparison status is correct, but first/second image counts "
            "were not separately reported"
        )

    matched = []
    mismatched = []
    unparsed = []

    for class_name, expected_pair in expected_counts.items():

        if len(expected_pair) != 2:
            unparsed.append(class_name)
            continue

        first_count = extract_section_count(
            first_text,
            class_name
        )

        second_count = extract_section_count(
            second_text,
            class_name
        )

        if first_count is None or second_count is None:
            unparsed.append(class_name)
            continue

        if [
            first_count,
            second_count
        ] == expected_pair:
            matched.append(class_name)
        else:
            mismatched.append({
                "class": class_name,
                "expected": expected_pair,
                "reported": [first_count, second_count],
            })

    if mismatched:
        return 0.0, "incorrect", (
            f"Incorrect reported counts: {mismatched}; "
            f"unparsed classes: {unparsed}"
        )

    if not unparsed and len(matched) == len(expected_counts):
        return 1.0, "correct", (
            "Comparison status and all category counts matched"
        )

    if matched:
        return 0.5, "partial", (
            f"Matched classes: {matched}; "
            f"unparsed classes: {unparsed}"
        )

    return None, "manual_review", (
        "Comparison status matched, but category counts could not be verified"
    )


# ============================================================
# MISSING ITEM DETECTION
# ============================================================

def score_missing_item(record):
    """
    Current dataset uses cross-family absent-object checks.
    It does not represent missing clinical inventory items.
    """
    return score_presence(record)


# ============================================================
# CATEGORY DISPATCH
# ============================================================

def score_record(record):
    answer = record.get("model_answer", "")

    if not answer or not str(answer).strip():
        return {
            "score": None,
            "classification": "manual_review",
            "review_required": True,
            "review_note": "Missing model answer",
        }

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
        "spatial_reasoning": score_spatial,
        "missing_item_detection": score_missing_item,
        "visual_comparison": score_comparison,
    }

    scorer = scorers.get(category)

    if scorer is None:
        score, classification, note = (
            None,
            "manual_review",
            f"Unknown category: {category}",
        )
    else:
        score, classification, note = scorer(record)

    return {
        "score": score,
        "classification": classification,
        "review_required": classification == "manual_review",
        "review_note": note,
    }


# ============================================================
# MAIN
# ============================================================

def main():
    global ANNOTATIONS

    print("\n========== VISTARA SCORING ENGINE V2 ==========")

    for path in [QUESTIONS_FILE, RESPONSES_FILE, ANNOTATIONS_DIR]:
        if not path.exists():
            raise FileNotFoundError(f"Required path not found: {path}")

    with open(QUESTIONS_FILE, "r", encoding="utf-8") as file:
        questions = json.load(file)

    with open(RESPONSES_FILE, "r", encoding="utf-8") as file:
        responses = json.load(file)

    ANNOTATIONS = load_annotations()

    print("Questions loaded:", len(questions))
    print("Responses loaded:", len(responses))
    print("Annotations loaded:", len(ANNOTATIONS))

    response_map = {
        item.get("question_id"): item
        for item in responses
    }

    scored_records = []
    category_stats = defaultdict(Counter)
    overall = Counter()

    for question in questions:
        qid = question.get("question_id")
        response = response_map.get(qid)

        if response is None:
            record = dict(question)
            record["model_answer"] = ""
            record["model_name"] = "missing_response"
        else:
            record = dict(question)
            record["model_answer"] = response.get("model_answer", "")
            record["model_name"] = response.get("model_name")

        result = score_record(record)

        scored = dict(record)
        scored["evaluation"] = result

        scored_records.append(scored)

        category = record.get("category", "unknown")
        classification = result["classification"]

        category_stats[category][classification] += 1
        overall[classification] += 1

    total = len(scored_records)

    automatic = [
        item for item in scored_records
        if not item["evaluation"]["review_required"]
        and item["evaluation"]["classification"] != "uncertain"
        and item["evaluation"]["score"] is not None
    ]

    automatic_scores = [
        item["evaluation"]["score"]
        for item in automatic
    ]

    automatic_accuracy = (
        sum(automatic_scores) / len(automatic_scores) * 100
        if automatic_scores else None
    )

    strict_accuracy = (
        overall["correct"] / total * 100
        if total else 0
    )

    automatic_coverage = (
        len(automatic) / total * 100
        if total else 0
    )

    uncertainty_percentage = (
        overall["uncertain"] / total * 100
        if total else 0
    )

    summary = {
        "project": "VISTARA",
        "scoring_engine": "V2",
        "model": (
            responses[0].get("model_name")
            if responses else None
        ),
        "total_questions": total,
        "correct": overall["correct"],
        "partial": overall["partial"],
        "incorrect": overall["incorrect"],
        "uncertain": overall["uncertain"],
        "manual_review": overall["manual_review"],
        "strict_accuracy_percentage": round(strict_accuracy, 2),
        "weighted_automatic_accuracy_percentage": (
            round(automatic_accuracy, 2)
            if automatic_accuracy is not None else None
        ),
        "automatic_scored_questions": len(automatic),
        "automatic_scoring_coverage_percentage": round(
            automatic_coverage, 2
        ),
        "uncertainty_percentage": round(
            uncertainty_percentage, 2
        ),
        "category_breakdown": {
            category: dict(stats)
            for category, stats in category_stats.items()
        },
        "methodology_notes": [
            "Identification penalizes recognized unsupported equipment claims.",
            "Counting uses the requested object class rather than the first number in the response.",
            "Spatial regions are derived from verified annotation bounding boxes.",
            "Visual comparisons require separate first-image and second-image counts for full credit.",
            "Comparison status alone receives partial credit, not full credit.",
            "Missing-item questions currently test cross-family absent-object detection, not inventory readiness omissions.",
            "Ambiguous answers are sent to manual review.",
            "Scores are preliminary and require manual audit before benchmark claims."
        ],
    }

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(
            scored_records,
            file,
            indent=4,
            ensure_ascii=False
        )

    with open(SUMMARY_FILE, "w", encoding="utf-8") as file:
        json.dump(
            summary,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\n========== OVERALL RESULTS ==========")
    print("Total questions:", total)
    print("Correct:", overall["correct"])
    print("Partial:", overall["partial"])
    print("Incorrect:", overall["incorrect"])
    print("Uncertain:", overall["uncertain"])
    print("Manual review:", overall["manual_review"])

    print(
        "Strict accuracy:",
        f"{strict_accuracy:.2f}%"
    )

    if automatic_accuracy is not None:
        print(
            "Weighted automatic accuracy:",
            f"{automatic_accuracy:.2f}%"
        )

    print(
        "Automatic scoring coverage:",
        f"{automatic_coverage:.2f}%"
    )

    print(
        "Uncertainty:",
        f"{uncertainty_percentage:.2f}%"
    )

    print("\n========== CATEGORY BREAKDOWN ==========")

    for category, stats in category_stats.items():
        print(f"\n{category}")

        for classification in [
            "correct",
            "partial",
            "incorrect",
            "uncertain",
            "manual_review",
        ]:
            print(
                f"  {classification}: "
                f"{stats[classification]}"
            )

    print("\nSaved scored records:", OUTPUT_FILE)
    print("Saved summary:", SUMMARY_FILE)
    print("\nSCORING COMPLETE")


if __name__ == "__main__":
    main()
