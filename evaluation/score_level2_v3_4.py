
import json
import re
from pathlib import Path
from collections import Counter, defaultdict

import score_level2_v3_2 as base

# ============================================================
# VISTARA LEVEL 2 - SCORING ENGINE V3.4
# V3.2 and V3.3 files remain unchanged.
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

QUESTIONS_FILE = BASE_DIR / "dataset" / "questions_level2.json"
RESPONSES_FILE = BASE_DIR / "evaluation" / "level2_model_responses.json"
ANNOTATIONS_DIR = BASE_DIR / "dataset" / "annotations"

OUTPUT_FILE = BASE_DIR / "evaluation" / "level2_v3_4_scored_results.json"
SUMMARY_FILE = BASE_DIR / "evaluation" / "level2_v3_4_summary.json"


# ============================================================
# NUMBER PARSING
# ============================================================

NUMBER_PATTERN = (
    r"(?:\d+|zero|one|two|three|four|five|six|"
    r"seven|eight|nine|ten)"
)


def number_value(value):
    return base.number_value(value)


# ============================================================
# V3.4 CONSERVATIVE CLASS ALIASES
# ============================================================

SAFE_CLASS_ALIASES = {
    "oxygen_mask": [
        "oxygen masks", "oxygen mask",
        "medical masks", "medical mask",
        "oxygen face masks", "face masks",
        "face mask", "masks", "mask"
    ],

    "syringe": [
        "syringes", "syringe"
    ],

    "bandage_roll": [
        "bandage rolls", "bandage roll",
        "rolls of bandage", "roll of bandage",
        "rolls of bandages", "roll of bandages",
        "roll bandages", "roll bandage"
    ],

    "gloves": [
        "pairs of gloves", "pair of gloves",
        "gloves pair", "blue gloves",
        "sterile gloves", "gloves", "glove"
    ],

    "gloves_pair": [
        "pairs of gloves", "pair of gloves",
        "gloves pair", "blue gloves",
        "sterile gloves", "gloves", "glove"
    ],

    "gauze_pack": [
        "gauze packs", "gauze pack",
        "gauze packets", "gauze packet",
        "packs of gauze", "pack of gauze"
    ],

    "gauze_pad": [
        "gauze pads", "gauze pad",
        "sterile pads", "sterile pad",
        "pieces of gauze", "piece of gauze"
    ],

    "medical_tape_roll": [
        "medical tape rolls", "medical tape roll",
        "rolls of medical tape", "roll of medical tape",
        "rolls of tape", "roll of tape",
        "tape rolls", "tape roll",
        "medical tapes", "medical tape"
    ],

    "oxygen_tubing_coil": [
        "oxygen tubing coils", "oxygen tubing coil",
        "coils of oxygen tubing", "coil of oxygen tubing",
        "oxygen tubing", "oxygen tubes",
        "oxygen tube", "oxygen hoses", "oxygen hose"
    ],

    "nebulizer_cup": [
        "nebulizer cups", "nebulizer cup"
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
    ]
}


def aliases_for_class(target_class):
    """
    Resolve aliases using the target class and image family.

    F01 uses gloves.
    F02 uses gloves_pair.

    Both classes share natural-language aliases, so the image
    family and expected ground-truth class determine the mapping.
    """
    return SAFE_CLASS_ALIASES.get(target_class, [])


def has_other_class_between(text, start, end, target_class):
    """
    Prevent a nearby number from being associated with the
    wrong object when another recognized class phrase occurs
    between the number and target object.
    """

    for class_name, aliases in SAFE_CLASS_ALIASES.items():

        if class_name == target_class:
            continue

        for alias in aliases:
            pattern = r"\b" + re.escape(alias) + r"\b"

            if re.search(pattern, text[start:end]):
                return True

    return False


def extract_count_for_class(answer, target_class):
    """
    Extract a count associated with a specific class.

    Supports:
      2 oxygen masks
      oxygen masks: 2
      oxygen masks are 2
      two oxygen masks

    Ambiguous or conflicting counts return None.
    """

    text = base.normalize_text(answer)
    aliases = sorted(
        aliases_for_class(target_class),
        key=len,
        reverse=True
    )

    counts = []

    for alias in aliases:

        pattern = r"\b" + re.escape(alias) + r"\b"

        for match in re.finditer(pattern, text):

            # Prevent "nebulizer mask" from being interpreted
            # as an oxygen mask.
            preceding_text = text[
                max(0, match.start() - 24):match.start()
            ]

            if (
                target_class == "oxygen_mask"
                and re.search(r"\bnebulizer\s*$", preceding_text)
            ):
                continue

            # Number immediately before the object phrase.
            prefix_start = max(0, match.start() - 24)
            prefix = text[prefix_start:match.start()]

            before = re.search(
                r"\b(" + NUMBER_PATTERN + r")\b"
                r"\s*(?:pieces?\s+of\s+)?$",
                prefix
            )

            if before:
                number_start = prefix_start + before.start()

                if not has_other_class_between(
                    text,
                    number_start,
                    match.start(),
                    target_class
                ):
                    value = number_value(before.group(1))

                    if value is not None:
                        counts.append(value)
                        continue

            # Number immediately after the object phrase.
            suffix_end = min(len(text), match.end() + 20)
            suffix = text[match.end():suffix_end]

            after = re.match(
                r"\s*(?::|=|-|are|is|of)?\s*"
                r"(" + NUMBER_PATTERN + r")\b",
                suffix
            )

            if after:
                number_end = match.end() + after.end()

                if not has_other_class_between(
                    text,
                    match.end(),
                    number_end,
                    target_class
                ):
                    value = number_value(after.group(1))

                    if value is not None:
                        counts.append(value)

    # Bare numeric answer is valid for ordinary counting.
    if not counts:

        bare = re.fullmatch(
            r"\s*(" + NUMBER_PATTERN + r")\s*",
            text
        )

        if bare:
            return number_value(bare.group(1))

        return None

    unique_counts = set(counts)

    if len(unique_counts) == 1:
        return unique_counts.pop()

    # Different counts associated with the same class:
    # do not guess.
    return None


# ============================================================
# SPATIAL REASONING - V3.3 LOGIC PRESERVED
# ============================================================

def get_spatial_region(image_id, target_class):

    annotation = base.ANNOTATIONS.get(image_id)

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

        distance = center_x + center_y

        matching_objects.append(
            (distance, center_x, center_y)
        )

    if not matching_objects:
        return None

    _, x, y = min(matching_objects)

    if x < 1 / 3:
        col = "left"
    elif x < 2 / 3:
        col = "center"
    else:
        col = "right"

    if y < 1 / 3:
        row = "top"
    elif y < 2 / 3:
        row = "middle"
    else:
        row = "bottom"

    return f"{row}_{col}"


def extract_spatial_region(answer, question=""):

    text = base.normalize_text(answer)
    question_text = base.normalize_text(question)

    if question_text and question_text in text:
        text = text.replace(question_text, " ")

    copied_phrases = [
        "object closest to the upper left corner",
        "object closest to the upper left",
        "object closest to the top left corner",
        "object closest to the top left",
        "closest to the upper left corner",
        "closest to the upper left",
        "closest to the top left corner",
        "closest to the top left",
        "which region of the image contains",
        "which region contains"
    ]

    for phrase in copied_phrases:
        text = text.replace(phrase, " ")

    text = " ".join(text.split())

    patterns = {
        "top_left": [
            r"\b(top|upper)\s+left(?:\s+corner)?\b",
            r"\bleft\s+(top|upper)\b"
        ],
        "top_center": [
            r"\b(top|upper)\s+(center|centre|middle)\b",
            r"\b(center|centre|middle)\s+(top|upper)\b"
        ],
        "top_right": [
            r"\b(top|upper)\s+right(?:\s+corner)?\b",
            r"\bright\s+(top|upper)\b"
        ],
        "middle_left": [
            r"\b(middle|center|centre)\s+left\b",
            r"\bleft\s+middle\b"
        ],
        "middle_center": [
            r"\bmiddle\s+(center|centre)\b",
            r"\b(center|centre)\s+middle\b",
            r"\b(center|centre)\s+region\b",
            r"\bcentral\s+region\b",
            r"\bexact\s+center\b",
            r"\bdead\s+center\b"
        ],
        "middle_right": [
            r"\b(middle|center|centre)\s+right\b",
            r"\bright\s+middle\b"
        ],
        "bottom_left": [
            r"\b(bottom|lower)\s+left(?:\s+corner)?\b",
            r"\bleft\s+(bottom|lower)\b"
        ],
        "bottom_center": [
            r"\b(bottom|lower)\s+(center|centre|middle)\b",
            r"\b(center|centre|middle)\s+(bottom|lower)\b"
        ],
        "bottom_right": [
            r"\b(bottom|lower)\s+right(?:\s+corner)?\b",
            r"\bright\s+(bottom|lower)\b"
        ]
    }

    found = set()

    for region, expressions in patterns.items():

        if any(re.search(expr, text) for expr in expressions):
            found.add(region)

    if not found and re.search(r"\b(top|upper)\s+shelf\b", text):

        if re.search(r"\b(left|left side)\b", text):
            found.add("top_left")

        elif re.search(r"\b(right|right side)\b", text):
            found.add("top_right")

        elif re.search(r"\b(center|centre|middle)\b", text):
            found.add("top_center")

    if len(found) != 1:
        return None

    return found.pop()


# ============================================================
# COMPARISON HELPERS
# ============================================================

def extract_comparison_status(answer):

    text = base.normalize_text(answer)

    same_patterns = [
        r"\bdid not change\b",
        r"\bno change\b",
        r"\bunchanged\b",
        r"\bremain the same\b",
        r"\bremained the same\b",
        r"\bsame counts\b",
        r"\bcounts are the same\b",
        r"\bdid not differ\b",
        r"\bidentical counts\b",
        r"\bexactly the same\b"
    ]

    changed_patterns = [
        r"\bcounts changed\b",
        r"\bhas changed\b",
        r"\bhave changed\b",
        r"\bdifferent counts\b",
        r"\bthere is a change\b",
        r"\bchanges between\b",
        r"\bcount increased\b",
        r"\bcount decreased\b",
        r"\bwas removed\b",
        r"\bwere removed\b",
        r"\bno longer visible\b",
        r"\bmore .* than\b",
        r"\bfewer .* than\b",
        r"\badditional\b",
        r"\badded\b"
    ]

    same_found = any(re.search(p, text) for p in same_patterns)
    changed_found = any(re.search(p, text) for p in changed_patterns)

    if same_found and changed_found:
        return "conflict"

    if same_found:
        return "same"

    if changed_found:
        return "changed"

    return None


def split_comparison_sections(answer):

    text = base.normalize_text(answer)

    first_patterns = [
        r"\bfirst image\b",
        r"\bimage 1\b",
        r"\bimage one\b",
        r"\bversion 1\b",
        r"\bfirst version\b"
    ]

    second_patterns = [
        r"\bsecond image\b",
        r"\bimage 2\b",
        r"\bimage two\b",
        r"\bversion 2\b",
        r"\bsecond version\b"
    ]

    first_matches = [
        m for p in first_patterns
        for m in [re.search(p, text)] if m
    ]

    second_matches = [
        m for p in second_patterns
        for m in [re.search(p, text)] if m
    ]

    if not first_matches or not second_matches:
        return None, None

    first = min(first_matches, key=lambda m: m.start())
    second = min(second_matches, key=lambda m: m.start())

    if first.start() >= second.start():
        return None, None

    first_text = text[first.end():second.start()]
    second_text = text[second.end():]

    if not first_text.strip() or not second_text.strip():
        return None, None

    return first_text, second_text


def extract_shared_count_text(answer):

    text = base.normalize_text(answer)

    patterns = [
        r"\bin both images\b",
        r"\bboth images show\b",
        r"\bboth images contain\b",
        r"\bin each image\b",
        r"\beach image contains\b",
        r"\beach image has\b",
        r"\bthe two images both show\b",
        r"\bthe two images contain\b"
    ]

    for pattern in patterns:

        match = re.search(pattern, text)

        if match:
            return text[match.end():]

    return None


# ============================================================
# V3.4 COMPARISON SCORING
# ============================================================

def score_comparison(record):

    ground_truth = record.get("ground_truth", {})
    answer = record.get("model_answer", "")

    expected_status = ground_truth.get("status")
    expected_counts = ground_truth.get("counts", {})

    if not expected_counts:
        return None, "manual_review", (
            "Comparison ground truth has no count data"
        )

    first_text, second_text = split_comparison_sections(answer)
    shared_text = extract_shared_count_text(answer)
    reported_status = extract_comparison_status(answer)

    if reported_status == "conflict":
        return None, "manual_review", (
            "Contradictory same/change statements"
        )

    # --------------------------------------------------------
    # CASE A: Separate first and second image sections.
    # --------------------------------------------------------

    if first_text is not None and second_text is not None:

        matched = []
        mismatched = []
        unparsed = []

        first_reported = {}
        second_reported = {}

        for class_name, expected_pair in expected_counts.items():

            if not isinstance(expected_pair, list) or len(expected_pair) != 2:
                unparsed.append(class_name)
                continue

            first_count = extract_count_for_class(
                first_text, class_name
            )

            second_count = extract_count_for_class(
                second_text, class_name
            )

            first_reported[class_name] = first_count
            second_reported[class_name] = second_count

            if first_count is None or second_count is None:
                unparsed.append(class_name)
                continue

            reported_pair = [first_count, second_count]

            if reported_pair == expected_pair:
                matched.append(class_name)

            else:
                mismatched.append({
                    "class": class_name,
                    "expected": expected_pair,
                    "reported": reported_pair
                })

        if mismatched:
            return 0.0, "incorrect", (
                f"Incorrect counts: {mismatched}; "
                f"unparsed classes: {unparsed}"
            )

        if not unparsed:

            inferred_status = (
                "same"
                if all(
                    first_reported[c] == second_reported[c]
                    for c in expected_counts
                )
                else "changed"
            )

            if (
                reported_status is not None
                and reported_status != inferred_status
            ):
                return None, "manual_review", (
                    "Written comparison status contradicts "
                    "the separate image counts"
                )

            reported_status = inferred_status

        if (
            reported_status is not None
            and reported_status != expected_status
        ):
            return 0.0, "incorrect", (
                f"Expected status {expected_status}; "
                f"reported status {reported_status}"
            )

        if not unparsed:
            return 1.0, "correct", (
                "All first/second image counts and comparison status matched"
            )

        if matched:
            return 0.5, "partial", (
                f"Matched classes: {matched}; "
                f"unparsed classes: {unparsed}"
            )

        if reported_status == expected_status:
            return 0.5, "partial", (
                "Comparison status matched, but count details were incomplete"
            )

        return None, "manual_review", (
            f"Insufficient count evidence; unparsed classes: {unparsed}"
        )

    # --------------------------------------------------------
    # CASE B: Shared counts for both images.
    # --------------------------------------------------------

    if shared_text is not None:

        matched = []
        mismatched = []
        unparsed = []

        for class_name, expected_pair in expected_counts.items():

            if not isinstance(expected_pair, list) or len(expected_pair) != 2:
                unparsed.append(class_name)
                continue

            if expected_pair[0] != expected_pair[1]:
                unparsed.append(class_name)
                continue

            predicted = extract_count_for_class(
                shared_text, class_name
            )

            if predicted is None:
                unparsed.append(class_name)
                continue

            if predicted == expected_pair[0]:
                matched.append(class_name)

            else:
                mismatched.append({
                    "class": class_name,
                    "expected": expected_pair[0],
                    "reported": predicted
                })

        if mismatched:
            return 0.0, "incorrect", (
                f"Incorrect shared counts: {mismatched}; "
                f"unparsed classes: {unparsed}"
            )

        if (
            reported_status is not None
            and reported_status != expected_status
        ):
            return 0.0, "incorrect", (
                f"Expected status {expected_status}; "
                f"reported status {reported_status}"
            )

        if not unparsed:
            return 1.0, "correct", (
                "All shared counts and comparison status matched"
            )

        if matched:
            return 0.5, "partial", (
                f"Matched shared counts: {matched}; "
                f"unparsed classes: {unparsed}"
            )

    # --------------------------------------------------------
    # CASE C: Status-only or insufficient evidence.
    # --------------------------------------------------------

    if reported_status is None:
        return None, "manual_review", (
            "Could not determine comparison status or parse count sections"
        )

    if reported_status != expected_status:
        return 0.0, "incorrect", (
            f"Expected status {expected_status}; "
            f"reported status {reported_status}"
        )

    return 0.5, "partial", (
        "Comparison status matched, but count details were insufficient"
    )


# ============================================================
# APPLY V3.4 OVERRIDES TO V3.2 SCORING MODULE
# ============================================================

base.extract_count_for_class = extract_count_for_class
base.get_spatial_region = get_spatial_region
base.extract_spatial_region = extract_spatial_region
base.score_comparison = score_comparison


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n========== VISTARA SCORING ENGINE V3.4 ==========")

    for path in [
        QUESTIONS_FILE,
        RESPONSES_FILE,
        ANNOTATIONS_DIR
    ]:

        if not path.exists():
            raise FileNotFoundError(
                f"Required path not found: {path}"
            )

    with open(QUESTIONS_FILE, "r", encoding="utf-8") as file:
        questions = json.load(file)

    with open(RESPONSES_FILE, "r", encoding="utf-8") as file:
        responses = json.load(file)

    base.ANNOTATIONS = base.load_annotations()

    print("Questions loaded:", len(questions))
    print("Responses loaded:", len(responses))
    print("Annotations loaded:", len(base.ANNOTATIONS))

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

        record = dict(question)

        if response is None:
            record["model_answer"] = ""
            record["model_name"] = "missing_response"

        else:
            record["model_answer"] = response.get(
                "model_answer", ""
            )

            record["model_name"] = response.get(
                "model_name"
            )

        result = base.score_record(record)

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
        if (
            not item["evaluation"]["review_required"]
            and item["evaluation"]["classification"] != "uncertain"
            and item["evaluation"]["score"] is not None
        )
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

    coverage = (
        len(automatic) / total * 100
        if total else 0
    )

    uncertainty_percentage = (
        overall["uncertain"] / total * 100
        if total else 0
    )

    summary = {
        "project": "VISTARA",
        "scoring_engine": "V3.4",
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
        "strict_accuracy_percentage": round(
            strict_accuracy, 2
        ),
        "weighted_automatic_accuracy_percentage": (
            round(automatic_accuracy, 2)
            if automatic_accuracy is not None else None
        ),
        "automatic_scored_questions": len(automatic),
        "automatic_scoring_coverage_percentage": round(
            coverage, 2
        ),
        "uncertainty_percentage": round(
            uncertainty_percentage, 2
        ),
        "category_breakdown": {
            category: dict(stats)
            for category, stats in category_stats.items()
        },
        "methodology_notes": [
            "V3.4 is a separate scoring engine; V3.2 and V3.3 files are preserved.",
            "Identification and unchanged categories retain V3.2 scoring logic.",
            "Counting uses conservative class-specific aliases.",
            "Ambiguous object descriptions are left unparsed rather than guessed.",
            "Count extraction supports numbers before and after object descriptions.",
            "Count association is restricted to nearby number-object phrases.",
            "Repeated synonyms with the same count are not double-counted.",
            "Conflicting count mentions are not automatically resolved.",
            "Spatial object selection uses center_x + center_y, matching the question generator.",
            "Vague spatial descriptions are sent to manual review.",
            "Spatial ground truth is checked against verified annotations.",
            "Comparison scoring checks separate first/second image counts.",
            "Shared counts are accepted only when corresponding ground-truth counts are equal.",
            "Comparison status can be inferred from complete separate count sections.",
            "Contradictory comparison status and count evidence is sent to manual review.",
            "Missing-item questions test cross-family absent-object detection, not clinical inventory readiness.",
            "Uncertain answers are reported separately.",
            "All metrics remain preliminary until manual validation."
        ]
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

    print("\n========== V3.4 OVERALL RESULTS ==========")
    print("Total questions:", total)
    print("Correct:", overall["correct"])
    print("Partial:", overall["partial"])
    print("Incorrect:", overall["incorrect"])
    print("Uncertain:", overall["uncertain"])
    print("Manual review:", overall["manual_review"])
    print("Strict accuracy:", f"{strict_accuracy:.2f}%")

    if automatic_accuracy is not None:
        print(
            "Weighted automatic accuracy:",
            f"{automatic_accuracy:.2f}%"
        )

    print("Automatic scoring coverage:", f"{coverage:.2f}%")
    print("Uncertainty:", f"{uncertainty_percentage:.2f}%")

    print("\n========== CATEGORY BREAKDOWN ==========")

    for category, stats in category_stats.items():

        print(f"\n{category}")

        for classification in [
            "correct",
            "partial",
            "incorrect",
            "uncertain",
            "manual_review"
        ]:

            print(
                f"  {classification}: "
                f"{stats[classification]}"
            )

    print("\nSaved scored records:", OUTPUT_FILE)
    print("Saved summary:", SUMMARY_FILE)
    print("\nV3.4 SCORING COMPLETE")


if __name__ == "__main__":
    main()
