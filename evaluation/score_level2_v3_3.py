
import json
import re
from pathlib import Path
from collections import Counter, defaultdict

import score_level2_v3_2 as base

# ============================================================
# VISTARA LEVEL 2 - SCORING ENGINE V3.3
# V3.2 remains unchanged.
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

QUESTIONS_FILE = BASE_DIR / "dataset" / "questions_level2.json"
RESPONSES_FILE = BASE_DIR / "evaluation" / "level2_model_responses.json"
ANNOTATIONS_DIR = BASE_DIR / "dataset" / "annotations"

OUTPUT_FILE = BASE_DIR / "evaluation" / "level2_v3_3_scored_results.json"
SUMMARY_FILE = BASE_DIR / "evaluation" / "level2_v3_3_summary.json"


# ============================================================
# IMPROVED COUNT EXTRACTION
# ============================================================

NUMBER_PATTERN = (
    r"(?:\d+|zero|one|two|three|four|five|six|"
    r"seven|eight|nine|ten)"
)


def extract_count_for_class(answer, target_class):
    """
    Extract a count only when a number is closely associated
    with the target class mention.

    Supports:
      - 2 oxygen masks
      - oxygen masks: 2
      - oxygen masks are 2
      - two oxygen masks

    If multiple different counts are associated with the
    target class, return None rather than guessing.
    """

    text = base.normalize_text(answer)
    aliases = sorted(
        base.aliases_for(target_class),
        key=len,
        reverse=True
    )

    counts = []

    for alias in aliases:
        pattern = base.alias_pattern(alias)

        for match in re.finditer(pattern, text):

            # Number immediately before the class phrase.
            prefix = text[max(0, match.start() - 24):match.start()]

            before = re.search(
                r"\b(" + NUMBER_PATTERN + r")\b"
                r"\s*(?:pieces?\s+of\s+)?$",
                prefix
            )

            if before:
                value = base.number_value(before.group(1))
                if value is not None:
                    counts.append(value)
                    continue

            # Number immediately after the class phrase.
            suffix = text[match.end():match.end() + 20]

            after = re.match(
                r"\s*(?::|=|-|are|is|of)?\s*"
                r"(" + NUMBER_PATTERN + r")\b",
                suffix
            )

            if after:
                value = base.number_value(after.group(1))
                if value is not None:
                    counts.append(value)

    # Bare numerical answer for ordinary counting questions.
    if not counts:
        bare = re.fullmatch(
            r"\s*(" + NUMBER_PATTERN + r")\s*",
            text
        )

        if bare:
            return base.number_value(bare.group(1))

        return None

    unique_counts = set(counts)

    if len(unique_counts) == 1:
        return unique_counts.pop()

    return None


# ============================================================
# SPATIAL REASONING - GROUND TRUTH
# ============================================================

def get_spatial_region(image_id, target_class):
    """
    Uses the same selection geometry as the question generator:
        center_x + center_y

    The object closest to the upper-left corner is selected
    using the minimum sum of normalized center coordinates.
    """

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

        # Match the question generator's geometry.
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
    """
    Only accepts a precise 3x3 region.

    Vague phrases such as 'middle of the image',
    'middle section', or 'left side' are not enough.
    """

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

    # Shelf descriptions count only when both axes are explicit.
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
        r"\bidentical counts\b"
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
        r"\bfewer .* than\b"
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
    """
    Supports:
      First image ... Second image ...
      Image 1 ... Image 2 ...
      Version 1 ... Version 2 ...
    """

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
# IMPROVED COMPARISON SCORING
# ============================================================

def score_comparison(record):
    ground_truth = record.get("ground_truth", {})
    answer = record.get("model_answer", "")

    expected_status = ground_truth.get("status")
    expected_counts = ground_truth.get("counts", {})

    if not expected_counts:
        return None, "manual_review", (
            "Comparison ground truth has no counts"
        )

    first_text, second_text = split_comparison_sections(answer)
    shared_text = extract_shared_count_text(answer)
    reported_status = extract_comparison_status(answer)

    if reported_status == "conflict":
        return None, "manual_review", (
            "Answer contains contradictory same/change statements"
        )

    # --------------------------------------------------------
    # CASE A: Separate first and second image sections.
    # --------------------------------------------------------

    if first_text is not None and second_text is not None:
        matched = []
        mismatched = []
        unparsed = []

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

        # Infer status from the two reported count sets.
        if not unparsed:
            inferred_status = (
                "same"
                if all(
                    extract_count_for_class(first_text, c) ==
                    extract_count_for_class(second_text, c)
                    for c in expected_counts
                )
                else "changed"
            )

            if reported_status and reported_status != inferred_status:
                return None, "manual_review", (
                    "Written status conflicts with the counts in the two sections"
                )

            reported_status = inferred_status

        if reported_status and reported_status != expected_status:
            return 0.0, "incorrect", (
                f"Expected status {expected_status}; "
                f"model reported or implied {reported_status}"
            )

        if mismatched:
            return 0.0, "incorrect", (
                f"Incorrect comparison counts: {mismatched}; "
                f"unparsed classes: {unparsed}"
            )

        if not unparsed:
            return 1.0, "correct", (
                "Comparison status and all first/second image counts matched"
            )

        if matched:
            return 0.5, "partial", (
                f"Matched classes: {matched}; "
                f"unparsed classes: {unparsed}"
            )

        return 0.5, "partial", (
            "Comparison status matched, but count details were incomplete"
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

            # A shared count cannot describe two different
            # ground-truth counts.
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

        if reported_status and reported_status != expected_status:
            return 0.0, "incorrect", (
                f"Expected status {expected_status}; "
                f"model reported {reported_status}"
            )

        if mismatched:
            return 0.0, "incorrect", (
                f"Incorrect shared counts: {mismatched}; "
                f"unparsed classes: {unparsed}"
            )

        if not unparsed:
            return 1.0, "correct", (
                "Comparison status and all shared counts matched"
            )

        if matched:
            return 0.5, "partial", (
                f"Matched shared counts: {matched}; "
                f"unparsed classes: {unparsed}"
            )

    # --------------------------------------------------------
    # CASE C: Status only, or insufficient count details.
    # --------------------------------------------------------

    if reported_status is None:
        return None, "manual_review", (
            "Could not determine comparison status or parse two image sections"
        )

    if reported_status != expected_status:
        return 0.0, "incorrect", (
            f"Expected status {expected_status}; "
            f"model reported {reported_status}"
        )

    return 0.5, "partial", (
        "Comparison status matched, but count details were insufficient"
    )


# ============================================================
# APPLY V3.3 OVERRIDES TO V3.2 SCORING MODULE
# ============================================================

base.extract_count_for_class = extract_count_for_class
base.get_spatial_region = get_spatial_region
base.extract_spatial_region = extract_spatial_region
base.score_comparison = score_comparison

# Keep the existing V3.2 spatial scorer, which now calls the
# improved V3.3 geometry and spatial-answer parser.


# ============================================================
# MAIN
# ============================================================

def main():
    print("\n========== VISTARA SCORING ENGINE V3.3 ==========")

    for path in [QUESTIONS_FILE, RESPONSES_FILE, ANNOTATIONS_DIR]:
        if not path.exists():
            raise FileNotFoundError(f"Required path not found: {path}")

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
            record["model_answer"] = response.get("model_answer", "")
            record["model_name"] = response.get("model_name")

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
        item["evaluation"]["score"] for item in automatic
    ]

    automatic_accuracy = (
        sum(automatic_scores) / len(automatic_scores) * 100
        if automatic_scores else None
    )

    strict_accuracy = (
        overall["correct"] / total * 100 if total else 0
    )

    coverage = (
        len(automatic) / total * 100 if total else 0
    )

    uncertainty_percentage = (
        overall["uncertain"] / total * 100 if total else 0
    )

    summary = {
        "project": "VISTARA",
        "scoring_engine": "V3.3",
        "model": responses[0].get("model_name") if responses else None,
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
        "automatic_scoring_coverage_percentage": round(coverage, 2),
        "uncertainty_percentage": round(uncertainty_percentage, 2),
        "category_breakdown": {
            category: dict(stats)
            for category, stats in category_stats.items()
        },
        "methodology_notes": [
            "V3.3 is a separate scoring engine; V3.2 files are preserved.",
            "Identification retains V3.2 class-level precision and recall.",
            "Counting uses closer number-to-object association.",
            "Spatial object selection uses center_x + center_y, matching the question generator.",
            "Vague spatial descriptions are sent to manual review.",
            "Spatial ground truth is checked against verified annotations.",
            "Comparison supports separate first/second image count sections.",
            "Comparison supports shared-count descriptions when both images have equal counts.",
            "Comparison status can be inferred from complete separate count sections.",
            "Conflicting comparison status and count claims are sent to manual review.",
            "Missing-item questions test cross-family absent-object detection, not clinical inventory readiness.",
            "Uncertain answers are reported separately.",
            "All metrics remain preliminary until manual validation."
        ]
    }

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(scored_records, file, indent=4, ensure_ascii=False)

    with open(SUMMARY_FILE, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4, ensure_ascii=False)

    print("\n========== V3.3 OVERALL RESULTS ==========")
    print("Total questions:", total)
    print("Correct:", overall["correct"])
    print("Partial:", overall["partial"])
    print("Incorrect:", overall["incorrect"])
    print("Uncertain:", overall["uncertain"])
    print("Manual review:", overall["manual_review"])
    print("Strict accuracy:", f"{strict_accuracy:.2f}%")

    if automatic_accuracy is not None:
        print("Weighted automatic accuracy:", f"{automatic_accuracy:.2f}%")

    print("Automatic scoring coverage:", f"{coverage:.2f}%")
    print("Uncertainty:", f"{uncertainty_percentage:.2f}%")

    print("\n========== CATEGORY BREAKDOWN ==========")

    for category, stats in category_stats.items():
        print(f"\n{category}")

        for classification in [
            "correct", "partial", "incorrect",
            "uncertain", "manual_review"
        ]:
            print(f"  {classification}: {stats[classification]}")

    print("\nSaved scored records:", OUTPUT_FILE)
    print("Saved summary:", SUMMARY_FILE)
    print("\nV3.3 SCORING COMPLETE")


if __name__ == "__main__":
    main()
