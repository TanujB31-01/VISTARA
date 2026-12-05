
import json
from pathlib import Path
from collections import Counter, defaultdict

ROOT = Path(__file__).resolve().parent.parent
ANNOTATIONS_DIR = ROOT / "dataset" / "annotations"
OUTPUT_FILE = ROOT / "dataset" / "questions_level2.json"

FAMILY_NAMES = {
    "F01": "emergency crash cart",
    "F02": "medical supply shelf",
    "F03": "respiratory equipment station",
    "F04": "wound-care supply tray"
}

def readable(name):
    return name.replace("_", " ")

def get_region(bbox, width, height):
    x1, y1, x2, y2 = bbox
    cx = ((x1 + x2) / 2) / width
    cy = ((y1 + y2) / 2) / height

    horizontal = "left" if cx < 1/3 else (
        "center" if cx < 2/3 else "right"
    )

    vertical = "upper" if cy < 1/3 else (
        "middle" if cy < 2/3 else "lower"
    )

    return f"{vertical}_{horizontal}"

def load_annotations():
    records = []

    for family in FAMILY_NAMES:
        folder = ANNOTATIONS_DIR / family / "candidates"

        for path in sorted(folder.glob("*.json")):
            data = json.loads(path.read_text(encoding="utf-8"))

            if data.get("image_id") != path.stem:
                raise ValueError(f"Image ID mismatch: {path.name}")

            if data.get("verification", {}).get(
                "ground_truth_verified"
            ) is not True:
                raise ValueError(f"Unverified annotation: {path.name}")

            actual_counts = Counter(
                obj["class"] for obj in data.get("objects", [])
            )

            if dict(actual_counts) != data.get("object_counts", {}):
                raise ValueError(
                    f"Object count mismatch: {path.name}"
                )

            data["_family"] = family
            data["_path"] = path
            records.append(data)

    if len(records) != 40:
        raise ValueError(
            f"Expected 40 annotations, found {len(records)}"
        )

    return records


def main():
    records = load_annotations()

    all_classes = sorted({
        obj["class"]
        for record in records
        for obj in record["objects"]
    })

    questions = []

    def add_question(image_id, category, question,
                     answer_type, ground_truth, **extra):

        item = {
            "question_id": f"QL2-{len(questions) + 1:03d}",
            "image_id": image_id,
            "category": category,
            "question": question,
            "answer_type": answer_type,
            "ground_truth": ground_truth
        }

        item.update(extra)
        questions.append(item)

    # -------------------------------------------------
    # 1. OBJECT IDENTIFICATION: 40 QUESTIONS
    # -------------------------------------------------

    for record in records:
        family = record["_family"]
        image_id = record["image_id"]

        classes = sorted(record["object_counts"].keys())

        add_question(
            image_id,
            "object_identification",
            f"Which equipment categories are visible in this "
            f"{FAMILY_NAMES[family]} image?",
            "list",
            classes
        )

    # -------------------------------------------------
    # 2. OBJECT COUNTING: 50 QUESTIONS
    # One question per image + 10 additional questions
    # -------------------------------------------------

    for record in records:
        image_id = record["image_id"]
        classes = sorted(record["object_counts"].keys())

        selected_class = classes[0]

        add_question(
            image_id,
            "object_counting",
            f"How many {readable(selected_class)} objects "
            f"are visible in the image?",
            "count",
            record["object_counts"][selected_class]
        )

    for record in records[:10]:
        image_id = record["image_id"]
        classes = sorted(record["object_counts"].keys())

        selected_class = classes[1]

        add_question(
            image_id,
            "object_counting",
            f"Count the visible {readable(selected_class)} "
            f"objects in the image.",
            "count",
            record["object_counts"][selected_class]
        )

    # -------------------------------------------------
    # 3. PRESENCE CHECKS: 40 QUESTIONS
    # These questions use objects actually present.
    # -------------------------------------------------

    for record in records:
        family = record["_family"]
        image_id = record["image_id"]

        selected_class = sorted(
            record["object_counts"].keys()
        )[0]

        add_question(
            image_id,
            "presence_absence",
            f"Is at least one {readable(selected_class)} "
            f"visible in this {FAMILY_NAMES[family]} image?",
            "boolean",
            True
        )

    # -------------------------------------------------
    # 4. SPATIAL REASONING: 30 QUESTIONS
    # Uses the annotated bounding-box coordinates.
    # -------------------------------------------------

    for record in records[:30]:
        family = record["_family"]
        image_id = record["image_id"]

        width = record["image_properties"]["width"]
        height = record["image_properties"]["height"]

        objects = record["objects"]

        # Select an object closest to the upper-left corner.
        selected = min(
            objects,
            key=lambda obj: (
                (obj["bbox"][0] + obj["bbox"][2]) / 2
                +
                (obj["bbox"][1] + obj["bbox"][3]) / 2
            )
        )

        selected_class = selected["class"]

        region = get_region(
            selected["bbox"], width, height
        )

        add_question(
            image_id,
            "spatial_reasoning",
            f"Which region of the image contains the "
            f"{readable(selected_class)} object closest "
            f"to the upper-left corner?",
            "position",
            region
        )

    # -------------------------------------------------
    # 5. ABSENT-OBJECT CHECKS: 20 QUESTIONS
    # Uses an object class belonging to another family.
    # This does NOT claim clinical inventory is missing.
    # -------------------------------------------------

    family_classes = defaultdict(set)

    for record in records:
        family_classes[record["_family"]].update(
            record["object_counts"].keys()
        )

    absent_candidates = {}

    for family in FAMILY_NAMES:
        absent_candidates[family] = sorted(
            set(all_classes) - family_classes[family]
        )

        if not absent_candidates[family]:
            raise ValueError(
                f"No absent-object candidates for {family}"
            )

    for index, record in enumerate(records[:20]):
        family = record["_family"]
        image_id = record["image_id"]

        candidates = absent_candidates[family]
        selected_class = candidates[index % len(candidates)]

        add_question(
            image_id,
            "missing_item_detection",
            f"Is a {readable(selected_class)} visible "
            f"in this {FAMILY_NAMES[family]} image?",
            "boolean",
            False,
            task_scope="cross_family_absent_object_detection"
        )

    # -------------------------------------------------
    # 6. VISUAL COMPARISON: 20 QUESTIONS
    # Groups the two versions of each scene.
    # -------------------------------------------------

    scenes = defaultdict(list)

    for record in records:
        family = record["_family"]
        scene_id = record.get(
            "scene_id",
            "_".join(record["image_id"].split("_")[:2])
        )

        scenes[(family, scene_id)].append(record)

    if len(scenes) != 20:
        raise ValueError(
            f"Expected 20 paired scenes, found {len(scenes)}"
        )

    for (family, scene_id), versions in sorted(scenes.items()):
        versions = sorted(
            versions,
            key=lambda item: item["image_id"]
        )

        if len(versions) != 2:
            raise ValueError(
                f"{scene_id}: expected 2 images, found {len(versions)}"
            )

        first, second = versions

        image_ids = [
            first["image_id"],
            second["image_id"]
        ]

        classes = sorted(
            set(first["object_counts"]) |
            set(second["object_counts"])
        )

        count_comparison = {}

        changed_classes = []

        for class_name in classes:
            count_a = first["object_counts"].get(class_name, 0)
            count_b = second["object_counts"].get(class_name, 0)

            count_comparison[class_name] = [count_a, count_b]

            if count_a != count_b:
                changed_classes.append(class_name)

        ground_truth = {
            "status": "changed" if changed_classes else "same",
            "counts": count_comparison,
            "changed_classes": changed_classes
        }

        add_question(
            image_ids[0],
            "visual_comparison",
            f"Compare the two versions of scene {scene_id}. "
            f"Did the visible equipment counts change? "
            f"Report the count of each equipment category "
            f"in the first and second image.",
            "comparison",
            ground_truth,
            image_ids=image_ids
        )

    # -------------------------------------------------
    # FINAL VALIDATION AND SAVE
    # -------------------------------------------------

    expected = {
        "object_identification": 40,
        "object_counting": 50,
        "presence_absence": 40,
        "spatial_reasoning": 30,
        "missing_item_detection": 20,
        "visual_comparison": 20
    }

    actual = Counter(
        question["category"] for question in questions
    )

    if len(questions) != 200:
        raise ValueError(
            f"Expected 200 questions, got {len(questions)}"
        )

    if dict(actual) != expected:
        raise ValueError(
            f"Category distribution mismatch: {dict(actual)}"
        )

    for question in questions:
        if question["image_id"] not in {
            record["image_id"] for record in records
        }:
            raise ValueError(
                f"Invalid image reference: {question['question_id']}"
            )

        for image_id in question.get("image_ids", []):
            if image_id not in {
                record["image_id"] for record in records
            }:
                raise ValueError(
                    f"Invalid comparison image: {image_id}"
                )

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    OUTPUT_FILE.write_text(
        json.dumps(questions, indent=4, ensure_ascii=False),
        encoding="utf-8"
    )

    print("\n========== LEVEL 2 QUESTION GENERATION ==========")
    print("Images used:", len(records))
    print("Questions generated:", len(questions))

    for category, count in expected.items():
        print(f"{category}: {count}")

    print("\nSaved to:", OUTPUT_FILE)
    print("VALIDATION: PASSED")


if __name__ == "__main__":
    main()
