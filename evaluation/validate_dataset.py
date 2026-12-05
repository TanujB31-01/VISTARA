
import json
import struct
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

QUESTIONS_FILE = PROJECT_ROOT / "dataset" / "questions.json"
IMAGES_DIR = PROJECT_ROOT / "dataset" / "images"

ALLOWED_TYPES = {
    "count",
    "boolean",
    "position",
    "missing_object"
}

REQUIRED_FIELDS = {
    "question_id",
    "image_id",
    "question",
    "answer_type",
    "ground_truth"
}


def validate_png(image_path):
    """Check PNG signature and image dimensions."""

    try:
        with open(image_path, "rb") as file:
            header = file.read(24)

        if len(header) < 24:
            return False, "File is too small"

        if header[:8] != b"\x89PNG\r\n\x1a\n":
            return False, "Invalid PNG signature"

        if header[12:16] != b"IHDR":
            return False, "Missing PNG IHDR header"

        width, height = struct.unpack(">II", header[16:24])

        if width <= 0 or height <= 0:
            return False, "Invalid image dimensions"

        return True, f"{width}x{height}"

    except OSError as error:
        return False, str(error)


def validate_ground_truth(answer_type, value):

    if answer_type == "count":
        return (
            isinstance(value, int)
            and not isinstance(value, bool)
            and value >= 0
        )

    if answer_type == "boolean":
        return isinstance(value, bool)

    if answer_type in {"position", "missing_object"}:
        return isinstance(value, str) and bool(value.strip())

    return False


def main():

    errors = []
    checked_images = set()
    question_ids = set()

    print("=" * 65)
    print("VISTARA DATASET VALIDATION")
    print("=" * 65)

    # Check questions file
    if not QUESTIONS_FILE.exists():
        print("ERROR: questions.json not found")
        return

    with open(QUESTIONS_FILE, "r", encoding="utf-8") as file:
        questions = json.load(file)

    if not isinstance(questions, list):
        print("ERROR: questions.json must contain a JSON list")
        return

    print(f"\nQuestions found: {len(questions)}")

    # Validate every question
    for question in questions:

        if not isinstance(question, dict):
            errors.append("Question entry must be a JSON object")
            continue

        qid = question.get("question_id", "UNKNOWN")

        missing_fields = REQUIRED_FIELDS - question.keys()

        if missing_fields:
            errors.append(
                f"{qid}: Missing fields {sorted(missing_fields)}"
            )
            continue

        if not isinstance(qid, str) or not qid.strip():
            errors.append("Question ID must be a non-empty string")
            continue

        if qid in question_ids:
            errors.append(f"{qid}: Duplicate question ID")
        else:
            question_ids.add(qid)

        image_id = question["image_id"]
        answer_type = question["answer_type"]

        if not isinstance(question["question"], str) or not question["question"].strip():
            errors.append(f"{qid}: Question text is empty")

        if not isinstance(image_id, str) or not image_id.strip():
            errors.append(f"{qid}: Invalid image ID")
            continue

        if answer_type not in ALLOWED_TYPES:
            errors.append(f"{qid}: Unsupported answer type")
        elif not validate_ground_truth(
            answer_type,
            question["ground_truth"]
        ):
            errors.append(
                f"{qid}: Invalid ground truth for {answer_type}"
            )

        image_path = IMAGES_DIR / f"{image_id}.png"

        if not image_path.exists():
            errors.append(
                f"{qid}: Image not found - {image_path.name}"
            )
        else:
            checked_images.add(image_id)

    # Validate image files
    print("\nIMAGE VALIDATION")
    print("-" * 65)

    valid_images = 0

    for image_id in sorted(checked_images):

        image_path = IMAGES_DIR / f"{image_id}.png"
        valid, details = validate_png(image_path)

        if valid:
            valid_images += 1
            print(f"{image_id}.png | VALID | {details}")
        else:
            errors.append(f"{image_id}.png: {details}")
            print(f"{image_id}.png | INVALID | {details}")

    # Final report
    print("\n" + "=" * 65)
    print("VALIDATION SUMMARY")
    print("=" * 65)

    print(f"Questions checked : {len(questions)}")
    print(f"Unique question IDs: {len(question_ids)}")
    print(f"Images checked    : {len(checked_images)}")
    print(f"Valid images      : {valid_images}")
    print(f"Errors found      : {len(errors)}")

    if errors:
        print("\nVALIDATION FAILED")

        for error in errors:
            print("ERROR:", error)

    else:
        print("\nVALIDATION PASSED")
        print("Dataset structure and referenced images are valid.")

    print("=" * 65)

    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
