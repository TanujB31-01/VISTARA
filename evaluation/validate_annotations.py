
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ANNOTATIONS_DIR = ROOT / "dataset" / "annotations"
IMAGES_DIR = ROOT / "dataset" / "images"

REQUIRED_FIELDS = {
    "image_id", "family", "scene_id", "version",
    "image_properties", "objects", "verification"
}

def validate_annotation(path):
    errors = []

    try:
        with open(path, "r", encoding="utf-8") as file:
            data = json.load(file)
    except (json.JSONDecodeError, OSError) as error:
        return [f"Invalid JSON or file error: {error}"]

    if not isinstance(data, dict):
        return ["Annotation must be a JSON object"]

    missing = REQUIRED_FIELDS - data.keys()
    if missing:
        return [f"Missing fields: {sorted(missing)}"]

    image_id = data["image_id"]

    if not isinstance(image_id, str) or not image_id.strip():
        errors.append("Invalid image_id")
    elif not (IMAGES_DIR / f"{image_id}.png").exists():
        errors.append(f"Image not found: {image_id}.png")

    if not isinstance(data["objects"], list):
        errors.append("objects must be a list")
        return errors

    for index, obj in enumerate(data["objects"]):
        label = f"Object {index + 1}"

        if not isinstance(obj, dict):
            errors.append(f"{label}: Must be a JSON object")
            continue

        for field in ("class", "count", "visibility", "position", "bbox"):
            if field not in obj:
                errors.append(f"{label}: Missing {field}")

        if not isinstance(obj.get("class"), str) or not obj.get("class", "").strip():
            errors.append(f"{label}: Invalid class")

        count = obj.get("count")
        if not isinstance(count, int) or isinstance(count, bool) or count < 1:
            errors.append(f"{label}: Count must be a positive integer")

        bbox = obj.get("bbox")
        if (
            not isinstance(bbox, list)
            or len(bbox) != 4
            or any(
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not 0 <= value <= 1
                for value in bbox
            )
        ):
            errors.append(f"{label}: Invalid bounding box")
        elif bbox[0] >= bbox[2] or bbox[1] >= bbox[3]:
            errors.append(f"{label}: Invalid bounding box coordinates")

    return errors


def main():
    print("=" * 60)
    print("VISTARA ANNOTATION VALIDATION")
    print("=" * 60)

    files = sorted(ANNOTATIONS_DIR.glob("*.json"))
    print(f"\nAnnotation files found: {len(files)}")

    total_errors = 0

    for path in files:
        errors = validate_annotation(path)

        if errors:
            print(f"\n{path.name} | INVALID")
            for error in errors:
                print("  ERROR:", error)
            total_errors += len(errors)
        else:
            print(f"{path.name} | VALID")

    print("\n" + "=" * 60)
    print(f"Files checked : {len(files)}")
    print(f"Errors found  : {total_errors}")

    if total_errors == 0 and files:
        print("ANNOTATION VALIDATION PASSED")
    else:
        print("ANNOTATION VALIDATION NEEDS ATTENTION")

    print("=" * 60)


if __name__ == "__main__":
    main()
