
from pathlib import Path
import json
import re

families = ["F01", "F02", "F03", "F04"]

image_root = Path("dataset/images")
annotation_root = Path("dataset/annotations")

pattern = re.compile(r"F\d{2}_S\d{2}_V\d\.png$")

total_images = 0
total_annotations = 0
issues = []

print("\n========== VISTARA DATASET AUDIT ==========\n")

for family in families:
    image_dir = image_root / family / "candidates"
    annotation_dir = annotation_root / family / "candidates"

    images = sorted(
        p for p in image_dir.glob("*.png")
        if pattern.fullmatch(p.name)
    ) if image_dir.exists() else []

    annotations = sorted(annotation_dir.glob("*.json")) if annotation_dir.exists() else []

    image_names = {p.stem for p in images}
    annotation_names = {p.stem for p in annotations}

    print(f"\n{family}")
    print(f"Images: {len(images)}")
    print(f"Annotation files: {len(annotations)}")

    total_images += len(images)
    total_annotations += len(annotations)

    for name in sorted(image_names - annotation_names):
        issues.append(f"MISSING ANNOTATION: {family}/{name}")

    for name in sorted(annotation_names - image_names):
        issues.append(f"ORPHAN ANNOTATION: {family}/{name}")

    for annotation in annotations:
        if annotation.stem not in image_names:
            continue

        try:
            data = json.loads(annotation.read_text(encoding="utf-8"))
            verified = data.get("verification", {}).get(
                "ground_truth_verified", False
            )

            if verified is not True:
                issues.append(f"NOT VERIFIED: {annotation}")

        except Exception as error:
            issues.append(f"INVALID JSON: {annotation} ({error})")

print("\n========== SUMMARY ==========")
print(f"Total images: {total_images}")
print(f"Total annotation files: {total_annotations}")
print(f"Expected images: 40")

if issues:
    print(f"\nIssues found: {len(issues)}")
    for issue in issues:
        print("-", issue)
    print("\nAUDIT: NEEDS ATTENTION")
else:
    print("\nAUDIT: PASSED")
