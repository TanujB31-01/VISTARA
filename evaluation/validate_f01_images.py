
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
IMAGE_DIR = ROOT / "dataset" / "images" / "F01"

EXPECTED = [
    "F01_S01_V0.png",
    "F01_S01_V1.png",
    "F01_S01_V2.png",
    "F01_S02_V0.png",
    "F01_S02_V1.png"
]

print("=" * 55)
print("VISTARA F01 IMAGE VALIDATION")
print("=" * 55)

errors = 0

for filename in EXPECTED:
    path = IMAGE_DIR / filename

    if not path.exists():
        print(f"MISSING: {filename}")
        errors += 1
        continue

    try:
        with Image.open(path) as image:
            image.verify()

        with Image.open(path) as image:
            width, height = image.size
            print(f"VALID: {filename} | {width}x{height}")

            if width < 256 or height < 256:
                print("WARNING: Low resolution")
    except Exception as error:
        print(f"INVALID: {filename} | {error}")
        errors += 1

print("-" * 55)
print("Expected images:", len(EXPECTED))
print("Errors:", errors)

if errors == 0:
    print("FILE VALIDATION PASSED")
else:
    print("FILE VALIDATION FAILED")
