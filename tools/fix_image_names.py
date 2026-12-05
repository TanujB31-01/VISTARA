
from pathlib import Path

folders = [
    Path("dataset/images/F02/candidates"),
    Path("dataset/images/F03/candidates"),
    Path("dataset/images/F04/candidates"),
    Path("dataset/images/F05/candidates"),
]

fixed = 0

for folder in folders:
    if not folder.exists():
        continue

    for file in folder.glob("*.png.png"):
        new_path = file.with_name(file.name[:-4])

        if new_path.exists():
            print(f"SKIPPED (already exists): {file.name}")
            continue

        file.rename(new_path)
        print(f"FIXED: {file.name} -> {new_path.name}")
        fixed += 1

print(f"\nCompleted. {fixed} filenames fixed.")
