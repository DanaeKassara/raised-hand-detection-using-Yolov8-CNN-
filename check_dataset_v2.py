from pathlib import Path
import cv2
import numpy as np


# =========================
# UNICODE-SAFE IMAGE READER
# =========================

def imread_unicode(path):
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_COLOR)
        return image
    except Exception:
        return None


# =========================
# PATHS
# =========================

BASE_DIR = Path(__file__).resolve().parents[1]

DATASET_DIR = BASE_DIR / "datasets" / "merged_dataset"

IMAGE_DIRS = {
    "train": DATASET_DIR / "images" / "train",
    "valid": DATASET_DIR / "images" / "valid",
    "test": DATASET_DIR / "images" / "test",
}

LABEL_DIRS = {
    "train": DATASET_DIR / "labels" / "train",
    "valid": DATASET_DIR / "labels" / "valid",
    "test": DATASET_DIR / "labels" / "test",
}

IMAGE_EXTENSIONS = [".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"]


# =========================
# HELPERS
# =========================

def get_images(folder):
    images = []
    if not folder.exists():
        return images

    for ext in IMAGE_EXTENSIONS:
        images.extend(folder.glob(f"*{ext}"))

    return images


def check_label_file(label_path):
    if not label_path.exists():
        return "missing"

    if label_path.stat().st_size == 0:
        return "empty"

    errors = []

    with open(label_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    for line_number, line in enumerate(lines, start=1):
        parts = line.strip().split()

        if len(parts) != 5:
            errors.append(f"line {line_number}: wrong format")
            continue

        try:
            cls = int(parts[0])
            x, y, w, h = map(float, parts[1:])
        except ValueError:
            errors.append(f"line {line_number}: non-numeric value")
            continue

        if cls != 0:
            errors.append(f"line {line_number}: class should be 0, found {cls}")

        if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
            errors.append(f"line {line_number}: bbox values out of YOLO range")

    if errors:
        return errors

    return "ok"


# =========================
# CHECK DATASET
# =========================

total_images = 0
total_labels = 0
total_positive = 0
total_negative = 0
missing_labels = []
broken_images = []
bad_labels = []

print("\nChecking dataset...\n")

for split in ["train", "valid", "test"]:
    image_dir = IMAGE_DIRS[split]
    label_dir = LABEL_DIRS[split]

    images = get_images(image_dir)

    if not images:
        print(f"{split}: folder missing or empty")
        continue

    split_positive = 0
    split_negative = 0
    split_missing = 0
    split_broken = 0
    split_bad = 0

    for img_path in images:
        total_images += 1

        image = imread_unicode(img_path)

        if image is None:
            broken_images.append(str(img_path))
            split_broken += 1

        label_path = label_dir / f"{img_path.stem}.txt"
        status = check_label_file(label_path)

        if status == "missing":
            missing_labels.append(str(label_path))
            split_missing += 1

        elif status == "empty":
            total_labels += 1
            total_negative += 1
            split_negative += 1

        elif status == "ok":
            total_labels += 1
            total_positive += 1
            split_positive += 1

        else:
            bad_labels.append((str(label_path), status))
            split_bad += 1

    print(f"{split.upper()}")
    print(f"  Images: {len(images)}")
    print(f"  Positives: {split_positive}")
    print(f"  Negatives: {split_negative}")
    print(f"  Missing labels: {split_missing}")
    print(f"  Broken images: {split_broken}")
    print(f"  Bad labels: {split_bad}")
    print()


# =========================
# FINAL REPORT
# =========================

print("FINAL SUMMARY")
print(f"Total images: {total_images}")
print(f"Total label files found: {total_labels}")
print(f"Total positives: {total_positive}")
print(f"Total negatives: {total_negative}")
print(f"Missing labels: {len(missing_labels)}")
print(f"Broken images: {len(broken_images)}")
print(f"Bad label files: {len(bad_labels)}")

if total_positive > 0:
    ratio = total_negative / total_positive
    print(f"Negative / Positive ratio: {ratio:.2f}")

print("\nRecommended ratio:")
print("  Negative / Positive ratio should be around 0.5 to 1.0")

if missing_labels:
    print("\nMissing label examples:")
    for item in missing_labels[:10]:
        print(" ", item)

if broken_images:
    print("\nBroken image examples:")
    for item in broken_images[:10]:
        print(" ", item)

if bad_labels:
    print("\nBad label examples:")
    for label_path, errors in bad_labels[:10]:
        print(" ", label_path)
        for err in errors:
            print("   -", err)

print("\nCheck complete.")