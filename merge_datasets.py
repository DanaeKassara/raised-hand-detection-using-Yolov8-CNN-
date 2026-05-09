import os
import shutil
import random
from pathlib import Path

# =========================
# ΡΥΘΜΙΣΕΙΣ
# =========================

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DATASETS_DIR = BASE_DIR / "datasets" / "raw"
OUTPUT_DIR = BASE_DIR / "datasets" / "merged_dataset"

# Τα positive YOLO datasets σου
POSITIVE_DATASETS = [
    RAW_DATASETS_DIR / "raised-hands",
    RAW_DATASETS_DIR / "classroom-raise-hands",
]

# Φάκελος με background / no raised hands images
NEGATIVE_IMAGES_DIR = RAW_DATASETS_DIR / "negatives" / "images"

# Split percentages
TRAIN_RATIO = 0.80
VAL_RATIO = 0.15
TEST_RATIO= 0.05

IMAGE_EXTENSIONS = [".jpg", ".jpeg", ".png", ".bmp", ".webp"]

CLASS_NAMES = ["raised_hand"]

random.seed(42)


# =========================
# ΒΟΗΘΗΤΙΚΕΣ ΣΥΝΑΡΤΗΣΕΙΣ
# =========================

def create_yolo_dirs():
    for split in ["train", "val", "test"]:
        (OUTPUT_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUTPUT_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)


def is_image(file_path):
    return file_path.suffix.lower() in IMAGE_EXTENSIONS


def copy_image_and_label(image_path, label_path, split, new_name):
    dst_img = OUTPUT_DIR / "images" / split / f"{new_name}{image_path.suffix.lower()}"
    dst_lbl = OUTPUT_DIR / "labels" / split / f"{new_name}.txt"

    shutil.copy2(image_path, dst_img)

    if label_path and label_path.exists():
        shutil.copy2(label_path, dst_lbl)
    else:
        # Negative image: άδειο label αρχείο
        dst_lbl.write_text("")


def collect_positive_samples():
    samples = []

    for dataset_path in POSITIVE_DATASETS:
        for split in ["train", "valid", "val", "test"]:
            images_dir = dataset_path / split / "images"
            labels_dir = dataset_path / split / "labels"

            if not images_dir.exists():
                continue

            for img_path in images_dir.iterdir():
                if not is_image(img_path):
                    continue

                label_path = labels_dir / f"{img_path.stem}.txt"
                if label_path.exists():
                    samples.append((img_path, label_path, "positive"))

    return samples


def collect_negative_samples():
    samples = []

    if not NEGATIVE_IMAGES_DIR.exists():
        print(f"Δεν βρέθηκε ο φάκελος negatives: {NEGATIVE_IMAGES_DIR}")
        return samples

    for img_path in NEGATIVE_IMAGES_DIR.iterdir():
        if is_image(img_path):
            samples.append((img_path, None, "negative"))

    return samples


def split_samples(samples):
    random.shuffle(samples)

    total = len(samples)
    train_end = int(total * TRAIN_RATIO)
    val_end = train_end + int(total * VAL_RATIO)

    train = samples[:train_end]
    val = samples[train_end:val_end]
    test = samples[val_end:]

    return train, val, test


def write_data_yaml():
    yaml_content = f"""path: {OUTPUT_DIR.resolve()}
train: images/train
val: images/val
test: images/test

names:
"""

    for i, name in enumerate(CLASS_NAMES):
        yaml_content += f"  {i}: {name}\n"

    (OUTPUT_DIR / "data.yaml").write_text(yaml_content, encoding="utf-8")


# =========================
# MAIN
# =========================

def main():
    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)

    create_yolo_dirs()

    positive_samples = collect_positive_samples()
    negative_samples = collect_negative_samples()

    all_samples = positive_samples + negative_samples

    print("Positive images:", len(positive_samples))
    print("Negative images:", len(negative_samples))
    print("Total images:", len(all_samples))

    train, val, test = split_samples(all_samples)

    split_map = {
        "train": train,
        "val": val,
        "test": test,
    }

    counter = 0

    for split, samples in split_map.items():
        for img_path, label_path, sample_type in samples:
            new_name = f"{sample_type}_{counter:06d}"
            copy_image_and_label(img_path, label_path, split, new_name)
            counter += 1

    write_data_yaml()

    print("\nMerge complete.")
    print("Train:", len(train))
    print("Val:", len(val))
    print("Test:", len(test))
    print(f"Dataset saved to: {OUTPUT_DIR.resolve()}")
    print(f"Use this YAML for YOLOv8: {OUTPUT_DIR / 'data.yaml'}")


if __name__ == "__main__":
    main()