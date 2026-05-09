from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_ROOT = BASE_DIR / "datasets" / "merged_dataset"


def count_files(folder: Path):
    if not folder.exists():
        return 0
    return len([f for f in folder.iterdir() if f.is_file()])


def main():
    print("Dataset root:", DATASET_ROOT)
    print("Dataset exists:", DATASET_ROOT.exists())

    for split in ["train", "val", "test"]:
        images_count = count_files(DATASET_ROOT / "images" / split)
        labels_count = count_files(DATASET_ROOT / "labels" / split)

        print(f"\n[{split.upper()}]")
        print(f"Images: {images_count}")
        print(f"Labels: {labels_count}")

        if images_count != labels_count:
            print("Warning: images and labels count do not match")


if __name__ == "__main__":
    main()