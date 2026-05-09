from pathlib import Path
import cv2
import random
import numpy as np

# Change this to your dataset folder
DATASET_PATH = Path(r"C:\Users\Δανάη\PycharmProjects\YOLOv8_Project\datasets\merged_dataset\images\train\positive_000093")

SPLIT = "train"  # train, valid, or test

IMAGES_DIR = DATASET_PATH / SPLIT / "images"
LABELS_DIR = DATASET_PATH / SPLIT / "labels"

CLASS_NAMES = ["raised-hands"]

IMAGE_EXTENSIONS = [".jpg", ".jpeg", ".png"]


def find_label_for_image(image_path):
    return LABELS_DIR / f"{image_path.stem}.txt"


def draw_yolo_boxes(image, label_path):
    height, width = image.shape[:2]

    if not label_path.exists():
        return image, 0

    with open(label_path, "r", encoding="utf-8") as file:
        lines = file.readlines()

    box_count = 0

    for line in lines:
        parts = line.strip().split()

        if len(parts) != 5:
            continue

        class_id = int(parts[0])
        x_center = float(parts[1])
        y_center = float(parts[2])
        box_width = float(parts[3])
        box_height = float(parts[4])

        x_center *= width
        y_center *= height
        box_width *= width
        box_height *= height

        x1 = int(x_center - box_width / 2)
        y1 = int(y_center - box_height / 2)
        x2 = int(x_center + box_width / 2)
        y2 = int(y_center + box_height / 2)

        class_name = CLASS_NAMES[class_id]

        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            image,
            class_name,
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        box_count += 1

    return image, box_count


def main():
    image_paths = []

    for extension in IMAGE_EXTENSIONS:
        image_paths.extend(IMAGES_DIR.glob(f"*{extension}"))

    if not image_paths:
        print("No images found. Check DATASET_PATH and SPLIT.")
        return

    random.shuffle(image_paths)

    print(f"Found {len(image_paths)} images in {IMAGES_DIR}")

    for image_path in image_paths:
        label_path = find_label_for_image(image_path)


        image = cv2.imdecode(
            np.fromfile(str(image_path), dtype=np.uint8),
            cv2.IMREAD_COLOR
        )

        if image is None:
            print(f"Could not open image: {image_path}")
            continue

        image_with_boxes, box_count = draw_yolo_boxes(image, label_path)

        cv2.imshow("YOLO Dataset Inspection", image_with_boxes)

        print(f"Image: {image_path.name} | Label: {label_path.name} | Boxes: {box_count}")
        print("Press any key for next image. Press ESC to stop.")

        key = cv2.waitKey(0)

        if key == 27:  # ESC
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()