import cv2
import random
from pathlib import Path
import numpy as np
import albumentations as A


# =========================
# UNICODE-SAFE IMAGE READER
# =========================

def imread_unicode(path):
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_COLOR)
        return image
    except Exception as e:
        print(f"Error reading image: {path} -> {e}")
        return None


# =========================
# PATHS
# =========================

BASE_DIR = Path(__file__).resolve().parents[1]

SOURCE_IMAGES = BASE_DIR / "datasets" / "merged_dataset" / "images" / "train"
SOURCE_LABELS = BASE_DIR / "datasets" / "merged_dataset" / "labels" / "train"

OUTPUT_IMAGES = BASE_DIR / "datasets" / "synthetic_v2" / "images"
OUTPUT_LABELS = BASE_DIR / "datasets" / "synthetic_v2" / "labels"

OUTPUT_IMAGES.mkdir(parents=True, exist_ok=True)
OUTPUT_LABELS.mkdir(parents=True, exist_ok=True)


# =========================
# SETTINGS
# =========================

NUM_TRICKY_POSITIVES = 250
NUM_COPY_PASTE_POSITIVES = 150
NUM_HARD_NEGATIVES = 300

IMAGE_EXTENSIONS = [".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"]


# =========================
# AUGMENTATIONS
# =========================

positive_aug = A.Compose(
    [
        A.RandomBrightnessContrast(p=0.7),
        A.MotionBlur(blur_limit=7, p=0.35),
        A.GaussNoise(p=0.35),
        A.ImageCompression(quality_range=(35, 80), p=0.35),
        A.Affine(
            scale=(0.85, 1.15),
            translate_percent=(-0.08, 0.08),
            rotate=(-12, 12),
            p=0.7
        ),
    ],
    bbox_params=A.BboxParams(
        format="yolo",
        label_fields=["class_labels"],
        min_visibility=0.25
    )
)

negative_aug = A.Compose(
    [
        A.RandomBrightnessContrast(p=0.8),
        A.MotionBlur(blur_limit=9, p=0.45),
        A.GaussNoise(p=0.45),
        A.ImageCompression(quality_range=(30, 75), p=0.45),
        A.Affine(
            scale=(0.85, 1.2),
            translate_percent=(-0.1, 0.1),
            rotate=(-15, 15),
            p=0.8
        ),
    ]
)


# =========================
# HELPERS
# =========================

def get_images(folder):
    images = []
    for ext in IMAGE_EXTENSIONS:
        images.extend(folder.glob(f"*{ext}"))
    return images


def read_yolo_labels(label_path):
    boxes = []
    classes = []

    if not label_path.exists():
        return boxes, classes

    with open(label_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()

            if len(parts) != 5:
                continue

            cls = int(parts[0])
            x, y, w, h = map(float, parts[1:])

            boxes.append([x, y, w, h])
            classes.append(cls)

    return boxes, classes


def save_yolo_labels(label_path, boxes, classes):
    with open(label_path, "w", encoding="utf-8") as f:
        for cls, box in zip(classes, boxes):
            x, y, w, h = box
            f.write(f"{int(cls)} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n")


def yolo_to_pixel(box, img_w, img_h):
    x, y, w, h = box

    x1 = int((x - w / 2) * img_w)
    y1 = int((y - h / 2) * img_h)
    x2 = int((x + w / 2) * img_w)
    y2 = int((y + h / 2) * img_h)

    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(img_w, x2)
    y2 = min(img_h, y2)

    return x1, y1, x2, y2


def pixel_to_yolo(x1, y1, x2, y2, img_w, img_h):
    x_center = ((x1 + x2) / 2) / img_w
    y_center = ((y1 + y2) / 2) / img_h
    w = (x2 - x1) / img_w
    h = (y2 - y1) / img_h

    return [x_center, y_center, w, h]


def imwrite_unicode(path, image):
    ext = Path(path).suffix
    success, encoded_img = cv2.imencode(ext, image)

    if success:
        encoded_img.tofile(str(path))
        return True

    return False


# =========================
# LOAD DATASET
# =========================

all_images = get_images(SOURCE_IMAGES)

positive_images = []
negative_images = []

for img_path in all_images:
    label_path = SOURCE_LABELS / f"{img_path.stem}.txt"
    boxes, classes = read_yolo_labels(label_path)

    if len(boxes) > 0:
        positive_images.append(img_path)
    else:
        negative_images.append(img_path)

print(f"Total train images found: {len(all_images)}")
print(f"Positive images found: {len(positive_images)}")
print(f"Negative images found: {len(negative_images)}")


if len(positive_images) == 0:
    raise RuntimeError("No positive images found. Check your labels/train folder.")

if len(all_images) == 0:
    raise RuntimeError("No images found. Check SOURCE_IMAGES path.")


# =========================
# 1. TRICKY POSITIVE AUGMENTATION
# =========================

created_tricky = 0

for i in range(NUM_TRICKY_POSITIVES):
    img_path = random.choice(positive_images)
    label_path = SOURCE_LABELS / f"{img_path.stem}.txt"

    image = imread_unicode(img_path)

    if image is None:
        print(f"Skipping unreadable image: {img_path}")
        continue

    boxes, classes = read_yolo_labels(label_path)

    if len(boxes) == 0:
        continue

    try:
        augmented = positive_aug(
            image=image,
            bboxes=boxes,
            class_labels=classes
        )
    except Exception as e:
        print(f"Skipping augmentation error: {img_path} -> {e}")
        continue

    aug_image = augmented["image"]
    aug_boxes = augmented["bboxes"]
    aug_classes = augmented["class_labels"]

    if len(aug_boxes) == 0:
        continue

    out_name = f"tricky_positive_{i:04d}"
    out_img_path = OUTPUT_IMAGES / f"{out_name}.jpg"
    out_lbl_path = OUTPUT_LABELS / f"{out_name}.txt"

    ok = imwrite_unicode(out_img_path, aug_image)

    if ok:
        save_yolo_labels(out_lbl_path, aug_boxes, aug_classes)
        created_tricky += 1


# =========================
# 2. COPY-PASTE SYNTHETIC POSITIVES
# =========================

created_copy_paste = 0

for i in range(NUM_COPY_PASTE_POSITIVES):
    source_img_path = random.choice(positive_images)
    source_label_path = SOURCE_LABELS / f"{source_img_path.stem}.txt"

    background_img_path = random.choice(all_images)

    source_img = imread_unicode(source_img_path)
    background_img = imread_unicode(background_img_path)

    if source_img is None:
        print(f"Skipping unreadable source image: {source_img_path}")
        continue

    if background_img is None:
        print(f"Skipping unreadable background image: {background_img_path}")
        continue

    source_h, source_w = source_img.shape[:2]
    bg_h, bg_w = background_img.shape[:2]

    source_boxes, source_classes = read_yolo_labels(source_label_path)

    if len(source_boxes) == 0:
        continue

    hand_box = random.choice(source_boxes)
    x1, y1, x2, y2 = yolo_to_pixel(hand_box, source_w, source_h)

    hand_crop = source_img[y1:y2, x1:x2]

    if hand_crop.size == 0:
        continue

    scale = random.uniform(0.6, 1.3)
    new_w = int(hand_crop.shape[1] * scale)
    new_h = int(hand_crop.shape[0] * scale)

    if new_w < 10 or new_h < 10:
        continue

    hand_crop = cv2.resize(hand_crop, (new_w, new_h))

    if new_w >= bg_w or new_h >= bg_h:
        continue

    paste_x = random.randint(0, bg_w - new_w)
    paste_y = random.randint(0, bg_h - new_h)

    if random.random() < 0.4:
        hand_crop = cv2.GaussianBlur(hand_crop, (3, 3), 0)

    background_img[paste_y:paste_y + new_h, paste_x:paste_x + new_w] = hand_crop

    new_box = pixel_to_yolo(
        paste_x,
        paste_y,
        paste_x + new_w,
        paste_y + new_h,
        bg_w,
        bg_h
    )

    bg_label_path = SOURCE_LABELS / f"{background_img_path.stem}.txt"
    bg_boxes, bg_classes = read_yolo_labels(bg_label_path)

    final_boxes = bg_boxes + [new_box]
    final_classes = bg_classes + [0]

    out_name = f"copy_paste_positive_{i:04d}"
    out_img_path = OUTPUT_IMAGES / f"{out_name}.jpg"
    out_lbl_path = OUTPUT_LABELS / f"{out_name}.txt"

    ok = imwrite_unicode(out_img_path, background_img)

    if ok:
        save_yolo_labels(out_lbl_path, final_boxes, final_classes)
        created_copy_paste += 1


# =========================
# 3. HARD NEGATIVE AUGMENTATION
# =========================

created_negatives = 0

if len(negative_images) > 0:
    for i in range(NUM_HARD_NEGATIVES):
        img_path = random.choice(negative_images)

        image = imread_unicode(img_path)

        if image is None:
            print(f"Skipping unreadable negative image: {img_path}")
            continue

        try:
            augmented = negative_aug(image=image)
        except Exception as e:
            print(f"Skipping negative augmentation error: {img_path} -> {e}")
            continue

        aug_image = augmented["image"]

        out_name = f"hard_negative_{i:04d}"
        out_img_path = OUTPUT_IMAGES / f"{out_name}.jpg"
        out_lbl_path = OUTPUT_LABELS / f"{out_name}.txt"

        ok = imwrite_unicode(out_img_path, aug_image)

        if ok:
            open(out_lbl_path, "w", encoding="utf-8").close()
            created_negatives += 1

else:
    print("No negative images found. Add no-raised-hands images first.")


# =========================
# FINAL REPORT
# =========================

print("\nSynthetic dataset generation complete.")
print(f"Created tricky positives: {created_tricky}")
print(f"Created copy-paste positives: {created_copy_paste}")
print(f"Created hard negatives: {created_negatives}")
print(f"Total created: {created_tricky + created_copy_paste + created_negatives}")
print(f"Output images: {OUTPUT_IMAGES}")
print(f"Output labels: {OUTPUT_LABELS}")