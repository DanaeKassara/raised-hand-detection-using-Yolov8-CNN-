from pathlib import Path
from ultralytics import YOLO
import cv2

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "runs" / "train" / "raised_hand_detector-3" / "weights" / "best.pt"
IMAGE_PATH = BASE_DIR / "datasets" / "sample_university.jpg"

CONF_THRESHOLD = 0.4


def main():
    print("Model exists:", MODEL_PATH.exists())
    print("Image exists:", IMAGE_PATH.exists())

    model = YOLO(str(MODEL_PATH))

    results = model.predict(
        source=str(IMAGE_PATH),
        conf=CONF_THRESHOLD,
        save=True
    )

    for result in results:
        boxes = result.boxes
        count = len(boxes)

        print(f"Detected raised hands: {count}")

        for i, box in enumerate(boxes):
            conf = float(box.conf[0])
            print(f"Detection {i + 1}: confidence={conf:.2f}")

        img = result.plot()
        output_path = r"C:\Users\Δανάη\PycharmProjects\YOLOv8_Project\scripts\prediction_result2.jpg"
        cv2.imwrite(output_path, img)

        print(f"Result saved at: {output_path}")


if __name__ == "__main__":
    main()