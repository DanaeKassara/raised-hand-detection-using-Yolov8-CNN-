from pathlib import Path
from ultralytics import YOLO


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_YAML = BASE_DIR / "datasets" / "merged_dataset" / "data.yaml"


def main():
    print("Data yaml:", DATA_YAML)
    print("Data yaml exists:", DATA_YAML.exists())

    if not DATA_YAML.exists():
        raise FileNotFoundError(f"Δεν βρέθηκε το data.yaml: {DATA_YAML}")

    model = YOLO("yolov8n.pt")

    model.train(
        data=str(DATA_YAML),
        epochs=50,
        imgsz=640,
        batch=16,
        workers=0,
        device="cpu",       # βάλε 0 μόνο αν έχεις NVIDIA GPU με CUDA
        project=str(BASE_DIR / "runs" / "train"),
        name="raised_hand_detector",
        pretrained=True,
        patience=15,
        save=True
    )


if __name__ == "__main__":
    main()