from ultralytics import YOLO
import cv2

def main():
    model = YOLO("runs/train/raised_hand_detector/weights/best.pt")

    # Για webcam βάλε source=0
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Could not open webcam.")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model.predict(source=frame, conf=0.25, verbose=False)

        annotated_frame = results[0].plot()
        count = len(results[0].boxes)

        cv2.putText(
            annotated_frame,
            f"Raised hands: {count}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        cv2.imshow("YOLOv8 Raised Hand Detection", annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()