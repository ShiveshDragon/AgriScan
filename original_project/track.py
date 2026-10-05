from ultralytics import YOLO
import cv2
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="best.pt")
parser.add_argument("--source", default="apple.mp4")
args = parser.parse_args()

model = YOLO(args.model)
cap = cv2.VideoCapture(args.source)

if not cap.isOpened():
    raise RuntimeError(f"Could not open video: {args.source}")

while cap.isOpened():
    success, frame = cap.read()

    if not success:
        break

    results = model.track(frame, persist=True, conf=0.25)
    annotated_frame = results[0].plot()

    cv2.imshow("Plant Disease Tracking", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
