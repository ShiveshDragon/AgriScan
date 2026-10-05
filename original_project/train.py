from ultralytics import YOLO
import argparse
import os

parser = argparse.ArgumentParser()
parser.add_argument("--data", default="data.yaml")
parser.add_argument("--model", default="yolov8s.pt")
parser.add_argument("--epochs", type=int, default=50)
parser.add_argument("--imgsz", type=int, default=640)
parser.add_argument("--batch", type=int, default=16)
parser.add_argument("--project", default="runs")
parser.add_argument("--name", default="plant_disease_yolov8")
args = parser.parse_args()

os.makedirs(args.project, exist_ok=True)

model = YOLO(args.model)

model.train(
    data=args.data,
    epochs=args.epochs,
    imgsz=args.imgsz,
    batch=args.batch,
    project=args.project,
    name=args.name,
    plots=True
)

print("\nTraining complete.")
print(f"Best weights: {args.project}/{args.name}/weights/best.pt")
