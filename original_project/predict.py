from ultralytics import YOLO
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--model", required=True)
parser.add_argument("--source", required=True)
parser.add_argument("--conf", type=float, default=0.25)
args = parser.parse_args()

model = YOLO(args.model)

results = model.predict(
    source=args.source,
    conf=args.conf,
    save=True
)

print("Prediction complete.")
for result in results:
    print(result.boxes)
