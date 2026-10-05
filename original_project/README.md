# 🌿 Plant Disease Detection using YOLOv8

A computer-vision project for detecting plant leaves and disease classes using **YOLOv8** and a dataset published on Roboflow Universe.

## Project pipeline

```text
Roboflow Dataset
      ↓
YOLOv8 Dataset Download
      ↓
Google Colab
      ↓
YOLOv8 Training
      ↓
best.pt
      ↓
Image / Video Inference
      ↓
Streamlit Web App
```

## Dataset

Dataset: **Plants Diseases Detection and Classification**

Source:
https://universe.roboflow.com/graduation-project-2023/plants-diseases-detection-and-classification

The Roboflow page currently lists **2,516 images** and **29 classes**. The dataset is an object-detection dataset and is published under **CC BY 4.0**.

Do not copy model-performance numbers from another training run into this repository. Record the precision, recall, mAP@50 and mAP@50-95 produced by **your own** training/evaluation run.

## Repository structure

```text
plant-disease-yolov8/
│
├── README.md
├── requirements.txt
├── runtime.txt
├── packages.txt
├── .gitignore
│
├── app.py
├── train.py
├── predict.py
├── track.py
├── data.yaml
│
├── notebooks/
│   └── YOLOv8_plant_detection.ipynb
│
├── models/
│   └── # best.pt goes here locally, but is ignored by Git
│
└── results/
    └── # training outputs; ignored by Git
```

## 1. Create the GitHub repository

Create a new empty GitHub repository, for example:

`plant-disease-yolov8`

Then clone it:

```bash
git clone https://github.com/YOUR_USERNAME/plant-disease-yolov8.git
cd plant-disease-yolov8
```

Copy the files in this repository into that folder.

## 2. Train in Google Colab

Open:

```text
notebooks/YOLOv8_plant_detection.ipynb
```

Upload/open it in Google Colab.

Download the dataset from Roboflow in YOLOv8 format and upload/extract it into Google Drive or Colab.

Then train:

```bash
pip install -U ultralytics
```

```python
from ultralytics import YOLO

model = YOLO("yolov8s.pt")

results = model.train(
    data="/content/plant-disease-dataset/data.yaml",
    epochs=50,
    imgsz=640,
    batch=16,
    project="/content/drive/MyDrive/plant-disease-yolov8/runs",
    name="plant_disease_yolov8",
    plots=True
)
```

The main trained model is:

```text
runs/plant_disease_yolov8/weights/best.pt
```

## 3. Validate

```python
from ultralytics import YOLO

model = YOLO(
    "/content/drive/MyDrive/plant-disease-yolov8/runs/plant_disease_yolov8/weights/best.pt"
)

metrics = model.val(
    data="/content/plant-disease-dataset/data.yaml"
)

print(metrics)
```

Record the metrics from this run in the README.

## 4. Test on images

```python
model.predict(
    source="/content/plant-disease-dataset/test/images",
    conf=0.25,
    save=True
)
```

## 5. Run locally

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Place your trained `best.pt` in the project root for local testing:

```text
plant-disease-yolov8/
├── app.py
├── best.pt
└── ...
```

Run:

```bash
streamlit run app.py
```

## 6. Streamlit deployment

For deployment, do not commit `best.pt` or private API keys.

The included `app.py` downloads `best.pt` from Google Drive using a Streamlit secret called:

```text
GDRIVE_FILE_ID
```

In Streamlit Cloud, add:

```toml
GDRIVE_FILE_ID = "YOUR_GOOGLE_DRIVE_FILE_ID"
```

Then deploy the repository.

## 7. Tracking

For local video tracking:

```bash
python track.py --model best.pt --source apple.mp4
```

Press `q` to stop.

## Important dataset attribution

This project uses the Roboflow Universe dataset:

**Plants Diseases Detection and Classification**  
Author/publisher shown by Roboflow: **Graduation Project 2023**  
License: **CC BY 4.0**

Dataset:
https://universe.roboflow.com/graduation-project-2023/plants-diseases-detection-and-classification

Roboflow:
https://roboflow.com/

Ultralytics:
https://github.com/ultralytics/ultralytics

## Citation

```bibtex
@misc{plants-diseases-detection-and-classification_dataset,
  title = {Plants Diseases Detection and Classification Dataset},
  type = {Open Source Dataset},
  author = {Graduation Project 2023},
  howpublished = {\url{https://universe.roboflow.com/graduation-project-2023/plants-diseases-detection-and-classification}},
  url = {https://universe.roboflow.com/graduation-project-2023/plants-diseases-detection-and-classification},
  journal = {Roboflow Universe},
  publisher = {Roboflow}
}
```

## License

The Roboflow dataset page lists the dataset as **CC BY 4.0**. Check the dataset license and attribution requirements before redistributing the dataset itself.
