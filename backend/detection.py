"""CPU inference with the supplied, unchanged checkpoint."""
import io
import threading
from pathlib import Path
from PIL import Image, ImageOps, UnidentifiedImageError

ROOT = Path(__file__).resolve().parent
MAX_BYTES = 10 * 1024 * 1024
HEALTHY_CLASSES = {'Apple leaf', 'Bell_pepper leaf', 'Blueberry leaf', 'Cherry leaf', 'Peach leaf', 'Potato leaf', 'Raspberry leaf', 'Soyabean leaf', 'Strawberry leaf', 'Tomato leaf', 'grape leaf'}


def decode_image(data):
    if len(data) > MAX_BYTES:
        raise ValueError('Please choose an image smaller than 10 MB.')
    try:
        with Image.open(io.BytesIO(data)) as source:
            if source.format not in {'JPEG', 'PNG'}:
                raise ValueError('Please choose a JPG or PNG image.')
            if source.width * source.height > 25_000_000:
                raise ValueError('This image is too large. Please resize it below 25 megapixels.')
            image = ImageOps.exif_transpose(source).convert('RGB')
            image.thumbnail((1600, 1600))
            return image.copy()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError('This image could not be opened. Try another JPG or PNG.') from exc


class Detector:
    def __init__(self):
        from ultralytics import YOLO
        self.model = YOLO(str(ROOT.parent / 'model' / 'best.pt'))
        self.lock = threading.Lock()
        if len(self.model.names) != 29:
            raise RuntimeError('The supplied model must expose 29 classes.')

    def predict(self, image, threshold=0.5):
        # PIL input preserves RGB correctly. Shared cached model is protected
        # because Ultralytics predictor state is mutable across requests.
        with self.lock:
            result = self.model.predict(source=image, conf=threshold, device='cpu', imgsz=640, max_det=50, verbose=False)[0]
            annotated = Image.fromarray(result.plot()[:, :, ::-1])
            detections = []
            for box in result.boxes:
                cls = int(box.cls.item())
                detections.append({'class_id': cls, 'class': self.model.names[cls], 'confidence': float(box.conf.item()), 'bbox_xyxy': [round(float(v), 1) for v in box.xyxy[0].tolist()]})
        return annotated, sorted(detections, key=lambda item: item['confidence'], reverse=True)


def png_bytes(image):
    out = io.BytesIO()
    image.save(out, format='PNG')
    return out.getvalue()
