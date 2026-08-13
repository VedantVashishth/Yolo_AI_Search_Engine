from ultralytics import YOLO
from pathlib import Path
import torch
from PIL import Image
import numpy
from src.config import load_config

class YOLOv11Inference:
    def __init__(self, model_name):
        self.model = YOLO(model_name)

        config = load_config("configs/defaults.yaml")
        self.conf_threshold = config["model"]["conf_threshold"]
        self.extensions = config["data"]["image_extensions"]

    def process_image(self, image_path):
        results = self.model.predict(
            source=image_path,
            conf=self.conf_threshold,
        )

        detection = []
        class_counts = {}

        for result in results:
            for box in result.boxes:
                cls = result.names[int(box.cls)]
                conf = float(box.conf)
                bbox = box.xyxy[0].tolist()

                detection.append({
                    'class' : cls,
                    'confidence' : conf,
                    'bbox' : bbox,
                    'count' : 1
                })
    def process_directory(self , directory):
        metadata = []
        patterns = [f"*.{ext}" for ext in self.extensions]
        image_path = []

        for pattern in patterns:
            image_path.extend(Path(directory).glob(pattern))

        for img_path in image_path:
            try:
                metadata.extend(self.process_image(img_path))
            except Exception as e:
                print(f"Error processing {img_path}: {str(e)}")
                continue
