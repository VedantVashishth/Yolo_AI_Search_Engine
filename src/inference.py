from ultralytics import YOLO
from pathlib import Path
import torch
from PIL import Image
import numpy
from src.config import load_config


#This file exists because: running object detection needs several moving parts working together — loading the model, feeding it images, and turning its raw output into something usable. Wrapping all of that in a class keeps it self-contained and reusable, instead of scattering loose functions everywhere.

class YOLOv11Inference:

    #The class loads the model once in __init__ — that's the whole reason it's a class and not a function.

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

        for result in results: #results = [<ultralytics Result object for this image>] You can't print this directly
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

                class_counts[cls] = class_counts.get(cls, 0) + 1

            for det in detection:
                det['count'] = class_counts[det['class']]

        return {
                'image_path' : str(image_path),
                'detections' : detection,
                'total_objects' : len(detection),
                'unique_class' : list(class_counts.keys()), 
                'class_counts' : class_counts 
        }    

                
    def process_directory(self , directory): #Take a folder → find all images inside it → run process_image() on each image → collect the results.
        metadata = []
        patterns = [f"*.{ext}" for ext in self.extensions]
        image_path = []

        for pattern in patterns:
            image_path.append(Path(directory).glob(pattern))

        for img_path in image_path:
            try:
                metadata.extend(self.process_image(img_path))
            except Exception as e:
                print(f"Error processing {img_path}: {str(e)}")
                continue
        return metadata
