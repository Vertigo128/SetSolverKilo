import os
import sys

# Fix DLL loading issue on Windows with conda environment
if sys.platform == 'win32':
    conda_env = os.path.dirname(sys.executable)  # Get the environment directory
    dll_path = os.path.join(conda_env, 'Library', 'bin')
    if os.path.exists(dll_path):
        try:
            os.add_dll_directory(dll_path)
        except (OSError, AttributeError):
            # Fallback for older Python versions or if add_dll_directory fails
            os.environ['PATH'] = dll_path + os.pathsep + os.environ.get('PATH', '')

import torch
import torch.nn as nn
from torchvision import models, transforms
from ultralytics import YOLO
from PIL import Image
from dataclasses import dataclass
from typing import List, Tuple, Dict
import yaml


@dataclass
class CardDetection:
    """Container for a single card detection with all attributes"""
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    confidence: float
    color: str  # 'Red', 'Green', 'Blue'
    shape: str  # 'Oval', 'Diamond', 'Squiggle'
    fill: str   # 'Full', 'Empty', 'Dashed'
    number: str # '1', '2', '3'

    def get_color_rgb(self):
        """Return RGB tuple for the card's color"""
        color_map = {
            'Red': (255, 0, 0),
            'Green': (0, 255, 0),
            'Blue': (0, 0, 255)
        }
        return color_map.get(self.color, (255, 255, 255))

    def get_label_text(self):
        """Get formatted label text"""
        return f"Shape: {self.shape}\nFill: {self.fill}\nNumber: {self.number}\nConf: {self.confidence:.2f}"

    def __str__(self):
        return f"{self.color} {self.shape} {self.fill} {self.number} (conf: {self.confidence:.2f})"


class ModelManager:
    """Singleton class to manage all 5 models (YOLO + 4 classifiers)"""

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        self._initialized = True

        # Model paths (configurable)
        self.yolo_path = None
        self.color_path = None
        self.shape_path = None
        self.fill_path = None
        self.number_path = None

        # Loaded models (lazy loading)
        self._yolo_model = None
        self._color_model = None
        self._shape_model = None
        self._fill_model = None
        self._number_model = None

        # Preprocessing transform for classifiers
        self.classifier_transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])

        # Class mappings (will be loaded from model_info.yaml files)
        self.color_classes = None
        self.shape_classes = None
        self.fill_classes = None
        self.number_classes = None

        # Device
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"ModelManager initialized. Using device: {self.device}")

    def _load_class_names_from_yaml(self, model_path):
        """Load class names from model_info.yaml file in the same directory as the model"""
        model_dir = os.path.dirname(model_path)
        yaml_path = os.path.join(model_dir, 'model_info.yaml')

        if os.path.exists(yaml_path):
            with open(yaml_path, 'r') as f:
                info = yaml.safe_load(f)
                return info.get('class_names', None)
        return None

    def set_model_paths(self, yolo_path, color_path, shape_path, fill_path, number_path):
        """Set paths for all models"""
        self.yolo_path = yolo_path
        self.color_path = color_path
        self.shape_path = shape_path
        self.fill_path = fill_path
        self.number_path = number_path

        # Verify all paths exist
        missing_models = []
        for name, path in [
            ('YOLO', yolo_path),
            ('Color', color_path),
            ('Shape', shape_path),
            ('Fill', fill_path),
            ('Number', number_path)
        ]:
            if not os.path.exists(path):
                missing_models.append(f"{name}: {path}")

        if missing_models:
            raise FileNotFoundError(
                f"Missing model files:\n" + "\n".join(missing_models)
            )

        # Load class names from model_info.yaml files
        self.color_classes = self._load_class_names_from_yaml(color_path)
        self.shape_classes = self._load_class_names_from_yaml(shape_path)
        self.fill_classes = self._load_class_names_from_yaml(fill_path)
        self.number_classes = self._load_class_names_from_yaml(number_path)

        # Fallback to default values if YAML files don't exist
        if self.color_classes is None:
            self.color_classes = ['Green', 'Purple', 'Red']  # Alphabetical order
            print("Warning: Color model_info.yaml not found, using default class names")
        if self.shape_classes is None:
            self.shape_classes = ['Diamond', 'Oval', 'Squiggle']  # Alphabetical order
            print("Warning: Shape model_info.yaml not found, using default class names")
        if self.fill_classes is None:
            self.fill_classes = ['Dashed', 'Empty', 'Full']  # Alphabetical order
            print("Warning: Fill model_info.yaml not found, using default class names")
        if self.number_classes is None:
            self.number_classes = ['1', '2', '3']
            print("Warning: Number model_info.yaml not found, using default class names")

        print(f"Loaded class mappings:")
        print(f"  Color: {self.color_classes}")
        print(f"  Shape: {self.shape_classes}")
        print(f"  Fill: {self.fill_classes}")
        print(f"  Number: {self.number_classes}")

    def get_yolo_model(self):
        """Lazy load YOLO model"""
        if self._yolo_model is None:
            if not self.yolo_path:
                raise RuntimeError("YOLO model path not set. Call set_model_paths() first.")
            print(f"Loading YOLO model from {self.yolo_path}")
            self._yolo_model = YOLO(self.yolo_path)
        return self._yolo_model

    def _load_classifier_model(self, model_path, num_classes):
        """Load a MobileNetV3 classifier model"""
        # Create model architecture
        model = models.mobilenet_v3_small(pretrained=False)
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)

        # Load trained weights
        model.load_state_dict(torch.load(model_path, map_location=self.device))
        model = model.to(self.device)
        model.eval()

        return model

    def get_classifier_model(self, model_type):
        """Lazy load a classifier model"""
        if model_type == 'color':
            if self._color_model is None:
                print(f"Loading Color classifier from {self.color_path}")
                self._color_model = self._load_classifier_model(self.color_path, len(self.color_classes))
            return self._color_model

        elif model_type == 'shape':
            if self._shape_model is None:
                print(f"Loading Shape classifier from {self.shape_path}")
                self._shape_model = self._load_classifier_model(self.shape_path, len(self.shape_classes))
            return self._shape_model

        elif model_type == 'fill':
            if self._fill_model is None:
                print(f"Loading Fill classifier from {self.fill_path}")
                self._fill_model = self._load_classifier_model(self.fill_path, len(self.fill_classes))
            return self._fill_model

        elif model_type == 'number':
            if self._number_model is None:
                print(f"Loading Number classifier from {self.number_path}")
                self._number_model = self._load_classifier_model(self.number_path, len(self.number_classes))
            return self._number_model

        else:
            raise ValueError(f"Unknown model type: {model_type}")

    def detect_cards(self, image_path, conf_threshold=0.25):
        """Run YOLO detection on an image"""
        model = self.get_yolo_model()
        results = model.predict(image_path, conf=conf_threshold, verbose=False)

        detections = []
        if len(results) > 0 and results[0].boxes is not None:
            for box in results[0].boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                conf = float(box.conf[0])
                detections.append({
                    'bbox': (x1, y1, x2, y2),
                    'confidence': conf
                })

        return detections

    def classify_card_crop(self, image, bbox):
        """Run all 4 classifiers on a card crop"""
        # Crop the image using bbox
        x1, y1, x2, y2 = bbox
        card_img = image.crop((x1, y1, x2, y2))

        # Preprocess
        input_tensor = self.classifier_transform(card_img).unsqueeze(0).to(self.device)

        # Run all 4 classifiers
        with torch.no_grad():
            color_output = self.get_classifier_model('color')(input_tensor)
            shape_output = self.get_classifier_model('shape')(input_tensor)
            fill_output = self.get_classifier_model('fill')(input_tensor)
            number_output = self.get_classifier_model('number')(input_tensor)

        # Get predictions
        color_idx = torch.argmax(color_output, dim=1).item()
        shape_idx = torch.argmax(shape_output, dim=1).item()
        fill_idx = torch.argmax(fill_output, dim=1).item()
        number_idx = torch.argmax(number_output, dim=1).item()

        return {
            'color': self.color_classes[color_idx],
            'shape': self.shape_classes[shape_idx],
            'fill': self.fill_classes[fill_idx],
            'number': self.number_classes[number_idx]
        }

    def run_full_inference(self, image_path, conf_threshold=0.25) -> List[CardDetection]:
        """Run complete inference pipeline on one image"""
        # Step 1: Detect cards with YOLO
        detections = self.detect_cards(image_path, conf_threshold)

        if not detections:
            return []

        # Step 2: Classify each detected card
        image = Image.open(image_path).convert('RGB')
        card_detections = []

        for det in detections:
            bbox = det['bbox']
            conf = det['confidence']

            try:
                # Run classifiers
                classifications = self.classify_card_crop(image, bbox)

                # Create CardDetection object
                card = CardDetection(
                    bbox=bbox,
                    confidence=conf,
                    color=classifications['color'],
                    shape=classifications['shape'],
                    fill=classifications['fill'],
                    number=classifications['number']
                )
                card_detections.append(card)
            except Exception as e:
                print(f"Warning: Failed to classify card at {bbox}: {e}")
                continue

        return card_detections

    def clear_cache(self):
        """Clear GPU cache (useful after batch processing)"""
        if self.device.type == 'cuda':
            torch.cuda.empty_cache()
