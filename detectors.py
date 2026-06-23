"""
detectors.py — Pretrained COCO object detectors
Models: SSD MobileNet | YOLOv5 | YOLOv8 | Faster R-CNN | DETR | RF-DETR
All weights are downloaded automatically on first run.
"""

import time
import torch
import torchvision
import torchvision.transforms as T
import cv2
import numpy as np
from abc import ABC, abstractmethod
from ultralytics import YOLO

COCO_CLASSES = [
    '__background__', 'person', 'bicycle', 'car', 'motorcycle', 'airplane',
    'bus', 'train', 'truck', 'boat', 'traffic light', 'fire hydrant', 'N/A',
    'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse',
    'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'N/A', 'backpack',
    'umbrella', 'N/A', 'N/A', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis',
    'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove',
    'skateboard', 'surfboard', 'tennis racket', 'bottle', 'N/A', 'wine glass',
    'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple', 'sandwich',
    'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake',
    'chair', 'couch', 'potted plant', 'bed', 'N/A', 'dining table', 'N/A',
    'N/A', 'toilet', 'N/A', 'tv', 'laptop', 'mouse', 'remote', 'keyboard',
    'cell phone', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator',
    'N/A', 'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier',
    'toothbrush'
]

np.random.seed(42)
COLORS = np.random.randint(0, 255, size=(len(COCO_CLASSES), 3), dtype=np.uint8)

# SOLID Principle
class BaseDetector(ABC):
    def __init__(self, conf_threshold: float = 0.45, device: str = None):
        self.conf_threshold = conf_threshold
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.name = "Base"

    @abstractmethod
    def load(self):
        """Download / load weights."""

    @abstractmethod
    def detect(self, frame_bgr: np.ndarray):
        """
        Returns:
            boxes list of [x1,y1,x2,y2] (ints)
            scores list of float
            labels list of str
        """

    def draw(self, frame_bgr: np.ndarray, boxes, scores, labels) -> np.ndarray:
        out = frame_bgr.copy()
        for box, score, label in zip(boxes, scores, labels):
            x1, y1, x2, y2 = box
            idx = COCO_CLASSES.index(label) if label in COCO_CLASSES else 0
            color = tuple(int(c) for c in COLORS[idx])
            cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
            text = f"{label} {score:.2f}"
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            cv2.rectangle(out, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
            cv2.putText(out, text, (x1 + 2, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        return out


#=========================SSDMobileNet==================================
class SSDMobileNetDetector(BaseDetector):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.name = "SSD MobileNet"

    def load(self):
        print(f"[{self.name}] Loading weights …")
        weights = torchvision.models.detection.SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
        self.model = torchvision.models.detection.ssdlite320_mobilenet_v3_large(weights=weights)
        self.model.eval().to(self.device)
        self.transforms = weights.transforms()
        print(f"[{self.name}] Ready on {self.device}")

    def detect(self, frame_bgr):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        from PIL import Image
        pil = Image.fromarray(rgb)
        inp = self.transforms(pil).unsqueeze(0).to(self.device)

        t0 = time.perf_counter()
        with torch.no_grad():
            preds = self.model(inp)[0]
        elapsed = (time.perf_counter() - t0) * 1000

        boxes, scores, labels = [], [], []
        for box, score, label in zip(preds["boxes"], preds["scores"], preds["labels"]):
            if score.item() >= self.conf_threshold:
                x1, y1, x2, y2 = box.int().tolist()
                boxes.append([x1, y1, x2, y2])
                scores.append(round(score.item(), 3))
                lbl = COCO_CLASSES[label.item()] if label.item() < len(COCO_CLASSES) else "unknown"
                labels.append(lbl)
        return boxes, scores, labels, elapsed


#=======================YOLOv5================================
class YOLOv5Detector(BaseDetector):
    def __init__(self, variant="yolov5s", **kw):
        super().__init__(**kw)
        self.variant = variant
        self.name = f"YOLOv5 ({variant})"

    def load(self):
        print(f"[{self.name}] Loading weights …")
        self.model = torch.hub.load(
            "ultralytics/yolov5", self.variant,
            pretrained=True, device='cpu', verbose=False
        )
        self.model.conf = self.conf_threshold
        print(f"[{self.name}] Ready on {self.device}")

    def detect(self, frame_bgr):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        t0 = time.perf_counter()
        results = self.model(rgb)
        elapsed = (time.perf_counter() - t0) * 1000

        boxes, scores, labels = [], [], []
        for *xyxy, conf, cls in results.xyxy[0].tolist():
            x1, y1, x2, y2 = [int(v) for v in xyxy]
            boxes.append([x1, y1, x2, y2])
            scores.append(round(conf, 3))
            labels.append(results.names[int(cls)])
        return boxes, scores, labels, elapsed


#==============+YOLOV8=================================
class YOLOv8Detector(BaseDetector):
    def __init__(self, variant="yolov8s.pt", **kw):
        super().__init__(**kw)
        self.variant = variant
        self.name = f"YOLOv8 ({variant.replace('.pt','')})"

    def load(self):
        print(f"[{self.name}] Loading weights …")
        self.model = YOLO(self.variant)
        print(f"[{self.name}] Ready on {self.device}")

    def detect(self, frame_bgr):
        t0 = time.perf_counter()
        results = self.model.predict(
            frame_bgr, conf=self.conf_threshold,
            device=self.device, verbose=False
        )[0]
        elapsed = (time.perf_counter() - t0) * 1000

        boxes, scores, labels = [], [], []
        for box in results.boxes:
            x1, y1, x2, y2 = box.xyxy[0].int().tolist()
            boxes.append([x1, y1, x2, y2])
            scores.append(round(float(box.conf), 3))
            labels.append(results.names[int(box.cls)])
        return boxes, scores, labels, elapsed


#=====================FASTRCNN-RESNET============================
class FasterRCNNDetector(BaseDetector):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.name = "Faster R-CNN"

    def load(self):
        print(f"[{self.name}] Loading weights …")
        weights = torchvision.models.detection.FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
        self.model = torchvision.models.detection.fasterrcnn_resnet50_fpn_v2(weights=weights)
        self.model.eval().to(self.device)
        self.transforms = weights.transforms()
        print(f"[{self.name}] Ready on {self.device}")

    def detect(self, frame_bgr):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        from PIL import Image
        pil = Image.fromarray(rgb)
        inp = self.transforms(pil).unsqueeze(0).to(self.device)

        t0 = time.perf_counter()
        with torch.no_grad():
            preds = self.model(inp)[0]
        elapsed = (time.perf_counter() - t0) * 1000

        boxes, scores, labels = [], [], []
        for box, score, label in zip(preds["boxes"], preds["scores"], preds["labels"]):
            if score.item() >= self.conf_threshold:
                x1, y1, x2, y2 = box.int().tolist()
                boxes.append([x1, y1, x2, y2])
                scores.append(round(score.item(), 3))
                lbl = COCO_CLASSES[label.item()] if label.item() < len(COCO_CLASSES) else "unknown"
                labels.append(lbl)
        return boxes, scores, labels, elapsed

#===============DETR==============================
class DETRDetector(BaseDetector):

    HF_MODEL = "facebook/detr-resnet-50"

    def __init__(self, **kw):
        super().__init__(**kw)
        self.name = "DETR (ResNet-50)"

    def load(self):
        print(f"[{self.name}] Loading weights from HuggingFace ({self.HF_MODEL}) …")
        from transformers import DetrImageProcessor, DetrForObjectDetection
        self.processor = DetrImageProcessor.from_pretrained(self.HF_MODEL)
        self.model = DetrForObjectDetection.from_pretrained(self.HF_MODEL)
        self.model.eval().to(self.device)
        # DETR uses its own id→label map (91 COCO slots incl. N/A)
        self._id2label = self.model.config.id2label
        print(f"[{self.name}] Ready on {self.device}")

    def detect(self, frame_bgr):
        from PIL import Image
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        inputs = self.processor(images=pil, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        t0 = time.perf_counter()
        with torch.no_grad():
            outputs = self.model(**inputs)
        elapsed = (time.perf_counter() - t0) * 1000

        # Post-process: map logits → COCO boxes at original image size
        target_sizes = torch.tensor([pil.size[::-1]], device=self.device)  # (H, W)
        results = self.processor.post_process_object_detection(
            outputs, threshold=self.conf_threshold, target_sizes=target_sizes
        )[0]

        boxes, scores, labels = [], [], []
        for score, label, box in zip(results["scores"], results["labels"], results["boxes"]):
            x1, y1, x2, y2 = [int(v) for v in box.tolist()]
            boxes.append([x1, y1, x2, y2])
            scores.append(round(score.item(), 3))
            labels.append(self._id2label.get(label.item(), "unknown"))
        return boxes, scores, labels, elapsed


#=============================RF-DETR===========================
class RFDETRDetector(BaseDetector):
    def __init__(self,  **kw):
        super().__init__(**kw)

    def load(self):
        print(f"[{self.name}] Loading weights …")
        from rfdetr import RFDETRMedium
        self.model = RFDETRMedium()
        print(f"[{self.name}] Ready on {self.device}")

    def detect(self, frame_bgr):
        from PIL import Image
        from rfdetr.assets.coco_classes import COCO_CLASSES
        self._COCO80 = COCO_CLASSES

        rgb  = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        pil  = Image.fromarray(rgb)

        t0 = time.perf_counter()
        # RF-DETR returns a supervision Detections object
        dets = self.model.predict(pil, threshold=self.conf_threshold)
        elapsed = (time.perf_counter() - t0) * 1000

        boxes, scores, labels = [], [], []
        if dets is not None and len(dets) > 0:
            for i in range(len(dets)):
                x1, y1, x2, y2 = [int(v) for v in dets.xyxy[i]]
                conf  = float(dets.confidence[i]) if dets.confidence is not None else 1.0
                cls_id = int(dets.class_id[i]) if dets.class_id is not None else 0
                # class_id is 0-based index into COCO80
                lbl = self._COCO80[cls_id] if 0 <= cls_id < len(self._COCO80) else "unknown"
                boxes.append([x1, y1, x2, y2])
                scores.append(round(conf, 3))
                labels.append(lbl)
        return boxes, scores, labels, elapsed

#=================================================================================================

def call_all_detectors(conf: float = 0.45) -> list:
    """All 6 models: 4 classical + 2 transformer-based."""
    return [
        SSDMobileNetDetector(conf_threshold=conf),
        YOLOv5Detector(variant="yolov5s", conf_threshold=conf),
        YOLOv8Detector(variant="yolov8s.pt", conf_threshold=conf),
        FasterRCNNDetector(conf_threshold=conf),
        DETRDetector(conf_threshold=conf),
        RFDETRDetector(conf_threshold=conf),
    ]


def call_yolo_and_tranformer(conf : float = 0.45) -> list:
    return [
        RFDETRDetector(variant='small',conf_threshold=conf),
        YOLOv8Detector(variant="yolov8s.pt", conf_threshold=conf),
    ]

def build_transformer_detectors(conf: float = 0.45) -> list:
    """Only the two transformer models — for focused comparison."""
    return [
        DETRDetector(conf_threshold=conf),
        RFDETRDetector(variant="small", conf_threshold=conf),
    ]



def build_classical_detectors(conf: float = 0.45) -> list:
    """Only the four classical models."""
    return [
        SSDMobileNetDetector(conf_threshold=conf),
        YOLOv5Detector(variant="yolov5s", conf_threshold=conf),
        YOLOv8Detector(variant="yolov8s.pt", conf_threshold=conf),
        FasterRCNNDetector(conf_threshold=conf),
    ]
