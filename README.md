# Object Detectors Comparison

Compare **6 pretrained COCO detectors** side-by-side — 4 classical CNN-based and 2 transformer-based.

The models are [SSD MobileNet v3 , YOLOv5s , YOLOv8s , Faster R-CNN , DETR , RFDETR]

This framework implements a multi-model inference pipeline for synchronized object detection benchmarking across heterogeneous architectures:

- Single input stream (image/video/webcam)
- Parallel inference across 6 detectors
- Synchronized visualization (frame-aligned outputs)
- Optional metric logging (latency, FPS, detection count)

All weights are pretrained on COCO and downloaded automatically on first run.

---

## Install

```bash
pip install torch torchvision ultralytics transformers timm rfdetr supervision \
            opencv-python matplotlib tabulate pillow
```
Take into consideration **RFDETR** at least should have python 3.10
---

## Quick Start

### Single image test
```bash
python test_single_image.py                           # all 6 models, downloads sample
python test_single_image.py --image my_photo.jpg      # your own image
python test_single_image.py --models transformers      # only DETR + RF-DETR
python test_single_image.py --models classical         # only 4 CNN models
```
Saves `comparison_image.jpg` 

### Live video comparison
```bash
python compare_models.py --source my_video.mp4        # all models
python compare_models.py --source 0                   # webcam
python compare_models.py --models transformers --source my_video.mp4
python compare_models.py --models classical   --source my_video.mp4
```


## All CLI Options

```
--source       Video path or webcam index            (default: 0)
--conf         Confidence threshold                   (default: 0.45)
--models       all | classical | transformers         (default: all)
--max_frames   Stop after N frames (0 = all)          (default: 0)
--resize       Resize shorter edge to N pixels        (default: 640)
--no_display   Disable live window
--save_video   Write per-model MP4 to ./output/
```

---

## Model Deep-Dive

### Architecture Comparison

```
Classical (YOLO/SSD/FasterRCNN)          Transformer (DETR / RF-DETR)
─────────────────────────────────        ──────────────────────────────────
CNN Backbone (ResNet / MobileNet)        CNN or ViT Backbone
       ↓                                        ↓
Feature Pyramid Network (FPN)            Positional Encoding
       ↓                                        ↓
Anchor boxes + sliding window            Transformer Encoder (global attention)
       ↓                                        ↓
Classification + Regression heads        Transformer Decoder (learned queries)
       ↓                                        ↓
Non-Maximum Suppression (NMS)            Direct set prediction — NO NMS needed
```

**Key differences:**
- **DETR** uses global self-attention — every region sees the whole image. Slower but box predictions don't overlap by design
- **RF-DETR** replaces the CNN backbone with a DINOv2 ViT, giving it rich pretrained visual features. Best accuracy of the 6
- **SSD/YOLO** use local convolutions + anchors — fast but need NMS post-processing
- **Faster R-CNN** uses a Region Proposal Network (RPN) — high accuracy but two-stage = slower

Also Till now DETR , RFDETR are not good options in the production due to computational power required. The optimal are YOLO and SSD in some cases.
But it's up to you you have all the models here test by yourself.


---

## Results

<p align="center">
  <img src="Result.jpeg" width="100%" />
</p>

---

<p align="center">
  <img src="output/output.gif" width="100%" />
</p>
