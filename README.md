# Intelligent ANPR: Real-Time Number Plate Recognition with EV Classification

Real-time Automatic Number Plate Recognition (ANPR) using **YOLOv8** for plate detection, **EasyOCR** for text recognition and **OpenCV** for preprocessing and Indian EV (green plate) classification. Entry and exit times are logged to CSV.

Published as an IEEE conference paper (see `paper/`).

## Pipeline

```
Camera / image / video
   → YOLOv8n plate detection (custom-trained)
   → Crop plate
   → Preprocess: resize 300×100 → bilateral filter → sharpen → adaptive threshold
   → Dual-pass EasyOCR (raw crop + preprocessed crop) → keep highest-confidence read
   → EV classification (HSV green-pixel ratio on centre crop)
   → Entry/exit log (plate_log.csv) + annotated frame
```

## Results (from the paper)

| Metric | Value |
|---|---|
| Plate detection mAP@0.5 | 0.912 (0.843 at night) |
| Precision / recall | 0.934 / 0.887 |
| OCR character accuracy | 74.1% single-pass → **87.3% dual-pass** |
| EV classification accuracy | 93.0% (4% false positives) |
| Latency | 87 ms/frame on RTX 3050 (~11.5 FPS) |

## Setup

```bash
git clone https://github.com/minal440/anpr-yolov8-easyocr.git
cd anpr-yolov8-easyocr
python -m venv venv
# Windows: venv\Scripts\activate    Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
```

Put your trained plate detector at `weights/best.pt` (see Training).

## Run

```bash
# Live webcam with a window (press ESC to quit)
python anpr.py --source webcam --weights weights/best.pt --display

# Single image
python anpr.py --source samples/car.jpg --weights weights/best.pt

# Video file
python anpr.py --source samples/parking.mp4 --weights weights/best.pt --display
```

Options: `--conf 0.5` detection threshold, `--gpu` run EasyOCR on GPU, `--camera 1` choose another webcam.

## Training

1. Download a licence-plate dataset in **YOLOv8 format** (e.g. from Roboflow Universe).
2. Edit `data.yaml` to point at it.
3. Train (a free Google Colab GPU works):

```bash
python train_plate_detector.py
```

Settings: YOLOv8n pretrained on COCO, 100 epochs, 640×640, batch 16, SGD, cosine LR 0.01 → 0.001.

## Project structure

```
anpr.py                  # full pipeline: detect → preprocess → OCR → EV → log
train_plate_detector.py  # fine-tune YOLOv8n on a plate dataset
data.yaml                # dataset config
weights/best.pt          # trained detector (not included if large)
```

## Limitations and future work

- No multi-object tracker yet: a 10-second cooldown prevents duplicate logs. ByteTrack/DeepSORT would track each vehicle across frames and allow voting over multiple OCR reads.
- OCR struggles with plates skewed more than ~20°, very low contrast or occlusion; perspective correction and an OCR model fine-tuned on Indian plate fonts would help.
- Faded EV plates shift towards yellow hue and cause most EV misses.
- Next steps: FastAPI + database backend, ONNX/TensorRT export for edge devices (Jetson / Raspberry Pi), low-light enhancement.

## Tech stack

Python · Ultralytics YOLOv8 · EasyOCR · OpenCV · NumPy
