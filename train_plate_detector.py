"""
Train a custom YOLOv8n licence-plate detector (paper section IV-A).

Dataset layout (YOLO format):
    dataset/
      images/train  images/val  images/test
      labels/train  labels/val  labels/test     # one .txt per image:
                                                # class x_center y_center width height (0-1)
data.yaml:
    path: dataset
    train: images/train
    val: images/val
    test: images/test
    names:
      0: license_plate
"""
from ultralytics import YOLO

# Start from COCO-pretrained nano weights (transfer learning)
model = YOLO("yolov8n.pt")

model.train(
    data="data.yaml",
    epochs=100,         # paper: 100 epochs
    imgsz=640,          # paper: 640x640 input
    batch=16,           # paper: batch size 16
    optimizer="SGD",    # paper: SGD
    lr0=0.01,           # initial learning rate 0.01
    lrf=0.1,            # final lr = lr0 * lrf = 0.001
    cos_lr=True,        # cosine learning-rate schedule
)

# Evaluate on the held-out test split: precision, recall, mAP@0.5
best = YOLO("runs/detect/train/weights/best.pt")
metrics = best.val(data="data.yaml", split="test")
print("mAP@0.5:", metrics.box.map50)
print("precision:", metrics.box.mp, "recall:", metrics.box.mr)
