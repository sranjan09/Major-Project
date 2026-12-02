import torch
import torchvision
import cv2
import matplotlib.pyplot as plt
import os
from torchvision.models.detection import (
    fasterrcnn_resnet50_fpn,
    FasterRCNN_ResNet50_FPN_Weights
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

VIDEO_PATH = os.path.join(
    BASE_DIR,
    "dataset",
    "raw_videos",
    "normal",
    "person01_walking_d1.avi"
)

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    print("Video not found. Switching to webcam...")
    cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Could not open video/webcam")
    exit()

weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT
model = fasterrcnn_resnet50_fpn(weights=weights)
model.eval()

detections = []
frames = 0

while frames < 30:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (640, 480))
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img_tensor = torchvision.transforms.functional.to_tensor(img)

    with torch.no_grad():
        outputs = model([img_tensor])[0]

    count = 0
    for label_id, score in zip(outputs["labels"], outputs["scores"]):
        if label_id == 1 and score > 0.3:
            count += 1

    detections.append(count)
    print(f"Frame {frames}: Persons = {count}")

    frames += 1

cap.release()

if len(detections) > 0:
    plt.plot(detections)
    plt.xlabel("Frame Number")
    plt.ylabel("Persons Detected")
    plt.title("R-CNN Detections per Frame")
    plt.show()
else:
    print("No frames processed.")