import torch
import torchvision
import cv2
import time
import matplotlib.pyplot as plt
import os
from torchvision.models.detection import (
    fasterrcnn_resnet50_fpn,
    FasterRCNN_ResNet50_FPN_Weights
)

# ---------------- BASE DIRECTORY ----------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

VIDEO_PATH = os.path.join(
    BASE_DIR,
    "dataset",
    "raw_videos",
    "normal",
    "person01_walking_d1.avi"   # change if needed
)

print("VIDEO PATH:", VIDEO_PATH)
print("Exists?", os.path.exists(VIDEO_PATH))

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    print("Video not found. Switching to webcam...")
    cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Could not open video/webcam")
    exit()

# ---------------- LOAD MODEL ----------------
weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT
model = fasterrcnn_resnet50_fpn(weights=weights)
model.eval()

fps_values = []
frames = 0

while frames < 30:  # small number because R-CNN is slow
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (640, 480))
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img_tensor = torchvision.transforms.functional.to_tensor(img)

    start = time.time()
    with torch.no_grad():
        model([img_tensor])
    end = time.time()

    fps = 1 / (end - start)
    fps_values.append(fps)

    print(f"Frame {frames} FPS: {fps:.2f}")
    frames += 1

cap.release()

if len(fps_values) > 0:
    plt.plot(fps_values)
    plt.xlabel("Frame Number")
    plt.ylabel("FPS")
    plt.title("R-CNN Detection Speed (FPS)")
    plt.show()
else:
    print("No frames processed.")