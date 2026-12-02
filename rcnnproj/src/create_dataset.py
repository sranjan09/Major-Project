import os
import cv2
import torch
import torchvision
from torchvision.transforms import functional as F

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(BASE_DIR,"dataset","raw_videos")
OUT_DIR = os.path.join(BASE_DIR,"dataset","processed")
os.makedirs(OUT_DIR,exist_ok=True)

from torchvision.models.detection import (
    fasterrcnn_resnet50_fpn,
    FasterRCNN_ResNet50_FPN_Weights
)

weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT
model = fasterrcnn_resnet50_fpn(weights=weights)

model.eval()

for label in ["normal","abnormal"]:
    in_dir = os.path.join(RAW_DIR,label)
    out_label = os.path.join(OUT_DIR,label)
    os.makedirs(out_label,exist_ok=True)

    for video in os.listdir(in_dir):
        if not video.endswith((".avi",".mp4")):
            continue

        cap = cv2.VideoCapture(os.path.join(in_dir,video))
        save_dir = os.path.join(out_label,video.split(".")[0])
        os.makedirs(save_dir,exist_ok=True)

        frame_id = 0
        
        frame_id = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.resize(frame, (640, 480))

            if frame_id % 5 != 0:
                frame_id += 1
                continue

            if frame_id % 20 == 0:
                print("Processing frame:", frame_id)

            img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img_tensor = F.to_tensor(img)

            with torch.no_grad():
                outputs = model([img_tensor])[0]

            for box, label_id, score in zip(
                outputs["boxes"],
                outputs["labels"],
                outputs["scores"],
            ):
                if score > 0.3 and label_id == 1:
                    x1 = int(box[0].item())
                    y1 = int(box[1].item())
                    x2 = int(box[2].item())
                    y2 = int(box[3].item())

                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
                    crop = frame[y1:y2, x1:x2]
                    if crop.size > 0:
                        cv2.imwrite(
                            os.path.join(save_dir, f"{frame_id}.jpg"),
                            crop
                        )

            frame_id += 1


        cap.release()

print(" R-CNN dataset created")
