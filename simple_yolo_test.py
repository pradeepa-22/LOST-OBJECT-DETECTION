import pathlib
import os
import cv2
import torch
import sys

# 🔧 Fix for loading Linux-trained weights on Windows
temp = pathlib.PosixPath
pathlib.PosixPath = pathlib.WindowsPath

# Add YOLOv5 to path
YOLO_DIR = r"C:\Users\Pradeepa\Documents\Object Detection\yolov5"
sys.path.append(YOLO_DIR)

print("Starting YOLO test...", flush=True)

try:
    from models.common import DetectMultiBackend
    from utils.torch_utils import select_device
    from utils.general import non_max_suppression
    from utils.augmentations import letterbox
    print("Imports successful", flush=True)
except Exception as e:
    print(f"Import error: {e}", flush=True)
    exit(1)

# Load model
weights_path = "best.pt"
if not os.path.exists(weights_path):
    print(f"Model not found: {weights_path}", flush=True)
    exit(1)

print("Loading model...", flush=True)
try:
    DEVICE = select_device("cpu")
    yolo = DetectMultiBackend(weights_path, device=DEVICE)
    yolo.eval()
    print(f"Model loaded. Classes: {yolo.names}", flush=True)
except Exception as e:
    print(f"Model loading error: {e}", flush=True)
    exit(1)

# Test with video
video_path = "airport_vid.mp4"
if not os.path.exists(video_path):
    print(f"Video not found: {video_path}", flush=True)
    exit(1)

print(f"Testing with video: {video_path}", flush=True)
cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    print("Cannot open video", flush=True)
    exit(1)

ret, frame = cap.read()
if not ret:
    print("Cannot read frame", flush=True)
    exit(1)

print(f"Frame shape: {frame.shape}", flush=True)

# Preprocess and detect
img = letterbox(frame, 640, stride=32, auto=True)[0]
img = img.transpose((2, 0, 1))[::-1]
img = np.ascontiguousarray(img)
im = torch.from_numpy(img).to(DEVICE)
im = im.float() / 255.0
if im.ndim == 3:
    im = im.unsqueeze(0)

print("Running detection...", flush=True)
pred = yolo(im)
if isinstance(pred, (list, tuple)):
    pred = pred[0]

pred = non_max_suppression(pred, conf_thres=0.1, iou_thres=0.45)[0]
det = pred.cpu().numpy() if pred is not None and len(pred) else np.array([])

print(f"Detections found: {len(det)}", flush=True)

if len(det) > 0:
    for i, (*xyxy, conf, cls) in enumerate(det):
        x1, y1, x2, y2 = xyxy
        class_name = yolo.names[int(cls)]
        print(f"Detection {i+1}: {class_name} (conf: {conf:.3f})", flush=True)
else:
    print("NO DETECTIONS FOUND", flush=True)

cap.release()
print("Test complete", flush=True)
