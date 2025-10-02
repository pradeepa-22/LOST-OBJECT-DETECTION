import pathlib
import os
import cv2
import numpy as np
import torch
import sys

# 🔧 Fix for loading Linux-trained weights on Windows
temp = pathlib.PosixPath
pathlib.PosixPath = pathlib.WindowsPath

# Add YOLOv5 to path
YOLO_DIR = r"C:\Users\Pradeepa\Documents\Object Detection\yolov5"
sys.path.append(YOLO_DIR)

from models.common import DetectMultiBackend
from utils.torch_utils import select_device
from utils.general import non_max_suppression
from utils.augmentations import letterbox

def debug_video_detection(video_path, weights_path="best.pt"):
    """Debug function to check if YOLO detects objects in video"""
    
    # Device setup
    DEVICE = select_device("cpu")  # Use CPU for debugging
    print(f"Using device: {DEVICE}")
    
    # Load model
    print(f"Loading model from: {weights_path}")
    yolo = DetectMultiBackend(weights_path, device=DEVICE)
    yolo.eval()
    print(f"Model classes: {yolo.names}")
    
    # Open video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"❌ Cannot open video: {video_path}")
        return
    
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"Video properties: {w}x{h} @ {fps} FPS, {total_frames} frames")
    
    # Process every 10th frame for debugging
    frame_idx = 0
    detections_found = 0
    frames_with_detections = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        frame_idx += 1
        
        # Only process every 10th frame for debugging
        if frame_idx % 10 != 0:
            continue
            
        # Preprocess frame for YOLO
        img = letterbox(frame, 640, stride=32, auto=True)[0]
        img = img.transpose((2, 0, 1))[::-1]  # BGR->RGB->CHW
        img = np.ascontiguousarray(img)
        im = torch.from_numpy(img).to(DEVICE)
        im = im.float() / 255.0
        if im.ndim == 3:
            im = im.unsqueeze(0)
        
        # Run inference with very low confidence threshold
        pred = yolo(im)
        if isinstance(pred, (list, tuple)):
            pred = pred[0]
        
        # Use very low confidence threshold to see all detections
        pred = non_max_suppression(pred, conf_thres=0.1, iou_thres=0.45)[0]
        det = pred.cpu().numpy() if pred is not None and len(pred) else np.array([])
        
        if len(det) > 0:
            frames_with_detections += 1
            detections_found += len(det)
            print(f"Frame {frame_idx}: Found {len(det)} detections")
            
            for i, (*xyxy, conf, cls) in enumerate(det):
                x1, y1, x2, y2 = xyxy
                class_name = yolo.names[int(cls)]
                print(f"  Detection {i+1}: {class_name} (conf: {conf:.3f}) at ({x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f})")
    
    cap.release()
    
    print(f"\n=== DETECTION SUMMARY ===")
    print(f"Total frames processed: {frame_idx // 10}")
    print(f"Frames with detections: {frames_with_detections}")
    print(f"Total detections found: {detections_found}")
    print(f"Average detections per frame: {detections_found / max(1, frames_with_detections):.2f}")
    
    if detections_found == 0:
        print("❌ NO DETECTIONS FOUND - This is the problem!")
        print("Possible issues:")
        print("1. Model confidence threshold too high")
        print("2. Objects in video don't match training classes")
        print("3. Video quality/resolution issues")
        print("4. Model weights corrupted")
    else:
        print("✅ Detections found - similarity matching might be the issue")

if __name__ == "__main__":
    # Test with available videos
    video_files = [
        "airport_vid.mp4",
        "blue_bag_video.mp4", 
        "laptop_vid.mp4",
        "nobag_video.mp4",
        "test2vid.mp4"
    ]
    
    for video_file in video_files:
        if os.path.exists(video_file):
            print(f"\n{'='*60}")
            print(f"TESTING: {video_file}")
            print(f"{'='*60}")
            debug_video_detection(video_file)
            break
    else:
        print("No video files found to test")
