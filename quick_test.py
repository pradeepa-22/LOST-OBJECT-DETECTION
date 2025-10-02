import pathlib
import os
import cv2
import torch

# 🔧 Fix for loading Linux-trained weights on Windows
temp = pathlib.PosixPath
pathlib.PosixPath = pathlib.WindowsPath

print("=== QUICK YOLO TEST ===")

# Check if model file exists
weights_path = "best.pt"
if os.path.exists(weights_path):
    print(f"✅ Model weights found: {weights_path}")
else:
    print(f"❌ Model weights NOT found: {weights_path}")
    exit(1)

# Check video files
video_files = ["airport_vid.mp4", "blue_bag_video.mp4", "laptop_vid.mp4", "nobag_video.mp4", "test2vid.mp4"]
available_videos = [vf for vf in video_files if os.path.exists(vf)]
print(f"✅ Available videos: {available_videos}")

if not available_videos:
    print("❌ No video files found")
    exit(1)

# Test with first available video
video_path = available_videos[0]
print(f"Testing with: {video_path}")

# Load model
try:
    print("Loading YOLO model...")
    yolo = torch.hub.load('ultralytics/yolov5', 'custom', path=weights_path, source='local')
    yolo.conf = 0.1  # Low confidence threshold
    print(f"✅ Model loaded. Classes: {yolo.names}")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    exit(1)

# Test video
try:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"❌ Cannot open video: {video_path}")
        exit(1)
    
    print("✅ Video opened successfully")
    
    # Read first frame
    ret, frame = cap.read()
    if not ret:
        print("❌ Cannot read first frame")
        exit(1)
    
    print(f"✅ First frame shape: {frame.shape}")
    
    # Run detection
    print("Running YOLO detection...")
    results = yolo(frame, size=640)
    det = results.xyxy[0].detach().cpu().numpy()
    
    print(f"Found {len(det)} detections")
    
    if len(det) > 0:
        for i, (*xyxy, conf, cls) in enumerate(det):
            x1, y1, x2, y2 = xyxy
            class_name = yolo.names[int(cls)]
            print(f"  Detection {i+1}: {class_name} (conf: {conf:.3f})")
    else:
        print("❌ NO DETECTIONS FOUND")
        print("This means YOLO is not detecting any objects in the video")
        print("Possible causes:")
        print("1. Objects in video don't match training classes (Bag, Handle, Straps)")
        print("2. Objects too small or unclear")
        print("3. Model needs retraining")
    
    cap.release()
    
except Exception as e:
    print(f"❌ Error during detection: {e}")

print("=== TEST COMPLETE ===")

