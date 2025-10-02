import pathlib
import os
import cv2
import torch
import sys

# 🔧 Fix for loading Linux-trained weights on Windows
temp = pathlib.PosixPath
pathlib.PosixPath = pathlib.WindowsPath

print("=== FIXED YOLO TEST ===")

# Add YOLOv5 to path
YOLO_DIR = r"C:\Users\Pradeepa\Documents\Object Detection\yolov5"
sys.path.append(YOLO_DIR)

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

# Load model using local YOLOv5
try:
    print("Loading YOLO model...")
    from models.common import DetectMultiBackend
    from utils.torch_utils import select_device
    from utils.general import non_max_suppression
    from utils.augmentations import letterbox
    
    DEVICE = select_device("cpu")
    yolo = DetectMultiBackend(weights_path, device=DEVICE)
    yolo.eval()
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
    
    # Preprocess frame for YOLO
    img = letterbox(frame, 640, stride=32, auto=True)[0]
    img = img.transpose((2, 0, 1))[::-1]  # BGR->RGB->CHW
    img = np.ascontiguousarray(img)
    im = torch.from_numpy(img).to(DEVICE)
    im = im.float() / 255.0
    if im.ndim == 3:
        im = im.unsqueeze(0)
    
    # Run detection
    print("Running YOLO detection...")
    pred = yolo(im)
    if isinstance(pred, (list, tuple)):
        pred = pred[0]
    
    # Use very low confidence threshold
    pred = non_max_suppression(pred, conf_thres=0.1, iou_thres=0.45)[0]
    det = pred.cpu().numpy() if pred is not None and len(pred) else np.array([])
    
    print(f"Found {len(det)} detections")
    
    if len(det) > 0:
        for i, (*xyxy, conf, cls) in enumerate(det):
            x1, y1, x2, y2 = xyxy
            class_name = yolo.names[int(cls)]
            print(f"  Detection {i+1}: {class_name} (conf: {conf:.3f}) at ({x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f})")
    else:
        print("❌ NO DETECTIONS FOUND")
        print("This means YOLO is not detecting any objects in the video")
        print("Possible causes:")
        print("1. Objects in video don't match training classes (Bag, Handle, Straps)")
        print("2. Objects too small or unclear")
        print("3. Model needs retraining")
        print("4. Objects are not bags/handles/straps")
    
    cap.release()
    
except Exception as e:
    print(f"❌ Error during detection: {e}")
    import traceback
    traceback.print_exc()

print("=== TEST COMPLETE ===")
