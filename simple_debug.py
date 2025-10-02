import pathlib
import os
import cv2
import numpy as np
import torch

# 🔧 Fix for loading Linux-trained weights on Windows
temp = pathlib.PosixPath
pathlib.PosixPath = pathlib.WindowsPath

def test_video_basic():
    """Basic test to see if we can read video files"""
    print("Testing video files...")
    
    video_files = [
        "airport_vid.mp4",
        "blue_bag_video.mp4", 
        "laptop_vid.mp4",
        "nobag_video.mp4",
        "test2vid.mp4"
    ]
    
    for video_file in video_files:
        if os.path.exists(video_file):
            print(f"\nFound video: {video_file}")
            cap = cv2.VideoCapture(video_file)
            if cap.isOpened():
                fps = cap.get(cv2.CAP_PROP_FPS)
                w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                print(f"  Properties: {w}x{h} @ {fps} FPS, {total_frames} frames")
                
                # Read first frame
                ret, frame = cap.read()
                if ret:
                    print(f"  First frame shape: {frame.shape}")
                    # Save first frame for inspection
                    cv2.imwrite(f"debug_frame_{video_file.replace('.mp4', '.jpg')}", frame)
                    print(f"  Saved first frame as: debug_frame_{video_file.replace('.mp4', '.jpg')}")
                cap.release()
            else:
                print(f"  ❌ Cannot open {video_file}")
        else:
            print(f"  ❌ File not found: {video_file}")

def test_model_loading():
    """Test if we can load the YOLO model"""
    print("\nTesting model loading...")
    
    try:
        import sys
        YOLO_DIR = r"C:\Users\Pradeepa\Documents\Object Detection\yolov5"
        sys.path.append(YOLO_DIR)
        
        from models.common import DetectMultiBackend
        from utils.torch_utils import select_device
        
        DEVICE = select_device("cpu")
        print(f"Device: {DEVICE}")
        
        weights_path = "best.pt"
        if os.path.exists(weights_path):
            print(f"Loading model from: {weights_path}")
            yolo = DetectMultiBackend(weights_path, device=DEVICE)
            yolo.eval()
            print(f"Model classes: {yolo.names}")
            print("✅ Model loaded successfully")
            return yolo, DEVICE
        else:
            print(f"❌ Model weights not found: {weights_path}")
            return None, None
            
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return None, None

def test_single_frame_detection():
    """Test detection on a single frame"""
    print("\nTesting single frame detection...")
    
    yolo, device = test_model_loading()
    if yolo is None:
        return
    
    # Find a video file
    video_files = ["airport_vid.mp4", "blue_bag_video.mp4", "laptop_vid.mp4", "nobag_video.mp4", "test2vid.mp4"]
    video_path = None
    for vf in video_files:
        if os.path.exists(vf):
            video_path = vf
            break
    
    if video_path is None:
        print("❌ No video files found")
        return
    
    print(f"Testing with video: {video_path}")
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"❌ Cannot open video: {video_path}")
        return
    
    # Read first frame
    ret, frame = cap.read()
    if not ret:
        print("❌ Cannot read frame")
        cap.release()
        return
    
    print(f"Frame shape: {frame.shape}")
    
    # Test detection with different confidence thresholds
    confidence_thresholds = [0.1, 0.25, 0.5, 0.7]
    
    for conf_thresh in confidence_thresholds:
        print(f"\nTesting with confidence threshold: {conf_thresh}")
        
        try:
            # Use torch.hub for simpler inference
            import torch.hub
            model = torch.hub.load('ultralytics/yolov5', 'custom', path='best.pt', source='local')
            model.conf = conf_thresh
            
            results = model(frame)
            detections = results.xyxy[0].cpu().numpy()
            
            print(f"  Found {len(detections)} detections")
            for i, det in enumerate(detections):
                x1, y1, x2, y2, conf, cls = det
                class_name = model.names[int(cls)]
                print(f"    Detection {i+1}: {class_name} (conf: {conf:.3f})")
                
        except Exception as e:
            print(f"  ❌ Error with confidence {conf_thresh}: {e}")
    
    cap.release()

if __name__ == "__main__":
    print("=== DEBUGGING OBJECT DETECTION ===")
    test_video_basic()
    test_model_loading()
    test_single_frame_detection()
    print("\n=== DEBUG COMPLETE ===")
