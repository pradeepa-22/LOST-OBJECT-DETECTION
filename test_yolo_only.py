import pathlib
import os
import cv2
import torch

# 🔧 Fix for loading Linux-trained weights on Windows
temp = pathlib.PosixPath
pathlib.PosixPath = pathlib.WindowsPath

def test_yolo_detection_only():
    """Test YOLO detection without similarity matching"""
    
    # Device setup
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {DEVICE}")
    
    # Load model
    weights_path = "best.pt"
    if not os.path.exists(weights_path):
        print(f"❌ Model weights not found: {weights_path}")
        return
    
    print(f"Loading model from: {weights_path}")
    yolo = torch.hub.load('ultralytics/yolov5', 'custom', path=weights_path, source='local')
    yolo.to(DEVICE).eval()
    
    # 🔧 VERY LOW CONFIDENCE THRESHOLD
    yolo.conf = 0.05  # Extremely low to catch all possible detections
    yolo.iou = 0.45
    
    print(f"Model classes: {yolo.names}")
    print(f"Confidence threshold: {yolo.conf}")
    
    # Test with available videos
    video_files = [
        "airport_vid.mp4",
        "blue_bag_video.mp4", 
        "laptop_vid.mp4",
        "nobag_video.mp4",
        "test2vid.mp4"
    ]
    
    for video_file in video_files:
        if not os.path.exists(video_file):
            continue
            
        print(f"\n{'='*60}")
        print(f"TESTING: {video_file}")
        print(f"{'='*60}")
        
        cap = cv2.VideoCapture(video_file)
        if not cap.isOpened():
            print(f"❌ Cannot open video: {video_file}")
            continue
        
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"Video properties: {w}x{h} @ {fps} FPS, {total_frames} frames")
        
        # Process every 30th frame
        frame_idx = 0
        detections_found = 0
        frames_with_detections = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            frame_idx += 1
            
            # Only process every 30th frame
            if frame_idx % 30 != 0:
                continue
            
            # Run YOLO detection
            results = yolo(frame, size=640)
            det = results.xyxy[0].detach().cpu().numpy()
            
            if len(det) > 0:
                frames_with_detections += 1
                detections_found += len(det)
                print(f"Frame {frame_idx}: Found {len(det)} detections")
                
                for i, (*xyxy, conf, cls) in enumerate(det):
                    x1, y1, x2, y2 = xyxy
                    class_name = yolo.names[int(cls)]
                    print(f"  Detection {i+1}: {class_name} (conf: {conf:.3f}) at ({x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f})")
                    
                    # Draw detection on frame
                    cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                    cv2.putText(frame, f"{class_name} {conf:.2f}", (int(x1), int(y1)-10),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            # Save frame with detections for first few frames
            if frame_idx <= 90 and len(det) > 0:  # First 3 processed frames
                output_path = f"debug_frame_{frame_idx}_{video_file.replace('.mp4', '.jpg')}"
                cv2.imwrite(output_path, frame)
                print(f"  Saved frame with detections: {output_path}")
        
        cap.release()
        
        print(f"\nSUMMARY for {video_file}:")
        print(f"  Total frames processed: {frame_idx // 30}")
        print(f"  Frames with detections: {frames_with_detections}")
        print(f"  Total detections found: {detections_found}")
        
        if detections_found == 0:
            print("  ❌ NO DETECTIONS FOUND!")
            print("  Possible issues:")
            print("    1. Objects in video don't match training classes (Bag, Handle, Straps)")
            print("    2. Video quality/resolution too low")
            print("    3. Model weights corrupted")
            print("    4. Objects too small or partially occluded")
        else:
            print("  ✅ YOLO detections found - similarity matching might be the issue")
            break  # Found detections, no need to test other videos

if __name__ == "__main__":
    print("🔍 TESTING YOLO DETECTION ONLY (NO SIMILARITY MATCHING)")
    test_yolo_detection_only()
    print("\n🔍 TEST COMPLETE")

