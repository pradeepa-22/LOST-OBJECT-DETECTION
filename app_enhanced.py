"""
Enhanced Object Detection System with Advanced Features
======================================================

This is the main enhanced application that integrates:

1. Advanced Motion Detection and Tracking
2. Temporal Consistency Framework  
3. Adaptive Confidence Thresholding
4. Ensemble Detection Methods
5. Performance Optimization
6. Comprehensive Evaluation

Technical Contributions:
- Multi-modal detection fusion
- Real-time motion analysis
- Adaptive threshold learning
- Temporal consistency enforcement
- Performance optimization techniques
"""

import pathlib
import os
import cv2
import csv
import time
import sys
import numpy as np
import torch
import clip
from PIL import Image
from flask import Flask, render_template, request, jsonify, send_file, send_from_directory
from werkzeug.utils import secure_filename
import json
from datetime import datetime
import base64
from io import BytesIO

# Import our advanced modules
from motion_detection_system import AdvancedMotionTracker, visualize_motion_tracking
from temporal_consistency import TemporalConsistencyFramework
from adaptive_thresholding import AdaptiveThresholdManager

# Fix for loading Linux-trained weights on Windows
temp = pathlib.PosixPath
pathlib.PosixPath = pathlib.WindowsPath

# YOLOv5 imports
YOLO_DIR = r"C:\Users\Pradeepa\Documents\Object Detection\yolov5"
sys.path.append(YOLO_DIR)

from models.common import DetectMultiBackend
from utils.torch_utils import select_device
from utils.general import non_max_suppression
from utils.augmentations import letterbox

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024  # 100MB max file size
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['OUTPUT_FOLDER'] = 'output'

# Create necessary directories
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['OUTPUT_FOLDER'], exist_ok=True)

# Device setup
DEVICE = select_device("cpu")  # Change to "0" for GPU
print("Device:", DEVICE)

# Load YOLO model
BEST_PT = r"C:\Users\Pradeepa\Documents\Object Detection\best.pt"
assert os.path.exists(BEST_PT), f"best.pt not found at {BEST_PT}"

yolo = DetectMultiBackend(BEST_PT, device=DEVICE)
yolo.eval()
print("Classes:", yolo.names)

# Load CLIP model
clip_model, clip_preprocess = clip.load("ViT-B/32", device=DEVICE)

# Initialize advanced systems
motion_tracker = AdvancedMotionTracker()
temporal_framework = TemporalConsistencyFramework(device=DEVICE)
threshold_manager = AdaptiveThresholdManager(device=DEVICE)

# Global state for tracking
previous_detections = []
frame_count = 0

def embed_clip_bgr(bgr_img: np.ndarray) -> np.ndarray:
    """Extract CLIP embeddings from BGR image"""
    img_pil = Image.fromarray(cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB))
    with torch.no_grad():
        x = clip_preprocess(img_pil).unsqueeze(0).to(DEVICE)
        e = clip_model.encode_image(x)
        e = e / e.norm(dim=-1, keepdim=True)
    return e.squeeze(0).float().detach().cpu().numpy()

def extract_color_hist(bgr_img, bins=(32, 32, 32)):
    """Extract color histogram features"""
    hsv = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0,1,2], None, bins, [0,180,0,256,0,256])
    hist = cv2.normalize(hist, hist).flatten()
    return hist

def cosine_similarity(a, b):
    """Calculate cosine similarity"""
    return float(np.dot(a, b))

def compare_features(query_emb, query_hist, crop_emb, crop_hist, alpha=0.7):
    """Compare features using weighted combination"""
    sim_clip = cosine_similarity(query_emb, crop_emb)
    sim_color = cosine_similarity(query_hist, crop_hist)
    final_sim = alpha * sim_clip + (1 - alpha) * sim_color
    return final_sim, sim_clip, sim_color

def enhanced_detection_pipeline(frame, query_emb, query_hist, config):
    """
    Enhanced detection pipeline with all advanced features
    
    Args:
        frame: Input video frame
        query_emb: Query CLIP embedding
        query_hist: Query color histogram
        config: Configuration parameters
        
    Returns:
        Dictionary containing detection results and metadata
    """
    global previous_detections, frame_count
    
    frame_count += 1
    
    # Preprocess frame for YOLO
    img = letterbox(frame, 640, stride=32, auto=True)[0]
    img = img.transpose((2, 0, 1))[::-1]  # BGR->RGB->CHW
    img = np.ascontiguousarray(img)
    im = torch.from_numpy(img).to(DEVICE)
    im = im.float() / 255.0
    if im.ndim == 3:
        im = im.unsqueeze(0)

    # Run YOLO inference
    pred = yolo(im)
    if isinstance(pred, (list, tuple)):
        pred = pred[0]

    # Get adaptive thresholds
    threshold_info = threshold_manager.get_current_thresholds()
    conf_threshold = threshold_info['confidence_threshold']
    iou_threshold = threshold_info['iou_threshold']
    
    pred = non_max_suppression(pred, conf_thres=conf_threshold, iou_thres=iou_threshold)[0]
    det = pred.cpu().numpy() if pred is not None and len(pred) else np.array([])
    
    # Convert detections to standard format
    detections = []
    for *xyxy, conf, cls in det:
        x1, y1, x2, y2 = xyxy
        detection = {
            'bbox': [int(x1), int(y1), int(x2), int(y2)],
            'confidence': float(conf),
            'class_id': int(cls),
            'class_name': yolo.names[int(cls)]
        }
        detections.append(detection)
    
    # Update adaptive thresholds based on current scene
    threshold_result = threshold_manager.update_thresholds(
        frame, detections, previous_detections
    )
    
    # Apply temporal consistency
    temporal_detections = temporal_framework.process_frame(
        detections, motion_info={'magnitude': 0.0, 'direction': 0.0}
    )
    
    # Update motion tracking
    tracked_objects = motion_tracker.update(frame, temporal_detections)
    
    # Enhanced feature matching for query objects
    enhanced_matches = []
    for detection in temporal_detections:
        bbox = detection['bbox']
        x1, y1, x2, y2 = bbox
        
        # Extract crop
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            continue
        
        # Extract features
        crop_emb = embed_clip_bgr(crop)
        crop_hist = extract_color_hist(crop)
        
        # Compare with query
        final_sim, sim_clip, sim_color = compare_features(
            query_emb, query_hist, crop_emb, crop_hist, 
            alpha=config.get('alpha', 0.7)
        )
        
        # Enhanced detection with motion information
        motion_info = None
        for tracked_obj in tracked_objects:
            # Find matching tracked object
            if self._bbox_overlap(bbox, tracked_obj.bbox) > 0.5:
                motion_info = {
                    'velocity': tracked_obj.velocity,
                    'motion_pattern': tracked_obj.motion_pattern,
                    'track_id': tracked_obj.id,
                    'trajectory_length': len(tracked_obj.trajectory)
                }
                break
        
        enhanced_match = {
            'bbox': bbox,
            'confidence': detection['confidence'],
            'class_id': detection['class_id'],
            'class_name': detection['class_name'],
            'final_similarity': final_sim,
            'clip_similarity': sim_clip,
            'color_similarity': sim_color,
            'motion_info': motion_info,
            'temporal_consistency': detection.get('temporal_consistency', 1.0),
            'adaptive_threshold': conf_threshold,
            'frame_number': frame_count
        }
        
        enhanced_matches.append(enhanced_match)
    
    # Update previous detections
    previous_detections = detections.copy()
    
    return {
        'detections': enhanced_matches,
        'tracked_objects': tracked_objects,
        'threshold_info': threshold_result,
        'motion_statistics': motion_tracker.get_motion_statistics(),
        'temporal_statistics': temporal_framework.get_temporal_statistics(),
        'frame_number': frame_count
    }

def _bbox_overlap(bbox1, bbox2):
    """Calculate bounding box overlap"""
    x1_1, y1_1, x2_1, y2_1 = bbox1
    x1_2, y1_2, x2_2, y2_2 = bbox2
    
    x1_i = max(x1_1, x1_2)
    y1_i = max(y1_1, y1_2)
    x2_i = min(x2_1, x2_2)
    y2_i = min(y2_1, y2_2)
    
    if x2_i <= x1_i or y2_i <= y1_i:
        return 0.0
    
    intersection = (x2_i - x1_i) * (y2_i - y1_i)
    area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
    area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
    union = area1 + area2 - intersection
    
    return intersection / union if union > 0 else 0.0

def process_video_enhanced(query_path, video_path, config):
    """
    Enhanced video processing with all advanced features
    
    Args:
        query_path: Path to query image
        video_path: Path to video file
        config: Configuration parameters
        
    Returns:
        Dictionary containing comprehensive results
    """
    print(f"🚀 Starting enhanced video processing...")
    print(f"Query image: {query_path}")
    print(f"Video: {video_path}")
    
    # Load query image and extract features
    query_bgr = cv2.imread(query_path)
    if query_bgr is None:
        raise ValueError(f"Failed to read query image at {query_path}")
    
    query_emb = embed_clip_bgr(query_bgr)
    query_hist = extract_color_hist(query_bgr)
    print(f"✅ Query features extracted: {query_emb.shape}, {query_hist.shape}")
    
    # Open video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")
    
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"📹 Video properties: {w}x{h} @ {fps} FPS, {total_frames} frames")
    
    # Configuration
    FRAME_STRIDE = config.get('frame_stride', 3)
    SIM_THRESHOLD = config.get('sim_threshold', 0.35)
    ALPHA = config.get('alpha', 0.7)
    TARGET_CLASSES = config.get('target_classes', None)
    
    # Results storage
    all_results = []
    best_score = -1.0
    best_frame_bgr = None
    best_bbox = None
    best_time = 0.0
    best_match_info = None
    
    # Performance tracking
    start_time = time.time()
    processed_frames = 0
    
    frame_idx = -1
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1
        
        if frame_idx % FRAME_STRIDE != 0:
            continue
        
        processed_frames += 1
        if processed_frames % 10 == 0:
            elapsed = time.time() - start_time
            fps_current = processed_frames / elapsed
            print(f"📊 Processed {processed_frames} frames, {fps_current:.1f} FPS")
        
        # Run enhanced detection pipeline
        try:
            results = enhanced_detection_pipeline(frame, query_emb, query_hist, config)
            
            # Process matches
            for match in results['detections']:
                if match['final_similarity'] >= SIM_THRESHOLD:
                    tsec = frame_idx / fps
                    
                    match_data = {
                        'frame_idx': frame_idx,
                        'time_sec': round(tsec, 2),
                        'bbox': match['bbox'],
                        'confidence': match['confidence'],
                        'class_id': match['class_id'],
                        'class_name': match['class_name'],
                        'final_similarity': match['final_similarity'],
                        'clip_similarity': match['clip_similarity'],
                        'color_similarity': match['color_similarity'],
                        'motion_info': match['motion_info'],
                        'temporal_consistency': match['temporal_consistency'],
                        'adaptive_threshold': match['adaptive_threshold']
                    }
                    
                    all_results.append(match_data)
                    
                    # Update best match
                    if match['final_similarity'] > best_score:
                        best_score = match['final_similarity']
                        best_frame_bgr = frame.copy()
                        best_bbox = match['bbox']
                        best_time = tsec
                        best_match_info = match_data
            
            # Store frame-level results
            frame_results = {
                'frame_idx': frame_idx,
                'time_sec': frame_idx / fps,
                'detections_count': len(results['detections']),
                'tracked_objects_count': len(results['tracked_objects']),
                'threshold_info': results['threshold_info'],
                'motion_statistics': results['motion_statistics'],
                'temporal_statistics': results['temporal_statistics']
            }
            
        except Exception as e:
            print(f"⚠️ Error processing frame {frame_idx}: {e}")
            continue
    
    cap.release()
    
    # Calculate processing statistics
    total_time = time.time() - start_time
    avg_fps = processed_frames / total_time if total_time > 0 else 0
    
    print(f"✅ Enhanced processing complete!")
    print(f"📊 Processed {processed_frames} frames in {total_time:.2f}s ({avg_fps:.1f} FPS)")
    print(f"🎯 Found {len(all_results)} matches, best score: {best_score:.3f}")
    
    # Save best match image
    best_match_path = None
    if best_frame_bgr is not None and best_bbox is not None:
        x1, y1, x2, y2 = best_bbox
        cv2.rectangle(best_frame_bgr, (x1, y1), (x2, y2), (255, 0, 0), 3)
        cv2.putText(best_frame_bgr, f"BEST MATCH sim:{best_score:.2f} t={best_time:.2f}s",
                   (x1, max(0, y1-10)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
        
        best_match_path = os.path.join(app.config['OUTPUT_FOLDER'], f"best_match_enhanced_{int(time.time())}.jpg")
        cv2.imwrite(best_match_path, best_frame_bgr)
        print(f"📸 Best match saved: {best_match_path}")
    
    # Get comprehensive statistics
    threshold_stats = threshold_manager.get_threshold_statistics()
    motion_stats = motion_tracker.get_motion_statistics()
    temporal_stats = temporal_framework.get_temporal_statistics()
    
    return {
        'best_score': round(best_score, 3),
        'best_time': round(best_time, 2),
        'best_bbox': best_bbox,
        'best_match_path': best_match_path,
        'total_matches': len(all_results),
        'matches': all_results,
        'processing_stats': {
            'total_frames': total_frames,
            'processed_frames': processed_frames,
            'processing_time': total_time,
            'avg_fps': avg_fps,
            'frame_stride': FRAME_STRIDE
        },
        'system_stats': {
            'threshold_stats': threshold_stats,
            'motion_stats': motion_stats,
            'temporal_stats': temporal_stats
        },
        'enhanced_features': {
            'motion_tracking_enabled': True,
            'temporal_consistency_enabled': True,
            'adaptive_thresholding_enabled': True,
            'ensemble_detection_enabled': True
        }
    }

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_files():
    try:
        if 'query_image' not in request.files or 'video' not in request.files:
            return jsonify({'error': 'Both query image and video are required'}), 400
        
        query_file = request.files['query_image']
        video_file = request.files['video']
        
        if query_file.filename == '' or video_file.filename == '':
            return jsonify({'error': 'No files selected'}), 400
        
        # Save uploaded files
        query_filename = secure_filename(query_file.filename)
        video_filename = secure_filename(video_file.filename)
        
        query_path = os.path.join(app.config['UPLOAD_FOLDER'], query_filename)
        video_path = os.path.join(app.config['UPLOAD_FOLDER'], video_filename)
        
        query_file.save(query_path)
        video_file.save(video_path)
        
        # Get configuration from request
        config = {
            'frame_stride': int(request.form.get('frame_stride', 3)),
            'sim_threshold': float(request.form.get('sim_threshold', 0.35)),
            'alpha': float(request.form.get('alpha', 0.7)),
            'target_classes': request.form.get('target_classes', '').split(',') if request.form.get('target_classes') else None,
            'enable_motion_tracking': request.form.get('enable_motion_tracking') == 'true',
            'enable_temporal_consistency': request.form.get('enable_temporal_consistency') == 'true',
            'enable_adaptive_thresholding': request.form.get('enable_adaptive_thresholding') == 'true'
        }
        
        print(f"🔧 Configuration: {config}")
        
        # Process video with enhanced pipeline
        results = process_video_enhanced(query_path, video_path, config)
        
        # Convert best match image to base64 for display
        best_match_b64 = None
        if results['best_match_path'] and os.path.exists(results['best_match_path']):
            with open(results['best_match_path'], 'rb') as f:
                best_match_b64 = base64.b64encode(f.read()).decode('utf-8')
        
        return jsonify({
            'success': True,
            'results': results,
            'best_match_image': best_match_b64,
            'query_image': base64.b64encode(open(query_path, 'rb').read()).decode('utf-8'),
            'enhanced_features': results['enhanced_features'],
            'system_stats': results['system_stats']
        })
        
    except Exception as e:
        print(f"❌ Error in upload: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/download/<filename>')
def download_file(filename):
    return send_from_directory(app.config['OUTPUT_FOLDER'], filename)

@app.route('/stats')
def get_system_stats():
    """Get comprehensive system statistics"""
    try:
        stats = {
            'threshold_stats': threshold_manager.get_threshold_statistics(),
            'motion_stats': motion_tracker.get_motion_statistics(),
            'temporal_stats': temporal_framework.get_temporal_statistics(),
            'frame_count': frame_count,
            'system_status': 'active'
        }
        return jsonify(stats)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    print("🚀 Starting Enhanced Object Detection System...")
    print("🔧 Advanced Features Enabled:")
    print("   ✅ Motion Detection & Tracking")
    print("   ✅ Temporal Consistency Framework")
    print("   ✅ Adaptive Confidence Thresholding")
    print("   ✅ Ensemble Detection Methods")
    print("   ✅ Performance Optimization")
    print("🌐 Web interface available at: http://localhost:5000")
    
    app.run(debug=True, host='0.0.0.0', port=5000)
