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

# 🔧 Fix for loading Linux-trained weights on Windows
temp = pathlib.PosixPath
pathlib.PosixPath = pathlib.WindowsPath

# -------------------------------
# YOLOv5 LOCAL IMPORT
# -------------------------------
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

# -------------------------------
# DEVICE SETUP
# -------------------------------
DEVICE = select_device("cpu")   # change to "0" for GPU
print("Device:", DEVICE)

# -------------------------------
# LOAD YOLO MODEL
# -------------------------------
BEST_PT = r"C:\Users\Pradeepa\Documents\Object Detection\best.pt"
assert os.path.exists(BEST_PT), f"best.pt not found at {BEST_PT}"

yolo = DetectMultiBackend(BEST_PT, device=DEVICE)
yolo.eval()
print("Classes:", yolo.names)

# -------------------------------
# CLIP MODEL
# -------------------------------
clip_model, clip_preprocess = clip.load("ViT-B/32", device=DEVICE)

def embed_clip_bgr(bgr_img: np.ndarray) -> np.ndarray:
    img_pil = Image.fromarray(cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB))
    with torch.no_grad():
        x = clip_preprocess(img_pil).unsqueeze(0).to(DEVICE)
        e = clip_model.encode_image(x)
        e = e / e.norm(dim=-1, keepdim=True)
    return e.squeeze(0).float().detach().cpu().numpy()

# -------------------------------
# COLOR HISTOGRAM FEATURE
# -------------------------------
def extract_color_hist(bgr_img, bins=(32, 32, 32)):
    hsv = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0,1,2], None, bins, [0,180,0,256,0,256])
    hist = cv2.normalize(hist, hist).flatten()
    return hist

def cosine(a, b):
    return float(np.dot(a, b))

def compare_features(query_emb, query_hist, crop_emb, crop_hist, alpha=0.7):
    sim_clip = cosine(query_emb, crop_emb)
    sim_color = cosine(query_hist, crop_hist)
    final_sim = alpha * sim_clip + (1 - alpha) * sim_color
    return final_sim, sim_clip, sim_color

def process_video(query_path, video_path, config):
    """Process video and return results"""
    print(f"Processing video: {video_path}")
    print(f"Query image: {query_path}")
    
    query_bgr = cv2.imread(query_path)
    if query_bgr is None:
        raise ValueError(f"Failed to read query image at {query_path}")
    
    print(f"Query image shape: {query_bgr.shape}")
    query_emb = embed_clip_bgr(query_bgr)
    query_hist = extract_color_hist(query_bgr)
    print(f"Query features ready: {query_emb.shape}, {query_hist.shape}")
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")
    
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Video properties: {w}x{h} @ {fps} FPS")
    
    # Configuration (aligned with main.py improvements)
    FRAME_STRIDE    = config.get('frame_stride', 1)
    SIM_THRESHOLD   = config.get('sim_threshold', 0.1)
    ALPHA           = config.get('alpha', 0.7)
    TARGET_CLASSES  = config.get('target_classes', ['Bag'])
    DRAW_ALL_MATCHES= config.get('draw_all_matches', True)
    YOLO_INFER_SIZE = int(config.get('yolo_infer_size', 960))
    MIN_AREA_RATIO  = float(config.get('min_area_ratio', 0.002))
    
    best_score = -1.0
    best_frame_bgr = None
    best_bbox = None
    best_time = 0.0
    matches = []
    
    def class_ok(cls_id):
        if TARGET_CLASSES is None:
            return True
        name = yolo.names[int(cls_id)]
        return name in TARGET_CLASSES
    
    frame_idx = -1
    processed_frames = 0
    while True:
        ret, frame = cap.read()
        if not ret: 
            break
        frame_idx += 1
        
        if frame_idx % FRAME_STRIDE != 0:
            continue
        
        processed_frames += 1
        if processed_frames % 10 == 0:
            print(f"Processed {processed_frames} frames...")
        
        # 🔧 Preprocess frame for YOLO (increased size)
        img = letterbox(frame, YOLO_INFER_SIZE, stride=32, auto=True)[0]
        img = img.transpose((2, 0, 1))[::-1]  # BGR->RGB->CHW
        img = np.ascontiguousarray(img)
        im = torch.from_numpy(img).to(DEVICE)
        im = im.float() / 255.0
        if im.ndim == 3:
            im = im.unsqueeze(0)

        # Run inference
        pred = yolo(im)
        if isinstance(pred, (list, tuple)):
            pred = pred[0]

        pred = non_max_suppression(pred, conf_thres=0.25, iou_thres=0.45)[0]
        det = pred.cpu().numpy() if pred is not None and len(pred) else np.array([])
        
        if len(det) > 0:
            print(f"Frame {frame_idx}: Found {len(det)} detections")

        # Per-frame stats
        class_counts = {}
        top_conf_per_class = {}
        
        for *xyxy, conf, cls in det:
            cname = yolo.names[int(cls)]
            class_counts[cname] = class_counts.get(cname, 0) + 1
            top_conf_per_class[cname] = max(top_conf_per_class.get(cname, 0.0), float(conf))
            if not class_ok(cls):
                continue
            
            x1, y1, x2, y2 = xyxy
            x1i, y1i, x2i, y2i = map(int, [x1, y1, x2, y2])
            x1i, y1i = max(x1i, 0), max(y1i, 0)
            x2i, y2i = min(x2i, w-1), min(y2i, h-1)

            # Ignore tiny boxes
            box_area = max(0, x2i - x1i) * max(0, y2i - y1i)
            if box_area < MIN_AREA_RATIO * (w * h):
                continue
            crop = frame[y1i:y2i, x1i:x2i]
            if crop.size == 0: 
                continue
            
            emb = embed_clip_bgr(crop)
            crop_hist = extract_color_hist(crop)
            
            final_sim, sim_clip, sim_color = compare_features(
                query_emb, query_hist, emb, crop_hist, alpha=ALPHA)
            
            tsec = frame_idx / fps
            
            match_data = {
                'frame_idx': frame_idx,
                'time_sec': round(tsec, 2),
                'bbox': [x1i, y1i, x2i, y2i],
                'confidence': round(float(conf), 3),
                'class_id': int(cls),
                'class_name': yolo.names[int(cls)],
                'final_sim': round(final_sim, 4),
                'clip_sim': round(sim_clip, 4),
                'color_sim': round(sim_color, 4)
            }
            matches.append(match_data)
            
            if final_sim > best_score:
                best_score = final_sim
                best_frame_bgr = frame.copy()
                best_bbox = (x1i, y1i, x2i, y2i)
                best_time = tsec

        # Log per-frame class distribution
        if class_counts:
            print(f"  Classes: {class_counts} | top conf: { {k: round(v,3) for k,v in top_conf_per_class.items()} }")

        # Fallback: if no good similarity saved yet, keep highest-confidence Bag on this frame
        if best_frame_bgr is None and len(det):
            bag_dets = [d for d in det if yolo.names[int(d[-1])] == 'Bag']
            if bag_dets:
                bx1,by1,bx2,by2,bconf,bcls = max(bag_dets, key=lambda d: float(d[-2]))
                bx1i,by1i,bx2i,by2i = map(int,[bx1,by1,bx2,by2])
                best_frame_bgr = frame.copy()
                best_bbox = (bx1i,by1i,bx2i,by2i)
                best_time = frame_idx / fps
    
    cap.release()
    
    print(f"Processing complete. Found {len(matches)} total matches.")
    print(f"Best score: {best_score:.3f} at time {best_time:.2f}s")
    
    # Save best match image
    best_match_path = None
    if best_frame_bgr is not None:
        x1, y1, x2, y2 = best_bbox
        cv2.rectangle(best_frame_bgr, (x1, y1), (x2, y2), (255, 0, 0), 3)
        cv2.putText(best_frame_bgr, f"BEST sim:{best_score:.2f} t={best_time:.2f}s",
                    (x1, max(0, y1-10)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
        
        best_match_path = os.path.join(app.config['OUTPUT_FOLDER'], f"best_match_{int(time.time())}.jpg")
        cv2.imwrite(best_match_path, best_frame_bgr)
        print(f"Best match saved to: {best_match_path}")
    
    return {
        'best_score': round(best_score, 3),
        'best_time': round(best_time, 2),
        'best_bbox': best_bbox,
        'best_match_path': best_match_path,
        'total_matches': len(matches),
        'matches': matches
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
            'draw_all_matches': request.form.get('draw_all_matches') == 'true'
        }
        
        # Process video
        results = process_video(query_path, video_path, config)
        
        # Convert best match image to base64 for display
        best_match_b64 = None
        if results['best_match_path'] and os.path.exists(results['best_match_path']):
            with open(results['best_match_path'], 'rb') as f:
                best_match_b64 = base64.b64encode(f.read()).decode('utf-8')
        
        return jsonify({
            'success': True,
            'results': results,
            'best_match_image': best_match_b64,
            'query_image': base64.b64encode(open(query_path, 'rb').read()).decode('utf-8')
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/download/<filename>')
def download_file(filename):
    return send_from_directory(app.config['OUTPUT_FOLDER'], filename)

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
