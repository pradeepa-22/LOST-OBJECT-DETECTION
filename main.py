import pathlib
temp = pathlib.PosixPath
pathlib.PosixPath = pathlib.WindowsPath

import torch, os, cv2, numpy as np
from PIL import Image
import clip, csv, time
import tkinter as tk
from tkinter import filedialog

# -------------------------------
# DEVICE & YOLO SETUP
# -------------------------------
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print("Device:", DEVICE)

# Select YOLO weights manually
BEST_PT = filedialog.askopenfilename(
    title="Select YOLO best.pt file",
    filetypes=[("PyTorch model", "*.pt")]
)

assert os.path.exists(BEST_PT), f"best.pt not found at {BEST_PT}"

yolo = torch.hub.load('ultralytics/yolov5', 'custom',
                      path=BEST_PT, source='github')
yolo.to(DEVICE).eval()

yolo.conf = 0.6  # Much lower confidence threshold
yolo.iou  = 0.45
print("Classes:", yolo.names)

# -------------------------------
# AUTO SELECT TARGET CLASSES (Bag vs Keys)
# -------------------------------
_names = list(yolo.names.values()) if isinstance(yolo.names, dict) else list(yolo.names)
auto_target = None
if any(n == 'Bag' for n in _names):
    auto_target = ['Bag']
elif any('key' in str(n).lower() for n in _names):
    auto_target = [n for n in _names if 'key' in str(n).lower()]
print("Auto-selected target classes:", auto_target or 'ALL')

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

# -------------------------------
# SELECT QUERY IMAGE
# -------------------------------
print("🔼 Select QUERY image...")

root = tk.Tk()
root.withdraw()  # hide the empty Tkinter root window

QUERY_PATH = filedialog.askopenfilename(
    parent=root,
    title="Select Query Image",
    filetypes=[("Images", "*.jpg *.jpeg *.png")]
)

root.destroy()  # close the hidden root after selection

if not QUERY_PATH:
    raise ValueError("❌ No query image selected!")

query_bgr = cv2.imread(QUERY_PATH)
assert query_bgr is not None, "Failed to read query image"

query_emb  = embed_clip_bgr(query_bgr)
query_hist = extract_color_hist(query_bgr)
print("✅ Query features ready:", query_emb.shape, query_hist.shape)
print("Selected query image:", QUERY_PATH)


# -------------------------------
# SELECT VIDEO
# -------------------------------
print("🔼 Select VIDEO...")
VIDEO_PATH = filedialog.askopenfilename(
    title="Select Video File",
    filetypes=[("Video files", "*.mp4 *.avi *.mov")]
)
assert os.path.exists(VIDEO_PATH), "Video not found"

# -------------------------------
# CONFIG
# -------------------------------
FRAME_STRIDE      = 1   # Process every frame for debugging
SIM_THRESHOLD     = 0.1 # More lenient similarity threshold
ALPHA             = 0.7
TARGET_CLASSES    = None  # Will be filled from auto_target below
DRAW_ALL_MATCHES  = True
YOLO_INFER_SIZE   = 960  # Increase input size for better small-object recall
MIN_AREA_RATIO    = 0.002  # Ignore tiny boxes (<0.2% of frame area)

# -------------------------------
# MOTION (Background Subtraction) CONFIG
# -------------------------------
ENABLE_BG_SUBTRACT = True
BG_HISTORY         = 500
BG_VAR_THRESHOLD   = 16
BG_DETECT_SHADOWS  = True
MOTION_KERNEL_SIZE = 5   # morphology kernel
MOTION_MIN_RATIO   = 0.001  # ignore motion blobs smaller than 0.1% of frame
MOTION_IOU_THR     = 0.1    # require some overlap between YOLO box and motion blob
SIM_BOOST_ON_MOTION= 0.10   # add to final similarity if motion overlap present

# OUTPUT
os.makedirs("output", exist_ok=True)
LOG_CSV     = "output/match_log.csv"
BEST_IMG    = "output/best_match.jpg"
OUT_VIDEO   = "output/annotated.mp4"

cap = cv2.VideoCapture(VIDEO_PATH)
assert cap.isOpened(), "Cannot open video"

fps   = cap.get(cv2.CAP_PROP_FPS) or 25.0
w     = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h     = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fourcc= cv2.VideoWriter_fourcc(*'mp4v')
vw    = cv2.VideoWriter(OUT_VIDEO, fourcc, fps, (w, h))

best_score = -1.0
best_frame_bgr = None
best_bbox = None
best_time = 0.0

# Apply auto target if not explicitly set by user
if TARGET_CLASSES is None:
    TARGET_CLASSES = auto_target

# -------------------------------
# INIT BACKGROUND SUBTRACTOR
# -------------------------------
if ENABLE_BG_SUBTRACT:
    back_sub = cv2.createBackgroundSubtractorMOG2(history=BG_HISTORY,
                                                  varThreshold=BG_VAR_THRESHOLD,
                                                  detectShadows=BG_DETECT_SHADOWS)
    motion_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (MOTION_KERNEL_SIZE, MOTION_KERNEL_SIZE))

def class_ok(cls_id):
    if TARGET_CLASSES is None: return True
    name = yolo.names[int(cls_id)]
    return name in TARGET_CLASSES

# -------------------------------
# PROCESS VIDEO
# -------------------------------
with open(LOG_CSV, "w", newline="") as fcsv:
    writer = csv.writer(fcsv)
    writer.writerow(["frame_idx","time_sec","x1","y1","x2","y2","conf","class_id",
                     "class_name","final_sim","clip_sim","color_sim"])

    frame_idx = -1
    while True:
        ret, frame = cap.read()
        if not ret: break
        frame_idx += 1

        if frame_idx % FRAME_STRIDE != 0:
            vw.write(frame)
            continue

        # -------------------------------
        # Background Subtraction (Motion Mask)
        # -------------------------------
        motion_boxes = []
        if ENABLE_BG_SUBTRACT:
            fgmask = back_sub.apply(frame)
            # remove shadows (127) and keep strong foreground
            fgmask = cv2.inRange(fgmask, 200, 255)
            # morphology to clean mask
            fgmask = cv2.morphologyEx(fgmask, cv2.MORPH_OPEN, motion_kernel, iterations=1)
            fgmask = cv2.morphologyEx(fgmask, cv2.MORPH_DILATE, motion_kernel, iterations=2)
            contours, _ = cv2.findContours(fgmask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            min_motion_area = MOTION_MIN_RATIO * (w * h)
            for cnt in contours:
                x, y, ww, hh = cv2.boundingRect(cnt)
                if ww * hh >= min_motion_area:
                    motion_boxes.append((x, y, x+ww, y+hh))
            # Optional: visualize motion areas (green boxes)
            if DRAW_ALL_MATCHES and motion_boxes:
                for mx1, my1, mx2, my2 in motion_boxes:
                    cv2.rectangle(frame, (int(mx1), int(my1)), (int(mx2), int(my2)), (0, 180, 0), 2)

        results = yolo(frame, size=YOLO_INFER_SIZE)
        det = results.xyxy[0].detach().cpu().numpy()
        
        # 🔍 DEBUG: Show detection count
        if len(det) > 0:
            print(f"Frame {frame_idx}: Found {len(det)} YOLO detections")

        # Per-frame class stats
        class_counts = {}
        top_conf_per_class = {}

        def _iou(a, b):
            ax1, ay1, ax2, ay2 = a
            bx1, by1, bx2, by2 = b
            ix1, iy1 = max(ax1, bx1), max(ay1, by1)
            ix2, iy2 = min(ax2, bx2), min(ay2, by2)
            if ix2 <= ix1 or iy2 <= iy1:
                return 0.0
            inter = (ix2 - ix1) * (iy2 - iy1)
            a_area = max(0, ax2 - ax1) * max(0, ay2 - ay1)
            b_area = max(0, bx2 - bx1) * max(0, by2 - by1)
            return inter / max(1, (a_area + b_area - inter))

        for x1, y1, x2, y2, conf, cls in det:
            # accumulate stats
            cname = yolo.names[int(cls)]
            class_counts[cname] = class_counts.get(cname, 0) + 1
            top_conf_per_class[cname] = max(top_conf_per_class.get(cname, 0.0), float(conf))
            
            if not class_ok(cls):
                if DRAW_ALL_MATCHES:
                    cv2.rectangle(frame, (int(x1),int(y1)),(int(x2),int(y2)), (0,255,0), 2)
                continue

            x1i,y1i,x2i,y2i = map(int,[x1,y1,x2,y2])
            x1i,y1i = max(x1i,0), max(y1i,0)
            x2i,y2i = min(x2i,w-1), min(y2i,h-1)
            # filter tiny boxes
            box_area = max(0, x2i - x1i) * max(0, y2i - y1i)
            if box_area < MIN_AREA_RATIO * (w * h):
                continue

            crop = frame[y1i:y2i, x1i:x2i]
            if crop.size == 0: continue

            # features
            emb = embed_clip_bgr(crop)
            crop_hist = extract_color_hist(crop)

            final_sim, sim_clip, sim_color = compare_features(query_emb, query_hist,
                                                             emb, crop_hist,
                                                             alpha=ALPHA)

            # Motion fusion: require overlap with motion and boost similarity
            if ENABLE_BG_SUBTRACT:
                has_motion = False
                if motion_boxes:
                    det_box = (x1i, y1i, x2i, y2i)
                    overlap = max((_iou(det_box, mb) for mb in motion_boxes), default=0.0)
                    has_motion = overlap >= MOTION_IOU_THR
                if not has_motion:
                    # Skip non-moving detections to reduce false positives
                    continue
                else:
                    final_sim = min(1.0, final_sim + SIM_BOOST_ON_MOTION)

            # 🔍 DEBUG: Show similarity scores
            print(f"  Detection: {yolo.names[int(cls)]} conf:{conf:.3f} sim:{final_sim:.3f} (C:{sim_clip:.3f},Clr:{sim_color:.3f})")

            # Draw
            color = (0,255,255) if final_sim >= SIM_THRESHOLD else (0,255,0)
            label = f"{yolo.names[int(cls)]} conf:{conf:.2f} sim:{final_sim:.2f} (C:{sim_clip:.2f},Clr:{sim_color:.2f})"
            cv2.rectangle(frame, (x1i,y1i), (x2i,y2i), color, 2)
            cv2.putText(frame, label, (x1i, max(0,y1i-8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            # Log
            tsec = frame_idx / fps
            writer.writerow([frame_idx,f"{tsec:.2f}",x1i,y1i,x2i,y2i,
                             f"{conf:.3f}",int(cls),yolo.names[int(cls)],
                             f"{final_sim:.4f}",f"{sim_clip:.4f}",f"{sim_color:.4f}"])

            # Best match update (by similarity)
            if final_sim > best_score:
                best_score = final_sim
                best_frame_bgr = frame.copy()
                best_bbox = (x1i,y1i,x2i,y2i)
                best_time = tsec

        # Fallback: if no good similarity found, keep highest-confidence target class of the frame
        if best_frame_bgr is None and len(det):
            # pick highest-conf among selected target classes (or all if None)
            def is_target(d):
                cname = yolo.names[int(d[-1])]
                return True if TARGET_CLASSES is None else (cname in TARGET_CLASSES)
            tgt_dets = [d for d in det if is_target(d)]
            if tgt_dets:
                bx1,by1,bx2,by2,bconf,bcls = max(tgt_dets, key=lambda d: float(d[-2]))
                bx1i,by1i,bx2i,by2i = map(int,[bx1,by1,bx2,by2])
                best_frame_bgr = frame.copy()
                best_bbox = (bx1i,by1i,bx2i,by2i)
                best_time = frame_idx / fps

        # log class distribution
        if class_counts:
            print(f"  Classes: {class_counts} | top conf: { {k: round(v,3) for k,v in top_conf_per_class.items()} }")

        vw.write(frame)

cap.release()
vw.release()

# -------------------------------
# SAVE BEST SNAPSHOT
# -------------------------------
print(f"✅ Done. Best match score: {best_score:.3f} at {best_time:.2f}s")
if best_frame_bgr is not None:
    x1,y1,x2,y2 = best_bbox
    cv2.rectangle(best_frame_bgr, (x1,y1),(x2,y2),(255,0,0), 3)
    cv2.putText(best_frame_bgr, f"BEST sim:{best_score:.2f} t={best_time:.2f}s",
                (x1, max(0,y1-10)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,0,0), 2)
    cv2.imwrite(BEST_IMG, best_frame_bgr)
    print("Best snapshot saved:", BEST_IMG)
else:
    print("⚠ No strong match found.")
    print("🔍 DEBUGGING INFO:")
    print(f"   YOLO confidence threshold: {yolo.conf}")
    print(f"   Similarity threshold: {SIM_THRESHOLD}")
    print("   If no detections were shown above, YOLO is not finding objects")
    print("   If detections were shown but no matches, similarity threshold is too high")