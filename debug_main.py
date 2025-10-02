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

# 🔧 LOWER CONFIDENCE THRESHOLD FOR DEBUGGING
yolo.conf = 0.1  # Much lower than original 0.25
yolo.iou  = 0.45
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
# CONFIG - LOWER THRESHOLDS FOR DEBUGGING
# -------------------------------
FRAME_STRIDE    = 1  # Process every frame for debugging
SIM_THRESHOLD   = 0.1  # Much lower similarity threshold
ALPHA           = 0.7
TARGET_CLASSES  = None
DRAW_ALL_MATCHES= True

# OUTPUT
os.makedirs("output", exist_ok=True)
LOG_CSV     = "output/debug_match_log.csv"
BEST_IMG    = "output/debug_best_match.jpg"
OUT_VIDEO   = "output/debug_annotated.mp4"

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

def class_ok(cls_id):
    if TARGET_CLASSES is None: return True
    name = yolo.names[int(cls_id)]
    return name in TARGET_CLASSES

# -------------------------------
# PROCESS VIDEO WITH DEBUG OUTPUT
# -------------------------------
print(f"🔍 DEBUGGING: Processing video with lower thresholds")
print(f"   Confidence threshold: {yolo.conf}")
print(f"   Similarity threshold: {SIM_THRESHOLD}")
print(f"   Frame stride: {FRAME_STRIDE}")

with open(LOG_CSV, "w", newline="") as fcsv:
    writer = csv.writer(fcsv)
    writer.writerow(["frame_idx","time_sec","x1","y1","x2","y2","conf","class_id",
                     "class_name","final_sim","clip_sim","color_sim"])

    frame_idx = -1
    total_detections = 0
    frames_with_detections = 0
    
    while True:
        ret, frame = cap.read()
        if not ret: break
        frame_idx += 1

        if frame_idx % FRAME_STRIDE != 0:
            vw.write(frame)
            continue

        # 🔍 DEBUG: Show progress every 30 frames
        if frame_idx % 30 == 0:
            print(f"Processing frame {frame_idx}...")

        results = yolo(frame, size=640)
        det = results.xyxy[0].detach().cpu().numpy()
        
        # 🔍 DEBUG: Count all detections
        if len(det) > 0:
            frames_with_detections += 1
            total_detections += len(det)
            print(f"Frame {frame_idx}: Found {len(det)} YOLO detections")

        for x1, y1, x2, y2, conf, cls in det:
            if not class_ok(cls):
                if DRAW_ALL_MATCHES:
                    cv2.rectangle(frame, (int(x1),int(y1)),(int(x2),int(y2)), (0,255,0), 2)
                continue

            x1i,y1i,x2i,y2i = map(int,[x1,y1,x2,y2])
            x1i,y1i = max(x1i,0), max(y1i,0)
            x2i,y2i = min(x2i,w-1), min(y2i,h-1)
            crop = frame[y1i:y2i, x1i:x2i]
            if crop.size == 0: continue

            # features
            emb = embed_clip_bgr(crop)
            crop_hist = extract_color_hist(crop)

            final_sim, sim_clip, sim_color = compare_features(query_emb, query_hist,
                                                             emb, crop_hist,
                                                             alpha=ALPHA)

            # 🔍 DEBUG: Show all similarity scores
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

            # Best match update
            if final_sim > best_score:
                best_score = final_sim
                best_frame_bgr = frame.copy()
                best_bbox = (x1i,y1i,x2i,y2i)
                best_time = tsec

        vw.write(frame)

cap.release()
vw.release()

# -------------------------------
# DEBUG SUMMARY
# -------------------------------
print(f"\n🔍 DEBUG SUMMARY:")
print(f"   Total frames processed: {frame_idx}")
print(f"   Frames with YOLO detections: {frames_with_detections}")
print(f"   Total YOLO detections: {total_detections}")
print(f"   Best similarity score: {best_score:.3f}")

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
    print("🔍 This suggests either:")
    print("   1. YOLO is not detecting objects (check confidence threshold)")
    print("   2. Similarity matching is too strict (check similarity threshold)")
    print("   3. Query image doesn't match objects in video")
