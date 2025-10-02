import torch, clip, cv2, os
import numpy as np
from PIL import Image

# -------------------------------
# Load YOLO model (Ultralytics YOLOv5/YOLOv8)
# -------------------------------
from ultralytics import YOLO  # if using YOLOv8
yolo_model = YOLO("yolov8s.pt")  # use pretrained model

# -------------------------------
# Load CLIP
# -------------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"
clip_model, preprocess = clip.load("ViT-B/32", device=device)

# -------------------------------
# User text input
# -------------------------------
description = "black bag"
text_tokens = clip.tokenize([description]).to(device)
text_features = clip_model.encode_text(text_tokens).detach().cpu().numpy()

# -------------------------------
# Video input
# -------------------------------
video_path = "airport_vid.mp4"
cap = cv2.VideoCapture(video_path)

output_path = "annotated_output.mp4"
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
fps = int(cap.get(cv2.CAP_PROP_FPS))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

frame_id = 0
best_match = {"score": 0, "frame": None}

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    frame_id += 1

    # Run YOLO detection
    results = yolo_model(frame)

    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])  # bounding box
            crop = frame[y1:y2, x1:x2]

            if crop.size == 0:
                continue

            # Convert crop to CLIP format
            crop_pil = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            image_input = preprocess(crop_pil).unsqueeze(0).to(device)
            image_features = clip_model.encode_image(image_input).detach().cpu().numpy()

            # Similarity (cosine)
            sim = np.dot(text_features, image_features.T) / (
                np.linalg.norm(text_features) * np.linalg.norm(image_features)
            )
            sim = float(sim[0][0])

            # Annotate if similarity is high
            if sim > 0.25:  # threshold (tune this)
                label = f"Match {sim:.2f}"
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
                cv2.putText(frame, label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, (0,255,0), 2)

                # Track best match
                if sim > best_match["score"]:
                    best_match["score"] = sim
                    best_match["frame"] = frame.copy()

    out.write(frame)

cap.release()
out.release()
cv2.destroyAllWindows()

print("✅ Processing finished. Output saved to:", output_path)

# Save best snapshot
if best_match["frame"] is not None:
    cv2.imwrite("best_match.jpg", best_match["frame"])
    print("📸 Best match snapshot saved: best_match.jpg")
