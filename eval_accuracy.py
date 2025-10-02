import os
import sys
import argparse
import glob
import cv2
import numpy as np
import torch

# 🔧 Fix for Linux-trained weights (PosixPath issue on Windows)
import pathlib
temp = pathlib.PosixPath
pathlib.PosixPath = pathlib.WindowsPath

# 🔧 Add YOLOv5 repo path
FILE = os.path.dirname(os.path.abspath(__file__))
YOLOV5_DIR = os.path.join(FILE, "yolov5")
if YOLOV5_DIR not in sys.path:
    sys.path.append(YOLOV5_DIR)

# ✅ YOLOv5 imports
from models.common import DetectMultiBackend
from utils.torch_utils import select_device
from utils.general import non_max_suppression


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate YOLOv5 detection accuracy on a validation set")
    parser.add_argument('--weights', type=str, default='best.pt', help='Path to YOLOv5 weights')
    parser.add_argument('--images', type=str, default=os.path.join('valid', 'images'), help='Path to validation images directory')
    parser.add_argument('--labels', type=str, default=os.path.join('valid', 'labels'), help='Path to validation labels directory')
    parser.add_argument('--conf', type=float, default=0.5, help='Confidence threshold')
    parser.add_argument('--iou', type=float, default=0.5, help='IoU threshold for TP/FP/FN')
    parser.add_argument('--limit', type=int, default=0, help='Limit number of images (0 = all)')
    parser.add_argument('--device', type=str, default='', help='Device string (cpu or 0,1 for GPUs)')
    return parser.parse_args()


def read_yolo_labels(label_path: str):
    boxes = []
    if not os.path.exists(label_path):
        return boxes
    with open(label_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 5:
                class_id = int(float(parts[0]))
                xc = float(parts[1]); yc = float(parts[2]); w = float(parts[3]); h = float(parts[4])
                boxes.append((class_id, xc, yc, w, h))
    return boxes


def xywhn_to_xyxy_pixels(xc, yc, w, h, img_w, img_h):
    x1 = (xc - w / 2.0) * img_w
    y1 = (yc - h / 2.0) * img_h
    x2 = (xc + w / 2.0) * img_w
    y2 = (yc + h / 2.0) * img_h
    return x1, y1, x2, y2


def calculate_iou_xyxy(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    a_area = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    b_area = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = a_area + b_area - inter
    return inter / union if union > 0 else 0.0


def load_yolov5_model(weights, device):
    backend_device = select_device(device)
    model = DetectMultiBackend(weights, device=backend_device)
    model.float()
    return model, backend_device


def predict_yolov5(model, device, image_path, conf):
    img = cv2.imread(image_path)
    if img is None:
        return []
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_tensor = torch.from_numpy(img_rgb).to(device)
    img_tensor = img_tensor.permute(2, 0, 1).float().unsqueeze(0) / 255.0
    with torch.no_grad():
        pred = model(img_tensor)
        pred = non_max_suppression(pred, conf_thres=conf)
    boxes = []
    if pred and pred[0] is not None and len(pred[0]):
        for det in pred[0].cpu().numpy():
            x1, y1, x2, y2, c, cl = det[:6]
            boxes.append((int(cl), float(c), (float(x1), float(y1), float(x2), float(y2))))
    return boxes


def evaluate(images_dir, labels_dir, weights, conf, iou_thr, limit, device):
    image_paths = sorted(glob.glob(os.path.join(images_dir, '*.jpg')) +
                         glob.glob(os.path.join(images_dir, '*.png')))
    if limit and limit > 0:
        image_paths = image_paths[:limit]
    if not image_paths:
        print(f"No images found in {images_dir}")
        return None

    print(f"Images: {len(image_paths)} | Labels: {labels_dir} | Weights: {weights}")

    model, device = load_yolov5_model(weights, device)

    per_image_correct = 0
    total_images = 0
    true_positives = 0
    false_positives = 0
    false_negatives = 0

    for img_path in image_paths:
        img = cv2.imread(img_path)
        if img is None:
            continue
        h, w = img.shape[:2]
        label_path = os.path.join(labels_dir, os.path.splitext(os.path.basename(img_path))[0] + '.txt')
        gt = read_yolo_labels(label_path)

        pred = predict_yolov5(model, device, img_path, conf)

        # Image-level correctness
        has_gt = len(gt) > 0
        has_pred = len(pred) > 0
        if has_gt == has_pred:
            per_image_correct += 1
        total_images += 1

        # Object-level matching
        gt_unused = [True] * len(gt)
        pred_unused = [True] * len(pred)

        gt_xyxy = []
        for (gcl, xc, yc, gw, gh) in gt:
            x1, y1, x2, y2 = xywhn_to_xyxy_pixels(xc, yc, gw, gh, w, h)
            gt_xyxy.append((gcl, (x1, y1, x2, y2)))

        for pi, (pcl, pconf, pbox) in enumerate(pred):
            best_g = -1
            best_iou = 0.0
            for gi, (gcl, gbox) in enumerate(gt_xyxy):
                if not gt_unused[gi]:
                    continue
                if pcl != gcl:
                    continue
                iou = calculate_iou_xyxy(pbox, gbox)
                if iou > best_iou:
                    best_iou = iou
                    best_g = gi
            if best_g >= 0 and best_iou >= iou_thr:
                true_positives += 1
                gt_unused[best_g] = False
                pred_unused[pi] = False

        false_positives += sum(1 for u in pred_unused if u)
        false_negatives += sum(1 for u in gt_unused if u)

    accuracy = per_image_correct / total_images if total_images > 0 else 0.0
    precision = (true_positives / (true_positives + false_positives)) if (true_positives + false_positives) > 0 else 0.0
    recall = (true_positives / (true_positives + false_negatives)) if (true_positives + false_negatives) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {
        'total_images': total_images,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'tp': true_positives,
        'fp': false_positives,
        'fn': false_negatives,
    }


def main():
    args = parse_args()
    app_root = os.path.dirname(os.path.abspath(__file__))
    weights_path = args.weights if os.path.isabs(args.weights) else os.path.join(app_root, args.weights)
    images_dir = args.images if os.path.isabs(args.images) else os.path.join(app_root, args.images)
    labels_dir = args.labels if os.path.isabs(args.labels) else os.path.join(app_root, args.labels)

    print("=" * 60)
    print("EVALUATE YOLOv5 MODEL ACCURACY")
    print("=" * 60)
    print(f"Weights: {weights_path}")
    print(f"Images : {images_dir}")
    print(f"Labels : {labels_dir}")
    print(f"Conf   : {args.conf} | IoU: {args.iou} | Limit: {args.limit or 'all'}")
    print("-" * 60)

    if not os.path.exists(weights_path):
        print(f"Weights file not found: {weights_path}")
        sys.exit(1)
    if not os.path.isdir(images_dir) or not os.path.isdir(labels_dir):
        print("Images or labels directory not found")
        sys.exit(1)

    metrics = evaluate(images_dir, labels_dir, weights_path, args.conf, args.iou, args.limit, args.device)
    if not metrics:
        print("Evaluation failed.")
        sys.exit(2)

    print("\nRESULTS")
    print("-" * 60)
    print(f"Total images  : {metrics['total_images']}")
    print(f"Accuracy      : {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)")
    print(f"Precision     : {metrics['precision']:.4f} ({metrics['precision']*100:.2f}%)")
    print(f"Recall        : {metrics['recall']:.4f} ({metrics['recall']*100:.2f}%)")
    print(f"F1            : {metrics['f1']:.4f} ({metrics['f1']*100:.2f}%)")
    print(f"TP / FP / FN  : {metrics['tp']} / {metrics['fp']} / {metrics['fn']}")
    print("=" * 60)


if __name__ == '__main__':
    main()
