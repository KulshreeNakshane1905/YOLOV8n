import os
import io
import glob
import base64
import traceback
import time
import math

import cv2
import numpy as np
from pathlib import Path
from flask import Flask, render_template, request, jsonify

# ── Try importing YOLO ──────────────────────────────────────
try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16 MB max upload

# ── Model search paths (matches your training script) ───────
MODEL_SEARCH_PATHS = [
    "runs/obb/runs/obb/dota_obb_v1/weights/best.pt",
    "runs/obb/dota_obb_v1/weights/best.pt",
    "runs/dota_obb_v1/weights/best.pt",
]

CLASS_NAMES = [
    'plane', 'ship', 'storage-tank', 'baseball-diamond',
    'tennis-court', 'basketball-court', 'ground-track-field',
    'harbor', 'bridge', 'large-vehicle', 'small-vehicle',
    'helicopter', 'roundabout', 'soccer-ball-field', 'swimming-pool'
]

COLORS = [
    (255, 87, 87),   (87, 197, 255),  (87, 255, 159),  (255, 196, 87),
    (196, 87, 255),  (255, 87, 196),  (87, 255, 87),   (255, 140, 87),
    (87, 140, 255),  (200, 200, 87),  (255, 160, 80),  (80, 255, 220),
    (220, 80, 255),  (100, 200, 100), (200, 100, 150)
]

# Global model state
model_state = {
    "model": None,
    "path": None,
    "loaded": False,
    "error": None,
    "load_time": None,
    "size_mb": None,
    "task": None,
    "num_classes": None,
    "class_names": None,
}


# ─────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────

def find_model():
    """Auto-find best.pt from known paths or by glob search."""
    for p in MODEL_SEARCH_PATHS:
        if os.path.exists(p):
            return p
    matches = glob.glob("runs/**/best.pt", recursive=True)
    if matches:
        return matches[0]
    return None


def img_to_base64(img_rgb):
    """Convert numpy RGB image to base64 PNG string."""
    success, buf = cv2.imencode('.png', cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR))
    if success:
        return base64.b64encode(buf.tobytes()).decode('utf-8')
    return None


def draw_obb_boxes(img_rgb, result):
    """Draw rotated OBB polygons on image."""
    img = img_rgb.copy()
    detections = []

    if result.obb is None or len(result.obb) == 0:
        return img, detections

    names = model_state["class_names"] or CLASS_NAMES

    for box in result.obb:
        cls_id    = int(box.cls.item())
        conf      = float(box.conf.item())
        pts       = box.xyxyxyxy[0].cpu().numpy().reshape(4, 2).astype(np.int32)
        color     = COLORS[cls_id % len(COLORS)]
        cls_name  = names[cls_id] if cls_id < len(names) else str(cls_id)

        # Rotation angle
        angle_rad = float(box.xywhr[0][4].item())
        angle_deg = angle_rad * 180 / math.pi

        cv2.polylines(img, [pts], isClosed=True, color=color, thickness=2)

        label = f"{cls_name} {conf:.2f}"
        tx, ty = pts[0]
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        ty = max(ty, th + 6)
        cv2.rectangle(img, (tx, ty - th - 4), (tx + tw + 6, ty), color, -1)
        cv2.putText(img, label, (tx + 3, ty - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        detections.append({
            "class_id":   cls_id,
            "class_name": cls_name,
            "confidence": round(conf, 4),
            "angle_deg":  round(angle_deg, 2),
            "rotated":    abs(angle_deg % 90) > 2,
        })

    return img, detections


# ─────────────────────────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/load-model', methods=['POST'])
def load_model_route():
    """Load the YOLO OBB model."""
    if not YOLO_AVAILABLE:
        return jsonify({"success": False,
                        "error": "ultralytics not installed. Run: pip install ultralytics"})

    data      = request.get_json(silent=True) or {}
    custom    = data.get('model_path', '').strip()
    model_path = custom if custom and os.path.exists(custom) else find_model()

    if not model_path:
        return jsonify({
            "success": False,
            "error": "No best.pt found. Train first or provide the full path.",
            "searched": MODEL_SEARCH_PATHS
        })

    try:
        t0    = time.time()
        model = YOLO(model_path)
        elapsed = round(time.time() - t0, 2)

        model_state.update({
            "model":       model,
            "path":        model_path,
            "loaded":      True,
            "error":       None,
            "load_time":   elapsed,
            "size_mb":     round(os.path.getsize(model_path) / (1024 * 1024), 2),
            "task":        model.task,
            "num_classes": len(model.names),
            "class_names": list(model.names.values()),
        })

        return jsonify({
            "success":     True,
            "model_path":  model_path,
            "size_mb":     model_state["size_mb"],
            "task":        model_state["task"],
            "load_time":   elapsed,
            "num_classes": model_state["num_classes"],
            "class_names": model_state["class_names"],
            "is_obb":      model.task == 'obb',
        })

    except Exception as e:
        model_state["loaded"] = False
        model_state["error"]  = str(e)
        return jsonify({"success": False, "error": str(e),
                        "traceback": traceback.format_exc()})


@app.route('/api/model-status')
def model_status():
    return jsonify({
        "loaded":      model_state["loaded"],
        "path":        model_state["path"],
        "size_mb":     model_state["size_mb"],
        "task":        model_state["task"],
        "load_time":   model_state["load_time"],
        "num_classes": model_state["num_classes"],
        "class_names": model_state["class_names"],
        "error":       model_state["error"],
        "yolo_available": YOLO_AVAILABLE,
    })


@app.route('/api/predict', methods=['POST'])
def predict():
    """Run OBB inference on an uploaded image."""
    if not model_state["loaded"]:
        return jsonify({"success": False, "error": "Model not loaded. Click 'Load Model' first."})

    if 'image' not in request.files:
        return jsonify({"success": False, "error": "No image uploaded."})

    file = request.files['image']
    if file.filename == '':
        return jsonify({"success": False, "error": "Empty filename."})

    try:
        # Read image
        buf = np.frombuffer(file.read(), np.uint8)
        img_bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if img_bgr is None:
            return jsonify({"success": False, "error": "Could not decode image."})

        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        conf_thresh = float(request.form.get('conf', 0.25))

        # Inference
        t0      = time.time()
        results = model_state["model"].predict(
            source  = img_bgr,
            imgsz   = 640,
            conf    = conf_thresh,
            iou     = 0.45,
            verbose = False,
        )
        infer_ms = round((time.time() - t0) * 1000, 1)

        result   = results[0]
        vis_img, detections = draw_obb_boxes(img_rgb, result)

        # Original image base64
        orig_b64 = img_to_base64(img_rgb)
        # Annotated image base64
        ann_b64  = img_to_base64(vis_img)

        rotated_count = sum(1 for d in detections if d["rotated"])

        return jsonify({
            "success":         True,
            "num_detections":  len(detections),
            "rotated_count":   rotated_count,
            "infer_ms":        infer_ms,
            "conf_threshold":  conf_thresh,
            "detections":      detections,
            "original_image":  orig_b64,
            "annotated_image": ann_b64,
            "image_size":      f"{img_bgr.shape[1]}x{img_bgr.shape[0]}",
        })

    except Exception as e:
        return jsonify({"success": False, "error": str(e),
                        "traceback": traceback.format_exc()})


if __name__ == '__main__':
    print("""
  ╔══════════════════════════════════════════════════╗
  ║   YOLO OBB Model Verification — Flask Server    ║
  ╠══════════════════════════════════════════════════╣
  ║   Open browser → http://localhost:5000           ║
  ╚══════════════════════════════════════════════════╝
    """)
    app.run(debug=True, host='0.0.0.0', port=5000)