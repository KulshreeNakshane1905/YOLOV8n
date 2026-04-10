import os
import glob
import random
import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from pathlib import Path
from ultralytics import YOLO

# ─────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────

# Exact path where your best.pt was saved
MODEL_PATH = "runs/obb/runs/obb/dota_obb_v1/weights/best.pt"
OUTPUT_DIR = "test_obb_results"
CONF       = 0.25   # confidence threshold
IMGSZ      = 640

# dota8 class names
CLASS_NAMES = [
    'plane', 'ship', 'storage-tank', 'baseball-diamond',
    'tennis-court', 'basketball-court', 'ground-track-field',
    'harbor', 'bridge', 'large-vehicle', 'small-vehicle',
    'helicopter', 'roundabout', 'soccer-ball-field', 'swimming-pool'
]

COLORS = [
    (255,  87,  87), (87,  197, 255), (87,  255, 159), (255, 196,  87),
    (196,  87, 255), (255,  87, 196), (87,  255,  87), (255, 140,  87),
    (87,  140, 255), (200, 200,  87), (255, 160,  80), (80,  255, 220),
    (220,  80, 255), (100, 200, 100), (200, 100, 150)
]

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────
# STEP 1 — LOAD MODEL
# ─────────────────────────────────────────────────────────────

def load_model():
    print("\n" + "="*55)
    print("  STEP 1: Loading Trained OBB Model")
    print("="*55)

    # Auto-find best.pt if path is wrong
    if not os.path.exists(MODEL_PATH):
        print(f"  ✗ Not found at: {MODEL_PATH}")
        print("  Searching for best.pt...")
        matches = glob.glob("runs/**/best.pt", recursive=True)
        if not matches:
            raise FileNotFoundError("No best.pt found. Run training first.")
        best = matches[0]
        print(f"  ✓ Found: {best}")
    else:
        best = MODEL_PATH

    model = YOLO(best)

    size_mb = os.path.getsize(best) / (1024*1024)
    print(f"\n  ✓ Model loaded  : {best}")
    print(f"  ✓ Size          : {size_mb:.1f} MB")
    print(f"  ✓ Task          : {model.task}")
    print(f"  ✓ Classes       : {len(model.names)}")
    print(f"  ✓ Class names   : {list(model.names.values())}")

    # Confirm it is OBB
    if model.task != 'obb':
        print(f"\n  ⚠ WARNING: model task is '{model.task}', expected 'obb'")
    else:
        print(f"\n  ✓ Confirmed OBB model — rotated boxes enabled")

    return model


# ─────────────────────────────────────────────────────────────
# STEP 2 — TEST ON DOTA8 VAL IMAGES
# ─────────────────────────────────────────────────────────────

def find_val_images():
    """Find dota8 validation images from Ultralytics cache."""
    search_dirs = [
        os.path.join(os.path.expanduser("~"), "datasets", "dota8", "images", "val"),
        os.path.join(os.path.expanduser("~"), "datasets", "dota8", "images", "train"),
        "datasets/dota8/images/val",
        "datasets/dota8/images/train",
        "../datasets/dota8/images/val",
    ]
    for d in search_dirs:
        imgs = glob.glob(os.path.join(d, "*.jpg")) + glob.glob(os.path.join(d, "*.png"))
        if imgs:
            return imgs, d
    return [], None


def test_on_dota8(model):
    print("\n" + "="*55)
    print("  STEP 2: Running Inference on DOTA8 Images")
    print("="*55)

    val_imgs, found_dir = find_val_images()

    if not val_imgs:
        print("  ✗ dota8 val images not found locally.")
        print("  Downloading dota8 sample via Ultralytics...")
        from ultralytics.utils import DATASETS_DIR
        import yaml
        # Trigger download by validating
        model.val(data='dota8.yaml', split='val', imgsz=IMGSZ,
                  device='cpu', verbose=False, exist_ok=True)
        val_imgs, found_dir = find_val_images()

    if not val_imgs:
        print("  ✗ Could not find val images even after download.")
        return []

    print(f"  ✓ Found {len(val_imgs)} images in: {found_dir}")

    samples = random.sample(val_imgs, min(6, len(val_imgs)))

    results = model.predict(
        source   = samples,
        imgsz    = IMGSZ,
        conf     = CONF,
        iou      = 0.45,
        save     = True,
        project  = OUTPUT_DIR,
        name     = "predictions",
        exist_ok = True,
        verbose  = False,
    )

    print(f"\n  {'#':<4} {'Image':<40} {'OBB Detections':>15}")
    print(f"  {'-'*62}")
    for i, (img_path, res) in enumerate(zip(samples, results)):
        n = len(res.obb) if res.obb is not None else 0
        print(f"  {i+1:<4} {Path(img_path).name:<40} {n:>15}")

    return results, samples


# ─────────────────────────────────────────────────────────────
# STEP 3 — VISUALIZE OBB DETECTIONS
# ─────────────────────────────────────────────────────────────

def draw_obb_boxes(image_path, result):
    """Draw rotated OBB polygons on image with class labels."""
    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    if result.obb is None or len(result.obb) == 0:
        return img, 0

    count = 0
    for box in result.obb:
        cls_id = int(box.cls.item())
        conf   = float(box.conf.item())

        # Get 4 corner points of the rotated box
        pts = box.xyxyxyxy[0].cpu().numpy().reshape(4, 2).astype(np.int32)

        color = COLORS[cls_id % len(COLORS)]
        label = f"{CLASS_NAMES[cls_id] if cls_id < len(CLASS_NAMES) else cls_id} {conf:.2f}"

        # Draw rotated polygon (THIS is what makes it OBB)
        cv2.polylines(img, [pts], isClosed=True, color=color, thickness=2)

        # Label
        tx, ty = pts[0]
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        ty = max(ty, th + 4)
        cv2.rectangle(img, (tx, ty - th - 4), (tx + tw + 4, ty), color, -1)
        cv2.putText(img, label, (tx + 2, ty - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        count += 1

    return img, count


def visualize_results(results, samples):
    print("\n" + "="*55)
    print("  STEP 3: Visualizing OBB Detections")
    print("="*55)

    n      = len(samples)
    cols   = 2
    rows   = (n + 1) // 2
    fig, axes = plt.subplots(rows, cols, figsize=(16, rows * 5))
    axes   = np.array(axes).flatten()

    fig.suptitle(
        "YOLO OBB — Oriented Bounding Box Detections\n"
        "(Rotated polygons = model correctly detecting OBB)",
        fontsize=13, fontweight='bold'
    )

    for i, (img_path, res) in enumerate(zip(samples, results)):
        vis_img, count = draw_obb_boxes(img_path, res)
        axes[i].imshow(vis_img)
        axes[i].set_title(
            f"{Path(img_path).name[:35]}\n{count} OBB detections (conf≥{CONF})",
            fontsize=8,
            color='green' if count > 0 else 'red'
        )
        axes[i].axis('off')

    for ax in axes[n:]:
        ax.axis('off')

    plt.tight_layout()
    save_path = os.path.join(OUTPUT_DIR, "obb_detections.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"\n  ✓ Saved → {save_path}")


# ─────────────────────────────────────────────────────────────
# STEP 4 — Rotation angles
# ─────────────────────────────────────────────────────────────

def prove_obb_working(results, samples):
    print("\n" + "="*55)
    print("  STEP 4: Proving OBB is Working (Rotation Angles)")
    print("="*55)

    print(f"\n  If angles ≠ 0° and ≠ 90°, model is detecting ROTATED boxes ✓")
    print(f"\n  {'Image':<35} {'Class':<20} {'Conf':>6}  {'Angle°':>8}")
    print(f"  {'-'*75}")

    total_dets  = 0
    rotated     = 0

    for img_path, res in zip(samples, results):
        if res.obb is None: continue
        for box in res.obb:
            cls_id = int(box.cls.item())
            conf   = float(box.conf.item())
            # xywhr: center_x, center_y, w, h, rotation_radians
            angle_rad = float(box.xywhr[0][4].item())
            angle_deg = angle_rad * 180 / 3.14159

            cls_name = CLASS_NAMES[cls_id] if cls_id < len(CLASS_NAMES) else str(cls_id)
            is_rotated = abs(angle_deg % 90) > 2   # not perfectly axis-aligned

            print(f"  {Path(img_path).name[:35]} {cls_name:<20} {conf:>6.3f}  "
                  f"{angle_deg:>7.1f}°  {'← ROTATED ✓' if is_rotated else ''}")
            total_dets += 1
            if is_rotated:
                rotated += 1

    print(f"\n  Total detections : {total_dets}")
    print(f"  Rotated boxes   : {rotated} / {total_dets}")

    if total_dets == 0:
        print("\n  ⚠ No detections — try lowering CONF threshold (currently 0.25)")
    elif rotated > 0:
        print("\n  ✓ MODEL IS WORKING CORRECTLY — detecting oriented (rotated) boxes")
    else:
        print("\n  ⚠ All boxes are axis-aligned — model may need more training")


# ─────────────────────────────────────────────────────────────
# STEP 5 — QUICK METRICS CHECK
# ─────────────────────────────────────────────────────────────

def quick_metrics(model):
    print("\n" + "="*55)
    print("  STEP 5: Quick Metrics on Validation Set")
    print("="*55)

    metrics = model.val(
        data     = 'dota8.yaml',
        split    = 'val',
        imgsz    = IMGSZ,
        device   = 'cpu',
        verbose  = False,
        exist_ok = True,
        name     = 'metrics_check',
        project  = OUTPUT_DIR,
    )

    map50   = metrics.box.map50
    map5095 = metrics.box.map
    prec    = metrics.box.mp
    rec     = metrics.box.mr

    print(f"""
  ╔══════════════════════════════════════════╗
  ║         MODEL PERFORMANCE REPORT         ║
  ╠══════════════════════════════════════════╣
  ║  mAP @ IoU=0.50      :  {map50:.4f}            ║
  ║  mAP @ IoU=0.50:0.95 :  {map5095:.4f}            ║
  ║  Precision           :  {prec:.4f}            ║
  ║  Recall              :  {rec:.4f}            ║
  ╠══════════════════════════════════════════╣""")

    if map50 >= 0.5:
        grade = "Excellent ✓✓"
    elif map50 >= 0.3:
        grade = "Good ✓"
    elif map50 >= 0.1:
        grade = "Fair — train more epochs"
    else:
        grade = "Poor — check dataset/config"

    print(f"  ║  Grade               :  {grade:<20}║")
    print(f"  ╚══════════════════════════════════════════╝")

    # Per-class table
    names_list = list(metrics.names.values())
    print(f"\n  Per-Class AP@50:")
    print(f"  {'Class':<25} {'AP@50':>8}  {'Bar'}")
    print(f"  {'-'*55}")
    for cls, ap in zip(names_list, metrics.box.ap50):
        bar = '█' * int(ap * 25)
        print(f"  {cls:<25} {ap:.4f}   {bar}")

    # Save bar chart
   # Save bar chart
    fig, ax = plt.subplots(figsize=(14, 5))
    active_names = names_list[:len(metrics.box.ap50)]   # ← ADD THIS LINE
    clrs = plt.cm.RdYlGn(np.array(metrics.box.ap50))
    bars = ax.bar(active_names, metrics.box.ap50, color=clrs,   # ← names_list → active_names
                  edgecolor='black', linewidth=0.5)
    ax.axhline(y=map50, color='blue', linestyle='--', linewidth=1.5,
               label=f'Mean mAP@50 = {map50:.3f}')
    ax.set_title('Per-Class mAP@50 — Validation Set', fontsize=13, fontweight='bold')
    ax.set_ylabel('AP @ IoU=0.50')
    ax.set_ylim(0, 1.05)
    ax.set_xticklabels(active_names, rotation=40, ha='right', fontsize=8)  # ← names_list → active_names
    ax.legend()
    for bar, ap in zip(bars, metrics.box.ap50):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{ap:.2f}', ha='center', va='bottom', fontsize=7)
    plt.tight_layout()
    save_path = os.path.join(OUTPUT_DIR, 'per_class_ap50.png')
    plt.savefig(save_path, dpi=150)
    plt.show()
    print(f"\n  ✓ Saved → {save_path}")

    return metrics


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":

    print("""
  ╔══════════════════════════════════════════════╗
  ║   YOLO OBB — Trained Model Test & Verify    ║
  ╚══════════════════════════════════════════════╝
    """)

    # Step 1: Load model
    model = load_model()

    # Step 2: Run inference
    results, samples = test_on_dota8(model)

    # Step 3: Visualize rotated boxes
    visualize_results(results, samples)

    # Step 4: Prove OBB working by printing rotation angles
    prove_obb_working(results, samples)

    # Step 5: Metrics
    metrics = quick_metrics(model)

    print(f"""
  ╔══════════════════════════════════════════════╗
  ║              ALL STEPS COMPLETE              ║
  ║   Check '{OUTPUT_DIR}/' for saved images     ║
  ╚══════════════════════════════════════════════╝
    """)