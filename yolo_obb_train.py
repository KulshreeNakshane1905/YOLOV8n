"""
  YOLO OBB (Oriented Bounding Box) - DOTA Dataset
============================================================
  Dataset  : DOTA (10 classes) from Roboflow
  Model    : YOLOv8n-OBB (Ultralytics)


# ─────────────────────────────────────────────────────────────
# SECTION 0 — IMPORTS
# ─────────────────────────────────────────────────────────────
import os
import glob
import yaml
import random
import zipfile
import shutil
import time

import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.image as mpimg
from pathlib import Path

from ultralytics import YOLO


# ─────────────────────────────────────────────────────────────
# SECTION 1 — CONFIGURATION
# ─────────────────────────────────────────────────────────────

# !! EDIT THIS PATH to where your zip file is located !!
ZIP_PATH = "Object Detector with DOTA dataset.v6i.yolov8.zip"

DATASET_DIR = "DOTA_OBB_Dataset"          # Extraction folder
OUTPUT_DIR  = "runs"                  # Training output folder
MODEL_NAME  = "yolov8n-obb.pt"            # Nano OBB model (fasst)
                                          # Options: yolov8s-obb.pt / yolov8m-obb.pt (more accurate)

CLASS_NAMES = [
    'armored-vehicle', 'bridge', 'harbor', 'helicopter',
    'large-vehicle', 'plane', 'roundabout', 'ship',
    'small-vehicle', 'storage-tank'
]

# Training hyperparameters
EPOCHS   = 30       # Increase to 50-100 for better accuracy
IMGSZ    = 640
BATCH    = 4        # Reduce to 4 if RAM issues
DEVICE   = "cpu"    # Change to 0 if you have an NVIDIA GPU
LR0      = 0.01
PATIENCE = 0     # Early stopping patience


# ─────────────────────────────────────────────────────────────
# SECTION 2 — HELPERS
# ─────────────────────────────────────────────────────────────

def print_section(title):
    """Print a formatted section header."""
    print("\n" + "=" * 60)
    print(f"  {title}")
    print("=" * 60)


def print_step(msg):
    print(f"\n  ▶ {msg}")


# ─────────────────────────────────────────────────────────────
# SECTION 3 — EXTRACT DATASET
# ─────────────────────────────────────────────────────────────

def extract_dataset(zip_path, dest_dir):
    print_section("STEP 1: Extracting Dataset")

    if not os.path.exists(zip_path):
        raise FileNotFoundError(
            f"\n  ✗ ZIP not found: '{zip_path}'\n"
            f"  ✓ Place the zip file in: {os.getcwd()}\n"
            f"  ✓ Or update ZIP_PATH at the top of this script."
        )

    if os.path.exists(dest_dir):
        print_step(f"Dataset folder already exists: '{dest_dir}' — skipping extraction.")
        return dest_dir

    print_step(f"Extracting '{zip_path}' → '{dest_dir}' ...")
    with zipfile.ZipFile(zip_path, 'r') as zf:
        zf.extractall(dest_dir)

    print_step("Extraction complete.")
    return dest_dir


# ─────────────────────────────────────────────────────────────
# SECTION 4 — FIX data.yaml PATHS
# ─────────────────────────────────────────────────────────────

def fix_yaml(dataset_dir):
    print_section("STEP 2: Fixing data.yaml Paths")

    yaml_path = os.path.join(dataset_dir, "data.yaml")
    if not os.path.exists(yaml_path):
        raise FileNotFoundError(f"data.yaml not found in '{dataset_dir}'")

    abs_dir = os.path.abspath(dataset_dir)

    with open(yaml_path, 'r') as f:
        data = yaml.safe_load(f)

    # Override with absolute paths so YOLO can find them from any working directory
    data['train'] = os.path.join(abs_dir, 'train', 'images')
    data['val']   = os.path.join(abs_dir, 'valid', 'images')
    data['test']  = os.path.join(abs_dir, 'test',  'images')
    data['nc']    = len(CLASS_NAMES)
    data['names'] = CLASS_NAMES

    with open(yaml_path, 'w') as f:
        yaml.dump(data, f, default_flow_style=False, allow_unicode=True)

    print_step(f"Updated data.yaml:")
    print(f"       train : {data['train']}")
    print(f"       val   : {data['val']}")
    print(f"       test  : {data['test']}")
    print(f"       nc    : {data['nc']}")
    print(f"       names : {data['names']}")

    return yaml_path


# ─────────────────────────────────────────────────────────────
# SECTION 5 — DATASET STATISTICS
# ─────────────────────────────────────────────────────────────

def dataset_stats(dataset_dir):
    print_section("STEP 3: Dataset Statistics")

    total_objects = {'train': {}, 'valid': {}, 'test': {}}

    for split in ['train', 'valid', 'test']:
        imgs = glob.glob(os.path.join(dataset_dir, split, 'images', '*.jpg'))
        lbls = glob.glob(os.path.join(dataset_dir, split, 'labels', '*.txt'))
        print_step(f"{split:>6}: {len(imgs):>4} images | {len(lbls):>4} label files")

        class_count = {name: 0 for name in CLASS_NAMES}
        for lbl in lbls:
            with open(lbl) as f:
                for line in f:
                    vals = line.strip().split()
                    if vals:
                        cls_id = int(vals[0])
                        if cls_id < len(CLASS_NAMES):
                            class_count[CLASS_NAMES[cls_id]] += 1
        total_objects[split] = class_count

    # Print class distribution for training split
    print(f"\n  Class Distribution (train):")
    print(f"  {'Class':<22} {'Count':>8}")
    print(f"  {'-'*32}")
    for cls, cnt in sorted(total_objects['train'].items(), key=lambda x: -x[1]):
        bar = '█' * min(30, cnt // 50)
        print(f"  {cls:<22} {cnt:>6}  {bar}")

    # Plot class distribution
    names  = list(total_objects['train'].keys())
    counts = list(total_objects['train'].values())
    colors = plt.cm.tab10(np.linspace(0, 1, len(names)))

    fig, ax = plt.subplots(figsize=(12, 5))
    bars = ax.bar(names, counts, color=colors, edgecolor='black', linewidth=0.5)
    ax.set_title('Class Distribution — DOTA Training Set', fontsize=14, fontweight='bold')
    ax.set_xlabel('Class')
    ax.set_ylabel('Object Count')
    ax.set_xticklabels(names, rotation=35, ha='right', fontsize=9)
    for bar, count in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
                str(count), ha='center', va='bottom', fontsize=8)
    plt.tight_layout()
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    plt.savefig(os.path.join(OUTPUT_DIR, 'class_distribution.png'), dpi=150)
    plt.show()
    print(f"\n  Saved → {OUTPUT_DIR}/class_distribution.png")


# ─────────────────────────────────────────────────────────────
# SECTION 6 — VISUALIZE OBB ANNOTATIONS
# ─────────────────────────────────────────────────────────────

def draw_obb_on_image(image_path, label_path, class_names):
    """Draw oriented bounding boxes on a single image."""
    img = cv2.imread(image_path)
    if img is None:
        return None
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]

    # Distinct color per class
    cmap   = plt.cm.Set1(np.linspace(0, 1, len(class_names)))
    colors = (cmap[:, :3] * 255).astype(int)

    if os.path.exists(label_path):
        with open(label_path) as f:
            for line in f:
                vals = line.strip().split()
                # OBB format: class x1 y1 x2 y2 x3 y3 x4 y4  (9 values)
                if len(vals) < 9:
                    continue
                cls_id = int(vals[0])
                pts = np.array([float(v) for v in vals[1:9]]).reshape(4, 2)
                pts[:, 0] *= w
                pts[:, 1] *= h
                pts = pts.astype(np.int32)

                color = tuple(colors[cls_id % len(colors)].tolist())

                # Draw rotated polygon
                cv2.polylines(img, [pts], isClosed=True, color=color, thickness=2)

                # Label background + text
                label_text = class_names[cls_id] if cls_id < len(class_names) else str(cls_id)
                (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
                tx, ty = pts[0]
                cv2.rectangle(img, (tx, ty - th - 4), (tx + tw + 4, ty), color, -1)
                cv2.putText(img, label_text, (tx + 2, ty - 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    return img


def visualize_annotations(dataset_dir, num_samples=6):
    print_section("STEP 4: Visualizing OBB Annotations")

    train_imgs = glob.glob(os.path.join(dataset_dir, 'train', 'images', '*.jpg'))
    if not train_imgs:
        print("  ✗ No training images found.")
        return

    samples = random.sample(train_imgs, min(num_samples, len(train_imgs)))

    rows = 2
    cols = 3
    fig, axes = plt.subplots(rows, cols, figsize=(18, 10))
    fig.suptitle('DOTA Dataset — Oriented Bounding Box (OBB) Annotations\n(Rotated polygons tightly fit angled objects)',
                 fontsize=13, fontweight='bold')

    for ax, img_path in zip(axes.flat, samples):
        lbl_path = img_path.replace('/images/', '/labels/').replace('\\images\\', '\\labels\\')
        lbl_path = lbl_path.replace('.jpg', '.txt')
        vis = draw_obb_on_image(img_path, lbl_path, CLASS_NAMES)
        if vis is not None:
            ax.imshow(vis)
            ax.set_title(Path(img_path).name[:40], fontsize=7)
        ax.axis('off')

    # Hide unused axes
    for ax in axes.flat[len(samples):]:
        ax.axis('off')

    plt.tight_layout()
    save_path = os.path.join(OUTPUT_DIR, 'obb_annotations_preview.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    print_step(f"Saved → {save_path}")


# ─────────────────────────────────────────────────────────────
# SECTION 7 — LOAD YOLO OBB MODEL
# ─────────────────────────────────────────────────────────────

def load_model():
    print_section("STEP 5: Loading YOLO OBB Model")

    # Downloads yolov8n-obb.pt automatically on first run
    model = YOLO(MODEL_NAME)

    print_step(f"Model     : {MODEL_NAME}")
    print_step(f"Task      : {model.task}")
    print_step(f"Device    : {DEVICE}")

    return model


# ─────────────────────────────────────────────────────────────
# SECTION 8 — TRAIN
# ─────────────────────────────────────────────────────────────

def train_model(model, yaml_path):
    print_section("STEP 6: Training YOLO OBB Model")
    print(f"""
  Hyperparameters:
  ┌─────────────────────────────┐
  │  Epochs     : {EPOCHS:<13}│
  │  Image Size : {IMGSZ:<13}│
  │  Batch Size : {BATCH:<13}│
  │  Device     : {DEVICE:<13}│
  │  LR (init)  : {LR0:<13}│
  │  Patience   : {PATIENCE:<13}│
  └─────────────────────────────┘
    """)

    start = time.time()

    results = model.train(
        data     = 'dota8.yaml',
        task     = 'obb',
        epochs   = EPOCHS,
        imgsz    = IMGSZ,
        batch    = BATCH,
        device   = DEVICE,
        name     = 'dota_obb_v1',
        project  = OUTPUT_DIR,
        patience = PATIENCE,
        lr0      = LR0,
        mosaic   = 1.0,        # Mosaic augmentation
        degrees  = 45,         # OBB-critical: random rotation augmentation
        flipud   = 0.5,        # Vertical flip
        fliplr   = 0.5,        # Horizontal flip
        save     = True,
        plots    = True,
        verbose  = True,
        exist_ok = True,
    )

    elapsed = time.time() - start
    print_step(f"Training finished in {elapsed/60:.1f} minutes.")
    print_step(f"Best model : {results.save_dir}/weights/best.pt")

    return results


# ─────────────────────────────────────────────────────────────
# SECTION 9 — PLOT TRAINING CURVES
# ─────────────────────────────────────────────────────────────

def plot_training_results(results):
    print_section("STEP 7: Training Curves")

    results_dir = str(results.save_dir)
    plot_files  = {
        'results.png'           : 'Training Metrics Over Epochs',
        'confusion_matrix.png'  : 'Confusion Matrix (Normalized)',
        'val_batch0_pred.jpg'   : 'Validation Batch 0 — Predictions',
        'val_batch0_labels.jpg' : 'Validation Batch 0 — Ground Truth',
    }

    for fname, title in plot_files.items():
        fpath = os.path.join(results_dir, fname)
        if os.path.exists(fpath):
            img = mpimg.imread(fpath)
            fig, ax = plt.subplots(figsize=(14, 6))
            ax.imshow(img)
            ax.set_title(title, fontsize=13, fontweight='bold')
            ax.axis('off')
            plt.tight_layout()
            plt.show()
            print_step(f"Displayed : {fname}")
        else:
            print_step(f"Not found : {fname}")


# ─────────────────────────────────────────────────────────────
# SECTION 10 — EVALUATE ON TEST SET
# ─────────────────────────────────────────────────────────────

def evaluate_model(results, yaml_path):
    print_section("STEP 8: Evaluating on Test Set")

    best_weights = os.path.join(str(results.save_dir), 'weights', 'best.pt')
    best_model   = YOLO(best_weights)

    metrics = best_model.val(
        data   = 'dota8.yaml',
        split  = 'test',
        imgsz  = IMGSZ,
        device = DEVICE,
        plots  = True,
        name   = 'test_eval',
        project= OUTPUT_DIR,
        exist_ok=True,
    )

    map50    = metrics.box.map50
    map5095  = metrics.box.map
    prec     = metrics.box.mp
    rec      = metrics.box.mr

    print(f"""
  ╔══════════════════════════════════════════╗
  ║        TEST SET EVALUATION RESULTS       ║
  ╠══════════════════════════════════════════╣
  ║  mAP @ 0.50        :  {map50:.4f}              ║
  ║  mAP @ 0.50:0.95   :  {map5095:.4f}              ║
  ║  Precision         :  {prec:.4f}              ║
  ║  Recall            :  {rec:.4f}              ║
  ╚══════════════════════════════════════════╝
    """)

    # Per-class mAP@50
    print("  Per-Class mAP@50:")
    print(f"  {'Class':<22} {'AP@50':>8}")
    print(f"  {'-'*32}")
    for cls_name, ap in zip(CLASS_NAMES, metrics.box.ap50):
        bar = '█' * int(ap * 20)
        print(f"  {cls_name:<22} {ap:.4f}  {bar}")

    # Bar chart of per-class AP
    fig, ax = plt.subplots(figsize=(12, 5))
    colors  = plt.cm.RdYlGn(np.array(metrics.box.ap50))
    bars    = ax.bar(CLASS_NAMES, metrics.box.ap50, color=colors, edgecolor='black', linewidth=0.5)
    ax.axhline(y=map50, color='blue', linestyle='--', linewidth=1.5, label=f'Mean mAP@50 = {map50:.3f}')
    ax.set_title('Per-Class mAP@50 — Test Set', fontsize=13, fontweight='bold')
    ax.set_xlabel('Class')
    ax.set_ylabel('Average Precision @ IoU=0.50')
    ax.set_ylim(0, 1.05)
    ax.set_xticklabels(CLASS_NAMES, rotation=35, ha='right', fontsize=9)
    ax.legend()
    for bar, ap in zip(bars, metrics.box.ap50):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{ap:.2f}', ha='center', va='bottom', fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'per_class_ap50.png'), dpi=150)
    plt.show()
    print_step(f"Saved → {OUTPUT_DIR}/per_class_ap50.png")

    return best_model, metrics


# ─────────────────────────────────────────────────────────────
# SECTION 11 — INFERENCE ON TEST IMAGES
# ─────────────────────────────────────────────────────────────

def run_inference(best_model, dataset_dir, num_images=6):
    print_section("STEP 9: Inference on Test Images")

    test_imgs = glob.glob(os.path.join(dataset_dir, 'test', 'images', '*.jpg'))
    if not test_imgs:
        print("  ✗ No test images found.")
        return

    samples = random.sample(test_imgs, min(num_images, len(test_imgs)))

    pred_results = best_model.predict(
        source  = samples,
        imgsz   = IMGSZ,
        conf    = 0.25,
        iou     = 0.45,
        save    = True,
        project = OUTPUT_DIR,
        name    = 'test_predictions',
        exist_ok= True,
    )

    print_step(f"Inference done on {len(samples)} images.")

    # Show predictions side-by-side with ground truth
    fig, axes = plt.subplots(num_images, 2, figsize=(16, num_images * 4))
    fig.suptitle('YOLO OBB — Ground Truth vs Predictions', fontsize=14, fontweight='bold')

    pred_dir = os.path.join(OUTPUT_DIR, 'test_predictions')

    for i, (img_path, pred_result) in enumerate(zip(samples, pred_results)):
        # Ground truth
        lbl_path = img_path.replace('/images/', '/labels/').replace('\\images\\', '\\labels\\')
        lbl_path = lbl_path.replace('.jpg', '.txt')
        gt_img   = draw_obb_on_image(img_path, lbl_path, CLASS_NAMES)

        # Prediction (saved by YOLO)
        pred_fname = os.path.basename(img_path)
        pred_fpath = os.path.join(pred_dir, pred_fname)
        if os.path.exists(pred_fpath):
            pred_img = mpimg.imread(pred_fpath)
        else:
            pred_img = mpimg.imread(img_path)

        ax_gt   = axes[i][0] if num_images > 1 else axes[0]
        ax_pred = axes[i][1] if num_images > 1 else axes[1]

        if gt_img is not None:
            ax_gt.imshow(gt_img)
        ax_gt.set_title(f'GT: {Path(img_path).name[:30]}', fontsize=7)
        ax_gt.axis('off')

        ax_pred.imshow(pred_img)
        ax_pred.set_title(f'Pred (conf≥0.25)', fontsize=7)
        ax_pred.axis('off')

    plt.tight_layout()
    save_path = os.path.join(OUTPUT_DIR, 'gt_vs_pred.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    print_step(f"Saved → {save_path}")


# ─────────────────────────────────────────────────────────────
# SECTION 12 — FINAL SUMMARY
# ─────────────────────────────────────────────────────────────

def print_final_summary(results, metrics):
    print_section("FINAL SUMMARY")
    print(f"""
  Model          : {MODEL_NAME}
  Dataset        : DOTA (Roboflow v6) — 10 Classes
  Classes        : {', '.join(CLASS_NAMES)}

  Training Config:
    Epochs       : {EPOCHS}
    Image Size   : {IMGSZ}
    Batch Size   : {BATCH}
    Device       : {DEVICE}

  Test Results:
    mAP@50       : {metrics.box.map50:.4f}
    mAP@50-95    : {metrics.box.map:.4f}
    Precision    : {metrics.box.mp:.4f}
    Recall       : {metrics.box.mr:.4f}

  Saved Files:
    Best Weights : {results.save_dir}/weights/best.pt
    Last Weights : {results.save_dir}/weights/last.pt
    Plots        : {OUTPUT_DIR}/
    """)


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":

    print("""
  ╔════════════════════════════════════════════════════════╗
  ║     YOLO OBB — Oriented Bounding Box Detection        ║
  ║     Dataset : DOTA (Detection in Optical RS Images)   ║
  ╚════════════════════════════════════════════════════════╝
    """)

