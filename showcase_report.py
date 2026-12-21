import os
import glob
import yaml
import pandas as pd
import cv2
from ultralytics import YOLO

# Paths inside your local showcase folder
DATASET_DIR = "dataset"
ARTIFACTS_DIR = "training_artifacts"
WEIGHTS_PATH = os.path.join(ARTIFACTS_DIR, "weights", "best.pt")

print("=" * 55)
print("1. DATASET SUMMARY (ROBOFLOW EXPORT)")
print("=" * 55)
with open(os.path.join(DATASET_DIR, "data.yaml"), "r") as f:
    data_cfg = yaml.safe_load(f)

print(f"Classes ({data_cfg['nc']}): {data_cfg['names']}")
total_images = 0
for split in ["train", "valid", "test"]:
    img_dir = os.path.join(DATASET_DIR, split, "images")
    if os.path.exists(img_dir):
        count = len(os.listdir(img_dir))
        total_images += count
        print(f"  - {split.capitalize():<6} split: {count} images")
print(f"  - Total dataset: {total_images} images\n")

print("=" * 55)
print("2. TRAINING CONFIGURATION (COLAB T4 GPU)")
print("=" * 55)
with open(os.path.join(ARTIFACTS_DIR, "args.yaml"), "r") as f:
    train_args = yaml.safe_load(f)

print(f"Base Architecture: {train_args.get('model')}")
print(f"Epochs Configured: {train_args.get('epochs')} (Patience: {train_args.get('patience')})")
print(f"Image Resolution:  {train_args.get('imgsz')}x{train_args.get('imgsz')}")
print(f"Batch Size:        {train_args.get('batch')}")
print(f"Optimizer:         {train_args.get('optimizer')}\n")

print("=" * 55)
print("3. BEST VALIDATION PERFORMANCE")
print("=" * 55)
results_df = pd.read_csv(os.path.join(ARTIFACTS_DIR, "results.csv"))
results_df.columns = results_df.columns.str.strip()
best_row = results_df.loc[results_df["metrics/mAP50(B)"].idxmax()]

print(f"Best Epoch:        {int(best_row['epoch'])}")
print(f"mAP@50:            {best_row['metrics/mAP50(B)']:.4f}")
print(f"mAP@50-95:         {best_row['metrics/mAP50-95(B)']:.4f}")
print(f"Precision:         {best_row['metrics/precision(B)']:.4f}")
print(f"Recall:            {best_row['metrics/recall(B)']:.4f}\n")

print("=" * 55)
print("4. RUNNING LIVE LOCAL CPU INFERENCE DEMO...")
print("=" * 55)
model = YOLO(WEIGHTS_PATH)
sample_images = glob.glob(os.path.join(DATASET_DIR, "valid", "images", "*"))[:5]

for img_path in sample_images:
    preds = model.predict(source=img_path, conf=0.25, device="cpu", verbose=False)
    annotated = preds[0].plot()
    cv2.imshow("Model Demo - Press any key for next image", annotated)
    cv2.waitKey(0)

cv2.destroyAllWindows()