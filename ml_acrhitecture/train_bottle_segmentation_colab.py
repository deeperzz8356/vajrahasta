"""Train and validate the Vajrahasta bottle segmentation model in Google Colab.

Run this file one section at a time in Colab. Lines beginning with ``# %%`` are
cell boundaries in editors that support Python notebook cells.
"""

# %% [markdown]
# STEP 1 — Install dependencies and select a GPU runtime in Colab first:
# Runtime > Change runtime type > T4 GPU.

# %%
import subprocess
import sys

subprocess.check_call(
    [sys.executable, "-m", "pip", "install", "-q", "ultralytics", "roboflow"]
)

# %% [markdown]
# STEP 2 — Mount Google Drive. Training outputs are stored there so they remain
# available if the Colab session disconnects.

# %%
from pathlib import Path

import torch
import yaml
from google.colab import drive

drive.mount("/content/drive")

OUTPUT_ROOT = Path("/content/drive/MyDrive/Vajrahasta/training")
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

if not torch.cuda.is_available():
    raise RuntimeError(
        "GPU is not enabled. Select Runtime > Change runtime type > T4 GPU."
    )

print("GPU:", torch.cuda.get_device_name(0))
print("Training output:", OUTPUT_ROOT)

# %% [markdown]
# STEP 3 — Add a Colab secret named ROBOFLOW_API_KEY using the key icon in the
# left sidebar. Enable notebook access for that secret. Never paste the key into
# this file.

# %%
from google.colab import userdata
from roboflow import Roboflow

api_key = userdata.get("ROBOFLOW_API_KEY")
if not api_key:
    raise RuntimeError(
        "Add ROBOFLOW_API_KEY to Colab Secrets and enable notebook access."
    )

roboflow = Roboflow(api_key=api_key)
project = roboflow.workspace("sediest").project("vajrahasta")
version = project.version(1)
dataset = version.download("yolov11", location="/content/vajrahasta_dataset")

DATA_YAML = Path(dataset.location) / "data.yaml"
print("Dataset configuration:", DATA_YAML)

# %% [markdown]
# STEP 4 — Verify that this is a one-class instance-segmentation dataset.

# %%
with DATA_YAML.open("r", encoding="utf-8") as yaml_file:
    dataset_config = yaml.safe_load(yaml_file)

class_names = dataset_config.get("names", [])
if isinstance(class_names, dict):
    class_names = [class_names[index] for index in sorted(class_names)]

if class_names != ["bottle"]:
    raise ValueError(
        f"Expected exactly one class named 'bottle', but found: {class_names}"
    )

for split in ("train", "val", "test"):
    if not dataset_config.get(split):
        raise ValueError(f"The dataset YAML does not define the '{split}' split.")

print("Dataset verified: one class ('bottle') with train/val/test splits.")
print(yaml.safe_dump(dataset_config, sort_keys=False))

# %% [markdown]
# STEP 5 — Train from the original COCO-pretrained YOLO11 segmentation model.

# %%
from ultralytics import YOLO

model = YOLO("yolo11n-seg.pt")
model.train(
    data=str(DATA_YAML),
    epochs=100,
    imgsz=640,
    batch=16,
    device=0,
    workers=2,
    patience=20,
    seed=42,
    deterministic=True,
    plots=True,
    project=str(OUTPUT_ROOT),
    name="bottle_seg_v1",
    exist_ok=False,
)

# %% [markdown]
# STEP 6 — Evaluate the best checkpoint on the untouched test split.

# %%
BEST_MODEL = OUTPUT_ROOT / "bottle_seg_v1" / "weights" / "best.pt"
if not BEST_MODEL.exists():
    raise FileNotFoundError(f"Training checkpoint not found: {BEST_MODEL}")

best_model = YOLO(str(BEST_MODEL))
test_metrics = best_model.val(
    data=str(DATA_YAML),
    split="test",
    imgsz=640,
    batch=16,
    device=0,
    plots=True,
    project=str(OUTPUT_ROOT),
    name="bottle_seg_v1_test",
    exist_ok=True,
)

print("Mask precision:", test_metrics.seg.mp)
print("Mask recall:", test_metrics.seg.mr)
print("Mask mAP50:", test_metrics.seg.map50)
print("Mask mAP50-95:", test_metrics.seg.map)

# %% [markdown]
# STEP 7 — Generate visible predictions from test images for manual inspection.

# %%
dataset_root = Path(dataset.location)
test_images = dataset_root / "test" / "images"
if not test_images.exists():
    raise FileNotFoundError(f"Test image directory not found: {test_images}")

best_model.predict(
    source=str(test_images),
    imgsz=640,
    conf=0.25,
    device=0,
    save=True,
    project=str(OUTPUT_ROOT),
    name="bottle_seg_v1_predictions",
    exist_ok=True,
)

print("Best model:", BEST_MODEL)
print("Test results:", OUTPUT_ROOT / "bottle_seg_v1_test")
print("Predictions:", OUTPUT_ROOT / "bottle_seg_v1_predictions")

# %% [markdown]
# Do not export INT8 yet. Review the test metrics and prediction masks first.
