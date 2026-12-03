"""Inspect a small Kaggle accident dataset (classification or YOLO detection),
optionally expand the training split with safe augmentations, and fine-tune YOLO.

Supports both common Kaggle folder structures:
1) Classification:
   dataset_dir/
     train/Accident/*.jpg
     train/Non Accident/*.jpg
     val/...
     test/...
2) YOLO Object Detection:
   dataset_dir/
     data.yaml (optional - auto-generated if missing)
     train/images/*.jpg & train/labels/*.txt
     val/images/*.jpg   & val/labels/*.txt
     test/images/*.jpg  & test/labels/*.txt
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import cv2
import numpy as np
import yaml
from ultralytics import YOLO

from config import DATASETS_DIR, WEIGHTS_DIR

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _list_images(folder: Path) -> list[Path]:
    if not folder.exists():
        return []
    return [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS]


def detect_dataset_format(dataset_dir: Path) -> tuple[str, dict]:
    """Auto-detect whether dataset_dir is YOLO detection or image classification."""
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

    # Check YOLO detection layout: train/images or data.yaml
    if (dataset_dir / "data.yaml").exists() or (dataset_dir / "train" / "images").exists():
        summary = {"format": "detect", "splits": {}}
        for split in ("train", "val", "valid", "test"):
            img_dir = dataset_dir / split / "images"
            lbl_dir = dataset_dir / split / "labels"
            if img_dir.exists():
                imgs = _list_images(img_dir)
                lbls = list(lbl_dir.glob("*.txt")) if lbl_dir.exists() else []
                summary["splits"][split] = {"images": len(imgs), "labels": len(lbls)}
        return "detect", summary

    # Check classification layout: train/<class_name>/*
    train_dir = dataset_dir / "train"
    if train_dir.exists():
        class_dirs = [d for d in train_dir.iterdir() if d.is_dir()]
        if class_dirs:
            summary = {"format": "classify", "splits": {}}
            for split in ("train", "val", "valid", "test"):
                sdir = dataset_dir / split
                if not sdir.exists():
                    continue
                counts = {c.name: len(_list_images(c)) for c in sorted(sdir.iterdir()) if c.is_dir()}
                if counts:
                    summary["splits"][split] = counts
            return "classify", summary

    raise ValueError(
        f"Could not recognize dataset structure in {dataset_dir}.\n"
        "Expected either train/images + train/labels (YOLO detection) "
        "or train/<class_name> folders (classification)."
    )


def _augment_image(img: np.ndarray, variant: int) -> np.ndarray:
    """Apply realistic CCTV augmentations (flip, brightness/contrast, mild blur/noise)."""
    out = img.copy()
    if variant % 3 == 0:
        out = cv2.flip(out, 1)
    elif variant % 3 == 1:
        # Simulate night / overcast / glare lighting shifts
        alpha = float(np.random.uniform(0.78, 1.24))
        beta = float(np.random.uniform(-22, 22))
        out = cv2.convertScaleAbs(out, alpha=alpha, beta=beta)
    else:
        # Mild CCTV compression blur + flip
        out = cv2.flip(out, 1)
        out = cv2.GaussianBlur(out, (3, 3), 0)
    return out


def prepare_classification_dataset(
    src_dir: Path,
    dst_dir: Path,
    augment_copies: int = 2,
) -> Path:
    """Copy dataset to dst_dir (normalizing 'valid' -> 'val') and augment ONLY train/."""
    if dst_dir.exists():
        shutil.rmtree(dst_dir)

    for split in ("train", "val", "valid", "test"):
        sdir = src_dir / split
        if not sdir.exists():
            continue
        target_split = "val" if split == "valid" else split
        for cls_dir in sdir.iterdir():
            if not cls_dir.is_dir():
                continue
            out_cls = dst_dir / target_split / cls_dir.name
            out_cls.mkdir(parents=True, exist_ok=True)
            for img_path in _list_images(cls_dir):
                shutil.copy2(img_path, out_cls / img_path.name)
                if target_split == "train" and augment_copies > 0:
                    img = cv2.imread(str(img_path))
                    if img is not None:
                        for v in range(augment_copies):
                            aug = _augment_image(img, v)
                            cv2.imwrite(str(out_cls / f"{img_path.stem}_aug{v}{img_path.suffix}"), aug)
    return dst_dir


def ensure_detect_yaml(dataset_dir: Path) -> Path:
    """Use existing data.yaml (fixing relative paths) or generate one automatically."""
    yaml_path = dataset_dir / "data.yaml"
    val_folder = "val" if (dataset_dir / "val" / "images").exists() else "valid"

    if yaml_path.exists():
        cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    else:
        # Infer class IDs from label files
        class_ids: set[int] = set()
        for txt in (dataset_dir / "train" / "labels").glob("*.txt"):
            for line in txt.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if parts:
                    class_ids.add(int(float(parts[0])))
        names = {cid: ("accident" if cid == 0 else f"class_{cid}") for cid in sorted(class_ids or {0})}
        cfg = {"names": names, "nc": len(names)}

    cfg["path"] = str(dataset_dir.resolve())
    cfg["train"] = "train/images"
    cfg["val"] = f"{val_folder}/images"
    if (dataset_dir / "test" / "images").exists():
        cfg["test"] = "test/images"

    out_yaml = DATASETS_DIR / "prepared_detect_data.yaml"
    out_yaml.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return out_yaml


def train(args: argparse.Namespace) -> None:
    dataset_dir = Path(args.data).resolve()
    fmt, summary = detect_dataset_format(dataset_dir)
    print(f"Detected dataset format: {fmt.upper()}")
    print("Split summary:", summary["splits"])

    if fmt == "classify":
        train_total = sum(summary["splits"].get("train", {}).values())
        aug_copies = args.augment_copies
        if aug_copies is None:
            aug_copies = 2 if train_total < 800 else 0

        if aug_copies > 0:
            prepared_dir = DATASETS_DIR / f"{dataset_dir.name}_prepared"
            print(f"Small training split ({train_total} images): creating {aug_copies} augmented copies per train image in {prepared_dir} ...")
            data_arg = str(prepare_classification_dataset(dataset_dir, prepared_dir, augment_copies=aug_copies))
        else:
            data_arg = str(dataset_dir)

        base_weights = args.weights or "yolo11n-cls.pt"
        model = YOLO(base_weights)
        results = model.train(
            data=data_arg,
            epochs=args.epochs,
            imgsz=args.imgsz or 224,
            batch=args.batch,
            patience=15,
            cos_lr=True,
            hsv_h=0.02,
            hsv_s=0.6,
            hsv_v=0.4,
            degrees=12.0,
            fliplr=0.5,
            erasing=0.25,
            project=str(DATASETS_DIR / "runs"),
            name="accident_cls",
            exist_ok=True,
        )
    else:
        yaml_file = ensure_detect_yaml(dataset_dir)
        base_weights = args.weights or "yolo11n.pt"
        model = YOLO(base_weights)
        # Freeze early backbone layers so small datasets don't overfit pretrained visual features
        results = model.train(
            data=str(yaml_file),
            epochs=args.epochs,
            imgsz=args.imgsz or 640,
            batch=args.batch,
            freeze=args.freeze,
            patience=15,
            cos_lr=True,
            mosaic=1.0,
            mixup=0.15,
            copy_paste=0.1,
            hsv_h=0.02,
            hsv_s=0.6,
            hsv_v=0.4,
            degrees=8.0,
            scale=0.5,
            fliplr=0.5,
            project=str(DATASETS_DIR / "runs"),
            name="accident_det",
            exist_ok=True,
        )

    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    if best_pt.exists():
        target = WEIGHTS_DIR / "accident_best.pt"
        shutil.copy2(best_pt, target)
        print(f"\nSaved fine-tuned model to: {target}")
        print("The hybrid detector will now load it automatically!")

        if "test" in summary["splits"]:
            print("\nEvaluating on test split...")
            test_model = YOLO(str(target))
            test_model.val(split="test")
    else:
        print("Training finished, but best.pt was not found in", results.save_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect and fine-tune YOLO on a Kaggle accident dataset")
    parser.add_argument("--data", required=True, help="Path to your Kaggle dataset folder (containing train/val/test)")
    parser.add_argument("--inspect-only", action="store_true", help="Only inspect dataset structure and counts")
    parser.add_argument("--epochs", type=int, default=40, help="Training epochs (early stopping active at patience=15)")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--imgsz", type=int, default=0, help="Image size (default: 224 for classify, 640 for detect)")
    parser.add_argument("--freeze", type=int, default=10, help="Backbone layers to freeze for small detection datasets")
    parser.add_argument("--augment-copies", type=int, default=None, help="Extra augmented copies per train image (classify)")
    parser.add_argument("--weights", default="", help="Optional custom base weights (e.g. yolov8n.pt)")
    args = parser.parse_args()

    if args.inspect_only:
        fmt, summary = detect_dataset_format(Path(args.data).resolve())
        print(f"Format: {fmt}")
        print("Splits:", summary["splits"])
        return

    train(args)


if __name__ == "__main__":
    main()
