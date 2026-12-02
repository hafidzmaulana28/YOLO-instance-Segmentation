from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml


DEFAULT_DATA_YAML = Path(r"D:\biji-kopi-hijau\dataset\data.yaml")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
SPLITS = ("train", "val", "test")


def json_safe(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    return value


def read_config(yaml_path: Path) -> tuple[dict[str, Any], Path, dict[int, str]]:
    config = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    base = Path(config.get("path", yaml_path.parent))
    if not base.is_absolute():
        base = (yaml_path.parent / base).resolve()
    raw_names = config.get("names", {})
    if isinstance(raw_names, list):
        names = {i: str(name) for i, name in enumerate(raw_names)}
    else:
        names = {int(i): str(name) for i, name in raw_names.items()}
    return config, base, names


def resolve_split(base: Path, raw_path: str | Path) -> Path:
    path = Path(raw_path)
    return path.resolve() if path.is_absolute() else (base / path).resolve()


def label_path_for(image_path: Path, images_dir: Path) -> Path:
    relative = image_path.relative_to(images_dir)
    if images_dir.name.lower() == "images":
        return images_dir.parent / "labels" / relative.with_suffix(".txt")
    return image_path.with_suffix(".txt")


def parse_label(label_path: Path, width: int, height: int, names: dict[int, str]) -> tuple[list[dict[str, Any]], list[str]]:
    rows: list[dict[str, Any]] = []
    issues: list[str] = []
    if not label_path.exists():
        return rows, ["label_missing"]
    try:
        lines = label_path.read_text(encoding="utf-8").splitlines()
    except UnicodeDecodeError:
        lines = label_path.read_text(encoding="utf-8-sig").splitlines()
    for line_number, line in enumerate(lines, start=1):
        tokens = line.split()
        if not tokens:
            continue
        try:
            class_value = float(tokens[0])
            class_id = int(class_value)
            coords = [float(v) for v in tokens[1:]]
        except ValueError:
            issues.append(f"invalid_number_line_{line_number}")
            continue
        if class_value != class_id:
            issues.append(f"non_integer_class_line_{line_number}")
        if class_id not in names:
            issues.append(f"unknown_class_{class_id}_line_{line_number}")
        if len(coords) < 6 or len(coords) % 2:
            issues.append(f"invalid_polygon_points_line_{line_number}")
            continue
        out_of_range = any(value < -0.001 or value > 1.001 for value in coords)
        if out_of_range:
            issues.append(f"coordinates_out_of_range_line_{line_number}")
        points = [(coords[i] * width, coords[i + 1] * height) for i in range(0, len(coords), 2)]
        rows.append({"class_id": class_id, "points": points})
    return rows, issues


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def make_annotation_preview(records: list[dict[str, Any]], class_ids: list[int], out_path: Path) -> None:
    """Make a compact visual sample of one annotated image per split/class."""
    colors = [(30, 210, 80), (40, 150, 255), (255, 160, 40), (210, 60, 220)]
    cells: list[list[np.ndarray]] = []
    cell_w, cell_h = 420, 300
    rng = random.Random(42)
    for split in SPLITS:
        row: list[np.ndarray] = []
        for class_id in class_ids[:2]:
            candidates = [r for r in records if r["split"] == split and class_id in r["classes"]]
            canvas = np.full((cell_h, cell_w, 3), 245, dtype=np.uint8)
            if candidates:
                sample = rng.choice(candidates)
                image = cv2.imread(str(sample["image_path"]))
                if image is not None:
                    overlay = image.copy()
                    for obj in sample["objects"]:
                        pts = np.array(obj["points"], dtype=np.float32).round().astype(np.int32)
                        color = colors[obj["class_id"] % len(colors)]
                        cv2.fillPoly(overlay, [pts], color)
                        cv2.polylines(image, [pts], True, color, 2, cv2.LINE_AA)
                    image = cv2.addWeighted(overlay, 0.25, image, 0.75, 0)
                    h, w = image.shape[:2]
                    scale = min((cell_w - 20) / w, (cell_h - 40) / h)
                    resized = cv2.resize(image, (max(1, int(w * scale)), max(1, int(h * scale))))
                    x = (cell_w - resized.shape[1]) // 2
                    y = 32 + (cell_h - 32 - resized.shape[0]) // 2
                    canvas[y:y + resized.shape[0], x:x + resized.shape[1]] = resized
                    title = f"{split} | target class {class_id} | {sample['image_path'].name[:38]}"
                else:
                    title = f"{split} | image unreadable"
            else:
                title = f"{split} | class {class_id}: no sample"
            cv2.putText(canvas, title, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (20, 20, 20), 1, cv2.LINE_AA)
            row.append(canvas)
        cells.append(row)
    if cells:
        sheet = np.vstack([np.hstack(row) for row in cells])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), sheet)


def audit(yaml_path: Path, report_dir: Path) -> dict[str, Any]:
    if not yaml_path.exists():
        raise FileNotFoundError(f"Data YAML tidak ditemukan: {yaml_path}")
    config, base, names = read_config(yaml_path)
    issues: list[str] = []
    if not names:
        issues.append("data.yaml tidak memiliki daftar names/classes")
    if len(names) != 2:
        issues.append(f"Ditemukan {len(names)} kelas; proyek ini diharapkan memakai 2 kelas")
    expected_names = {0: "biji_normal", 1: "biji_berkulit_tanduk"}
    if names and names != expected_names:
        issues.append(f"Nama/ID kelas berbeda dari rencana: {names}")

    split_paths: dict[str, Path] = {}
    for split in SPLITS:
        key = "val" if split == "val" else split
        raw_split = config.get(key)
        if not raw_split:
            issues.append(f"data.yaml tidak mendefinisikan split '{key}'")
            continue
        split_paths[split] = resolve_split(base, raw_split)
        if not split_paths[split].exists():
            issues.append(f"Folder {split} tidak ditemukan: {split_paths[split]}")

    split_summary: dict[str, Any] = {}
    records: list[dict[str, Any]] = []
    hashes_by_split: dict[str, dict[str, str]] = defaultdict(dict)
    for split, images_dir in split_paths.items():
        image_paths = sorted(p for p in images_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
        labels_dir = images_dir.parent / "labels" if images_dir.name.lower() == "images" else None
        label_paths = sorted(labels_dir.rglob("*.txt")) if labels_dir and labels_dir.exists() else []
        object_counts: Counter[int] = Counter()
        photo_counts: Counter[int] = Counter()
        mixed = 0
        missing_labels: list[str] = []
        empty_labels: list[str] = []
        invalid_labels: list[dict[str, Any]] = []
        unreadable_images: list[str] = []
        split_records: list[dict[str, Any]] = []
        for image_path in image_paths:
            image = cv2.imread(str(image_path))
            if image is None:
                unreadable_images.append(str(image_path))
                continue
            height, width = image.shape[:2]
            label_path = label_path_for(image_path, images_dir)
            objects, row_issues = parse_label(label_path, width, height, names)
            if not label_path.exists():
                missing_labels.append(str(image_path))
            elif not objects:
                empty_labels.append(str(label_path))
            if row_issues and row_issues != ["label_missing"]:
                invalid_labels.append({"label": str(label_path), "issues": row_issues})
            present = {obj["class_id"] for obj in objects}
            for obj in objects:
                object_counts[obj["class_id"]] += 1
            for class_id in present:
                photo_counts[class_id] += 1
            if len(present) > 1:
                mixed += 1
            record = {
                "split": split,
                "image_path": image_path,
                "label_path": label_path,
                "objects": objects,
                "classes": present,
            }
            split_records.append(record)
            try:
                hashes_by_split[sha256(image_path)][split] = str(image_path)
            except OSError as exc:
                issues.append(f"Gagal membaca file untuk hash: {image_path} ({exc})")
        if labels_dir and labels_dir.exists():
            image_label_pairs = {label_path_for(p, images_dir).resolve() for p in image_paths}
            orphan_labels = [str(p) for p in label_paths if p.resolve() not in image_label_pairs]
        else:
            orphan_labels = []
        split_summary[split] = {
            "images": len(image_paths),
            "labels": len(label_paths),
            "objects_by_class": {str(i): object_counts.get(i, 0) for i in names},
            "photos_by_class": {str(i): photo_counts.get(i, 0) for i in names},
            "mixed_class_images": mixed,
            "images_missing_labels": len(missing_labels),
            "empty_labels": len(empty_labels),
            "orphan_labels": len(orphan_labels),
            "unreadable_images": len(unreadable_images),
            "invalid_label_files": invalid_labels,
            "examples": {
                "missing_labels": missing_labels[:10],
                "empty_labels": empty_labels[:10],
                "orphan_labels": orphan_labels[:10],
                "unreadable_images": unreadable_images[:10],
            },
        }
        records.extend(split_records)

    duplicate_hashes = [
        {"sha256": digest, "paths": paths}
        for digest, paths in hashes_by_split.items()
        if len(paths) > 1
    ]
    for split in ("train", "val", "test"):
        if split not in split_summary:
            continue
        if split_summary[split]["images_missing_labels"]:
            issues.append(f"{split}: ada gambar tanpa label yang cocok")
        if split_summary[split]["orphan_labels"]:
            issues.append(f"{split}: ada label tanpa gambar yang cocok")
        if split_summary[split]["invalid_label_files"]:
            issues.append(f"{split}: ada format anotasi yang perlu diperiksa")
        if split_summary[split]["empty_labels"]:
            issues.append(f"{split}: ada label kosong; pastikan memang gambar tanpa objek")
        for class_id, class_name in names.items():
            if split_summary[split]["photos_by_class"].get(str(class_id), 0) == 0:
                issues.append(f"{split}: tidak ada foto kelas '{class_name}'")
    if duplicate_hashes:
        issues.append("Ada file gambar yang identik tersebar di lebih dari satu split")
    if sum(v.get("mixed_class_images", 0) for v in split_summary.values()) == 0:
        issues.append("Belum ada foto yang memuat kedua kelas sekaligus")
    if "test" in split_summary:
        for class_id, class_name in names.items():
            count = split_summary["test"]["objects_by_class"].get(str(class_id), 0)
            if count < 50:
                issues.append(f"Test: kelas '{class_name}' hanya memiliki {count} objek; metrik per kelas dapat kurang stabil (50 bukan syarat baku)")

    report = {
        "data_yaml": str(yaml_path.resolve()),
        "dataset_root": str(base),
        "class_names": {str(k): v for k, v in names.items()},
        "splits": split_summary,
        "identical_images_across_splits": duplicate_hashes,
        "issues_to_review": issues,
    }
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / "dataset_audit.json"
    report_path.write_text(json.dumps(json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    make_annotation_preview(records, sorted(names), report_dir / "annotation_preview.png")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Periksa struktur dan anotasi dataset YOLO segmentation.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_YAML, help="Lokasi data.yaml")
    parser.add_argument("--reports", type=Path, default=Path(__file__).parent / "reports", help="Folder laporan")
    args = parser.parse_args()
    report = audit(args.data, args.reports)
    print(f"Dataset root : {report['dataset_root']}")
    print(f"Kelas        : {report['class_names']}")
    for split, info in report["splits"].items():
        print(f"\n{split.upper()}: {info['images']} foto, {info['labels']} label, {info['mixed_class_images']} foto campuran")
        for class_id, class_name in report["class_names"].items():
            print(f"  {class_name}: {info['photos_by_class'][class_id]} foto, {info['objects_by_class'][class_id]} objek")
        print(f"  label hilang: {info['images_missing_labels']}; anotasi kosong: {info['empty_labels']}; file gambar rusak: {info['unreadable_images']}")
    print("\nCatatan pemeriksaan:")
    if report["issues_to_review"]:
        for item in report["issues_to_review"]:
            print(f"  - {item}")
    else:
        print("  Tidak ditemukan masalah struktur dasar.")
    print(f"\nLaporan JSON: {args.reports / 'dataset_audit.json'}")
    print(f"Pratinjau anotasi: {args.reports / 'annotation_preview.png'}")


if __name__ == "__main__":
    main()
