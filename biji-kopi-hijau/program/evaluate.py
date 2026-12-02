from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = Path(r"D:\biji-kopi-hijau\dataset\data.yaml")


def as_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluasi model segmentasi pada validation atau test.")
    parser.add_argument("--weights", type=Path, required=True, help="Lokasi best.pt")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="")
    parser.add_argument("--name", default="evaluation")
    parser.add_argument("--project", type=Path, default=ROOT / "runs")
    args = parser.parse_args()

    weights = args.weights.resolve()
    data_path = args.data.resolve()
    if not weights.exists():
        raise FileNotFoundError(f"Bobot model tidak ditemukan: {weights}")
    if not data_path.exists():
        raise FileNotFoundError(f"Data YAML tidak ditemukan: {data_path}")
    names_raw = (yaml.safe_load(data_path.read_text(encoding="utf-8")) or {}).get("names", {})
    names = names_raw if isinstance(names_raw, list) else {int(k): v for k, v in names_raw.items()}

    model = YOLO(str(weights))
    kwargs = {
        "data": str(data_path),
        "split": args.split,
        "imgsz": args.imgsz,
        "plots": True,
        "project": str(args.project.resolve()),
        "name": f"{args.name}_{args.split}",
        "exist_ok": True,
    }
    if args.device:
        kwargs["device"] = args.device
    metrics = model.val(**kwargs)

    report: dict[str, Any] = {
        "weights": str(weights),
        "split": args.split,
        "metrics": {},
        "mask_map_by_class": {},
    }
    for metric_name, report_name in (("box", "box"), ("seg", "mask")):
        metric_group = getattr(metrics, metric_name, None)
        if metric_group is None:
            continue
        report["metrics"][report_name] = {
            key: as_float(getattr(metric_group, key, None))
            for key in ("map", "map50", "map75", "mp", "mr")
        }
    seg_metrics = getattr(metrics, "seg", None)
    class_maps = getattr(seg_metrics, "maps", []) if seg_metrics is not None else []
    for class_id, value in enumerate(class_maps):
        class_name = names[class_id] if isinstance(names, list) else names.get(class_id, f"class_{class_id}")
        report["mask_map_by_class"][str(class_name)] = as_float(value)

    report_dir = ROOT / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / f"metrics_{args.split}.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\nLaporan tersimpan: {report_path}")
    if args.split == "test":
        print("Catatan: gunakan test sebagai evaluasi akhir. Untuk perubahan model, lihat hasil validation.")


if __name__ == "__main__":
    main()
