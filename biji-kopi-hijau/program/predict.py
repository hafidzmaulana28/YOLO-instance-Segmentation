from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

import cv2
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description="Segmentasi dan klasifikasi biji kopi pada gambar.")
    parser.add_argument("--weights", type=Path, required=True, help="Lokasi best.pt")
    parser.add_argument("--source", required=True, help="File gambar atau folder gambar")
    parser.add_argument("--conf", type=float, default=0.25, help="Batas confidence 0 sampai 1")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="")
    parser.add_argument("--output", type=Path, default=ROOT / "predictions")
    args = parser.parse_args()

    weights = args.weights.resolve()
    source = Path(args.source).resolve()
    if not weights.exists():
        raise FileNotFoundError(f"Bobot model tidak ditemukan: {weights}")
    if not source.exists():
        raise FileNotFoundError(f"Gambar/folder tidak ditemukan: {source}")
    if not 0 <= args.conf <= 1:
        raise ValueError("Nilai --conf harus berada antara 0 dan 1.")

    model = YOLO(str(weights))
    kwargs = {"source": str(source), "conf": args.conf, "imgsz": args.imgsz, "verbose": False}
    if args.device:
        kwargs["device"] = args.device
    results = model.predict(**kwargs)
    output_dir = args.output.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    detail_rows: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []

    for result in results:
        counts: Counter[str] = Counter()
        image_name = Path(result.path).name
        boxes = result.boxes
        if boxes is not None:
            for box in boxes:
                class_id = int(box.cls.item())
                class_name = result.names.get(class_id, str(class_id))
                confidence = float(box.conf.item())
                counts[class_name] += 1
                xyxy = [float(v) for v in box.xyxy[0].tolist()]
                detail_rows.append({
                    "image": image_name,
                    "class_id": class_id,
                    "class_name": class_name,
                    "confidence": round(confidence, 5),
                    "x1": round(xyxy[0], 2),
                    "y1": round(xyxy[1], 2),
                    "x2": round(xyxy[2], 2),
                    "y2": round(xyxy[3], 2),
                })
        plot = result.plot()
        out_name = f"{Path(image_name).stem}_hasil.jpg"
        cv2.imwrite(str(output_dir / out_name), plot)
        summary_rows.append({
            "image": image_name,
            "normal": counts.get("biji_normal", 0),
            "berkulit_tanduk": counts.get("biji_berkulit_tanduk", 0),
            "total": sum(counts.values()),
            "hasil_gambar": out_name,
        })
        print(f"{image_name}: normal={counts.get('biji_normal', 0)}, berkulit_tanduk={counts.get('biji_berkulit_tanduk', 0)}")

    for filename, rows, fields in (
        ("ringkasan_gambar.csv", summary_rows, ["image", "normal", "berkulit_tanduk", "total", "hasil_gambar"]),
        ("detail_prediksi.csv", detail_rows, ["image", "class_id", "class_name", "confidence", "x1", "y1", "x2", "y2"]),
    ):
        with (output_dir / filename).open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    print(f"\nGambar beranotasi dan CSV tersimpan di: {output_dir}")


if __name__ == "__main__":
    main()
