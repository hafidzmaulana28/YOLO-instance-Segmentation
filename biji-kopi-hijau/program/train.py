from __future__ import annotations

import argparse
from pathlib import Path

import torch
import yaml
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = Path(r"D:\biji-kopi-hijau\dataset\data.yaml")


def main() -> None:
    parser = argparse.ArgumentParser(description="Latih model YOLO segmentasi biji kopi.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="Lokasi data.yaml")
    parser.add_argument("--model", default="yolo11n-seg.pt", help="Checkpoint segmentasi awal")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--workers", type=int, default=0, help="0 biasanya aman di Windows")
    parser.add_argument("--device", default="", help="Kosong=otomatis, atau isi cpu / 0")
    parser.add_argument("--name", default="kopi_yolo11n_seg")
    parser.add_argument("--project", type=Path, default=ROOT / "runs")
    args = parser.parse_args()

    data_path = args.data.resolve()
    if not data_path.exists():
        raise FileNotFoundError(f"Data YAML tidak ditemukan: {data_path}")
    config = yaml.safe_load(data_path.read_text(encoding="utf-8")) or {}
    if len(config.get("names", {})) != 2:
        raise ValueError("Pastikan data.yaml berisi tepat dua kelas: normal dan berkulit tanduk.")
    if not torch.cuda.is_available():
        print("GPU CUDA tidak terdeteksi. Training akan berjalan di CPU dan dapat memakan waktu lama.")
        print("Untuk mempercepat, jalankan script ini di Google Colab dengan GPU lalu salin best.pt kembali.")

    model = YOLO(args.model)
    train_args = {
        "data": str(data_path),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "workers": args.workers,
        "patience": 20,
        "seed": 42,
        "project": str(args.project.resolve()),
        "name": args.name,
        "plots": True,
        "save": True,
        "verbose": True,
    }
    if args.device:
        train_args["device"] = args.device
    model.train(**train_args)
    print("\nSelesai. Bobot terbaik biasanya tersimpan di:")
    print(args.project.resolve() / args.name / "weights" / "best.pt")


if __name__ == "__main__":
    main()
