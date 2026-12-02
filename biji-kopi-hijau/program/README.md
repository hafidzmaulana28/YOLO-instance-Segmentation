# Program Segmentasi Biji Kopi Hijau

Program Python untuk memeriksa dataset YOLO segmentation, melatih model dua kelas, mengevaluasi hasil, dan mencoba prediksi melalui halaman web sederhana.

## Penempatan folder

Ekstrak seluruh isi paket program ke `D:\biji-kopi-hijau\program`. Dataset tetap berada di `D:\biji-kopi-hijau\dataset`; jangan taruh script program di dalam folder train/valid/test. Susunan akhirnya:

```text
D:\biji-kopi-hijau\
├── dataset\
│   ├── train\
│   ├── valid\
│   ├── test\
│   └── data.yaml
└── program\
    ├── train.py
    ├── evaluate.py
    ├── predict.py
    ├── app.py
    └── ...
```

## Yang dikerjakan program

- `audit_dataset.py`: menghitung foto dan objek per kelas, memeriksa kecocokan gambar-label, format poligon, gambar yang memuat dua kelas, gambar identik lintas split, dan membuat pratinjau anotasi.
- `train.py`: fine-tuning model YOLO11n-seg pralatih pada dataset.
- `evaluate.py`: menghitung metrik box dan mask untuk validation atau test.
- `predict.py`: memprediksi satu gambar atau satu folder dan menyimpan gambar bertanda, ringkasan CSV, serta detail prediksi.
- `app.py`: halaman lokal untuk mengunggah gambar dan melihat hasil.

## Persiapan di Windows dan VS Code

Gunakan Python yang sudah terpasang. Pada komputer ini terdeteksi Python 3.14.7, sehingga tidak perlu meminta launcher mencari Python 3.11. Jika di komputer lain tersedia beberapa versi, Python 3.11 atau 3.12 juga bisa dipakai. Pilih interpreter virtual environment project ini di VS Code.

```powershell
cd "D:\biji-kopi-hijau\program"
python --version
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Jika `python --version` juga tidak dikenali, lihat daftar interpreter yang terpasang dengan `py -0p`, lalu buat environment memakai path `python.exe` yang ditampilkan, contohnya `"D:\Python314\python.exe" -m venv .venv`.

Jika PowerShell menolak aktivasi environment, jalankan perintah berikut sekali pada terminal itu, lalu aktifkan lagi:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

## 1. Periksa dataset sebelum training

```powershell
python audit_dataset.py --data "D:\biji-kopi-hijau\dataset\data.yaml"
```

Program membuat `reports/dataset_audit.json` dan `reports/annotation_preview.png`. Buka gambar pratinjau untuk memastikan poligon mengikuti biji. Audit struktur tidak bisa memastikan secara otomatis bahwa label kelasnya benar secara visual; periksa juga beberapa gambar satu per satu.

Konfigurasi `data.yaml` yang diperiksa saat paket ini dibuat menunjuk ke folder dataset D: dan memakai kelas:

```yaml
path: D:/biji-kopi-hijau/dataset
train: train/images
val: valid/images
test: test/images
names:
  0: biji_normal
  1: biji_berkulit_tanduk
```

## 2. Latih model

```powershell
python train.py --data "D:\biji-kopi-hijau\dataset\data.yaml" --epochs 100 --imgsz 640 --batch 4
```

Model terbaik disimpan di `runs/kopi_yolo11n_seg/weights/best.pt`. Bobot pralatih YOLO11n-seg akan diunduh otomatis jika belum ada. Jika komputer hanya memakai CPU, proses training bisa lama. Dataset tidak disalin atau diubah oleh program.

## 3. Lihat hasil selama pengembangan

Gunakan validation untuk mengecek perubahan model:

```powershell
python evaluate.py --weights "runs\kopi_yolo11n_seg\weights\best.pt" --data "D:\biji-kopi-hijau\dataset\data.yaml" --split val
```

Laporan metrik disimpan di `reports/metrics_val.json`. Setelah model final dipilih, evaluasi test satu kali:

```powershell
python evaluate.py --weights "runs\kopi_yolo11n_seg\weights\best.pt" --data "D:\biji-kopi-hijau\dataset\data.yaml" --split test --name final
```

Lihat metrik per kelas, terutama `mask.map50`, `mask.map`, precision/recall, confusion matrix, dan gambar hasil validasi di folder `runs`. Nilai test dipakai sebagai hasil akhir; jangan gunakan test berulang kali untuk memilih parameter.

## 4. Coba satu gambar atau folder gambar

```powershell
python predict.py --weights "runs\kopi_yolo11n_seg\weights\best.pt" --source "D:\folder-uji\foto-kopi.jpg"
```

Hasil tersimpan dalam folder `predictions`: gambar bertanda mask dan label, `ringkasan_gambar.csv`, dan `detail_prediksi.csv`. Untuk satu folder, isi `--source` dengan alamat folder tersebut.

## 5. Jalankan halaman aplikasi

```powershell
streamlit run app.py
```

Halaman lokal akan terbuka di browser. Unggah gambar dan atur batas confidence untuk melihat hasil. Nilai confidence yang lebih rendah biasanya menampilkan lebih banyak prediksi, termasuk kemungkinan prediksi keliru.

## Cara menilai apakah hasilnya sudah baik

Tidak ada nilai yang menjamin model "maksimal" untuk semua gambar. Gunakan hasil validation untuk memperbaiki model, lalu ukur hasil akhir pada test. Perhatikan metrik mask untuk bentuk segmentasi dan metrik per kelas agar kelemahan kelas normal atau berkulit tanduk tidak tertutup oleh nilai rata-rata. Buka juga prediksi yang salah: kesalahan label, mask yang meleset, foto terlalu gelap/jauh, atau latar yang berbeda dapat membutuhkan perbaikan yang berbeda.

Saat audit dataset sebelumnya, belum ada foto campuran dua kelas. Ini tidak mencegah training, tetapi jika aplikasi akan menerima gambar dengan kedua kelas dalam satu frame, tambahkan contoh seperti itu di train, validation, dan test.
