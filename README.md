# Bone Cancer Detection AI (BTXRD + YOLO11)

> **Disclaimer Medis:** Proyek ini dibuat **untuk edukasi & prototipe riset, bukan alat diagnosis medis**. Hasil prediksi AI tidak menggantikan pemeriksaan dokter spesialis radiologi atau ortopedi.

Sistem deteksi tumor dan kanker tulang dari citra rontgen (*X-ray*) berbasis Ultralytics **YOLO11s** yang dilatih pada dataset **BTXRD**, dengan prioritas triase klinis **3 kelas** (`malignant > benign > normal`) dan antarmuka web **Streamlit**.

## Arsitektur Singkat

- **Detektor Objek (`yolo11s`)**: mendeteksi 2 kelas bounding box (`0: benign`, `1: malignant`) dengan citra `normal` sebagai *background samples* (file label `.txt` kosong).
- **Triase Klinis Terpusat (`src/inference.py`)**: satu modul inferensi bersama untuk evaluasi dan web UI, menerapkan prioritas keselamatan `malignant > benign > normal`, normalisasi gambar 16-bit/grayscale/RGBA ke RGB, serta pewarnaan bounding box (`#E53935` merah untuk `malignant`, `#FB8C00` oranye untuk `benign`).
- **Web Demo (`app.py`)**: antarmuka Streamlit berbahasa Indonesia untuk mengunggah citra X-ray atau memilih sampel uji, mengatur confidence/IoU threshold, melihat status triase, membandingkan citra asli vs overlay bounding box, serta menampilkan ringkasan metrik evaluasi.

## Struktur Direktori

```text
D:\KULIAH\AI\
├── Photo\                       # Dataset mentah (read-only, tidak dimodifikasi)
│   └── BTXRD\BTXRD\
└── bone-cancer-ai\              # Direktori proyek ini
    ├── app.py                   # Aplikasi web Streamlit
    ├── pyproject.toml           # Konfigurasi uv & dependensi Python 3.13
    ├── src\
    │   ├── prepare_data.py      # Konversi LabelMe BTXRD -> format YOLO + split manifest
    │   ├── train.py             # Pelatihan YOLO11s (CUDA 12.8 / CPU fallback)
    │   ├── evaluate.py          # Kalibrasi threshold + evaluasi BTXRD & Roboflow
    │   └── inference.py         # Inferensi, triase klinis, dan visualisasi bounding box
    ├── tests\                   # Unit & integration tests (pytest)
    ├── data\yolo_btxrd\         # Dataset hasil preparasi (images/, labels/, data.yaml)
    └── runs\                    # Bobot model (runs/detect/...) & hasil evaluasi (runs/eval/)
```

## Panduan Cepat (Quickstart)

Jalankan semua perintah dari dalam `D:\KULIAH\AI\bone-cancer-ai\`:

```powershell
# 1. Sinkronisasi environment Python 3.13 + dependensi (CUDA 12.8 PyTorch)
uv sync

# 2. Siapkan dataset BTXRD ke format YOLO
uv run python -m src.prepare_data --btxrd-dir ..\Photo\BTXRD\BTXRD --output-dir data\yolo_btxrd

# 3. Latih model YOLO11s (untuk RAM 8 GB gunakan --batch 8 --workers 0 --cache disk)
uv run python -m src.train --data data\yolo_btxrd\data.yaml

# 3b. (Opsional) Fine-tuning lanjutan 30 epoch dengan augmentasi scale/zoom lebih kuat (v1.1)
uv run python -m src.train --weights runs\detect\bone_cancer\weights\best.pt --name bone_cancer_ft --epochs 30 --patience 12 --batch 8 --workers 0 --scale 0.6 --lr0 0.002 --cos-lr --cache disk

# 4. Evaluasi model & kalibrasi threshold optimal
uv run python -m src.evaluate --weights runs\detect\bone_cancer\weights\best.pt --dataset-dir data\yolo_btxrd --output-dir runs\eval

# 5. Jalankan demo web Streamlit
uv run streamlit run app.py

# 6. Jalankan seluruh unit tests
uv run pytest -v
```

Untuk menambahkan evaluasi eksternal Roboflow pada langkah ke-4, sertakan argumen `--roboflow-test <path_ke_folder_test>`.

## Ringkasan Hasil Evaluasi (v1.1 Fine-Tuned)

Hasil terekam di `runs/eval/metrics.json` menggunakan bobot `runs/detect/bone_cancer/weights/best.pt` (60 epoch baseline + 30 epoch fine-tuning `scale=0.6`, `cos_lr=True`) dan confidence threshold optimal `0.15` (dikalibrasi pada split validasi 561 citra):

### 1. BTXRD Test — Deteksi Objek

| Metrik | Nilai |
| --- | --- |
| mAP@50 | 0.5254 (52.5%) |
| mAP@50-95 | 0.2528 (25.3%) |
| Box Precision | 0.6036 (60.4%) |
| Box Recall | 0.5055 (50.6%) |

### 2. BTXRD Test — Klasifikasi Triase 3-Kelas (563 Citra)

- **Accuracy:** `0.8259` (82.6%, naik +4.3% dari v1.0)
- **Macro-F1:** `0.7854` (78.5%, naik +4.2% dari v1.0)

| Kelas | Precision | Recall | F1-Score | Support |
| --- | --- | --- | --- | --- |
| `normal` | 0.8129 | 0.9397 | 0.8717 | 282 |
| `benign` | 0.8777 | 0.7205 | 0.7914 | 229 |
| `malignant` | 0.7143 | 0.6731 | 0.6931 | 52 |

### 3. Uji Eksternal Roboflow — Klasifikasi 2-Kelas (872 Citra)

- **Accuracy:** `0.7878` (78.8%, naik +8.4% dari v1.0)
- **Macro-F1:** `0.7826` (78.3%, naik +8.0% dari v1.0)

| Kelas | Precision | Recall | F1-Score | Support |
| --- | --- | --- | --- | --- |
| `normal` | 0.7919 | 0.8422 | 0.8163 | 488 |
| `cancer` | 0.7819 | 0.7188 | 0.7490 | 384 |

Plot matriks konfusi tersimpan di `runs/eval/confusion_matrix_btxrd.png` dan `runs/eval/confusion_matrix_roboflow.png`.
