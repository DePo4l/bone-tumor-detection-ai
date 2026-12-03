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

# 3. Latih model YOLO11s
uv run python -m src.train --data data\yolo_btxrd\data.yaml

# 4. Evaluasi model & kalibrasi threshold optimal
uv run python -m src.evaluate --weights runs\detect\bone_cancer\weights\best.pt --dataset-dir data\yolo_btxrd --output-dir runs\eval

# 5. Jalankan demo web Streamlit
uv run streamlit run app.py

# 6. Jalankan seluruh unit tests
uv run pytest -v
```

Untuk menambahkan evaluasi eksternal Roboflow pada langkah ke-4, sertakan argumen `--roboflow-test <path_ke_folder_test>`.

## Ringkasan Hasil Evaluasi

Hasil terekam di `runs/eval/metrics.json` menggunakan bobot `runs/detect/bone_cancer/weights/best.pt` dan confidence threshold optimal `0.10` (dikalibrasi pada split validasi 561 citra dengan target `malignant recall >= 0.80`; tercapai `0.8431` pada validasi):

### 1. BTXRD Test — Deteksi Objek

| Metrik | Nilai |
| --- | --- |
| mAP@50 | 0.5354 (53.5%) |
| mAP@50-95 | 0.2550 (25.5%) |
| Box Precision | 0.6185 (61.8%) |
| Box Recall | 0.5025 (50.3%) |

### 2. BTXRD Test — Klasifikasi Triase 3-Kelas (563 Citra)

- **Accuracy:** `0.7833` (78.3%)
- **Macro-F1:** `0.7435` (74.3%)

| Kelas | Precision | Recall | F1-Score | Support |
| --- | --- | --- | --- | --- |
| `normal` | 0.8157 | 0.8475 | 0.8313 | 282 |
| `benign` | 0.7905 | 0.7249 | 0.7563 | 229 |
| `malignant` | 0.6000 | 0.6923 | 0.6429 | 52 |

### 3. Uji Eksternal Roboflow — Klasifikasi 2-Kelas (872 Citra)

- **Accuracy:** `0.7041` (70.4%)
- **Macro-F1:** `0.7031` (70.3%)

| Kelas | Precision | Recall | F1-Score | Support |
| --- | --- | --- | --- | --- |
| `normal` | 0.7638 | 0.6824 | 0.7208 | 488 |
| `cancer` | 0.6445 | 0.7318 | 0.6854 | 384 |

Plot matriks konfusi tersimpan di `runs/eval/confusion_matrix_btxrd.png` dan `runs/eval/confusion_matrix_roboflow.png`.
