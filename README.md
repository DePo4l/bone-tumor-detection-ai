# Bone Tumor & Cancer Detection AI (BTXRD + YOLO11)

> **Disclaimer Medis:** Proyek ini dibuat **untuk edukasi, riset, dan portofolio — bukan alat diagnosis medis**. Hasil prediksi AI tidak menggantikan pemeriksaan dokter spesialis radiologi atau ortopedi.

Sistem deteksi tumor dan kanker tulang dari citra rontgen (*X-ray*) berbasis Ultralytics **YOLO11s** yang dilatih pada dataset **BTXRD**, dengan prioritas triase klinis **3 kelas** (`Malignant > Benign > Normal`), **Class-Agnostic NMS**, dan antarmuka web **Streamlit** yang sederhana.

---

## Prasyarat

Pastikan perangkat sudah memiliki:

1. **Git** — [git-scm.com](https://git-scm.com/downloads)
2. **Python 3.13** (`>=3.13, <3.14`) — [python.org](https://www.python.org/downloads/)
3. **`uv`** (manajer environment & paket Python) — install sekali jika belum ada:
   - **Windows (PowerShell):**
     ```powershell
     powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
     ```
   - **macOS / Linux:**
     ```bash
     curl -LsSf https://astral.sh/uv/install.sh | sh
     ```
4. **Hardware:** GPU NVIDIA (CUDA) disarankan untuk training & inferensi cepat, tetapi aplikasi tetap otomatis berjalan di **CPU** jika GPU tidak tersedia.

---

## Cara Instalasi & Pakai (Langsung Pakai Model Terlatih `v1.1.0`)

Ikuti 4 langkah ini jika ingin **langsung mencoba aplikasi deteksi** tanpa perlu melatih ulang model dari awal.

### 1. Clone Repositori

```powershell
git clone https://github.com/DePo4l/bone-tumor-detection-ai.git
cd bone-tumor-detection-ai
```

### 2. Install Dependensi

```powershell
uv sync --python 3.13
```

*(Perintah ini otomatis membuat virtual environment `.venv` dan memasang PyTorch, Ultralytics YOLO11, Streamlit, serta seluruh dependensi proyek.)*

### 3. Unduh Model Terlatih (`best.pt`) & Metrik Evaluasi (`metrics.json`)

Unduh dari [GitHub Release v1.1.0](https://github.com/DePo4l/bone-tumor-detection-ai/releases/tag/v1.1.0) atau langsung jalankan perintah berikut dari dalam folder proyek:

- **Windows (PowerShell):**
  ```powershell
  New-Item -ItemType Directory -Force -Path runs\detect\bone_cancer\weights, runs\eval | Out-Null
  Invoke-WebRequest -Uri "https://github.com/DePo4l/bone-tumor-detection-ai/releases/download/v1.1.0/best.pt" -OutFile "runs\detect\bone_cancer\weights\best.pt"
  Invoke-WebRequest -Uri "https://github.com/DePo4l/bone-tumor-detection-ai/releases/download/v1.1.0/metrics.json" -OutFile "runs\eval\metrics.json"
  ```

- **macOS / Linux:**
  ```bash
  mkdir -p runs/detect/bone_cancer/weights runs/eval
  curl -L "https://github.com/DePo4l/bone-tumor-detection-ai/releases/download/v1.1.0/best.pt" -o runs/detect/bone_cancer/weights/best.pt
  curl -L "https://github.com/DePo4l/bone-tumor-detection-ai/releases/download/v1.1.0/metrics.json" -o runs/eval/metrics.json
  ```

### 4. Jalankan Aplikasi Web

```powershell
uv run streamlit run app.py
```

Browser akan otomatis terbuka di **http://localhost:8501**.

### Cara Menggunakan Aplikasi

1. Klik **Unggah foto X-ray tulang** (format `JPG`, `JPEG`, `PNG`, `BMP`, atau `WEBP`) — atau pilih dari dropdown contoh jika dataset uji lokal tersedia.
2. AI langsung menampilkan:
   - **Kartu Status Triase:** Hijau (**Normal**), Oranye (**Benign / Tumor Jinak**), atau Merah (**Malignant / Kanker Ganas**).
   - **Visualisasi Bounding Box** lokasi area curiga pada citra X-ray.
3. Centang **Bandingkan gambar asli** jika ingin melihat citra mentah dan hasil deteksi berdampingan.
4. Buka **Detail Deteksi** untuk melihat tabel kelas, skor confidence, dan koordinat kotak.
5. Buka **Pengaturan & Info Model** untuk menggeser **Confidence Threshold** (geser ke kiri agar lebih sensitif untuk skrining awal, atau ke kanan agar lebih ketat mengurangi salah deteksi).
6. Scroll ke bagian bawah halaman untuk melihat **Ringkasan Performa & Persentase Keberhasilan Model**.
7. Untuk **mematikan server**, klik jendela terminal dan tekan **`Ctrl + C`**.

---

## (Opsional) Membuat Aplikasi Online Sementara dari Laptop

Jika ingin membagikan link HTTPS sementara (misalnya untuk presentasi/demo ke dosen atau dibuka dari HP) menggunakan [Cloudflare Tunnel (`cloudflared`)](https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/):

1. **Terminal 1** — jalankan Streamlit:
   ```powershell
   uv run streamlit run app.py --server.port 8501 --server.headless true --server.fileWatcherType none
   ```
2. **Terminal 2** — buka tunnel publik:
   ```powershell
   cloudflared tunnel --url http://localhost:8501
   ```
3. Bagikan URL `https://xxxx.trycloudflare.com` yang muncul di Terminal 2. Tekan **`Ctrl + C`** di kedua terminal untuk mematikan akses online.

---

## (Opsional) Melatih & Mengevaluasi Model dari Nol

Jika ingin mereproduksi seluruh pipeline training menggunakan dataset **BTXRD** (dan uji eksternal **Roboflow**):

1. Siapkan folder dataset mentah (read-only) sejajar dengan folder proyek, misalnya `..\Photo\BTXRD\BTXRD\` (berisi `dataset.xlsx`, `images/`, dan `Annotations/`) serta opsional `..\Photo\test\` (Roboflow `_classes.csv`).
2. Jalankan pipeline lengkap dari dalam folder proyek:

```powershell
# 1. Konversi anotasi LabelMe BTXRD -> format YOLO (stratified split 70/15/15)
uv run python -m src.prepare_data --btxrd-dir ..\Photo\BTXRD\BTXRD --output-dir data\yolo_btxrd

# 2. Training awal YOLO11s 60 epoch
#    Catatan: untuk laptop RAM 8 GB, tambahkan --batch 8 --workers 0 --cache disk
uv run python -m src.train --data data\yolo_btxrd\data.yaml

# 3. (Opsional) Fine-tuning lanjutan 30 epoch dengan augmentasi zoom lebih kuat (v1.1)
uv run python -m src.train --weights runs\detect\bone_cancer\weights\best.pt --name bone_cancer_ft --epochs 30 --patience 12 --batch 8 --workers 0 --scale 0.6 --lr0 0.002 --cos-lr --cache disk

# 4. Evaluasi resmi (BTXRD Test + uji eksternal Roboflow opsional)
uv run python -m src.evaluate --weights runs\detect\bone_cancer\weights\best.pt --dataset-dir data\yolo_btxrd --output-dir runs\eval --roboflow-test ..\Photo\test

# 5. Jalankan seluruh unit tests (pytest)
uv run pytest -v
```

---

## Arsitektur & Struktur Direktori

- **Detektor Objek (`yolo11s`)**: mendeteksi 2 kelas bounding box (`0: benign`, `1: malignant`) dengan citra `normal` sebagai *background samples* (file label `.txt` kosong).
- **Triase Klinis Terpusat (`src/inference.py`)**: satu modul inferensi bersama untuk evaluasi dan web UI, menerapkan **Class-Agnostic NMS**, prioritas keselamatan `Malignant > Benign > Normal`, normalisasi citra 16-bit/grayscale/RGBA ke RGB, serta pewarnaan bounding box (`#E53935` merah untuk `malignant`, `#FB8C00` oranye untuk `benign`).
- **Web Demo (`app.py`)**: antarmuka Streamlit 1 kolom dengan upload X-ray, visualisasi bounding box, pengaturan threshold + penjelasan detail, dan ringkasan persentase performa di bagian bawah.

```text
bone-tumor-detection-ai/
├── app.py                     # Aplikasi web Streamlit
├── pyproject.toml             # Konfigurasi uv & dependensi Python 3.13
├── src/
│   ├── prepare_data.py        # Konversi LabelMe BTXRD -> format YOLO + split manifest
│   ├── train.py               # Pelatihan & fine-tuning YOLO11s (CUDA / CPU)
│   ├── evaluate.py            # Kalibrasi threshold + evaluasi BTXRD & Roboflow
│   └── inference.py           # Inferensi, Class-Agnostic NMS, triase klinis, & overlay
├── tests/                     # 27+ unit & integration tests (pytest)
├── data/yolo_btxrd/           # Dataset hasil preparasi (di-ignore git)
└── runs/                      # Bobot best.pt & hasil evaluasi metrics.json (di-ignore git)
```

---

## Ringkasan Hasil Evaluasi (v1.1 + Class-Agnostic NMS)

Hasil terekam di `runs/eval/metrics.json` menggunakan bobot `v1.1.0` (`60` epoch baseline + `30` epoch fine-tuning `scale=0.6`, `cos_lr=True`, `agnostic_nms=True`) dengan confidence threshold optimal `0.15` (dikalibrasi pada split validasi 561 citra):

### 1. BTXRD Test — Deteksi Objek (563 Citra)

| Metrik | Nilai |
| --- | --- |
| mAP@50 | `0.5254` (**52,5%**) |
| mAP@50-95 | `0.2528` (**25,3%**) |
| Box Precision | `0.6036` (**60,4%**) |
| Box Recall | `0.5055` (**50,6%**) |

### 2. BTXRD Test — Klasifikasi Triase 3-Kelas (563 Citra)

- **Accuracy:** `0.8313` (**83,1%**, naik +4,8% dari v1.0)
- **Macro-F1:** `0.7937` (**79,4%**, naik +5,0% dari v1.0)

| Kelas | Precision | Recall | F1-Score | Support |
| --- | --- | --- | --- | --- |
| `normal` | 81,3% | **94,0%** | 87,2% | 282 |
| `benign` | 87,6% | 73,8% | **80,1%** | 229 |
| `malignant` | **77,3%** | 65,4% | **70,8%** | 52 |

### 3. Uji Eksternal Roboflow — Klasifikasi 2-Kelas (872 Citra, Zero-Shot)

- **Accuracy:** `0.7878` (**78,8%**, naik +8,4% dari v1.0)
- **Macro-F1:** `0.7826` (**78,3%**, naik +8,0% dari v1.0)

| Kelas | Precision | Recall | F1-Score | Support |
| --- | --- | --- | --- | --- |
| `normal` | 79,2% | 84,2% | 81,6% | 488 |
| `cancer` | 78,2% | 71,9% | 74,9% | 384 |

---

## Troubleshooting Singkat

- **Perintah `uv` tidak dikenali setelah instalasi:** Tutup dan buka ulang terminal, atau jalankan langsung dari `.venv`:
  ```powershell
  .\.venv\Scripts\streamlit.exe run app.py
  ```
- **Port `8501` sudah dipakai aplikasi lain:** Ganti port, misalnya:
  ```powershell
  uv run streamlit run app.py --server.port 8502
  ```
- **Error `Bobot model tidak ditemukan`:** Pastikan file `best.pt` sudah diunduh ke lokasi persis `runs/detect/bone_cancer/weights/best.pt`.
- **Training kena kehabisan RAM di laptop 8 GB:** Gunakan `--batch 8 --workers 0` (atau `--batch 4 --workers 0`).
