# Spesifikasi Desain: Bone Cancer Detection AI (BTXRD + YOLO11)

**Tanggal:** 2026-12-03  
**Lokasi Proyek:** `D:\KULIAH\AI\bone-cancer-ai\` (setara dengan `D:\KULIAH\AI\Photo\`)  
**Target Hardware:** NVIDIA GeForce RTX 3050 6GB Laptop GPU, Python 3.13 (`uv`)

---

## 1. Tujuan & Batasan

- **Tujuan:** Membangun sistem AI end-to-end untuk tugas kuliah / portofolio yang mampu mendeteksi lokasi tumor tulang (bounding box) pada citra X-ray dan mengklasifikasikan status gambar ke dalam 3 kelas klinis: **Normal**, **Benign (Tumor Jinak)**, dan **Malignant (Kanker Ganas)**.
- **Ruang Lingkup Output:**
  1. Pipeline persiapan data reproducible dari dataset **BTXRD**.
  2. Pipeline training model deteksi objek **YOLO11s** di GPU lokal.
  3. Pipeline evaluasi komprehensif (deteksi mAP + klasifikasi 3-kelas + uji generalisasi lintas-dataset opsional pada **Roboflow `test`**).
  4. Demo web lokal interaktif menggunakan **Streamlit**.
  5. Unit & smoke test otomatis menggunakan **pytest**.
- **Batasan & Disclaimer Medis:** Proyek ini murni untuk edukasi, riset, dan portofolio — **bukan** perangkat medis dan tidak boleh digunakan untuk diagnosis klinis.
- **Prinsip Desain:** Satu model tunggal (minim kompleksitas, tanpa konflik antar-model), satu tanggung jawab per modul, dan folder dataset asli `D:\KULIAH\AI\Photo\` bersifat *read-only* (tidak dimodifikasi).

---

## 2. Struktur Direktori

```text
D:\KULIAH\AI\
├── Photo/                              # Dataset asli (read-only)
│   ├── BTXRD/BTXRD/
│   │   ├── dataset.xlsx                # 3.746 baris metadata & label klinis
│   │   ├── images/                     # 3.746 gambar X-ray (.jpeg/.jpg)
│   │   └── Annotations/                # 1.867 file JSON format LabelMe
│   └── test/                           # 872 gambar Roboflow + _classes.csv (uji eksternal)
└── bone-cancer-ai/                     # Repositori proyek AI (terpisah, setara Photo/)
    ├── docs/superpowers/specs/         # Dokumen spesifikasi desain
    ├── data/yolo_btxrd/                # Output konversi dataset format YOLO (di-ignore git)
    │   ├── images/{train,val,test}/
    │   ├── labels/{train,val,test}/
    │   ├── data.yaml
    │   └── split_manifest.csv          # Rekam jejak split & ground-truth 3-kelas
    ├── src/
    │   ├── __init__.py
    │   ├── prepare_data.py             # Parse BTXRD -> split stratified + label YOLO
    │   ├── train.py                    # Training YOLO11s di GPU
    │   ├── inference.py                # Modul prediksi bersama (model, triage, overlay)
    │   └── evaluate.py                 # Evaluasi BTXRD (mAP + 3-kelas) & Roboflow eksternal
    ├── tests/
    │   ├── test_prepare_data.py
    │   └── test_inference.py
    ├── runs/                           # Bobot best.pt & hasil evaluasi (di-ignore git)
    ├── app.py                          # Demo web Streamlit
    ├── pyproject.toml                  # Dependensi Python 3.13 via uv
    ├── .gitignore
    └── README.md
```

---

## 3. Data & Pipeline Persiapan (`src/prepare_data.py`)

### 3.1 Karakteristik Dataset BTXRD
Hasil inspeksi langsung terhadap `../Photo/BTXRD/BTXRD/`:
- Total citra: **3.746** (0 gambar hilang).
- Distribusi kelas gambar (`dataset.xlsx`):
  - `normal`: **1.879** (0 file anotasi — diperlakukan sebagai background/negative sample).
  - `benign` (tumor jinak): **1.525**.
  - `malignant` (kanker ganas): **342** (297 osteosarcoma + 45 other mt).
- Setiap gambar tumor memiliki tepat 1 file JSON LabelMe dengan minimal 1 bentuk `rectangle` (`ann_no_rect=0`).
- Seluruh label `rectangle` terpetakan bersih tanpa ambiguitas:
  - `malignant` (class ID `1`): `osteosarcoma`, `other mt`
  - `benign` (class ID `0`): `osteochondroma`, `multiple osteochondromas`, `simple bone cyst`, `giant cell tumor`, `osteofibroma`, `synovial osteochondroma`, `other bt`
- Edge case terdeteksi: terdapat **2 kotak** dengan koordinat terbalik (`x1 > x2` atau `y1 > y2`).

### 3.2 Aturan Konversi & Split
1. **Normalisasi Bounding Box (`labelme_rect_to_yolo`):**
   - Ambil hanya shape dengan `shape_type == "rectangle"`.
   - Hitung `x_min, x_max = sorted([x1, x2])` dan `y_min, y_max = sorted([y1, y2])`.
   - Clamp koordinat piksel ke `[0, width]` dan `[0, height]`.
   - Konversi ke format YOLO ternormalisasi: `xc = ((x_min + x_max) / 2) / width`, `yc = ((y_min + y_max) / 2) / height`, `bw = (x_max - x_min) / width`, `bh = (y_max - y_min) / height`.
   - Lewati kotak degenerat jika `bw <= 0` atau `bh <= 0`.
2. **Label File YOLO:**
   - Gambar tumor: 1 baris per kotak `"{class_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}"`.
   - Gambar normal: file `.txt` kosong (0 byte).
3. **Stratified Split:**
   - Rasio: **70% train / 15% val / 15% test** dengan `random_state=42`, terstratifikasi pada label tingkat gambar (`normal`, `benign`, `malignant`).
   - Output `split_manifest.csv` menyimpan `image_id, split, image_label, num_boxes` untuk menjamin keterlacakan evaluasi.
4. **Penempatan File Gambar:**
   - Gunakan `os.link` (NTFS hardlink) dari `../Photo/BTXRD/BTXRD/images/` ke `data/yolo_btxrd/images/{split}/` agar hemat ~1 GB disk dan instan; otomatis fallback ke `shutil.copy2` jika berbeda drive/filesystem.
5. **Konfigurasi `data.yaml`:**
   - Menunjuk path absolut ke `data/yolo_btxrd`, `train: images/train`, `val: images/val`, `test: images/test`, `names: {0: benign, 1: malignant}`.

---

## 4. Pipeline Training (`src/train.py`)

- **Model Base:** `yolo11s.pt` (Ultralytics pretrained COCO, ~9.4M parameter — optimal untuk VRAM 6GB).
- **Konfigurasi Default (dapat diubah via argumen CLI):**
  - `data`: `data/yolo_btxrd/data.yaml`
  - `epochs`: `60`
  - `patience`: `15` (early stopping berbasis mAP validasi)
  - `imgsz`: `640`
  - `batch`: `16`
  - `amp`: `True` (mixed precision FP16 untuk RTX 3050)
  - `device`: otomatis `"0"` jika `torch.cuda.is_available()` else `"cpu"`
  - `workers`: `4` (aman di Windows dengan guard `if __name__ == "__main__":`)
  - `seed`: `42`
  - `project`: `runs/detect`, `name`: `bone_cancer`, `exist_ok`: `True`
- **Augmentasi Ramah Citra X-Ray:**
  - `hsv_h=0.0`, `hsv_s=0.0` (X-ray grayscale — tidak perlu pergeseran warna), `hsv_v=0.2` (variasi kecerahan/eksposur X-ray)
  - `degrees=10.0`, `translate=0.1`, `scale=0.3`, `fliplr=0.5`, `flipud=0.0`
- **Output Utama:** `runs/detect/bone_cancer/weights/best.pt` serta grafik kurva loss & mAP bawaan Ultralytics.

---

## 5. Modul Inferensi Bersama (`src/inference.py`)

Satu modul tunggal yang digunakan oleh `evaluate.py` dan `app.py` agar logika klasifikasi dan rendering selalu identik.

### 5.1 Struktur Data & Fungsi Publik
- `Detection` (dataclass): `class_id: int`, `class_name: str` (`"benign"` | `"malignant"`), `confidence: float`, `bbox: tuple[float, float, float, float]` (`x1, y1, x2, y2` piksel).
- `PredictionResult` (dataclass): `status: str` (`"normal"` | `"benign"` | `"malignant"`), `max_confidence: float`, `detections: list[Detection]`.
- `load_model(weights_path: Path) -> YOLO`: Validasi keberadaan file bobot; melempar `FileNotFoundError` dengan pesan instruksi training jika tidak ada.
- `classify_detections(detections: list[Detection]) -> tuple[str, float]`:
  - Jika ada ≥1 deteksi `malignant` → `("malignant", max confidence di antara kotak malignant)`.
  - Else jika ada ≥1 deteksi `benign` → `("benign", max confidence di antara kotak benign)`.
  - Else → `("normal", 0.0)`.
- `predict_image(model, image: Image.Image | Path, conf: float = 0.25, iou: float = 0.45) -> PredictionResult`:
  - Membuka gambar (jika path), memvalidasi & mengonversi ke mode `"RGB"` (menangani grayscale 1-channel, 16-bit, maupun RGBA).
  - Menjalankan inferensi YOLO dengan `conf` dan `iou`, mem-parse kotak hasil, dan memanggil `classify_detections`.
- `draw_detections(image: Image.Image, detections: list[Detection]) -> Image.Image`:
  - Menggambar bounding box + label teks (`"Malignant 0.87"` / `"Benign 0.74"`) pada salinan gambar RGB menggunakan Pillow (`ImageDraw`).
  - Warna konsisten: **merah `#E53935`** untuk `malignant`, **oranye `#FB8C00`** untuk `benign`.

### 5.2 Penanganan Error
- Format file bukan gambar atau file korup → melempar `ValueError` yang ditangkap bersih oleh UI/CLI.
- Bobot `best.pt` belum ada → pesan jelas meminta user menjalankan `uv run python src/train.py`.

---

## 6. Pipeline Evaluasi (`src/evaluate.py`)

1. **Tuning Threshold di `val` Split:**
   - Menjalankan inferensi sekali di `val` split pada confidence rendah (`conf=0.05`) lalu mengevaluasi kandidat threshold `0.10, 0.15, ..., 0.70` di memori (cepat, tanpa inferensi ulang).
   - Kriteria pemilihan: memaksimalkan **Macro-F1 3-kelas** di antara kandidat yang memiliki `malignant recall >= 0.80`; jika tidak ada kandidat mencapai `0.80`, pilih kandidat dengan `malignant recall` tertinggi (tie-break: Macro-F1 tertinggi).
2. **Evaluasi Akhir di BTXRD `test` Split (menggunakan threshold terpilih):**
   - **Deteksi:** menjalankan `model.val(data=..., split="test")` untuk mendapatkan `mAP@50`, `mAP@50-95`, box Precision, dan box Recall.
   - **Klasifikasi 3-kelas (`normal`, `benign`, `malignant`):** menghitung Accuracy, Macro-F1, Precision/Recall/F1 per kelas (khususnya **Malignant Sensitivity/Recall**), serta menyimpan heatmap `runs/eval/confusion_matrix_btxrd.png`.
3. **Uji Generalisasi Eksternal Opsional (`--roboflow-test ../Photo/test`):**
   - Membaca `../Photo/test/_classes.csv` (872 gambar, ground truth `cancer` vs `normal`).
   - Memetakan prediksi model: `benign` atau `malignant` → `cancer`, `normal` → `normal`.
   - Menghitung Accuracy, Precision, Recall, F1, dan menyimpan `runs/eval/confusion_matrix_roboflow.png`.
4. **Ringkasan Terstruktur:**
   - Menyimpan seluruh hasil evaluasi dan `optimal_conf_threshold` ke `runs/eval/metrics.json`.

---

## 7. Demo Web Lokal (`app.py` — Streamlit)

- **Header & Disclaimer:** Judul aplikasi + kotak peringatan jelas (*"Untuk edukasi & prototipe, bukan alat diagnosis medis"*).
- **Sidebar:**
  - Slider `Confidence Threshold` (`0.05`–`0.90`, default membaca `optimal_conf_threshold` dari `runs/eval/metrics.json` jika ada, else `0.25`).
  - Ringkasan metrik model terakhir (jika `runs/eval/metrics.json` tersedia).
- **Area Utama:**
  - Komponen upload gambar (`jpg`, `jpeg`, `png`, `webp`) + opsional pemilih sampel cepat dari `data/yolo_btxrd/images/test/` (jika folder sudah tersedia).
  - Setelah gambar dipilih, tampilkan **status prediksi utama** dengan warna kode klinis:
    - Hijau: **Normal (Tidak Terdeteksi Tumor)**
    - Oranye: **Benign (Indikasi Tumor Jinak)**
    - Merah: **Malignant (Indikasi Kanker Ganas)**
  - Layout **2 kolom**: X-ray Asli di kiri, Hasil Deteksi Bounding Box di kanan.
  - Tabel detail tiap deteksi: nomor, kelas (`Benign`/`Malignant`), skor confidence (%), dan koordinat kotak `(x1, y1, x2, y2)`.
- **Caching:** Model dimuat sekali melalui `@st.cache_resource` agar prediksi berulang instan.

---

## 8. Pengujian (`tests/`)

Dijalankan via `uv run pytest`:
- **`tests/test_prepare_data.py`:**
  - Konversi kotak LabelMe normal → nilai `(xc, yc, bw, bh)` presisi.
  - Penanganan kotak terbalik (`x1 > x2` / `y1 > y2`) dan clamping koordinat di luar batas gambar.
  - Mapping seluruh 9 subtipe BTXRD → hanya `0` (`benign`) atau `1` (`malignant`), plus error untuk label tak dikenal.
  - Validasi stratified split: total data terjaga, tidak ada kebocoran `image_id` antar train/val/test, dan ketiga kelas hadir di semua split.
- **`tests/test_inference.py`:**
  - Aturan triage `classify_detections`: kosong → `normal`, hanya `benign` → `benign`, hanya `malignant` → `malignant`, campuran `benign + malignant` → `malignant` (prioritas keselamatan klinis).
  - `draw_detections` menghasilkan gambar RGB berukuran sama tanpa memutasi input asli.
  - Error handling: `load_model` pada path tidak ada melempar `FileNotFoundError`; gambar korup melempar `ValueError`.
