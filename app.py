"""Minimal Streamlit web demo UI for BTXRD bone tumor & cancer detection."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import streamlit as st

from src.inference import (
    DEFAULT_WEIGHTS_PATH,
    Detection,
    draw_detections,
    load_model,
    open_rgb_image,
    predict_image,
)

DEFAULT_METRICS_PATH = Path("runs/eval/metrics.json")
DEFAULT_TEST_IMAGES_DIR = Path("data/yolo_btxrd/images/test")
DEFAULT_CONF_THRESHOLD = 0.25
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

CLASS_LABELS: dict[str, str] = {
    "normal": "Normal (Tulang Sehat)",
    "benign": "Benign (Tumor Jinak)",
    "malignant": "Malignant (Kanker Ganas)",
}

STATUS_BADGE_CONFIG: dict[str, dict[str, str]] = {
    "normal": {
        "label": "Normal (Tidak Terdeteksi Tumor)",
        "bg": "#E8F5E9",
        "border": "#2E7D32",
        "text": "#1B5E20",
    },
    "benign": {
        "label": "Benign (Indikasi Tumor Jinak)",
        "bg": "#FFF3E0",
        "border": "#FB8C00",
        "text": "#E65100",
    },
    "malignant": {
        "label": "Malignant (Indikasi Kanker Ganas)",
        "bg": "#FFEBEE",
        "border": "#E53935",
        "text": "#B71C1C",
    },
}


def load_eval_metrics(metrics_path: Path = DEFAULT_METRICS_PATH) -> dict[str, Any] | None:
    """Load evaluation summary JSON if present and valid, otherwise return None."""
    path = Path(metrics_path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def load_default_threshold(metrics_path: Path = DEFAULT_METRICS_PATH) -> float:
    """Read optimal confidence threshold from metrics.json or fall back to 0.25."""
    metrics = load_eval_metrics(metrics_path)
    if metrics is None:
        return DEFAULT_CONF_THRESHOLD

    value = metrics.get("optimal_conf_threshold")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return DEFAULT_CONF_THRESHOLD

    threshold = float(value)
    if not 0.0 <= threshold <= 1.0:
        return DEFAULT_CONF_THRESHOLD
    return threshold


def format_detections_table(detections: list[Detection]) -> list[dict[str, Any]]:
    """Format YOLO Detection objects into Indonesian display rows for Streamlit."""
    rows: list[dict[str, Any]] = []
    for idx, det in enumerate(detections, start=1):
        x1, y1, x2, y2 = det.bbox
        rows.append(
            {
                "No": idx,
                "Kelas": CLASS_LABELS.get(det.class_name, det.class_name.title()),
                "Confidence": f"{det.confidence * 100:.1f}%",
                "Bounding Box (x1, y1, x2, y2)": (
                    f"({round(x1)}, {round(y1)}, {round(x2)}, {round(y2)})"
                ),
            }
        )
    return rows


def format_per_class_table(metrics: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Format per-class BTXRD evaluation metrics into display rows."""
    if not metrics:
        return []
    cls = metrics.get("btxrd_classification") or {}
    per_class = cls.get("per_class") or {}
    rows: list[dict[str, Any]] = []
    for key in ("normal", "benign", "malignant"):
        entry = per_class.get(key)
        if not isinstance(entry, dict):
            continue
        rows.append(
            {
                "Kelas": CLASS_LABELS.get(key, key.title()),
                "Precision": f"{float(entry.get('precision', 0.0)):.1%}",
                "Recall": f"{float(entry.get('recall', 0.0)):.1%}",
                "F1-Score": f"{float(entry.get('f1', 0.0)):.1%}",
                "Jumlah Uji": int(entry.get("support", 0)),
            }
        )
    return rows


def _render_model_performance_section(metrics: dict[str, Any] | None) -> None:
    """Render complete model accuracy & per-class percentages cleanly at the bottom."""
    st.divider()
    st.subheader("Ringkasan Performa & Persentase Keberhasilan Model")

    if not metrics:
        st.info("Data evaluasi (`runs/eval/metrics.json`) belum tersedia.")
        return

    cls = metrics.get("btxrd_classification") or {}
    det = metrics.get("btxrd_detection") or {}
    ext = metrics.get("roboflow_external") or {}
    opt_conf = metrics.get("optimal_conf_threshold")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Akurasi 3-Kelas", f"{float(cls.get('accuracy', 0.0)):.1%}")
    c2.metric("Macro-F1", f"{float(cls.get('macro_f1', 0.0)):.1%}")
    c3.metric("Uji Luar (Roboflow)", f"{float(ext.get('accuracy', 0.0)):.1%}" if ext else "—")
    c4.metric("Lokasi Box (mAP@50)", f"{float(det.get('map50', 0.0)):.1%}")

    b1, b2, b3, b4 = st.columns(4)
    b1.metric("mAP@50-95", f"{float(det.get('map50_95', 0.0)):.1%}")
    b2.metric("Box Precision", f"{float(det.get('box_precision', 0.0)):.1%}")
    b3.metric("Box Recall", f"{float(det.get('box_recall', 0.0)):.1%}")
    b4.metric(
        "Threshold Optimal",
        f"{float(opt_conf):.2f}" if isinstance(opt_conf, (int, float)) and not isinstance(opt_conf, bool) else "0.25",
    )

    per_class_rows = format_per_class_table(metrics)
    if per_class_rows:
        st.markdown(f"**Rincian Per Kelas — BTXRD Test ({int(cls.get('num_images', 0))} foto)**")
        st.dataframe(per_class_rows, width="stretch", hide_index=True)

    if ext:
        ext_pc = ext.get("per_class") or {}
        ext_norm = ext_pc.get("normal") or {}
        ext_can = ext_pc.get("cancer") or {}
        st.caption(
            f"Uji Eksternal Roboflow ({int(ext.get('num_images', 0))} foto, zero-shot): "
            f"Akurasi **{float(ext.get('accuracy', 0.0)):.1%}** • "
            f"Macro-F1 **{float(ext.get('macro_f1', 0.0)):.1%}** • "
            f"Normal Recall **{float(ext_norm.get('recall', 0.0)):.1%}** • "
            f"Cancer Recall **{float(ext_can.get('recall', 0.0)):.1%}**"
        )


def list_sample_images(test_dir: Path, limit: int = 12) -> list[Path]:
    """List up to `limit` sorted image files from test_dir, or [] if missing."""
    directory = Path(test_dir)
    if limit <= 0 or not directory.is_dir():
        return []
    images = [
        p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ]
    return sorted(images, key=lambda p: p.name)[:limit]


@st.cache_resource(show_spinner=False)
def _get_cached_model(weights_path: str) -> Any:
    """Cache loaded YOLO weights across Streamlit reruns."""
    return load_model(Path(weights_path))


def _render_status_badge(status: str, max_confidence: float, num_detections: int) -> None:
    """Render a compact color-coded clinical triage banner."""
    cfg = STATUS_BADGE_CONFIG.get(status, STATUS_BADGE_CONFIG["normal"])
    sub = (
        f"Confidence {max_confidence:.1%} • {num_detections} area terdeteksi"
        if num_detections > 0
        else "Tidak ada lesi di atas threshold"
    )
    st.markdown(
        f"""
        <div style="
            background-color: {cfg['bg']};
            border-left: 5px solid {cfg['border']};
            padding: 12px 16px;
            border-radius: 6px;
            margin: 10px 0 14px 0;
        ">
            <div style="color: {cfg['text']}; font-size: 1.1rem; font-weight: 700;">
                {cfg['label']}
            </div>
            <div style="color: #333333; margin-top: 2px; font-size: 0.9rem;">
                {sub}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _select_image_source() -> tuple[bytes | Path | None, str | None]:
    """Render file uploader with an optional compact BTXRD sample picker."""
    uploaded_file = st.file_uploader(
        "Unggah foto X-ray tulang",
        type=["png", "jpg", "jpeg", "bmp", "webp"],
    )
    if uploaded_file is not None:
        return uploaded_file.getvalue(), uploaded_file.name

    samples = list_sample_images(DEFAULT_TEST_IMAGES_DIR, limit=12)
    if not samples:
        return None, None

    selected = st.selectbox(
        "Atau coba gambar contoh",
        options=["— Pilih sampel uji —"] + [p.name for p in samples],
        index=0,
    )
    chosen = next((p for p in samples if p.name == selected), None)
    return (chosen, chosen.name) if chosen is not None else (None, None)


def render_app() -> None:
    """Render the clean, minimal Streamlit web demo."""
    st.set_page_config(
        page_title="Deteksi Tumor Tulang",
        layout="centered",
        initial_sidebar_state="collapsed",
    )

    st.title("Deteksi Tumor Tulang")
    st.caption(
        "AI deteksi tumor tulang dari X-ray (YOLO11s + BTXRD). "
        "**Disclaimer:** Khusus edukasi & prototipe, bukan alat diagnosis medis."
    )

    metrics = load_eval_metrics(DEFAULT_METRICS_PATH)
    default_threshold = load_default_threshold(DEFAULT_METRICS_PATH)

    image_source, source_label = _select_image_source()

    with st.expander("Pengaturan & Info Model", expanded=False):
        st.markdown("**1. Confidence Threshold (Batas Keyakinan Deteksi)**")
        conf_threshold = st.slider(
            "Confidence Threshold",
            min_value=0.05,
            max_value=0.95,
            value=min(0.95, max(0.05, default_threshold)),
            step=0.05,
            help="Ambang minimal skor keyakinan AI untuk menampilkan kotak deteksi.",
        )
        st.markdown(
            f"""
- **Fungsi:** Menentukan seberapa yakin AI sebelum menandai suatu area tulang sebagai tumor.
- **Geser ke kiri (lebih rendah, misal `0.10–0.15`):** AI lebih **sensitif** — memperkecil risiko tumor/kanker terlewat (cocok untuk skrining awal), namun bisa memunculkan deteksi ragu-ragu (*false positive*).
- **Geser ke kanan (lebih tinggi, misal `0.30–0.50`):** AI lebih **ketat** — hanya menampilkan temuan yang sangat yakin dan menekan alarm palsu pada tulang sehat, namun lesi yang samar berisiko tidak terdeteksi.
- **Nilai bawaan (`{default_threshold:.2f}`):** Dipilih otomatis dari hasil kalibrasi terbaik pada data validasi BTXRD.
            """.strip()
        )

        st.divider()
        st.markdown("**2. Tentang Model & Cara Kerja Triase**")
        st.markdown(
            """
- **Arsitektur:** **YOLO11s** (deteksi objek) yang dilatih pada dataset klinis **BTXRD** (3.746 citra X-ray tulang).
- **Aturan Prioritas Klinis (`Malignant > Benign > Normal`):** Jika pada satu X-ray terdeteksi minimal 1 lesi ganas (**Merah**), status akhir langsung **Malignant**; jika hanya lesi jinak (**Oranye**), status **Benign**; jika tidak ada deteksi di atas threshold, status **Normal**.
- **Class-Agnostic NMS:** Mencegah munculnya dua kotak kelas berbeda yang saling menumpuk pada satu lokasi tumor yang sama.
            """.strip()
        )

        if metrics:
            cls = metrics.get("btxrd_classification") or {}
            det = metrics.get("btxrd_detection") or {}
            ext = metrics.get("roboflow_external") or {}
            mal = (cls.get("per_class") or {}).get("malignant") or {}

            st.divider()
            st.markdown("**3. Performa Evaluasi & Arti Setiap Metrik**")
            st.markdown(
                f"""
- **Akurasi 3-Kelas BTXRD (`{cls.get('accuracy', 0.0):.1%}`):** Persentase citra uji yang status akhirnya (*Normal / Jinak / Ganas*) ditebak tepat oleh AI.
- **Macro-F1 (`{cls.get('macro_f1', 0.0):.1%}`):** Rata-rata keseimbangan *Precision* & *Recall* secara adil di ketiga kelas — penting karena jumlah kasus kanker ganas lebih sedikit daripada jinak/normal.
- **Malignant Recall / Sensitivitas Ganas (`{mal.get('recall', 0.0):.1%}`):** Persentase kasus kanker ganas asli yang berhasil tertangkap AI (semakin tinggi, semakin kecil risiko kanker terlewat).
- **mAP@50 (`{det.get('map50', 0.0):.1%}`):** Tingkat ketepatan **posisi kotak lokasi tumor** dibanding anotasi radiolog pada tumpang-tindih (IoU) minimal 50%.
                """.strip()
            )
            if ext:
                st.markdown(
                    f"- **Uji Eksternal Roboflow (`{ext.get('accuracy', 0.0):.1%}`):** Akurasi pada 872 citra X-ray dari sumber berbeda (tidak pernah dipakai training) untuk menguji daya generalisasi model."
                )

    if image_source is not None:
        try:
            model = _get_cached_model(str(DEFAULT_WEIGHTS_PATH))
        except FileNotFoundError as exc:
            st.error(f"Bobot model tidak ditemukan: {exc}")
            _render_model_performance_section(metrics)
            return

        try:
            rgb_image = open_rgb_image(image_source)
            result = predict_image(model, rgb_image, conf=conf_threshold)
        except (ValueError, TypeError) as exc:
            st.error(f"Gagal memproses gambar '{source_label or 'input'}': {exc}")
            _render_model_performance_section(metrics)
            return

        _render_status_badge(result.status, result.max_confidence, len(result.detections))

        annotated = draw_detections(rgb_image, result.detections)
        compare = st.checkbox("Bandingkan gambar asli", value=False)
        if compare:
            col1, col2 = st.columns(2)
            col1.image(rgb_image, caption="Asli", width="stretch")
            col2.image(annotated, caption="Deteksi (Merah: Ganas | Oranye: Jinak)", width="stretch")
        else:
            st.image(
                annotated,
                caption=f"{source_label} — Merah: Malignant | Oranye: Benign",
                width="stretch",
            )

        rows = format_detections_table(result.detections)
        if rows:
            with st.expander(f"Detail Deteksi ({len(rows)})", expanded=False):
                st.dataframe(rows, width="stretch", hide_index=True)

    _render_model_performance_section(metrics)


if __name__ == "__main__":
    render_app()
