"""Streamlit web demo UI for BTXRD bone tumor & cancer detection."""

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
    "benign": "Benign (Tumor Jinak)",
    "malignant": "Malignant (Kanker Ganas)",
}

STATUS_BADGE_CONFIG: dict[str, dict[str, str]] = {
    "normal": {
        "label": "Normal (Tidak Terdeteksi Tumor)",
        "bg": "#E8F5E9",
        "border": "#2E7D32",
        "text": "#1B5E20",
        "detail": "Tidak ditemukan indikasi lesi tumor tulang di atas ambang confidence.",
    },
    "benign": {
        "label": "Benign (Indikasi Tumor Jinak)",
        "bg": "#FFF3E0",
        "border": "#FB8C00",
        "text": "#E65100",
        "detail": "Terdeteksi lesi yang mengarah pada tumor tulang jinak.",
    },
    "malignant": {
        "label": "Malignant (Indikasi Kanker Ganas)",
        "bg": "#FFEBEE",
        "border": "#E53935",
        "text": "#B71C1C",
        "detail": "Prioritas klinis: terdeteksi indikasi tumor tulang ganas.",
    },
}


def load_eval_metrics(metrics_path: Path = DEFAULT_METRICS_PATH) -> dict[str, Any] | None:
    """Load evaluation summary JSON if present and valid, otherwise return None."""
    path = Path(metrics_path)
    try:
        raw = path.read_text(encoding="utf-8")
        data = json.loads(raw)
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


def _render_sidebar(default_threshold: float, metrics: dict[str, Any] | None) -> tuple[float, float]:
    """Render inference controls and evaluation metrics summary in the sidebar."""
    with st.sidebar:
        st.header("Pengaturan Inferensi")
        conf_threshold = st.slider(
            "Confidence Threshold",
            min_value=0.05,
            max_value=0.95,
            value=min(0.95, max(0.05, default_threshold)),
            step=0.05,
            help="Ambang batas minimum skor keyakinan deteksi bounding box.",
        )
        iou_threshold = st.slider(
            "IoU Threshold (NMS)",
            min_value=0.10,
            max_value=0.90,
            value=0.45,
            step=0.05,
            help="Ambang overlap Non-Maximum Suppression untuk menggabungkan box ganda.",
        )

        st.divider()
        st.subheader("Ringkasan Evaluasi Model")
        if metrics is None:
            st.info(
                "Metrik evaluasi belum tersedia (`runs/eval/metrics.json` tidak ditemukan). "
                "Threshold default menggunakan 0.25."
            )
            return conf_threshold, iou_threshold

        opt_conf = metrics.get("optimal_conf_threshold")
        if isinstance(opt_conf, (int, float)) and not isinstance(opt_conf, bool):
            st.caption(f"Threshold optimal (validasi): **{float(opt_conf):.2f}**")

        det = metrics.get("btxrd_detection") or {}
        if det:
            st.markdown("**BTXRD Test — Deteksi Objek**")
            c1, c2 = st.columns(2)
            c1.metric("mAP@50", f"{det.get('map50', 0.0):.1%}")
            c2.metric("mAP@50-95", f"{det.get('map50_95', 0.0):.1%}")
            c3, c4 = st.columns(2)
            c3.metric("Box Precision", f"{det.get('box_precision', 0.0):.1%}")
            c4.metric("Box Recall", f"{det.get('box_recall', 0.0):.1%}")

        cls = metrics.get("btxrd_classification") or {}
        if cls:
            st.markdown("**BTXRD Test — Klasifikasi 3-Kelas**")
            mal_recall = (cls.get("per_class") or {}).get("malignant", {}).get("recall", 0.0)
            c1, c2 = st.columns(2)
            c1.metric("Accuracy", f"{cls.get('accuracy', 0.0):.1%}")
            c2.metric("Macro-F1", f"{cls.get('macro_f1', 0.0):.1%}")
            st.metric("Malignant Recall", f"{mal_recall:.1%}")

        ext = metrics.get("roboflow_external") or {}
        if ext:
            st.markdown("**Uji Eksternal Roboflow (2-Kelas)**")
            c1, c2 = st.columns(2)
            c1.metric("Accuracy", f"{ext.get('accuracy', 0.0):.1%}")
            c2.metric("Macro-F1", f"{ext.get('macro_f1', 0.0):.1%}")

    return conf_threshold, iou_threshold


def _render_status_badge(status: str, max_confidence: float, num_detections: int) -> None:
    """Render color-coded clinical triage badge (green/orange/red)."""
    cfg = STATUS_BADGE_CONFIG.get(status, STATUS_BADGE_CONFIG["normal"])
    conf_note = (
        f"Confidence tertinggi: <strong>{max_confidence:.1%}</strong> ({num_detections} deteksi)"
        if num_detections > 0
        else "0 deteksi di atas threshold"
    )
    st.markdown(
        f"""
        <div style="
            background-color: {cfg['bg']};
            border-left: 6px solid {cfg['border']};
            padding: 14px 18px;
            border-radius: 6px;
            margin: 12px 0 18px 0;
        ">
            <div style="color: {cfg['text']}; font-size: 1.2rem; font-weight: 700;">
                Status Triase: {cfg['label']}
            </div>
            <div style="color: #212121; margin-top: 4px; font-size: 0.95rem;">
                {cfg['detail']} &mdash; {conf_note}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _select_image_source() -> tuple[bytes | Path | None, str | None]:
    """Render file uploader and optional BTXRD test sample selector."""
    uploaded_file = st.file_uploader(
        "Unggah Citra Rontgen Tulang (PNG/JPG/JPEG/BMP/WEBP)",
        type=["png", "jpg", "jpeg", "bmp", "webp"],
    )

    samples = list_sample_images(DEFAULT_TEST_IMAGES_DIR, limit=12)
    sample_names = ["(Tidak memilih sampel)"] + [p.name for p in samples]
    selected_name = st.selectbox(
        "Atau pilih contoh citra uji BTXRD (opsional)",
        options=sample_names,
        index=0,
    )

    if uploaded_file is not None:
        return uploaded_file.getvalue(), uploaded_file.name

    if selected_name != "(Tidak memilih sampel)":
        chosen = next((p for p in samples if p.name == selected_name), None)
        if chosen is not None:
            return chosen, chosen.name

    return None, None


def render_app() -> None:
    """Render the full Streamlit web demo application."""
    st.set_page_config(
        page_title="Deteksi Tumor & Kanker Tulang (BTXRD + YOLO11)",
        layout="wide",
    )

    st.title("Deteksi Tumor & Kanker Tulang dari Citra Rontgen")
    st.caption(
        "Model YOLO11s terlatih pada dataset BTXRD dengan prioritas triase klinis "
        "(Malignant > Benign > Normal)."
    )
    st.warning(
        "**Disclaimer:** Untuk edukasi & prototipe, bukan alat diagnosis medis. "
        "Konsultasikan setiap temuan radiologi dengan dokter spesialis terkait."
    )

    metrics = load_eval_metrics(DEFAULT_METRICS_PATH)
    default_threshold = load_default_threshold(DEFAULT_METRICS_PATH)
    conf_threshold, iou_threshold = _render_sidebar(default_threshold, metrics)

    image_source, source_label = _select_image_source()
    if image_source is None:
        st.info("Unggah gambar rontgen tulang atau pilih sampel uji di atas untuk memulai analisis.")
        return

    try:
        model = _get_cached_model(str(DEFAULT_WEIGHTS_PATH))
    except FileNotFoundError as exc:
        st.error(
            f"Bobot model tidak ditemukan: {exc}. "
            "Jalankan `uv run python -m src.train` terlebih dahulu untuk melatih model."
        )
        return

    try:
        rgb_image = open_rgb_image(image_source)
        result = predict_image(model, rgb_image, conf=conf_threshold, iou=iou_threshold)
    except (ValueError, TypeError) as exc:
        st.error(
            f"Gagal memproses gambar '{source_label or 'input'}': {exc}. "
            "Pastikan file berupa citra rontgen yang valid dan tidak rusak."
        )
        return

    _render_status_badge(result.status, result.max_confidence, len(result.detections))

    col_orig, col_pred = st.columns(2)
    with col_orig:
        st.subheader("Citra Asli")
        st.image(rgb_image, caption=source_label, width="stretch")

    with col_pred:
        st.subheader("Visualisasi Deteksi")
        annotated = draw_detections(rgb_image, result.detections)
        st.image(
            annotated,
            caption="Merah: Malignant (#E53935) | Oranye: Benign (#FB8C00)",
            width="stretch",
        )

    st.subheader("Tabel Deteksi Bounding Box")
    rows = format_detections_table(result.detections)
    if rows:
        st.dataframe(rows, width="stretch", hide_index=True)
    else:
        st.info("Tidak ada bounding box tumor yang terdeteksi di atas confidence threshold saat ini.")


if __name__ == "__main__":
    render_app()
