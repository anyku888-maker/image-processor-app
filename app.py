import io
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import streamlit as st
from PIL import Image

from core.processors import (
    apply_convolution,
    calc_psnr,
    detect_faces,
    rgb_to_yuv_channels,
)

for _font in ("Microsoft JhengHei", "Noto Sans CJK TC", "PingFang TC", "Arial Unicode MS"):
    if any(f.name == _font for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.sans-serif"] = [_font, "DejaVu Sans"]
        break
plt.rcParams["axes.unicode_minus"] = False

st.set_page_config(
    page_title="影像處理工作室",
    page_icon="🎨",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.35rem;
        padding-bottom: 2.5rem;
        max-width: 1360px;
    }
    .hero-card {
        background: radial-gradient(circle at top right, rgba(56, 189, 248, 0.22), transparent 45%),
                    linear-gradient(135deg, #0f172a 0%, #1e293b 55%, #090d16 100%);
        border: 1px solid rgba(148, 163, 184, 0.22);
        border-radius: 18px;
        padding: 1.6rem 1.9rem;
        margin-bottom: 1.4rem;
        box-shadow: 0 18px 40px rgba(2, 6, 23, 0.45);
    }
    .hero-badge {
        display: inline-block;
        font-size: 0.78rem;
        font-weight: 600;
        color: #7dd3fc;
        background: rgba(56, 189, 248, 0.14);
        border: 1px solid rgba(56, 189, 248, 0.35);
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        margin-bottom: 0.65rem;
    }
    .hero-card h1 {
        margin: 0 0 0.4rem 0;
        font-size: 2rem;
        font-weight: 700;
        color: #f8fafc;
        letter-spacing: 0.02em;
    }
    .hero-card p {
        margin: 0;
        color: #cbd5e1;
        font-size: 0.98rem;
    }
    .panel-card {
        background: rgba(15, 23, 42, 0.72);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 16px;
        padding: 1rem 1.15rem;
        margin-bottom: 1rem;
        box-shadow: 0 10px 24px rgba(2, 6, 23, 0.28);
    }
    [data-testid="stMetric"] {
        background: rgba(15, 23, 42, 0.85);
        border: 1px solid rgba(56, 189, 248, 0.22);
        border-radius: 14px;
        padding: 0.9rem 1.1rem;
    }
    [data-testid="stMetricLabel"] {
        color: #94a3b8 !important;
    }
    [data-testid="stMetricValue"] {
        color: #f8fafc !important;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.5rem;
        background: rgba(15, 23, 42, 0.65);
        padding: 0.35rem;
        border-radius: 14px;
        border: 1px solid rgba(148, 163, 184, 0.15);
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 10px;
        padding: 0.55rem 1.15rem;
        font-weight: 600;
        color: #cbd5e1;
    }
    .stTabs [aria-selected="true"] {
        background: rgba(56, 189, 248, 0.18) !important;
        color: #f8fafc !important;
    }
    img {
        border-radius: 12px;
        border: 1px solid rgba(148, 163, 184, 0.16);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

KERNELS = {
    "原圖恆等 (Identity)": np.array([[0, 0, 0], [0, 1, 0], [0, 0, 0]], dtype=np.float32),
    "銳化 (Sharpen)": np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32),
    "邊緣偵測 (Edge Detect)": np.array([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]], dtype=np.float32),
    "方框模糊 3x3 (Box Blur)": np.ones((3, 3), dtype=np.float32) / 9.0,
    "浮雕 (Emboss)": np.array([[-2, -1, 0], [-1, 1, 1], [0, 1, 2]], dtype=np.float32),
    "自訂 3x3 卷積核": None,
}


def make_sample_image() -> np.ndarray:
    h, w = 360, 540
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = xx / max(w - 1, 1)
    ny = yy / max(h - 1, 1)

    r = np.clip(35 + 175 * (1 - nx) + 35 * np.sin(ny * np.pi), 0, 255)
    g = np.clip(45 + 145 * ny + 45 * np.cos(nx * np.pi * 2), 0, 255)
    b = np.clip(80 + 165 * nx + 25 * (1 - ny), 0, 255)
    img = np.stack([r, g, b], axis=-1).astype(np.uint8)

    # 加入幾何色塊與邊框，方便觀察銳化、模糊與邊緣偵測差異
    img[65:165, 75:195] = (248, 250, 252)
    img[115:255, 225:335] = (15, 23, 42)
    img[185:305, 365:475] = (56, 189, 248)
    for y in range(60, 310, 28):
        img[y : y + 3, 55:495] = (226, 232, 240)
    return img


def plot_histogram(img_rgb: np.ndarray, title: str):
    fig, ax = plt.subplots(figsize=(5.4, 2.4))
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#0b1120")
    for idx, (col, label) in enumerate((("#f87171", "R"), ("#4ade80", "G"), ("#38bdf8", "B"))):
        hist, _ = np.histogram(img_rgb[:, :, idx].ravel(), bins=256, range=(0, 256))
        ax.plot(hist, color=col, linewidth=1.4, label=label, alpha=0.95)
        ax.fill_between(range(256), hist, color=col, alpha=0.12)
    ax.set_xlim(0, 255)
    ax.set_title(title, fontsize=10, fontweight="bold", color="#f1f5f9", pad=8)
    ax.set_xlabel("像素強度 (0-255)", fontsize=8.5, color="#94a3b8")
    ax.set_ylabel("像素數量", fontsize=8.5, color="#94a3b8")
    ax.tick_params(colors="#94a3b8", labelsize=8)
    ax.legend(loc="upper right", frameon=False, fontsize=8, ncol=3, labelcolor="#e2e8f0")
    ax.grid(alpha=0.18, linestyle="--", color="#64748b")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("bottom", "left"):
        ax.spines[spine].set_color("#334155")
    fig.tight_layout()
    return fig


def to_png_bytes(img_rgb: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(img_rgb).save(buf, format="PNG")
    return buf.getvalue()


st.markdown(
    """
    <div class="hero-card">
        <div class="hero-badge">Computer Vision Workbench</div>
        <h1>🎨 影像處理工作室</h1>
        <p>整合 2D 卷積與 PSNR/MSE 量化分析、RGB / YUV 通道拆解，以及 Haar 人臉偵測與結果匯出。</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("### 📥 影像輸入")
    uploaded = st.file_uploader("上傳圖片（PNG / JPG / BMP）", type=["png", "jpg", "jpeg", "bmp"])
    use_sample = st.checkbox("使用內建範例圖", value=uploaded is None)

    if uploaded is not None and not use_sample:
        src = np.array(Image.open(uploaded).convert("RGB"))
        source_label = uploaded.name
    else:
        src = make_sample_image()
        source_label = "內建幾何漸層範例圖"

    h, w, c = src.shape
    st.divider()
    st.markdown("### ℹ️ 影像資訊")
    st.markdown(f"- **來源**：{source_label}")
    st.markdown(f"- **解析度**：`{w} × {h} px`")
    st.markdown(f"- **通道數**：`{c}`（RGB）")

tab_conv, tab_color, tab_face = st.tabs(
    ["🧮 2D 卷積與 PSNR", "🌈 RGB / YUV 通道", "🙂 人臉偵測"]
)

with tab_conv:
    ctrl_left, ctrl_right = st.columns([3, 1])
    with ctrl_left:
        kernel_name = st.selectbox("選擇卷積核預設", list(KERNELS.keys()))
    with ctrl_right:
        show_hist = st.toggle("顯示 RGB 直方圖", value=True)

    if kernel_name == "自訂 3x3 卷積核":
        st.caption("調整 3×3 權重矩陣並即時套用：")
        defaults = [[0.0, -1.0, 0.0], [-1.0, 5.0, -1.0], [0.0, -1.0, 0.0]]
        grid = []
        for r in range(3):
            cols = st.columns(3)
            row = [
                cols[k].number_input(
                    f"({r},{k})",
                    value=defaults[r][k],
                    step=0.5,
                    key=f"k_{r}_{k}",
                    label_visibility="collapsed",
                )
                for k in range(3)
            ]
            grid.append(row)
        kernel = np.array(grid, dtype=np.float32)
    else:
        kernel = KERNELS[kernel_name]

    processed = apply_convolution(src, kernel)
    mse_val = float(np.mean((src.astype(np.float64) - processed.astype(np.float64)) ** 2))
    psnr_val = calc_psnr(src, processed)

    m1, m2, m3 = st.columns(3)
    m1.metric("PSNR (dB)", "∞" if np.isinf(psnr_val) else f"{psnr_val:.2f}")
    m2.metric("MSE 均方誤差", f"{mse_val:.2f}")
    m3.metric("卷積核總和", f"{float(np.sum(kernel)):.2f}")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="panel-card">', unsafe_allow_html=True)
        st.image(src, caption="原始影像", use_container_width=True)
        if show_hist:
            st.pyplot(plot_histogram(src, "原圖 RGB 直方圖"), use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
    with col2:
        st.markdown('<div class="panel-card">', unsafe_allow_html=True)
        st.image(processed, caption=f"處理後影像（{kernel_name}）", use_container_width=True)
        if show_hist:
            st.pyplot(plot_histogram(processed, "處理後 RGB 直方圖"), use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    st.download_button(
        "⬇️ 下載處理後 PNG",
        data=to_png_bytes(processed),
        file_name="filtered.png",
        mime="image/png",
        type="primary",
    )

with tab_color:
    st.markdown('<div class="panel-card">', unsafe_allow_html=True)
    st.markdown("#### RGB 通道")
    r1, r2, r3 = st.columns(3)
    r1.image(src[:, :, 0], caption="R 紅色通道", clamp=True, use_container_width=True)
    r2.image(src[:, :, 1], caption="G 綠色通道", clamp=True, use_container_width=True)
    r3.image(src[:, :, 2], caption="B 藍色通道", clamp=True, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="panel-card">', unsafe_allow_html=True)
    st.markdown("#### YUV 通道")
    y, u, v = rgb_to_yuv_channels(src)
    c1, c2, c3 = st.columns(3)
    c1.image(y, caption="Y 亮度通道", clamp=True, use_container_width=True)
    c2.image(u, caption="U 色度通道", clamp=True, use_container_width=True)
    c3.image(v, caption="V 色度通道", clamp=True, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

with tab_face:
    p1, p2 = st.columns(2)
    scale = p1.slider("縮放比例 (Scale Factor)", 1.05, 1.5, 1.1, 0.05)
    neighbors = p2.slider("鄰近門檻 (Min Neighbors)", 1, 10, 5)

    face_img, count = detect_faces(src, scale_factor=scale, min_neighbors=neighbors)

    if count > 0:
        st.success(f"成功偵測到 {count} 張人臉。")
    else:
        st.info("未偵測到人臉。可上傳含正面人臉的照片，或調低「鄰近門檻」後再試。")

    st.markdown('<div class="panel-card">', unsafe_allow_html=True)
    st.image(face_img, caption=f"偵測結果（共 {count} 張人臉）", use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

    st.download_button(
        "⬇️ 下載偵測結果 PNG",
        data=to_png_bytes(face_img),
        file_name="faces.png",
        mime="image/png",
        type="primary",
    )
