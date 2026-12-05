import streamlit as st
from ultralytics import YOLO
from PIL import Image
import pandas as pd
import numpy as np
import io
import os
from datetime import datetime

# 1. PAGE CONFIGURATION

st.set_page_config(
    page_title="PHOTO COFFEE | Coffee Identification System",
    page_icon="☕",
    layout="wide",
    initial_sidebar_state="expanded"
)
MODEL_PATH = "best.pt"
# Confidence tetap, tanpa pengaturan manual pengguna.
CONFIDENCE = 0.40

# 2. CUSTOM CSS

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@500;600;700&display=swap');
:root {
    --bg: #F4F0E8;
    --card: #FFFCF6;
    --dark: #271B15;
    --brown: #79513B;
    --caramel: #C18A56;
    --muted: #8B8177;
    --line: #E5DCCF;
    --green: #667D60;
}
html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}
.stApp {
    background: var(--bg);
    color: var(--dark);
}
header[data-testid="stHeader"] {
    background: transparent;
}
header[data-testid="stHeader"] {
    background: transparent !important;
    visibility: visible !important;
    display: flex !important;
    z-index: 999999 !important;
}

[data-testid="stSidebarCollapsedControl"] {
    display: flex !important;
    visibility: visible !important;
    opacity: 1 !important;
    position: fixed !important;
    top: 0.5rem !important;
    left: 0.5rem !important;
    z-index: 999999 !important;
}
/* SIDEBAR */
section[data-testid="stSidebar"] {
    background: var(--dark);
}
section[data-testid="stSidebar"] * {
    color: #F5EFE6;
}
section[data-testid="stSidebar"] .stRadio label {
    padding: 12px;
    border-radius: 10px;
}
section[data-testid="stSidebar"] .stRadio label:hover {
    background: #3A2B22;
}
/* BRAND */
.brand {
    display: flex;
    align-items: center;
    gap: 13px;
    padding: 10px 5px 35px;
}
.brand-icon {
    width: 45px;
    height: 45px;
    background: var(--caramel);
    border-radius: 12px;
    display: flex;
    justify-content: center;
    align-items: center;
    font-size: 25px;
}
.brand-name {
    font-family: 'Playfair Display', serif;
    font-size: 19px;
    letter-spacing: 1px;
    color: #FFF9F1;
}
.brand-sub {
    font-size: 9px;
    color: #B8A89A;
    letter-spacing: 2px;
    margin-top: 4px;
}
.nav-label {
    color: #9E8C7D;
    font-size: 10px;
    letter-spacing: 2px;
    padding: 10px 5px;
}
/* HEADING */
h1, h2, h3 {
    font-family: 'Playfair Display', serif !important;
    color: var(--dark);
}
h1 {
    font-size: 34px !important;
}
.subtitle {
    color: var(--muted);
    font-size: 14px;
    line-height: 1.7;
    margin-bottom: 25px;
}
/* TOPBAR */
.topbar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 28px;
}
.breadcrumb {
    color: var(--muted);
    font-size: 12px;
}
.top-tag {
    background: #E8E0D4;
    padding: 9px 15px;
    border-radius: 20px;
    font-size: 11px;
    color: var(--brown);
}
/* HERO */
.hero {
    background: linear-gradient(125deg, #38271C, #6A4B34);
    color: #FFF9F1;
    padding: 38px;
    border-radius: 20px;
    margin-bottom: 25px;
}
.hero-tag {
    color: #D5B28C;
    font-size: 11px;
    letter-spacing: 2px;
    margin-bottom: 17px;
}
.hero h2 {
    color: #FFF9F1 !important;
    font-size: 34px;
    margin-bottom: 12px;
}
.hero p {
    color: #D6C7B8;
    font-size: 13px;
    line-height: 1.8;
    max-width: 600px;
}
/* CARD */
.custom-card {
    background: var(--card);
    border: 1px solid var(--line);
    border-radius: 17px;
    padding: 23px;
    margin-bottom: 15px;
}
.metric-label {
    color: var(--muted);
    font-size: 12px;
    margin-bottom: 12px;
}
.metric-value {
    font-size: 27px;
    font-weight: 700;
    color: var(--dark);
}
.metric-foot {
    color: var(--green);
    font-size: 11px;
    margin-top: 9px;
}
.section-title {
    font-family: 'Playfair Display', serif;
    font-size: 22px;
    margin: 25px 0 18px;
}
/* CLASS CARD */
.class-card {
    display: flex;
    align-items: center;
    gap: 15px;
    background: var(--card);
    border: 1px solid var(--line);
    border-radius: 15px;
    padding: 20px;
    margin-bottom: 15px;
}
.coffee-icon {
    width: 53px;
    height: 53px;
    background: #EFE5D7;
    border-radius: 14px;
    display: flex;
    justify-content: center;
    align-items: center;
    font-size: 27px;
}
/* BUTTON */
.stButton > button {
    background: var(--brown);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 12px 18px;
    font-family: 'DM Sans', sans-serif;
    font-weight: 600;
}
.stButton > button:hover {
    background: #5E3C28;
    color: white;
    border: none;
}
/* UPLOADER */
[data-testid="stFileUploader"] {
    background: #FAF7F1;
    border: 2px dashed #D9CBBB;
    border-radius: 15px;
    padding: 20px;
}
/* RESULT */
.result-box {
    background: #F0E8DC;
    border-radius: 14px;
    padding: 22px;
    margin-top: 15px;
}
/* IMAGE */
[data-testid="stImage"] img {
    border-radius: 12px;
}
/* TABLE */
[data-testid="stDataFrame"] {
    background: var(--card);
    border-radius: 12px;
}
/* FOOTER */
.footer {
    border-top: 1px solid var(--line);
    margin-top: 40px;
    padding-top: 20px;
    color: var(--muted);
    font-size: 11px;
}
hr {
    border-color: var(--line);
}
/* RESPONSIVE */
@media(max-width: 700px) {
    h1 {
        font-size: 27px !important;
    }
    .hero {
        padding: 25px;
    }
    .hero h2 {
        font-size: 25px;
    }
    .top-tag {
        display: none;
    }
}
</style>
""", unsafe_allow_html=True)

# 3. LOAD YOLO MODEL

@st.cache_resource
def load_model():
    return YOLO(MODEL_PATH)
if not os.path.exists(MODEL_PATH):
    st.error(
        "File best.pt tidak ditemukan. "
        "Pastikan best.pt berada dalam folder yang sama dengan app.py."
    )
    st.stop()
try:
    model = load_model()
except Exception as e:
    st.error(f"Gagal memuat model: {e}")
    st.stop()

# 4. SESSION STATE

if "history" not in st.session_state:
    st.session_state.history = []
if "current_result" not in st.session_state:
    st.session_state.current_result = None
if "last_upload_id" not in st.session_state:
    st.session_state.last_upload_id = None

# 5. SIDEBAR

with st.sidebar:
    st.markdown("""
    <div class="brand">
        <div class="brand-icon">☕</div>
        <div>
            <div class="brand-name">PHOTO COFFEE</div>
            <div class="brand-sub">COFFEE IDENTIFICATION</div>
        </div>
    </div>
    <div class="nav-label">MAIN MENU</div>
    """, unsafe_allow_html=True)
    page = st.radio(
        "Navigation",
        [
            "Dashboard",
            "Coffee Scanner",
            "Analytics",
            "History",
            "About System"
        ],
        label_visibility="collapsed"
    )
    st.markdown("""
    <br><br>
    <div style="
        border-top:1px solid #49372D;
        padding-top:18px;
        color:#B7A99A;
        font-size:12px;
    ">
        🟢 Web Interface Online
    </div>
    """, unsafe_allow_html=True)

# 6. TOPBAR

st.markdown(f"""
<div class="topbar">
    <div class="breadcrumb">
        PHOTO COFFEE / {page.upper()}
    </div>
    <div class="top-tag">
        COFFEE AI TECHNOLOGY
    </div>
</div>
""", unsafe_allow_html=True)

# 7. DASHBOARD

if page == "Dashboard":
    st.title("Dashboard Overview")
    st.markdown("""
    <p class="subtitle">
        Coffee identification and visual analysis system.
    </p>
    <div class="hero">
        <div class="hero-tag">
            COFFEE IDENTIFICATION SYSTEM
        </div>
        <h2>
            Discover the Identity<br>
            of Your Coffee.
        </h2>
        <p>
            An image-based coffee classification platform designed
            to identify Arabika, Ekselsa, Liberika, and Robusta
            coffee beans through digital image processing
            and computer vision.
        </p>
    </div>
    """, unsafe_allow_html=True)
    col1, col2, col3, col4 = st.columns(4)
    metrics = [
        ("Coffee Varieties", "04", "Supported classes"),
        ("Technology", "YOLOv8", "Deep learning model"),
        ("System", "AI Vision", "Computer vision"),
        ("Interface", "Web App", "Responsive interface")
    ]
    for col, item in zip(
        [col1, col2, col3, col4],
        metrics
    ):
        with col:
            st.markdown(f"""
            <div class="custom-card">
                <div class="metric-label">
                    {item[0]}
                </div>
                <div class="metric-value">
                    {item[1]}
                </div>
                <div class="metric-foot">
                    {item[2]}
                </div>
            </div>
            """, unsafe_allow_html=True)
    st.markdown(
        '<div class="section-title">Coffee Varieties</div>',
        unsafe_allow_html=True
    )
    coffee_classes = [
        ("☕", "Arabika", "Coffea arabica"),
        ("☕", "Ekselsa", "Coffea excelsa"),
        ("☕", "Liberika", "Coffea liberica"),
        ("☕", "Robusta", "Coffea canephora")
    ]
    col1, col2 = st.columns(2)
    for i, item in enumerate(coffee_classes):
        target_col = col1 if i % 2 == 0 else col2
        with target_col:
            st.markdown(f"""
            <div class="class-card">
                <div class="coffee-icon">
                    {item[0]}
                </div>
                <div>
                    <h3>{item[1]}</h3>
                    <p style="color:#8B8177;font-size:11px">
                        {item[2]}
                    </p>
                </div>
            </div>
            """, unsafe_allow_html=True)
    st.markdown(
        '<div class="section-title">System Workflow</div>',
        unsafe_allow_html=True
    )
    workflow = [
        ("STEP 01", "Image Input",
         "Upload coffee bean imagery."),
        ("STEP 02", "Image Processing",
         "Image preparation and feature analysis."),
        ("STEP 03", "Detection",
         "Identification using trained YOLOv8."),
        ("STEP 04", "Visualization",
         "Display detection information.")
    ]
    cols = st.columns(4)
    for col, item in zip(cols, workflow):
        with col:
            st.markdown(f"""
            <div class="custom-card">
                <div style="
                    color:#C18A56;
                    font-size:12px;
                    font-weight:bold;
                    margin-bottom:12px;
                ">
                    {item[0]}
                </div>
                <h4>{item[1]}</h4>
                <p style="
                    color:#8B8177;
                    font-size:11px;
                    line-height:1.7;
                ">
                    {item[2]}
                </p>
            </div>
            """, unsafe_allow_html=True)

# 8. COFFEE SCANNER

elif page == "Coffee Scanner":
    st.title("Coffee Scanner")
    st.markdown("""
    <p class="subtitle">
        Upload a coffee bean image to identify its variety
        using the trained YOLOv8 model.
    </p>
    """, unsafe_allow_html=True)
    st.markdown(
        '<div class="section-title">Upload Coffee Image</div>',
        unsafe_allow_html=True
    )
    uploaded_file = st.file_uploader(
        "Select coffee image",
        type=["jpg", "jpeg", "png"],
        key="coffee_upload"
    )
    if uploaded_file is not None:
        upload_id = (
            uploaded_file.name,
            uploaded_file.size
        )
        if upload_id != st.session_state.last_upload_id:
            st.session_state.current_result = None
            st.session_state.last_upload_id = upload_id
        image = Image.open(uploaded_file).convert("RGB")
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("### Original Image")
            st.image(
                image,
                use_container_width=True
            )
        with col2:
            st.markdown("### Detection Result")
            if st.button(
                "🔍 Analyze Image",
                use_container_width=True
            ):
                try:
                    with st.spinner(
                        "YOLOv8 is analyzing the image..."
                    ):
                        results = model.predict(
                            source=image,
                            conf=CONFIDENCE,
                            save=False,
                            verbose=False
                        )
                        result = results[0]
                        annotated_image = result.plot()
                        annotated_image = annotated_image[:, :, ::-1]
                        boxes = result.boxes
                        detection_data = []
                        if boxes is not None and len(boxes) > 0:
                            for box in boxes:
                                class_id = int(box.cls.item())
                                confidence = float(box.conf.item())
                                class_name = model.names[class_id]
                                coordinates = box.xyxy[0].tolist()
                                detection_data.append({
                                    "Nama Kelas": class_name,
                                    "Confidence (%)": round(
                                        confidence * 100, 2
                                    ),
                                    "X1": round(
                                        coordinates[0], 2
                                    ),
                                    "Y1": round(
                                        coordinates[1], 2
                                    ),
                                    "X2": round(
                                        coordinates[2], 2
                                    ),
                                    "Y2": round(
                                        coordinates[3], 2
                                    )
                                })
                        result_info = {
                            "name": uploaded_file.name,
                            "image": image.copy(),
                            "annotated": annotated_image.copy(),
                            "detections": detection_data,
                            "time": datetime.now().strftime(
                                "%d-%m-%Y %H:%M:%S"
                            ),
                            "total": len(detection_data)
                        }
                        st.session_state.current_result = result_info
                        st.session_state.history.insert(
                            0,
                            result_info
                        )
                        st.session_state.history = (
                            st.session_state.history[:20]
                        )
                except Exception as e:
                    st.error(
                        f"Detection error: {e}"
                    )
            if st.session_state.current_result is not None:
                st.image(
                    st.session_state.current_result["annotated"],
                    use_container_width=True
                )
            else:
                st.info(
                    "Click Analyze Image to start detection."
                )
        # DETECTION INFORMATION
        current = st.session_state.current_result
        if current is not None:
            st.divider()
            st.markdown(
                '<div class="section-title">Detection Information</div>',
                unsafe_allow_html=True
            )
            detections = current["detections"]
            if len(detections) > 0:
                df = pd.DataFrame(detections)
                total_objects = len(detections)
                highest_conf = df["Confidence (%)"].max()
                average_conf = df["Confidence (%)"].mean()
                col1, col2, col3 = st.columns(3)
                col1.metric(
                    "Total Objects Detected",
                    total_objects
                )
                col2.metric(
                    "Highest Confidence",
                    f"{highest_conf:.2f}%"
                )
                col3.metric(
                    "Average Confidence",
                    f"{average_conf:.2f}%"
                )
                st.markdown("### Detection Details")
                st.dataframe(
                    df,
                    use_container_width=True,
                    hide_index=True
                )
                st.markdown("### Coffee Class Summary")
                summary = (
                    df.groupby("Nama Kelas")
                    .agg(
                        Jumlah=("Nama Kelas", "count"),
                        Rata_rata_Confidence=(
                            "Confidence (%)", "mean"
                        )
                    )
                    .reset_index()
                )
                summary["Rata_rata_Confidence"] = (
                    summary["Rata_rata_Confidence"].round(2)
                )
                st.dataframe(
                    summary,
                    use_container_width=True,
                    hide_index=True
                )
                # DOWNLOAD IMAGE
                image_buffer = io.BytesIO()
                Image.fromarray(
                    current["annotated"]
                ).save(
                    image_buffer,
                    format="PNG"
                )
                st.download_button(
                    "⬇ Download Detection Image",
                    data=image_buffer.getvalue(),
                    file_name="coffee_detection_result.png",
                    mime="image/png"
                )
                # DOWNLOAD CSV
                csv_data = df.to_csv(
                    index=False
                ).encode("utf-8")
                st.download_button(
                    "⬇ Download Detection Data",
                    data=csv_data,
                    file_name="coffee_detection_data.csv",
                    mime="text/csv"
                )
            else:
                st.warning(
                    "Tidak ada objek yang terdeteksi pada gambar."
                )
    else:
        st.markdown("""
        <div class="custom-card" style="text-align:center;padding:40px">
            <div style="font-size:40px">
                📷
            </div>
            <h3>Upload Coffee Image</h3>
            <p style="color:#8B8177;font-size:12px">
                Select an image file to start detection.
            </p>
        </div>
        """, unsafe_allow_html=True)
    st.markdown("""
    <div class="custom-card">
        <h3>Scanner Information</h3>
        <p style="
            color:#8B8177;
            font-size:12px;
            line-height:1.8;
        ">
            This system uses a trained YOLOv8 model to detect
            coffee bean varieties from uploaded images.
            Detection results include class labels, confidence
            scores, and object coordinates.
        </p>
    </div>
    """, unsafe_allow_html=True)

# 9. ANALYTICS

elif page == "Analytics":
    st.title("Analytics")
    st.markdown("""
    <p class="subtitle">
        Overview of actual coffee detection results.
    </p>
    """, unsafe_allow_html=True)
    history = st.session_state.history
    total_images = len(history)
    all_detections = []
    for item in history:
        all_detections.extend(
            item["detections"]
        )
    total_objects = len(all_detections)
    total_classes = len(set(
        d["Nama Kelas"] for d in all_detections
    ))
    col1, col2, col3, col4 = st.columns(4)
    metrics = [
        ("Total Images", total_images),
        ("Total Objects", total_objects),
        ("Coffee Classes", total_classes),
        ("Technology", "YOLOv8")
    ]
    for col, item in zip(
        [col1, col2, col3, col4],
        metrics
    ):
        with col:
            st.markdown(f"""
            <div class="custom-card">
                <div class="metric-label">
                    {item[0]}
                </div>
                <div class="metric-value">
                    {item[1]}
                </div>
            </div>
            """, unsafe_allow_html=True)
    st.markdown(
        '<div class="section-title">Coffee Categories</div>',
        unsafe_allow_html=True
    )
    if total_objects > 0:
        df = pd.DataFrame(all_detections)
        class_counts = df["Nama Kelas"].value_counts()
        for class_name, count in class_counts.items():
            percentage = count / total_objects * 100
            st.markdown(f"""
            <div style="margin-bottom:20px">
                <div style="
                    display:flex;
                    justify-content:space-between;
                    font-size:13px;
                    margin-bottom:8px;
                ">
                    <span>{class_name}</span>
                    <span>
                        {count} objects ({percentage:.2f}%)
                    </span>
                </div>
                <div style="
                    height:10px;
                    background:#E9E0D5;
                    border-radius:20px;
                    overflow:hidden;
                ">
                    <div style="
                        height:100%;
                        width:{percentage}%;
                        background:#C18A56;
                        border-radius:20px;
                    "></div>
                </div>
            </div>
            """, unsafe_allow_html=True)
        st.markdown("### Detection Statistics")
        summary = (
            df.groupby("Nama Kelas")
            .agg(
                Total_Detection=("Nama Kelas", "count"),
                Average_Confidence=(
                    "Confidence (%)", "mean"
                ),
                Maximum_Confidence=(
                    "Confidence (%)", "max"
                )
            )
            .reset_index()
            .round(2)
        )
        st.dataframe(
            summary,
            use_container_width=True,
            hide_index=True
        )
    else:
        st.info(
            "Belum ada data deteksi. "
            "Silakan lakukan deteksi melalui Coffee Scanner."
        )
    st.markdown("""
    <p style="
        color:#8B8177;
        font-size:11px;
        margin-top:20px;
    ">
        Note: Analytics are calculated from actual detection
        results during the current application session.
        These values are not model evaluation metrics.
    </p>
    """, unsafe_allow_html=True)

# 10. HISTORY

elif page == "History":
    st.title("Detection History")
    st.markdown("""
    <p class="subtitle">
        Recent images analyzed during the current application session.
    </p>
    """, unsafe_allow_html=True)
    history = st.session_state.history
    if len(history) > 0:
        st.markdown(
            f"**Total Detection Sessions: {len(history)}**"
        )
        st.divider()
        for index, item in enumerate(history):
            with st.container():
                col1, col2 = st.columns([1, 3])
                with col1:
                    st.image(
                        item["image"],
                        use_container_width=True
                    )
                with col2:
                    st.markdown(
                        f"### {item['name']}"
                    )
                    st.write(
                        f"📅 {item['time']}"
                    )
                    st.write(
                        f"🔍 Total Objects: {item['total']}"
                    )
                    if item["total"] > 0:
                        detected_classes = [
                            d["Nama Kelas"]
                            for d in item["detections"]
                        ]
                        st.write(
                            "☕ Detected Classes: "
                            + ", ".join(detected_classes)
                        )
                    else:
                        st.write("No objects detected.")
                    with st.expander("View Detection Details"):
                        st.image(
                            item["annotated"],
                            use_container_width=True
                        )
                        if item["total"] > 0:
                            st.dataframe(
                                pd.DataFrame(item["detections"]),
                                use_container_width=True,
                                hide_index=True
                            )
                st.divider()
        if st.button(
            "🗑 Clear Detection History",
            use_container_width=True
        ):
            st.session_state.history = []
            st.session_state.current_result = None
            st.rerun()
    else:
        st.markdown("""
        <div class="custom-card" style="text-align:center;padding:40px">
            <div style="font-size:40px">
                ◷
            </div>
            <h3>No Detection History</h3>
            <p style="color:#8B8177;font-size:12px">
                No images have been analyzed during this session.
            </p>
        </div>
        """, unsafe_allow_html=True)

# 11. ABOUT SYSTEM

elif page == "About System":
    st.title("About System")
    st.markdown("""
    <p class="subtitle">
        An introduction to the PHOTO COFFEE project.
    </p>
    <div class="custom-card">
        <h2>PHOTO COFFEE</h2>
        <p style="
            color:#65574C;
            font-size:13px;
            line-height:1.9;
        ">
            PHOTO COFFEE is a coffee identification system
            developed using digital image processing,
            computer vision, and deep learning.
            The system focuses on identifying four coffee
            bean varieties through digital images.
        </p>
        <h3>Research Objective</h3>
        <p style="
            color:#65574C;
            font-size:13px;
            line-height:1.9;
        ">
            To develop a computer vision-based system
            for identifying Arabika, Ekselsa, Liberika,
            and Robusta coffee beans through digital images
            using the YOLOv8 model.
        </p>
        <h3>Classification Categories</h3>
        <p style="
            color:#65574C;
            font-size:13px;
            line-height:1.9;
        ">
            Arabika, Ekselsa, Liberika, and Robusta.
        </p>
        <h3>Technology</h3>
        <p style="
            color:#65574C;
            font-size:13px;
            line-height:1.9;
        ">
            Python, YOLOv8, Streamlit, Digital Image Processing,
            Computer Vision, and Deep Learning.
        </p>
        <h3>Research Development</h3>
        <p style="
            color:#65574C;
            font-size:13px;
            line-height:1.9;
        ">
            This project is part of an undergraduate research
            development initiative integrating agricultural
            commodities with artificial intelligence
            and computer vision technology.
        </p>
    </div>
    """, unsafe_allow_html=True)

# 12. FOOTER

st.markdown("""
<div class="footer">
    <div style="
        display:flex;
        justify-content:space-between;
        flex-wrap:wrap;
        gap:10px;
    ">
        <span>
            PHOTO COFFEE · Coffee Identification System
        </span>
        <span>
            Digital Image Processing & Computer Vision
        </span>
    </div>
</div>
""", unsafe_allow_html=True)
