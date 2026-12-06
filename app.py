import os
import io
import sqlite3
import tempfile
from datetime import datetime

import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from PIL import Image
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader

MODEL_PATH = "models/best_model.keras"
DB_PATH = "results/predictions.db"

CLASSES = ["Mild", "Moderate", "No_DR", "Proliferate_DR", "Severe"]

os.makedirs("results", exist_ok=True)

st.set_page_config(
    page_title="Retina AI | Detection System",
    page_icon="👁️",
    layout="wide"
)

# ---------------- DATABASE ----------------

def init_db():
    con = sqlite3.connect(DB_PATH)
    con.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id TEXT,
            patient_name TEXT,
            age INTEGER,
            gender TEXT,
            date TEXT,
            predicted_class TEXT,
            confidence REAL,
            image_name TEXT
        )
    """)
    con.commit()
    con.close()

def save_record(patient, prediction, confidence, image_name):
    con = sqlite3.connect(DB_PATH)
    con.execute("""
        INSERT INTO predictions
        (patient_id, patient_name, age, gender, date,
         predicted_class, confidence, image_name)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        patient["id"], patient["name"], patient["age"],
        patient["gender"], datetime.now().strftime("%Y-%m-%d %H:%M"),
        prediction, confidence, image_name
    ))
    con.commit()
    con.close()

def get_records():
    con = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query(
        "SELECT * FROM predictions ORDER BY id DESC", con
    )
    con.close()
    return df

init_db()

# ---------------- MODEL ----------------

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

def prepare_image(image):
    image = image.convert("RGB").resize((224, 224))
    arr = np.array(image, dtype=np.float32)
    arr = tf.keras.applications.mobilenet_v2.preprocess_input(arr)
    return np.expand_dims(arr, axis=0)

def predict_image(image):
    model = load_model()
    arr = prepare_image(image)
    scores = model.predict(arr, verbose=0)[0]
    idx = int(np.argmax(scores))
    return CLASSES[idx], float(scores[idx]) * 100, scores

# ---------------- GRAD CAM ----------------

def make_gradcam(image, class_index):
    model = load_model()

    try:
        base = next(
            layer for layer in model.layers
            if isinstance(layer, tf.keras.Model)
            and any(l.name == "out_relu" for l in layer.layers)
        )

        grad_model = tf.keras.Model(
            model.inputs,
            [base.get_layer("out_relu").output, model.output]
        )

        arr = prepare_image(image)

        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model(arr)
            loss = predictions[:, class_index]

        grads = tape.gradient(loss, conv_outputs)
        weights = tf.reduce_mean(grads, axis=(1, 2))
        heatmap = tf.reduce_sum(
            conv_outputs[0] * weights[0], axis=-1
        )
        heatmap = tf.maximum(heatmap, 0)
        heatmap /= tf.maximum(tf.reduce_max(heatmap), 1e-8)

        heatmap = tf.image.resize(
            heatmap[..., tf.newaxis], (224, 224)
        ).numpy().squeeze()

        original = np.array(image.convert("RGB").resize((224, 224)))
        colored = plt.get_cmap("jet")(heatmap)[:, :, :3]
        overlay = np.clip(
            0.55 * original / 255.0 + 0.45 * colored, 0, 1
        )
        return overlay

    except Exception as e:
        st.warning(f"Grad-CAM unavailable: {e}")
        return None

# ---------------- PDF REPORT ----------------

def create_pdf(patient, prediction, confidence, scores, image):
    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=(595, 842))

    pdf.setFont("Helvetica-Bold", 20)
    pdf.drawString(45, 790, "Diabetic Retinopathy AI Report")

    pdf.setFont("Helvetica", 11)
    pdf.drawString(45, 750, f"Patient ID: {patient['id']}")
    pdf.drawString(45, 730, f"Patient Name: {patient['name']}")
    pdf.drawString(45, 710, f"Age: {patient['age']}")
    pdf.drawString(45, 690, f"Gender: {patient['gender']}")
    pdf.drawString(45, 670, f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M')}")

    pdf.setFont("Helvetica-Bold", 14)
    pdf.drawString(45, 625, f"Predicted Class: {prediction}")
    pdf.drawString(45, 600, f"Model Confidence: {confidence:.2f}%")

    pdf.setFont("Helvetica-Bold", 12)
    pdf.drawString(45, 560, "Class Probabilities")

    pdf.setFont("Helvetica", 11)
    for i, name in enumerate(CLASSES):
        pdf.drawString(
            45, 535 - i * 22,
            f"{name}: {scores[i] * 100:.2f}%"
        )

    image_buffer = io.BytesIO()
    image.convert("RGB").save(image_buffer, format="JPEG")
    image_buffer.seek(0)

    pdf.drawImage(
        ImageReader(image_buffer), 340, 390,
        width=190, height=150, preserveAspectRatio=True
    )

    pdf.setFont("Helvetica-Bold", 10)
    pdf.drawString(45, 300, "Important Medical Disclaimer")

    pdf.setFont("Helvetica", 9)
    pdf.drawString(
        45, 280,
        "This is an educational AI research result, not a clinical diagnosis."
    )
    pdf.drawString(
        45, 265,
        "Consult a qualified ophthalmologist for medical assessment."
    )

    pdf.save()
    buffer.seek(0)
    return buffer

# ---------------- SIDEBAR ----------------

st.sidebar.title("👁️ RETINA AI")
st.sidebar.caption("Diabetic Retinopathy Detection")
page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Dashboard",
        "AI Prediction",
        "Grad-CAM Analysis",
        "Patient Management",
        "Prediction History",
        "Model Analytics",
        "Image Comparison",
        "About Project"
    ]
)

st.sidebar.divider()
st.sidebar.success("AI Model: MobileNetV2")
st.sidebar.caption("Model: best_model.keras")

# ---------------- DASHBOARD ----------------

if page == "Dashboard":
    st.title("👁️ Retina AI Dashboard")
    st.write("Welcome to the Diabetic Retinopathy Detection System.")

    df = get_records()

    a, b, c, d = st.columns(4)
    a.metric("Total Predictions", len(df))
    b.metric("Unique Patients", df["patient_id"].nunique() if len(df) else 0)
    c.metric("Mild Cases", int((df["predicted_class"] == "Mild").sum()) if len(df) else 0)
    d.metric("Severe Cases", int((df["predicted_class"] == "Severe").sum()) if len(df) else 0)

    st.subheader("Disease Distribution")
    if len(df):
        counts = df["predicted_class"].value_counts().reindex(CLASSES, fill_value=0)
        fig, ax = plt.subplots(figsize=(9, 4))
        sns.barplot(x=counts.index, y=counts.values, ax=ax)
        ax.set_ylabel("Number of Predictions")
        st.pyplot(fig)
        plt.close(fig)

        st.subheader("Recent Predictions")
        st.dataframe(df.head(10), use_container_width=True)
    else:
        st.info("No predictions yet. Go to AI Prediction to get started.")

# ---------------- PREDICTION ----------------

elif page == "AI Prediction":
    st.title("🔬 AI Retina Image Prediction")
    st.write("Upload a retinal fundus image for AI classification.")

    with st.form("patient_form"):
        c1, c2 = st.columns(2)
        with c1:
            pid = st.text_input("Patient ID")
            name = st.text_input("Patient Name")
        with c2:
            age = st.number_input("Age", min_value=1, max_value=120, value=30)
            gender = st.selectbox("Gender", ["Male", "Female", "Other"])

        uploaded = st.file_uploader(
            "Upload Retina Image",
            type=["jpg", "jpeg", "png"]
        )
        submitted = st.form_submit_button("Analyze Retina Image")

    if uploaded:
        image = Image.open(uploaded).convert("RGB")
        st.image(image, caption="Uploaded Retina Image", width=400)

    if submitted:
        if not pid.strip() or not name.strip():
            st.error("Please enter Patient ID and Patient Name.")
        elif not uploaded:
            st.error("Please upload a retinal image.")
        else:
            try:
                with st.spinner("AI is analyzing the image..."):
                    image = Image.open(uploaded).convert("RGB")
                    patient = {
                        "id": pid, "name": name,
                        "age": int(age), "gender": gender
                    }
                    prediction, confidence, scores = predict_image(image)

                    save_record(
                        patient, prediction, confidence, uploaded.name
                    )

                    st.session_state["last_result"] = {
                        "patient": patient,
                        "prediction": prediction,
                        "confidence": confidence,
                        "scores": scores.tolist(),
                        "image": image.copy()
                    }

                st.success("Analysis completed!")

            except Exception as e:
                st.error(f"Prediction error: {e}")

    result = st.session_state.get("last_result")
    if result:
        st.divider()
        st.subheader("Prediction Results")

        c1, c2 = st.columns(2)
        c1.metric("Predicted Disease Class", result["prediction"])
        c2.metric("Model Confidence", f"{result['confidence']:.2f}%")

        st.subheader("Probability Distribution")
        for name, score in zip(CLASSES, result["scores"]):
            st.write(f"{name}: {score * 100:.2f}%")
            st.progress(float(np.clip(score, 0, 1)))

        pdf = create_pdf(
            result["patient"], result["prediction"],
            result["confidence"], result["scores"], result["image"]
        )
        st.download_button(
            "📄 Download PDF Report",
            data=pdf,
            file_name="retina_report.pdf",
            mime="application/pdf"
        )

# ---------------- GRAD CAM ----------------

elif page == "Grad-CAM Analysis":
    st.title("🔥 Grad-CAM Visual Explanation")
    st.info("Grad-CAM highlights image regions influencing the model prediction. It is not a confirmed lesion map.")

    uploaded = st.file_uploader(
        "Upload Retina Image", type=["jpg", "jpeg", "png"],
        key="gradcam"
    )

    if uploaded and st.button("Generate Heatmap"):
        try:
            image = Image.open(uploaded).convert("RGB")
            prediction, confidence, scores = predict_image(image)
            heatmap = make_gradcam(image, int(np.argmax(scores)))

            st.metric("Predicted Class", prediction)
            st.metric("Confidence", f"{confidence:.2f}%")

            if heatmap is not None:
                c1, c2 = st.columns(2)
                c1.image(image, caption="Original Image")
                c2.image(heatmap, caption="Grad-CAM Heatmap")
        except Exception as e:
            st.error(str(e))

# ---------------- PATIENT MANAGEMENT ----------------

elif page == "Patient Management":
    st.title("👨‍⚕️ Patient Management")
    df = get_records()

    if len(df):
        patients = df.drop_duplicates("patient_id")
        search = st.text_input("Search Patient ID or Name")

        if search:
            patients = patients[
                patients["patient_id"].str.contains(search, case=False, na=False)
                | patients["patient_name"].str.contains(search, case=False, na=False)
            ]

        st.dataframe(
            patients[["patient_id", "patient_name", "age", "gender", "date"]],
            use_container_width=True
        )

        selected = st.selectbox(
            "View patient records",
            patients["patient_id"].tolist()
        )
        if selected:
            st.dataframe(
                df[df["patient_id"] == selected],
                use_container_width=True
            )
    else:
        st.info("No patient records available yet.")

# ---------------- HISTORY ----------------

elif page == "Prediction History":
    st.title("📋 Prediction History")
    df = get_records()

    if len(df):
        selected = st.selectbox("Filter by disease", ["All"] + CLASSES)
        if selected != "All":
            df = df[df["predicted_class"] == selected]

        st.dataframe(df, use_container_width=True)

        st.download_button(
            "Download CSV History",
            df.to_csv(index=False).encode("utf-8"),
            "prediction_history.csv",
            "text/csv"
        )
    else:
        st.info("No prediction history found.")

# ---------------- ANALYTICS ----------------

elif page == "Model Analytics":
    st.title("📊 Model Performance Analytics")
    st.warning(
        "The figures below are generated from the saved training history. "
        "Validation accuracy is not test-set accuracy."
    )

    for title, path in [
        ("Accuracy Graph", "results/accuracy.png"),
        ("Loss Graph", "results/loss.png"),
        ("Confusion Matrix", "results/confusion_matrix.png")
    ]:
        st.subheader(title)
        if os.path.exists(path):
            st.image(path, use_container_width=True)
        else:
            st.info(f"{path} not generated yet. Run model evaluation to create it.")

    st.write("Model architecture: MobileNetV2")
    st.write("Classes:", ", ".join(CLASSES))

# ---------------- IMAGE COMPARISON ----------------

elif page == "Image Comparison":
    st.title("🖼️ Retina Image Comparison")

    c1, c2 = st.columns(2)
    with c1:
        img1 = st.file_uploader("First Retina Image", type=["jpg", "jpeg", "png"], key="img1")
    with c2:
        img2 = st.file_uploader("Second Retina Image", type=["jpg", "jpeg", "png"], key="img2")

    if img1 and img2:
        im1 = Image.open(img1).convert("RGB")
        im2 = Image.open(img2).convert("RGB")

        c1.image(im1, caption="Image 1")
        c2.image(im2, caption="Image 2")

        if st.button("Compare Predictions"):
            try:
                p1, conf1, scores1 = predict_image(im1)
                p2, conf2, scores2 = predict_image(im2)

                st.subheader("Comparison Results")
                c1.metric("Image 1", p1, f"{conf1:.2f}% confidence")
                c2.metric("Image 2", p2, f"{conf2:.2f}% confidence")

                comparison = pd.DataFrame({
                    "Class": CLASSES,
                    "Image 1": scores1 * 100,
                    "Image 2": scores2 * 100
                })
                st.dataframe(comparison, use_container_width=True)
            except Exception as e:
                st.error(str(e))

# ---------------- ABOUT ----------------

elif page == "About Project":
    st.title("ℹ️ About Diabetic Retinopathy Detection")
    st.write("""
    This project uses transfer learning with MobileNetV2
    to classify retinal fundus images into five categories.

    **Disease classes**
    - No_DR: No diabetic retinopathy
    - Mild: Mild non-proliferative diabetic retinopathy
    - Moderate: Moderate non-proliferative diabetic retinopathy
    - Severe: Severe non-proliferative diabetic retinopathy
    - Proliferate_DR: Proliferative diabetic retinopathy

    **Technologies**
    - Python
    - TensorFlow / Keras
    - MobileNetV2
    - Streamlit
    - SQLite
    - Matplotlib and Seaborn
    """)

    st.subheader("Medical Disclaimer")
    st.warning(
        "This application is for educational and research purposes only. "
        "Predictions are not medical diagnoses. A qualified eye specialist "
        "must assess retinal images and determine clinical care."
    )

st.sidebar.divider()
st.sidebar.caption("Academic AI Research Project")
st.sidebar.caption("MobileNetV2 | TensorFlow | Streamlit")
