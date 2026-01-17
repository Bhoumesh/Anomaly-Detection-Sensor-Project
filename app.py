import streamlit as st
import pandas as pd
import joblib
import os

st.set_page_config(page_title="Anomaly Detection", layout="wide")

# ---------- Load model & scaler ----------
try:
    model = joblib.load("model/anomaly_model.pkl")
    scaler = joblib.load("model/scaler.pkl")
except FileNotFoundError:
    st.error("❌ Model files not found. Please train the model first using the notebook.")
    st.stop()

st.title("🔍 Industrial Anomaly Detection System")

st.write("Upload sensor data CSV file to detect anomalies.")

# ---------- File upload ----------
uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

if uploaded_file is not None:
    try:
        # Read data
        data = pd.read_csv(uploaded_file)
        st.subheader("📊 Uploaded Data")
        st.dataframe(data.head(), use_container_width=True)

        # ---------- Preprocessing ----------
        scaled_data = scaler.transform(data)

        # ---------- Prediction ----------
        predictions = model.predict(scaled_data)

        # Isolation Forest outputs:
        #  1  -> Normal
        # -1  -> Anomaly
        data["Anomaly"] = predictions
        data["Anomaly"] = data["Anomaly"].map({1: "Normal", -1: "Anomaly"})

        # ---------- Results ----------
        st.subheader("🎯 Prediction Results")
        st.dataframe(data, use_container_width=True)

        # ---------- Statistics ----------
        col1, col2 = st.columns(2)
        
        anomaly_count = (data["Anomaly"] == "Anomaly").sum()
        normal_count = (data["Anomaly"] == "Normal").sum()

        with col1:
            st.success(f"✅ Normal Points: {normal_count}")
        with col2:
            st.error(f"⚠️ Anomalies Detected: {anomaly_count}")
            
    except Exception as e:
        st.error(f"Error processing file: {str(e)}")
