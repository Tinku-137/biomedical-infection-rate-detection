import streamlit as st
import pandas as pd
import numpy as np
import random
import time
import joblib

# -------------------------------------
# 1️⃣ LOAD TRAINED MODEL & ENCODER
# -------------------------------------
model = joblib.load("infection_predictor_model.pkl")
encoder = joblib.load("infection_label_encoder.pkl")

# -------------------------------------
# 2️⃣ STREAMLIT APP SETUP
# -------------------------------------
st.set_page_config(page_title="AIoT Infection Monitor (ML Model)", layout="wide")
st.title("🏥 AIoT-Enabled Biomedical Infection Level Monitoring (ML Model)")
st.markdown("This dashboard uses the trained Machine Learning model to predict infection levels in each hospital room based on real-time sensor data.")

# -------------------------------------
# 3️⃣ DEFINE ROOM DETAILS & SENSOR LIMITS
# -------------------------------------
rooms = ["ICU", "Operation Theatre", "Private Ward", "General Ward", "Dark Room"]

sensor_ranges = {
    "T": (20, 45),        # Temperature °C
    "H": (30, 90),        # Humidity %
    "CO2": (400, 2000),   # CO₂ ppm
    "PMS2_5": (5, 200),   # PM2.5 µg/m³
    "VoC": (50, 500)      # VOC ppb
}

# -------------------------------------
# 4️⃣ FUNCTION TO PREDICT INFECTION LEVEL
# -------------------------------------
def predict_infection_level(data):
    df = pd.DataFrame([data])
    pred = model.predict(df)
    label = encoder.inverse_transform(pred)[0]

    # Assign colors for UI
    if label == "Safe":
        color = "#4CAF50"  # Green
    elif label == "Moderate":
        color = "#FFC107"  # Yellow
    else:
        color = "#F44336"  # Red
    return label, color

# -------------------------------------
# 5️⃣ DASHBOARD LOOP (SIMULATION)
# -------------------------------------
placeholder = st.empty()

while True:
    with placeholder.container():
        st.subheader("🕒 Live Hospital Infection Monitor (ML-Powered) — Updates every 10 sec")
        cols = st.columns(len(rooms))
        alerts = []

        for i, room in enumerate(rooms):
            # Generate random sensor values
            data = {
                "T": random.uniform(*sensor_ranges["T"]),
                "H": random.uniform(*sensor_ranges["H"]),
                "CO2": random.uniform(*sensor_ranges["CO2"]),
                "PMS2_5": random.uniform(*sensor_ranges["PMS2_5"]),
                "VoC": random.uniform(*sensor_ranges["VoC"])
            }

            level, color = predict_infection_level(data)

            # Display box for each room
            with cols[i]:
                st.markdown(f"""
                <div style="background-color:{color}; padding:20px; border-radius:15px; text-align:center; box-shadow: 0 4px 10px rgba(0,0,0,0.3)">
                    <h3>{room}</h3>
                    <p><b>Temperature:</b> {data['T']:.1f} °C</p>
                    <p><b>Humidity:</b> {data['H']:.1f} %</p>
                    <p><b>CO₂:</b> {data['CO2']:.0f} ppm</p>
                    <p><b>PM2.5:</b> {data['PMS2_5']:.1f} µg/m³</p>
                    <p><b>VOC:</b> {data['VoC']:.0f} ppb</p>
                    <h4>🧠 Infection Level: <b>{level}</b></h4>
                </div>
                """, unsafe_allow_html=True)

            # Collect alerts
            if level == "High":
                alerts.append(room)

        # Show alert summary
        if alerts:
            st.error(f"🚨 High Infection Risk detected in: {', '.join(alerts)}")
        else:
            st.success("✅ All hospital rooms are currently in Safe or Moderate range.")

        st.caption("Refreshing automatically... next update in 10 seconds ⏳")
        time.sleep(10)
