import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
import joblib

# -------------------------------
# STEP 1: Generate synthetic hospital infection dataset
# -------------------------------
np.random.seed(42)

n_samples = 5000
data = {
    "T": np.random.uniform(18, 45, n_samples),          # Temperature (°C)
    "H": np.random.uniform(20, 80, n_samples),          # Humidity (%)
    "CO2": np.random.uniform(400, 2000, n_samples),     # ppm
    "PMS2_5": np.random.uniform(0, 300, n_samples),     # µg/m³
    "VoC": np.random.uniform(0, 1000, n_samples),       # volatile organic compounds
}

df = pd.DataFrame(data)

# -------------------------------
# STEP 2: Create Infection Level Labels
# -------------------------------
def classify_infection(row):
    risk = (0.3*row['PMS2_5']/300 +
            0.25*row['CO2']/2000 +
            0.2*row['VoC']/1000 +
            0.15*row['H']/80 +
            0.1*row['T']/45)
    
    if risk < 0.4:
        return "Safe"
    elif risk < 0.7:
        return "Moderate"
    else:
        return "High"

df["infection_level"] = df.apply(classify_infection, axis=1)

# -------------------------------
# STEP 3: Encode labels & train ML model
# -------------------------------
encoder = LabelEncoder()
df["infection_label"] = encoder.fit_transform(df["infection_level"])

X = df[["T", "H", "CO2", "PMS2_5", "VoC"]]
y = df["infection_label"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

accuracy = model.score(X_test, y_test)
print(f"✅ Model trained successfully with accuracy: {accuracy:.2f}")

# -------------------------------
# STEP 4: Save the model
# -------------------------------
joblib.dump(model, "infection_predictor_model.pkl")
joblib.dump(encoder, "infection_label_encoder.pkl")

print("💾 Model files saved in:", "C:\\Users\\MSI\\Biomedical Infection")
