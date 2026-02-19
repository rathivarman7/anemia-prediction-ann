import streamlit as st
import torch
import torch.nn as nn
import numpy as np
import joblib

# ---------------------------
# Define Model Architecture
# ---------------------------
class AnemiaANN(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(input_size, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1)
        )

    def forward(self, x):
        return self.model(x)


# ---------------------------
# Load Model
# ---------------------------
input_size = 5   # 4 blood values + gender
model = AnemiaANN(input_size)
model.load_state_dict(torch.load("anemia_model.pth"))
model.eval()

# ---------------------------
# Load Scaler
# ---------------------------
scaler = joblib.load("scaler.pkl")


# ---------------------------
# Streamlit UI
# ---------------------------
st.title("🩸 Anemia Prediction App")

st.write("Enter patient details below:")

hemoglobin = st.number_input("Hemoglobin", min_value=0.0)
mcv = st.number_input("MCV", min_value=0.0)
mch = st.number_input("MCH", min_value=0.0)
mchc = st.number_input("MCHC", min_value=0.0)

# Gender selection
gender_label = st.selectbox("Gender", ["Male", "Female"])

# Encoding (IMPORTANT: Male = 0, Female = 1)
if gender_label == "Male":
    gender = 0
else:
    gender = 1


# ---------------------------
# Prediction Button
# ---------------------------
if st.button("Predict"):

    # IMPORTANT: Follow training column order
    data = np.array([[gender, hemoglobin, mch, mchc, mcv]])

    # Scale
    data = scaler.transform(data)

    # Convert to tensor
    data = torch.tensor(data, dtype=torch.float32)

    with torch.no_grad():
        raw_output = model(data)
        output = torch.sigmoid(raw_output)

        probability = output.item() * 100
        prediction = (output > 0.5).float()

    st.write(f"Prediction Probability: {probability:.2f}%")

    if prediction.item() == 1:
        st.error("⚠️ Anemia Detected")
    else:
        st.success("✅ No Anemia Detected")