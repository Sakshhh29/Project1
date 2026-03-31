import streamlit as st
import joblib
import numpy as np

# Load model
model = joblib.load("C:/Users/Sakshi Parte/Downloads/model (2).pkl")

st.title("Breast Cancer Prediction")

# Add an image
st.image("https://g.co/gemini/share/d748085045a8", caption="Microscopic view of breast cancer cells", use_column_width=True)


# Input fields
clump_thickness = st.number_input("Clump Thickness", 1, 10)
cell_size = st.number_input("Uniformity of Cell Size", 1, 10)
cell_shape = st.number_input("Uniformity of Cell Shape", 1, 10)
marginal_adhesion = st.number_input("Marginal Adhesion", 1, 10)
epithelial_cell_size = st.number_input("Single Epithelial Cell Size", 1, 10)
bare_nuclei = st.number_input("Bare Nuclei", 1, 10)
bland_chromatin = st.number_input("Bland Chromatin", 1, 10)
normal_nucleoli = st.number_input("Normal Nucleoli", 1, 10)
mitoses = st.number_input("Mitoses", 1, 10)

if st.button("Predict"):
    # No extra 10th feature
    features = [clump_thickness, cell_size, cell_shape, marginal_adhesion,
                epithelial_cell_size, bare_nuclei, bland_chromatin,
                normal_nucleoli, mitoses]


    features = np.array(features).reshape(1, -1)
    prediction = model.predict(features)[0]

    if prediction == 0:
        st.success("Benign (Not Cancerous)")
    else:
        st.error("Malignant (Cancerous)")
