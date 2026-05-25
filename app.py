import streamlit as st
import pickle
import numpy as np

# Load semua model dan scaler dari file .pkl
with open('nb_model_smote.pkl', 'rb') as f:
    nb_model = pickle.load(f)
with open('scaler_nb.pkl', 'rb') as f:
    scaler_nb = pickle.load(f)
with open('lin_reg_model.pkl', 'rb') as f:
    lin_reg = pickle.load(f)
with open('scaler_reg.pkl', 'rb') as f:
    scaler_reg = pickle.load(f)

# Bikin Sidebar buat menu navigasi
st.sidebar.title("Menu Navigasi")
pilihan = st.sidebar.selectbox("Pilih Halaman:", ["Prediksi Glucose", "Klasifikasi Outcome Diabetes"])

# Halaman 1: Linear Regression
if pilihan == "Prediksi Glucose":
    st.title("Prediksi Glucose - Linear Regression")
    st.write("Silahkan input data pasien untuk memprediksi kadar Glucose.")
    
    # Form input sekadar contoh (bisa disesuaikan dengan fitur independen di modul 2)
    bmi_input = st.number_input("Masukkan BMI", min_value=0.0, format="%.2f")
    age_input = st.number_input("Masukkan Usia (Age)", min_value=0)
    
    if st.button("Prediksi Glucose"):
        st.info("Tombol prediksi ditekan. (Pastikan model Linear Regression sudah ditraining di modul sebelumnya)")

# Halaman 2: Naive Bayes
elif pilihan == "Klasifikasi Outcome Diabetes":
    st.title("Klasifikasi Risiko Diabetes")
    st.write("Masukkan data klinis pasien untuk melihat klasifikasi menggunakan model Naive Bayes.")
    
    # Form input dibagi jadi 2 kolom biar rapi
    col1, col2 = st.columns(2)
    with col1:
        age = st.number_input("Age", min_value=0)
        pregnancies = st.number_input("Pregnancies", min_value=0)
        bmi = st.number_input("BMI", min_value=0.0)
        glucose = st.number_input("Glucose", min_value=0.0)
        bp = st.number_input("Blood Pressure", min_value=0)
        hba1c = st.number_input("HbA1c", min_value=0)
        ldl = st.number_input("LDL", min_value=0)
        hdl = st.number_input("HDL", min_value=0)
        
    with col2:
        trigly = st.number_input("Triglycerides", min_value=0)
        waist = st.number_input("Waist Circumference", min_value=0)
        hip = st.number_input("Hip Circumference", min_value=0)
        whr = st.number_input("WHR", min_value=0.0)
        fam_hist = st.selectbox("Family History (0=Tidak, 1=Ya)", [0, 1])
        diet = st.selectbox("Diet Type (0, 1, 2)", [0, 1, 2])
        hyper = st.selectbox("Hypertension (0=Tidak, 1=Ya)", [0, 1])
        med_use = st.selectbox("Medication Use (0=Tidak, 1=Ya)", [0, 1])
        
    if st.button("Lihat Prediksi Klasifikasi"):
        # Susunan matriks data HARUS sama persis dengan urutan kolom di CSV saat training
        user_input = np.array([[age, pregnancies, bmi, glucose, bp, hba1c, ldl, hdl, 
                                trigly, waist, hip, whr, fam_hist, diet, hyper, med_use]])
        
        # Scaling inputan dari user
        input_scaled = scaler_nb.transform(user_input)
        
        # Prediksi pakai model
        hasil = nb_model.predict(input_scaled)
        
        if hasil[0] == 1:
            st.error("Hasil: Pasien diprediksi DIABETES (Kelas 1).")
        else:
            st.success("Hasil: Pasien diprediksi NON-DIABETES (Kelas 0).")
