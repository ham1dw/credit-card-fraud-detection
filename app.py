import streamlit as st
import joblib
import numpy as np

# Yadda saxladığımız modeli yükləyirik
model = joblib.load('fraud_model.pkl')

st.set_page_config(page_title="Dələduzluq Aşkarlanması", page_icon="💳")
st.title("💳 Kredit Kartı Dələduzluğunun Aşkarlanması")
st.write("Bu proqram Machine Learning (Random Forest) modelindən istifadə edərək əməliyyatın normal və ya dələduzluq olduğunu yoxlayır.")

# İstifadəçidən əsas məlumatları alırıq
st.subheader("Əməliyyat məlumatlarını daxil edin:")

amount = st.number_input("Əməliyyat məbləği (USD)", min_value=0.0, value=100.0)
time = st.number_input("Əməliyyat vaxtı (saniyə ilə)", min_value=0.0, value=50000.0)

st.info("Qeyd: V1-V28 dəyərləri anonimləşdirilmiş bank xüsusiyyətləridir. Yoxlamaq üçün nümunə dəyişiklik edə bilərsiniz.")
v1 = st.slider("V1 parametri", -30.0, 5.0, 0.0)
v4 = st.slider("V4 parametri", -5.0, 15.0, 0.0)
v14 = st.slider("V14 parametri", -20.0, 10.0, 0.0)

# Düymə basılanda proqnoz veririk
if st.button("Əməliyyatı Yoxla"):
    # Model 30 sütun gözlədiyi üçün digər sütunları 0 (orta qiymət) kimi doldururuq
    features = np.zeros((1, 30))
    features[0, 0] = time
    features[0, 1] = v1
    features[0, 4] = v4
    features[0, 14] = v14
    features[0, 29] = amount

    prediction = model.predict(features)[0]
    probability = model.predict_proba(features)[0][1]

    if prediction == 1:
        st.error(f"⚠️ DİQQƏT: Dələduzluq riski aşkarlandı! (Ehtimal: {probability*100:.1f}%)")
    else:
        st.success(f"✅ Normal əməliyyatdır. (Dələduzluq ehtimalı: {probability*100:.1f}%)")