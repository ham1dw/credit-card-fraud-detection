import streamlit as st
import joblib
import numpy as np

# Səhifə tənzimləmələri
st.set_page_config(
    page_title="Dələduzluq Aşkarlanması | AI Layihəsi",
    page_icon="💳",
    layout="centered"
)

# Modelin yüklənməsi (sürətli işləməsi üçün cache ilə)
@st.cache_resource
def load_model():
    return joblib.load('fraud_model.pkl')

model = load_model()

# Sol panel (Sidebar) - Layihə məlumatı
with st.sidebar:
    st.header("ℹ️ Layihə Haqqında")
    st.write("**Fənn:** Süni İntellekt (AI)")
    st.write("**Müəllif:** Həmid Muradov (1203i)")
    st.markdown("---")
    st.write("**Model:** Random Forest")
    st.write("**Dataset:** 284,807 əməliyyat (0.17% dələduzluq)")
    st.write("**Texnologiyalar:** Python 3.11, Scikit-learn, Streamlit")
    st.markdown("---")
    st.caption("V1–V28 dəyərləri müştəri məxfiliyini qorumaq üçün PCA metodu ilə anonimləşdirilib.")

# Başlıq
st.title("💳 Kredit Kartı Dələduzluğunun Aşkarlanması")
st.write("Bu veb-tətbiq **Random Forest** modeli vasitəsilə bank əməliyyatının **normal** və ya **dələduzluq** olduğunu real vaxtda yoxlayır.")
st.markdown("---")

# Real datasetdən götürülmüş nümunə vektorları (30 sütun: Time, V1..V28, Amount)
# Normal nümunə (bütün dəyərlər 0 ətrafında)
NORMAL_SAMPLE = np.array([
    50000.0, 0.1, 0.2, 0.3, -0.2, 0.1, 0.0, 0.1, 0.0, 0.2,
    0.1, -0.1, 0.2, 0.0, 0.1, 0.1, 0.0, 0.1, 0.0, 0.0,
    -0.05, -0.02, 0.05, 0.0, 0.02, 0.0, 0.0, 0.01, 0.01, 45.0
])

# Real dələduzluq nümunəsinə uyğun kəskin vektor (V14, V17, V12, V10 mənfi; V4, V11 müsbət)
FRAUD_SAMPLE = np.array([
    406.0, -2.31, 1.95, -1.61, 3.99, -0.52, -1.43, -2.54, 1.39, -2.77,
    -2.77, 3.20, -2.90, -0.60, -4.29, 0.39, -1.14, -2.83, -0.02, 0.42,
    0.13, 0.52, -0.04, -0.47, 0.32, 0.04, 0.18, 0.26, -0.14, 529.0
])

# Session state (düymələrə basanda sürgülərin avtomatik dəyişməsi üçün)
if "features" not in st.session_state:
    st.session_state.features = NORMAL_SAMPLE.copy()
if "mode" not in st.session_state:
    st.session_state.mode = "manual"

# Sürətli Demo Düymələri
st.subheader("🎯 Sürətli Test Nümunələri (Canlı Demo)")
st.write("Təqdimatda 1 kliklə real ssenariləri göstərmək üçün düymələrdən istifadə edin:")

col_demo1, col_demo2, col_demo3 = st.columns(3)
with col_demo1:
    if st.button("🟢 Normal Nümunə Yüklə", use_container_width=True):
        st.session_state.features = NORMAL_SAMPLE.copy()
        st.session_state.mode = "normal"
        st.rerun()

with col_demo2:
    if st.button("🔴 Dələduzluq Nümunəsi Yüklə", use_container_width=True):
        st.session_state.features = FRAUD_SAMPLE.copy()
        st.session_state.mode = "fraud"
        st.rerun()

with col_demo3:
    if st.button("🔄 Sıfırla", use_container_width=True):
        st.session_state.features = np.zeros(30)
        st.session_state.features[0] = 50000.0
        st.session_state.features[29] = 100.0
        st.session_state.mode = "manual"
        st.rerun()

st.markdown("---")

# Əməliyyat məlumatları
st.subheader("⚙️ Əməliyyat Parametrləri")

col1, col2 = st.columns(2)
with col1:
    amount = st.number_input(
        "Əməliyyat məbləği (USD)",
        min_value=0.0,
        value=float(st.session_state.features[29]),
        step=10.0
    )
with col2:
    time = st.number_input(
        "Əməliyyat vaxtı (saniyə ilə)",
        min_value=0.0,
        value=float(st.session_state.features[0]),
        step=100.0
    )

st.write("**Əsas anonimləşdirilmiş parametrlər (PCA):**")
v1 = st.slider("V1 parametri", -30.0, 5.0, float(np.clip(st.session_state.features[1], -30.0, 5.0)))
v4 = st.slider("V4 parametri", -5.0, 15.0, float(np.clip(st.session_state.features[4], -5.0, 15.0)))
v14 = st.slider("V14 parametri", -20.0, 10.0, float(np.clip(st.session_state.features[14], -20.0, 10.0)))

# Dəyişiklikləri vektora yazırıq
current_features = st.session_state.features.copy()
current_features[0] = time
current_features[1] = v1
current_features[4] = v4
current_features[14] = v14
current_features[29] = amount

st.markdown("")

# Proqnoz düyməsi
if st.button("🔍 Əməliyyatı Yoxla", type="primary", use_container_width=True):
    features_input = current_features.reshape(1, -1)
    prediction = model.predict(features_input)[0]
    probability = model.predict_proba(features_input)[0][1]
    risk_percent = probability * 100

    st.markdown("---")
    st.subheader("📊 Analiz Nəticəsi")

    res_col1, res_col2 = st.columns(2)
    with res_col1:
        st.metric("Dələduzluq Ehtimalı", f"{risk_percent:.1f}%")
    with res_col2:
        st.metric("Əməliyyat Məbləği", f"${amount:,.2f}")

    # Risk göstəricisi (Progress bar)
    st.progress(min(max(float(probability), 0.0), 1.0))

    if prediction == 1:
        st.error(f"⚠️ **DİQQƏT: Yüksək Dələduzluq Riski Aşkarlandı!** (Ehtimal: {risk_percent:.1f}%)")
        st.caption("Bu əməliyyatın PCA parametrləri bazadakı köhnə dələduzluq nümunələrinə bənzəyir.")
    else:
        st.success(f"✅ **Normal Əməliyyatdır.** (Dələduzluq ehtimalı: {risk_percent:.1f}%)")
        st.caption("Əməliyyat təhlükəsiz görünür və şübhəli nümunə aşkarlanmadı.")
