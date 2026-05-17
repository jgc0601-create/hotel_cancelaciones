import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

st.set_page_config(
    page_title="🏨 Predictor de Cancelaciones Hoteleras",
    page_icon="🏨",
    layout="wide"
)

@st.cache_resource
def cargar_modelo():
    modelo       = joblib.load("Grupo_Modelo_Final.pkl")
    preprocessor = joblib.load("preprocessor_hoteles.pkl")
    info         = joblib.load("info_modelo.pkl")
    return modelo, preprocessor, info

modelo, preprocessor, info = cargar_modelo()

st.title("🏨 Predictor de Cancelaciones Hoteleras")
st.markdown("""
Esta aplicación predice si una reserva hotelera será cancelada utilizando
un modelo de **Random Forest Optimizado** con umbral de decisión ajustado a **0.35**,
lo que permite detectar el **81.1%** de las cancelaciones reales.
""")
st.markdown("---")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Accuracy",  f"{info['metricas_test']['accuracy']:.2%}")
col2.metric("Recall",    f"{info['metricas_test']['recall']:.2%}")
col3.metric("F1-Score",  f"{info['metricas_test']['f1_score']:.2%}")
col4.metric("ROC-AUC",   f"{info['metricas_test']['roc_auc']:.2%}")
st.markdown("---")

st.subheader("📋 Ingresa los datos de la reserva")
col_izq, col_der = st.columns(2)

with col_izq:
    st.markdown("**Variables Numéricas**")
    tarifa_media_diaria = st.number_input("Tarifa media diaria (€)", min_value=0.0, max_value=1000.0, value=120.0, step=10.0)
    antelacion_reserva  = st.number_input("Días de antelación", min_value=0, max_value=700, value=45)
    adultos  = st.number_input("Número de adultos", min_value=1, max_value=10, value=2)
    ninos    = st.number_input("Número de niños",   min_value=0, max_value=10, value=0)
    total_peticiones_especiales = st.number_input("Peticiones especiales", min_value=0, max_value=10, value=1)
    cancelaciones_previas = st.number_input("Cancelaciones previas", min_value=0, max_value=20, value=0)
    cambios_reserva = st.number_input("Cambios a la reserva", min_value=0, max_value=20, value=0)

with col_der:
    st.markdown("**Variables Categóricas**")
    tipo_deposito    = st.selectbox("Tipo de depósito", ["No Deposit", "Non Refund", "Refundable"])
    segmento_mercado = st.selectbox("Segmento de mercado", ["Online TA", "Offline TA/TO", "Direct", "Corporate", "Groups"])
    mes_llegada      = st.selectbox("Mes de llegada", ["January","February","March","April","May","June","July","August","September","October","November","December"])
    tipo_cliente     = st.selectbox("Tipo de cliente", ["Transient", "Transient-Party", "Contract", "Group"])

st.markdown("---")

if st.button("🔮 Predecir Cancelación", type="primary", use_container_width=True):
    reserva = pd.DataFrame([{
        "tarifa_media_diaria":         tarifa_media_diaria,
        "antelacion_reserva":          antelacion_reserva,
        "adultos":                     adultos,
        "ninos":                       ninos,
        "total_peticiones_especiales": total_peticiones_especiales,
        "cancelaciones_previas":       cancelaciones_previas,
        "cambios_reserva":             cambios_reserva,
        "tipo_deposito":               tipo_deposito,
        "segmento_mercado":            segmento_mercado,
        "mes_llegada":                 mes_llegada,
        "tipo_cliente":                tipo_cliente
    }])

    reserva_prep = preprocessor.transform(reserva)
    probabilidad = float(modelo.predict_proba(reserva_prep)[0][1])
    prediccion   = int(probabilidad >= 0.35)

    if probabilidad < 0.35:
        riesgo = "BAJO";     emoji = "🟢"; color = "green"
        accion = "Sin acción especial requerida. Alta probabilidad de check-in."
    elif probabilidad < 0.55:
        riesgo = "MEDIO";    emoji = "🟡"; color = "orange"
        accion = "Monitorear. Considerar contacto proactivo con el cliente."
    elif probabilidad < 0.75:
        riesgo = "ALTO";     emoji = "🟠"; color = "darkorange"
        accion = "Alta probabilidad de cancelación. Evaluar overbooking o solicitar confirmación."
    else:
        riesgo = "MUY ALTO"; emoji = "🔴"; color = "red"
        accion = "Cancelación muy probable. Activar plan de contingencia inmediatamente."

    st.markdown("---")
    st.subheader("📊 Resultado de la Predicción")
    col_res1, col_res2, col_res3 = st.columns(3)

    with col_res1:
        if prediccion == 1:
            st.error("⚠️ **CANCELARÁ**")
        else:
            st.success("✅ **NO cancelará**")
    with col_res2:
        st.metric("Probabilidad de cancelación", f"{probabilidad:.1%}")
    with col_res3:
        st.metric("Nivel de riesgo", f"{emoji} {riesgo}")

    fig, ax = plt.subplots(figsize=(8, 1.5))
    ax.barh([""], [probabilidad * 100], color=color, height=0.5)
    ax.barh([""], [100 - probabilidad * 100], left=[probabilidad * 100], color="#e0e0e0", height=0.5)
    ax.axvline(35, color="red", linestyle="--", lw=1.5, label="Umbral 0.35")
    ax.set_xlim(0, 100)
    ax.set_xlabel("Probabilidad (%)")
    ax.set_title(f"Probabilidad de cancelación: {probabilidad:.1%}")
    ax.legend(fontsize=8)
    plt.tight_layout()
    st.pyplot(fig)
    st.info(f"**Acción sugerida:** {accion}")

st.markdown("---")
with st.expander("ℹ️ Información del modelo"):
    st.markdown(f"""
    **Modelo:** {info["modelo_nombre"]}
    **Umbral de decisión:** 0.35
    **Variables:** {len(info["numeric_cols"])} numéricas + {len(info["cat_cols"])} categóricas

    **Variables más importantes:**
    - antelacion_reserva — 29.1%
    - tarifa_media_diaria — 23.9%
    - tipo_deposito_Non Refund — 9.3%
    """)
