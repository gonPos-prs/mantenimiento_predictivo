# Dashboard de Mantenimiento Predictivo + Órdenes de Trabajo con Groq
import os
import uuid
from datetime import datetime

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Mantenimiento Predictivo", page_icon="🏭", layout="wide")

FEATURES = ['temperatura_c', 'vibracion_mms', 'horas_operacion', 'presion_psi']
NOMBRES_ESTADO = {0: "Operación Normal", 1: "Mantenimiento Preventivo", 2: "Fallo Crítico"}


@st.cache_resource
def cargar_modelo():
    return joblib.load('modelo_mantenimiento.pkl')


def obtener_api_key():
    try:
        return st.secrets["GROQ_API_KEY"]
    except Exception:
        return os.environ.get("GROQ_API_KEY")


def generar_texto_groq(prompt_usuario):
    """Devuelve (texto, nombre_modelo). Lanza excepción si Groq falla."""
    from groq import Groq
    api_key = obtener_api_key()
    if not api_key:
        raise RuntimeError("No hay GROQ_API_KEY configurada.")
    client = Groq(api_key=api_key)

    modelos_activos = [
        m.id for m in client.models.list().data
        if not any(x in m.id.lower() for x in ["whisper", "guard", "tts", "playai", "embed"])
    ]
    if not modelos_activos:
        raise RuntimeError("No hay modelos de chat disponibles en la cuenta de Groq.")
    # Preferir modelos grandes (mejor calidad); si no hay, cualquier llama; si no, el primero
    preferidos = ["llama-3.3-70b", "gpt-oss-120b", "llama-3.1-70b", "70b"]
    modelo_groq = next(
        (m for p in preferidos for m in modelos_activos if p in m.lower()),
        next((m for m in modelos_activos if "llama" in m.lower()), modelos_activos[0]),
    )

    completion = client.chat.completions.create(
        model=modelo_groq,
        messages=[
            {"role": "system", "content": "Eres un Jefe de Mantenimiento Industrial con 20 años de experiencia en plantas de manufactura automatizada. Respondes en español, de forma técnica, precisa y accionable."},
            {"role": "user", "content": prompt_usuario},
        ],
        temperature=0.3,
        max_tokens=4096,
    )
    truncado = completion.choices[0].finish_reason == "length"
    return completion.choices[0].message.content, modelo_groq, truncado


# --- Modelo (única dependencia de datos: el .pkl) ---
try:
    modelo = cargar_modelo()
except Exception as e:
    st.error(f"❌ No se pudo cargar 'modelo_mantenimiento.pkl': {e}")
    st.stop()

st.title("🏭 Sistema Predictivo de Mantenimiento Industrial")
st.write("**Machine Learning (Scikit-Learn)** clasifica el estado de la máquina y **Groq API** emite la orden de trabajo.")

# --- Controles en sidebar ---
st.sidebar.header("🔧 Lecturas de Sensores")
temperatura = st.sidebar.slider("Temperatura (°C)", 40.0, 120.0, 60.0, step=0.5)
vibracion = st.sidebar.slider("Vibración (mm/s)", 0.0, 12.0, 1.5, step=0.1)
horas = st.sidebar.slider("Horas de operación", 0, 5000, 300, step=10)
presion = st.sidebar.slider("Presión (PSI)", 70.0, 170.0, 92.0, step=0.5)

# --- Tarjetas de métricas ---
col1, col2, col3, col4 = st.columns(4)
col1.metric("Temperatura", f"{temperatura} °C")
col2.metric("Vibración", f"{vibracion} mm/s")
col3.metric("Operación", f"{horas} hrs")
col4.metric("Presión", f"{presion} PSI")

if st.button("Evaluar Maquinaria", type="primary"):
    entrada = pd.DataFrame([[temperatura, vibracion, horas, presion]], columns=FEATURES)
    estado = int(modelo.predict(entrada)[0])
    probas = modelo.predict_proba(entrada)[0]
    prob_estado = probas[list(modelo.classes_).index(estado)] * 100

    st.subheader("📊 Diagnóstico del Modelo")
    msg = f"**{NOMBRES_ESTADO[estado]}** (Probabilidad: {prob_estado:.1f}%)"
    if estado == 0:
        st.success(f"✅ {msg}")
    elif estado == 1:
        st.warning(f"⚠️ {msg}")
    else:
        st.error(f"🚨 {msg}")

    prob_df = pd.DataFrame(
        {"Probabilidad (%)": [p * 100 for p in probas]},
        index=[NOMBRES_ESTADO[int(c)] for c in modelo.classes_],
    )
    st.bar_chart(prob_df)

    # --- Orden de trabajo con Groq (resiliente a fallos) ---
    st.subheader("🤖 Documento de Mantenimiento (Groq API)")
    lecturas = (f"- Temperatura: {temperatura} °C\n- Vibración: {vibracion} mm/s\n"
                f"- Horas de operación: {horas} hrs\n- Presión: {presion} PSI\n"
                f"- Diagnóstico del modelo ML: {NOMBRES_ESTADO[estado]} ({prob_estado:.1f}%)")
    if estado == 0:
        prompt = (f"Lecturas de la máquina:\n{lecturas}\n\nRedacta un dictamen BREVE (máx. 5 líneas) "
                  "en Markdown de monitoreo preventivo de rutina.")
    else:
        folio = f"OT-{datetime.now():%Y%m%d}-{uuid.uuid4().hex[:4].upper()}"
        urgencia = "URGENTE: incluye protocolo de paro inmediato" if estado == 2 else "PREVENTIVA programada"
        prompt = (f"Lecturas de la máquina:\n{lecturas}\n\nGenera una Orden de Trabajo {urgencia} en Markdown "
                  f"con exactamente estas 4 secciones: **Folio** (usa {folio}), **Diagnóstico**, "
                  "**Acciones Técnicas** (3 acciones numeradas, específicas a estas lecturas) y "
                  "**Equipo de Protección Personal (EPP)** (lista de equipo concreto: casco, guantes dieléctricos, etc.). "
                  "Sé detallado y profesional: el Diagnóstico en un párrafo de 4 a 6 líneas que explique qué indica cada lectura; "
                  "cada acción técnica con 3 a 4 líneas (qué hacer, con qué herramienta y cómo verificar). "
                  "Termina la orden completa, sin cortar ninguna sección.")
    try:
        with st.spinner("Generando documento con Groq..."):
            texto, modelo_groq, truncado = generar_texto_groq(prompt)
        st.caption(f"⚡ Modelo Groq: `{modelo_groq}`")
        st.markdown(texto)
        if truncado:
            st.warning("⚠️ La respuesta se cortó por límite de longitud. Vuelve a pulsar Evaluar.")
    except Exception as e:
        st.warning("⚠️ No se pudo generar el documento con Groq (clave inválida, límite de peticiones o sin conexión). "
                   "El diagnóstico de Machine Learning anterior sigue siendo válido.")
        st.caption(f"Detalle técnico: {type(e).__name__}")
