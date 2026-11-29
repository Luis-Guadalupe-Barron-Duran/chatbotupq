import os
import json
import logging
from logging.handlers import RotatingFileHandler
import joblib
import pandas as pd
import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "Models")
LOGS_DIR = os.path.join(BASE_DIR, "Logs")
DATA_PATH = os.path.join(BASE_DIR, "Data", "Dataset_UPQ_v2.csv")
LOGO_UPQ = os.path.join(BASE_DIR, "Frontend", "Assets", "UPQ-Logo.png")
LOGO_CARDENAL = os.path.join(BASE_DIR, "Frontend", "Assets", "Cardenal.png")

os.makedirs(LOGS_DIR, exist_ok=True)
logger = logging.getLogger("chatbot")
logger.setLevel(logging.INFO)
logger.propagate = False
if not logger.handlers:
    manejador_log = RotatingFileHandler(
        os.path.join(LOGS_DIR, "chatbot.log"),
        maxBytes=1_000_000,
        backupCount=5,
        encoding="utf-8"
    )
    manejador_log.setFormatter(logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    ))
    logger.addHandler(manejador_log)

st.set_page_config(
    page_title="Chatbot UPQ",
    page_icon=LOGO_CARDENAL if os.path.exists(LOGO_CARDENAL) else "🎓",
    layout="centered"
)

st.markdown("""
    <style>
        .stButton > button {
            background-color: #1d2951;
            color: white;
            font-weight: bold;
            border-radius: 8px;
            width: 100%;
            border: none;
        }
        .stButton > button:hover {
            background-color: #c8102e;
            color: white;
        }
        h1 {
            color: #1d2951 !important;
        }
    </style>
""", unsafe_allow_html=True)

@st.cache_resource
def cargar_recursos():
    modelo = joblib.load(os.path.join(MODELS_DIR, "modelo1.pkl"))
    vectorizador = joblib.load(os.path.join(MODELS_DIR, "vectorizador1.pkl"))
    df = pd.read_csv(DATA_PATH)
    respuestas = (
        df.dropna(subset=["intencion", "respuesta"])
        .drop_duplicates(subset=["intencion"])
        .set_index("intencion")["respuesta"]
        .to_dict()
    )
    return modelo, vectorizador, respuestas

modelo, vectorizador, respuestas_por_intencion = cargar_recursos()
UMBRAL_CONFIANZA = 0.35

with st.sidebar:
    col1, col2 = st.columns([2, 1])
    with col1:
        st.markdown("## **UPQ**")
    with col2:
        if os.path.exists(LOGO_CARDENAL):
            st.image(LOGO_CARDENAL, width=55)

    if st.button("+ Nuevo chat"):
        st.session_state.mensajes = []
        st.rerun()

    st.divider()
    st.caption("**Asistente Virtual Institucional**")

if os.path.exists(LOGO_UPQ):
    col_izq, col_centro, col_der = st.columns([1.2, 1, 1.2])
    with col_centro:
        st.image(LOGO_UPQ, width=140)

st.markdown("<h1 style='text-align: center;'>¿Cuál es tu pregunta?</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; color: #666666;'>Escribe tus dudas sobre la Universidad Politécnica de Querétaro.</p>", unsafe_allow_html=True)

if "mensajes" not in st.session_state:
    st.session_state.mensajes = []

for msg in st.session_state.mensajes:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("Escribe tu pregunta aquí..."):
    st.session_state.mensajes.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    texto_tfidf = vectorizador.transform([prompt])
    probabilidades = modelo.predict_proba(texto_tfidf)[0]
    indice_max = probabilidades.argmax()
    confianza = float(probabilidades[indice_max])
    intencion = modelo.classes_[indice_max]

    if confianza < UMBRAL_CONFIANZA:
        respuesta_bot = (
            "No estoy seguro de haber entendido tu duda. "
            "¿Podrías reformularla o preguntar sobre trámites, ubicaciones o carreras de la UPQ?"
        )
        decision = "RECHAZAR: confianza menor al umbral"
    else:
        if intencion in respuestas_por_intencion:
            respuesta_bot = respuestas_por_intencion[intencion]
            decision = "RESPONDER: confianza igual o mayor al umbral"
        else:
            respuesta_bot = "Encontré el tema, pero aún no tengo una respuesta configurada para él."
            decision = "RESPUESTA FALTANTE: la intención no tiene respuesta configurada"

    mejores_predicciones = sorted(
        zip(modelo.classes_, probabilidades),
        key=lambda prediccion: float(prediccion[1]),
        reverse=True
    )[:3]
    detalle_predicciones = "\n".join(
        f"  - {str(clase)}: {float(probabilidad):.2%}"
        for clase, probabilidad in mejores_predicciones
    )
    logger.info(
        "Consulta del usuario\n"
        "  Pregunta: %s\n"
        "  Intención elegida: %s (confianza: %.2f%%)\n"
        "  Umbral configurado: %.2f%%\n"
        "  Decisión: %s\n"
        "  Mejores intenciones:\n%s\n"
        "  Respuesta entregada: %s",
        json.dumps(prompt, ensure_ascii=False),
        str(intencion),
        confianza * 100,
        UMBRAL_CONFIANZA * 100,
        decision,
        detalle_predicciones,
        json.dumps(respuesta_bot, ensure_ascii=False)
    )

    st.session_state.mensajes.append({"role": "assistant", "content": respuesta_bot})
    with st.chat_message("assistant"):
        st.markdown(respuesta_bot)