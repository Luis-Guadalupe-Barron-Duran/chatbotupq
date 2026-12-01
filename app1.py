import os
import json
import logging
import re
import unicodedata
import uuid
from datetime import datetime
from difflib import get_close_matches
from logging.handlers import RotatingFileHandler

import joblib
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from sklearn.metrics.pairwise import cosine_similarity

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "Models")
LOGS_DIR = os.path.join(BASE_DIR, "Logs")
DATA_PATH = os.path.join(BASE_DIR, "Data", "Dataset_UPQ_v5.csv")
LOGO_UPQ = os.path.join(BASE_DIR, "Frontend", "Assets", "UPQ-Logo.png")
LOGO_CARDENAL = os.path.join(BASE_DIR, "Frontend", "Assets", "Cardenal.png")

PALABRAS_VACIAS = {
    "a", "al", "algo", "como", "con", "cual", "cuales", "cuando", "de",
    "del", "donde", "el", "ella", "en", "es", "esta", "este", "la", "las",
    "le", "lo", "los", "me", "mi", "mis", "para", "por", "que", "quien",
    "se", "si", "son", "su", "sus", "te", "tu", "un", "una", "uno", "unos",
    "unas", "y", "hola", "buenos", "dias", "tardes", "noches", "gracias", "oye"
}

SALUDOS = {
    "hola", "buenos dias", "buenas tardes", "buenas noches",
    "que tal", "saludos", "hola upq", "buen dia"
}
DESPEDIDAS = {
    "gracias", "muchas gracias", "adios", "hasta luego", "bye", "nos vemos"
}

UMBRAL_SIMILITUD = 0.28
UMBRAL_CONFIANZA = 0.35
UMBRAL_SUGERENCIA = 0.20
MAX_CHATS_HISTORIAL = 20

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

def normalizar_texto(texto):
    texto_norm = unicodedata.normalize("NFKD", str(texto).casefold())
    texto_sin_acentos = "".join(
        c for c in texto_norm if not unicodedata.combining(c)
    )
    return re.sub(r"[^a-z0-9\s]", "", texto_sin_acentos).strip()


def extraer_terminos(texto):
    texto_limpio = normalizar_texto(texto)
    return {
        termino
        for termino in texto_limpio.split()
        if len(termino) >= 3
        and not termino.isdigit()
        and termino not in PALABRAS_VACIAS
    }


def buscar_terminos_tolerantes(terminos_usuario, vocabulario_dataset):
    reconocidos = set()
    lista_vocab = list(vocabulario_dataset)
    for termino in terminos_usuario:
        if termino in vocabulario_dataset:
            reconocidos.add(termino)
        else:
            similares = get_close_matches(termino, lista_vocab, n=1, cutoff=0.80)
            if similares:
                reconocidos.add(similares[0])
    return sorted(reconocidos)

def sincronizar_localstorage(chats_dict):
    chats_ordenados = dict(
        sorted(
            chats_dict.items(),
            key=lambda item: item[1].get("actualizado", ""),
            reverse=True
        )[:MAX_CHATS_HISTORIAL]
    )
    datos_json = json.dumps(chats_ordenados, ensure_ascii=False)
    datos_escapados = json.dumps(datos_json)

    components.html(
        f"""
        <script>
            try {{
                window.parent.localStorage.setItem('upq_chatbot_chats', {datos_escapados});
            }} catch (e) {{
                console.warn('No se pudo acceder a localStorage:', e);
            }}
        </script>
        """,
        height=0,
        width=0
    )

def crear_nuevo_chat():
    chat_id = str(uuid.uuid4())[:8]
    ahora = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    st.session_state.chats[chat_id] = {
        "titulo": "Nueva conversación",
        "mensajes": [],
        "actualizado": ahora
    }
    st.session_state.chat_actual_id = chat_id
    st.session_state.sugerencias_activas = []

@st.cache_resource
def cargar_recursos():
    modelo = joblib.load(os.path.join(MODELS_DIR, "modelo.pkl"))
    vectorizador = joblib.load(os.path.join(MODELS_DIR, "vectorizador.pkl"))
    df = pd.read_csv(DATA_PATH)

    df_limpio = df.dropna(subset=["intencion", "respuesta"]).drop_duplicates(subset=["intencion"])
    respuestas = df_limpio.set_index("intencion")["respuesta"].to_dict()
    ejemplos_intencion = df_limpio.set_index("intencion")["pregunta"].to_dict()

    preguntas = df["pregunta"].dropna().astype(str)
    matriz_preguntas = vectorizador.transform(preguntas)

    vocabulario_preguntas = set()
    for pregunta in preguntas:
        vocabulario_preguntas.update(extraer_terminos(pregunta))

    return (
        modelo,
        vectorizador,
        respuestas,
        ejemplos_intencion,
        matriz_preguntas,
        vocabulario_preguntas
    )

def procesar_consulta(
    prompt,
    modelo,
    vectorizador,
    respuestas_por_intencion,
    ejemplos_por_intencion,
    matriz_preguntas,
    vocabulario_preguntas
):
    texto_limpio = normalizar_texto(prompt)

    if texto_limpio in SALUDOS:
        return (
            "¡Hola! Soy el asistente virtual de la UPQ. "
            "¿En qué te puedo ayudar hoy? (Ej. carreras, ubicación, becas, inscripciones).",
            "SALUDO",
            []
        )

    if texto_limpio in DESPEDIDAS:
        return (
            "¡Con gusto! Si tienes más dudas sobre la Universidad Politécnica de Querétaro, aquí estaré.",
            "DESPEDIDA",
            []
        )

    texto_tfidf = vectorizador.transform([prompt])
    terminos_usuario = extraer_terminos(prompt)
    terminos_reconocidos = buscar_terminos_tolerantes(terminos_usuario, vocabulario_preguntas)

    similitud_maxima = 0.0
    if texto_tfidf.nnz:
        similitud_maxima = float(cosine_similarity(texto_tfidf, matriz_preguntas).max())

    probabilidades = modelo.predict_proba(texto_tfidf)[0]
    indice_max = probabilidades.argmax()
    confianza = float(probabilidades[indice_max])
    intencion = modelo.classes_[indice_max]

    mejores_predicciones = sorted(
        zip(modelo.classes_, probabilidades),
        key=lambda pred: float(pred[1]),
        reverse=True
    )[:3]

    sugerencias = []
    if not terminos_reconocidos and similitud_maxima < 0.45:
        respuesta_bot = (
            "No encontré términos relacionados con la información de la UPQ. "
            "¿Podrías reformular tu pregunta?"
        )
        decision = "RECHAZAR: no hay términos informativos reconocidos"
    elif similitud_maxima < UMBRAL_SIMILITUD or confianza < UMBRAL_CONFIANZA:
        if confianza >= UMBRAL_SUGERENCIA:
            respuesta_bot = (
                "No estoy completamente seguro de lo que buscas, "
                "pero quizá te refieras a alguna de estas preguntas:"
            )
            sugerencias = [
                ejemplos_por_intencion[clase]
                for clase, prob in mejores_predicciones[:2]
                if clase in ejemplos_por_intencion and prob >= 0.15
            ]
            decision = "SUGERIR: confianza intermedia con opciones"
        else:
            respuesta_bot = (
                "No estoy seguro de haber entendido tu duda. "
                "¿Podrías reformularla o preguntar sobre trámites, ubicaciones o carreras de la UPQ?"
            )
            decision = "RECHAZAR: confianza/similitud menor al umbral"
    else:
        if intencion in respuestas_por_intencion:
            respuesta_bot = respuestas_por_intencion[intencion]
            decision = "RESPONDER: confianza igual o mayor al umbral"
        else:
            respuesta_bot = "Encontré el tema, pero aún no tengo una respuesta configurada para él."
            decision = "RESPUESTA FALTANTE: la intención no tiene respuesta configurada"

    detalle_predicciones = "\n".join(
        f"  - {str(clase)}: {float(probabilidad):.2%}"
        for clase, probabilidad in mejores_predicciones
    )
    logger.info(
        "Consulta del usuario\n"
        "  Pregunta: %s\n"
        "  Intención elegida: %s (confianza: %.2f%%)\n"
        "  Términos reconocidos: %s\n"
        "  Similitud máxima: %.2f%%\n"
        "  Decisión: %s\n"
        "  Mejores intenciones:\n%s\n"
        "  Respuesta entregada: %s",
        json.dumps(prompt, ensure_ascii=False),
        str(intencion),
        confianza * 100,
        json.dumps(terminos_reconocidos, ensure_ascii=False),
        similitud_maxima * 100,
        decision,
        detalle_predicciones,
        json.dumps(respuesta_bot, ensure_ascii=False)
    )

    return respuesta_bot, decision, sugerencias

st.set_page_config(
    page_title="Chatbot UPQ",
    page_icon=LOGO_CARDENAL if os.path.exists(LOGO_CARDENAL) else "🎓",
    layout="centered"
)

st.markdown("""
    <style>
        /* Botones principales y sugerencias */
        .stButton > button {
            background-color: #1d2951;
            color: #ffffff;
            font-weight: 500;
            border-radius: 20px;
            width: 100%;
            border: 1px solid rgba(255, 255, 255, 0.12);
            transition: all 0.2s ease;
        }
        .stButton > button:hover {
            background-color: #c8102e;
            color: #ffffff;
            border-color: #c8102e;
        }

        /* Botón "Nueva conversación" en sidebar */
        section[data-testid="stSidebar"] .stButton > button[kind="primary"] {
            background-color: #1d2951;
            color: #ffffff;
            border-radius: 20px;
            font-weight: 600;
            justify-content: center;
            padding: 0.5rem 1rem;
        }
        section[data-testid="stSidebar"] .stButton > button[kind="primary"]:hover {
            background-color: #c8102e;
            color: #ffffff;
        }

        /* Lista limpia de chats recientes en sidebar */
        section[data-testid="stSidebar"] .stButton > button[kind="secondary"] {
            background-color: transparent;
            color: inherit;
            text-align: left;
            justify-content: flex-start;
            border: none;
            border-radius: 20px;
            padding: 0.4rem 0.85rem;
            font-weight: 400;
            font-size: 0.88rem;
            box-shadow: none;
        }
        section[data-testid="stSidebar"] .stButton > button[kind="secondary"]:hover {
            background-color: rgba(255, 255, 255, 0.08);
            color: inherit;
        }

        /* Resaltado suave para el chat activo */
        section[data-testid="stSidebar"] div[class*="st-key-sel_active_"] button {
            background-color: rgba(255, 255, 255, 0.14);
            font-weight: 600;
        }

        /* Botón pequeño de eliminar chat */
        section[data-testid="stSidebar"] div[class*="st-key-del_"] button {
            background-color: transparent;
            color: inherit;
            opacity: 0.7;
            padding: 0.3rem;
            justify-content: center;
        }
        section[data-testid="stSidebar"] div[class*="st-key-del_"] button:hover {
            background-color: rgba(200, 16, 46, 0.25);
            color: #ff6b6b;
            opacity: 1;
        }
    </style>
""", unsafe_allow_html=True)

(
    modelo,
    vectorizador,
    respuestas_por_intencion,
    ejemplos_por_intencion,
    matriz_preguntas,
    vocabulario_preguntas
) = cargar_recursos()

if "chats" not in st.session_state:
    st.session_state.chats = {}

if not st.session_state.chats:
    crear_nuevo_chat()
elif "chat_actual_id" not in st.session_state or st.session_state.chat_actual_id not in st.session_state.chats:
    st.session_state.chat_actual_id = next(iter(st.session_state.chats))

if "sugerencias_activas" not in st.session_state:
    st.session_state.sugerencias_activas = []

with st.sidebar:
    col1, col2 = st.columns([3, 1])
    with col1:
        st.markdown("### **UPQ**")
    with col2:
        if os.path.exists(LOGO_CARDENAL):
            st.image(LOGO_CARDENAL, width=42)

    if st.button("Nueva conversación", icon=":material/edit_square:", type="primary", use_container_width=True):
        crear_nuevo_chat()
        st.rerun()

    st.markdown("<div style='margin-top: 14px; margin-bottom: 6px; font-size: 0.8rem; color: #556070; padding-left: 10px;'>Recientes</div>", unsafe_allow_html=True)

    chats_ordenados = sorted(
        st.session_state.chats.items(),
        key=lambda item: item[1].get("actualizado", ""),
        reverse=True
    )

    for cid, datos_chat in chats_ordenados:
        es_activo = (cid == st.session_state.chat_actual_id)
        titulo_corto = datos_chat["titulo"]
        if len(titulo_corto) > 26:
            titulo_corto = titulo_corto[:26] + "..."

        col_chat, col_del = st.columns([5.5, 1])

        with col_chat:
            clave_btn = f"sel_active_{cid}" if es_activo else f"sel_{cid}"
            if st.button(
                titulo_corto,
                key=clave_btn,
                type="secondary",
                use_container_width=True
            ):
                st.session_state.chat_actual_id = cid
                st.session_state.sugerencias_activas = []
                st.rerun()

        with col_del:
            if st.button("", icon=":material/delete:", key=f"del_{cid}", help="Eliminar chat"):
                del st.session_state.chats[cid]
                if not st.session_state.chats:
                    crear_nuevo_chat()
                elif st.session_state.chat_actual_id == cid:
                    st.session_state.chat_actual_id = next(iter(st.session_state.chats))
                st.rerun()

    st.divider()
    st.caption("Universidad Politécnica de Querétaro")

if os.path.exists(LOGO_UPQ):
    col_izq, col_centro, col_der = st.columns([1.2, 1, 1.2])
    with col_centro:
        st.image(LOGO_UPQ, width=140)

st.markdown("<h1 style='text-align: center;'>¿Cuál es tu pregunta?</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; color: #556070;'>Escribe tus dudas sobre la Universidad Politécnica de Querétaro.</p>", unsafe_allow_html=True)

chat_activo = st.session_state.chats[st.session_state.chat_actual_id]

for msg in chat_activo["mensajes"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

prompt_usuario = st.chat_input("Escribe tu pregunta aquí...")

if st.session_state.sugerencias_activas:
    cols = st.columns(len(st.session_state.sugerencias_activas))
    for idx, sug in enumerate(st.session_state.sugerencias_activas):
        if cols[idx].button(sug, key=f"sug_{idx}"):
            prompt_usuario = sug
            st.session_state.sugerencias_activas = []

if prompt_usuario:
    st.session_state.sugerencias_activas = []

    if not chat_activo["mensajes"]:
        chat_activo["titulo"] = prompt_usuario.strip()

    chat_activo["mensajes"].append({"role": "user", "content": prompt_usuario})

    respuesta_bot, _, sugerencias = procesar_consulta(
        prompt_usuario,
        modelo,
        vectorizador,
        respuestas_por_intencion,
        ejemplos_por_intencion,
        matriz_preguntas,
        vocabulario_preguntas
    )

    chat_activo["mensajes"].append({"role": "assistant", "content": respuesta_bot})
    chat_activo["actualizado"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    st.session_state.sugerencias_activas = sugerencias

    sincronizar_localstorage(st.session_state.chats)
    st.rerun()