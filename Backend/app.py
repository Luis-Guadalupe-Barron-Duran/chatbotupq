import os
import joblib
import pandas as pd
from flask import Flask, request, jsonify, send_from_directory

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FRONTEND_DIR = os.path.join(BASE_DIR, "..", "Frontend")
MODELS_DIR = os.path.join(BASE_DIR, "..", "Models")
DATA_PATH = os.path.join(BASE_DIR, "..", "Data", "Dataset_UPQ_v2.csv")

app = Flask(__name__, static_folder=FRONTEND_DIR, static_url_path="")

modelo = joblib.load(os.path.join(MODELS_DIR, "modelo1.pkl"))
vectorizador = joblib.load(os.path.join(MODELS_DIR, "vectorizador1.pkl"))

df = pd.read_csv(DATA_PATH)
respuestas_por_intencion = (
    df.dropna(subset=["intencion", "respuesta"])
    .drop_duplicates(subset=["intencion"])
    .set_index("intencion")["respuesta"]
    .to_dict()
)

UMBRAL_CONFIANZA = 0.35


@app.route("/")
def inicio():
    return send_from_directory(os.path.join(FRONTEND_DIR, "Html"), "Index.html")


@app.route("/preguntar", methods=["POST"])
def preguntar():
    datos = request.get_json(silent=True) or {}
    pregunta = str(datos.get("pregunta", "")).strip()

    if not pregunta:
        return jsonify({"respuesta": "Por favor, escribe una pregunta."}), 400

    texto_tfidf = vectorizador.transform([pregunta])
    probabilidades = modelo.predict_proba(texto_tfidf)[0]
    indice_max = probabilidades.argmax()
    confianza = float(probabilidades[indice_max])
    intencion = modelo.classes_[indice_max]

    if confianza < UMBRAL_CONFIANZA:
        respuesta = (
            "No estoy seguro de haber entendido tu duda. "
            "¿Podrías reformularla o preguntar sobre trámites, ubicaciones o carreras de la UPQ?"
        )
    else:
        respuesta = respuestas_por_intencion.get(
            intencion,
            "Encontré el tema, pero aún no tengo una respuesta configurada para él."
        )

    return jsonify({
        "respuesta": respuesta,
        "intencion": intencion,
        "confianza": round(confianza, 3)
    })


if __name__ == "__main__":
    app.run(debug=True, port=5000)