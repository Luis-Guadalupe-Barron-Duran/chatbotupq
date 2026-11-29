INSTRUICCIONES PARA CORRER EL PROYECTO

1.- Acceder a la terminal ubicandose en la carpeta raiz de proyecto
	ejemplo:  C:\chatbotupq-main>

2.- Ingresar el comando para correr los requerimientos
	pip install -r requirements.txt

3.- Ejecutar este comando para correr el proyecto
	streamlit run app1.py

REGISTRO DEL CHATBOT

El comportamiento del modelo se guarda en `Logs/chatbot.log`. Cada consulta
registra la pregunta, la intención elegida, su confianza, el umbral, las tres
intenciones más probables, la decisión de responder o rechazar y la respuesta
entregada. El archivo rota al llegar a 1 MB y conserva hasta cinco respaldos.

El registro se guarda localmente e incluye las preguntas y respuestas; evita
compartirlo si contiene información privada.