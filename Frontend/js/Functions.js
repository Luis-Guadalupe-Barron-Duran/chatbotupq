document.addEventListener("DOMContentLoaded", () => {
  const formChat = document.getElementById("form-chat");
  const inputPregunta = document.getElementById("input-pregunta");
  const pantallaBienvenida = document.getElementById("pantalla-bienvenida");
  const historialChat = document.getElementById("historial-chat");
  const btnNuevoChat = document.getElementById("btn-nuevo-chat");

  function agregarMensaje(texto, remitente) {
    if (pantallaBienvenida.style.display !== "none") {
      pantallaBienvenida.style.display = "none";
      historialChat.style.display = "flex";
    }

    const burbuja = document.createElement("div");
    burbuja.classList.add("mensaje");
    burbuja.classList.add(remitente === "usuario" ? "mensaje-usuario" : "mensaje-bot");
    burbuja.textContent = texto;

    historialChat.appendChild(burbuja);
    historialChat.scrollTop = historialChat.scrollHeight;
    return burbuja;
  }

  formChat.addEventListener("submit", async (e) => {
    e.preventDefault();

    const pregunta = inputPregunta.value.trim();
    if (!pregunta) return;

    agregarMensaje(pregunta, "usuario");
    inputPregunta.value = "";
    inputPregunta.disabled = true;

    const burbujaCarga = agregarMensaje("Escribiendo...", "bot");

    try {
      const respuestaHttp = await fetch("/preguntar", {
        method: "POST",
        headers: {
          "Content-Type": "application/json"
        },
        body: JSON.stringify({ pregunta })
      });

      const datos = await respuestaHttp.json();
      burbujaCarga.textContent = datos.respuesta || "No se recibió respuesta del servidor.";
    } catch (error) {
      burbujaCarga.textContent = "Error de conexión con el servidor. Verifica que app.py esté corriendo.";
      console.error("Error al consultar /preguntar:", error);
    } finally {
      inputPregunta.disabled = false;
      inputPregunta.focus();
      historialChat.scrollTop = historialChat.scrollHeight;
    }
  });

  btnNuevoChat.addEventListener("click", (e) => {
    e.preventDefault();
    historialChat.innerHTML = "";
    historialChat.style.display = "none";
    pantallaBienvenida.style.display = "flex";
    inputPregunta.value = "";
    inputPregunta.focus();
  });
});