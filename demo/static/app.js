"use strict";

const $ = (id) => document.getElementById(id);
const remoto = location.protocol === "https:";
const video = $("videoAlta") || document.createElement("video");
video.muted = true;
video.playsInline = true;
const captura = document.createElement("canvas");
let turno = 0;

function mensaje(texto = "", error = false) {
  $("mensaje").textContent = texto;
  $("mensaje").classList.toggle("error", error);
}

function detener() {
  turno++;
  video.srcObject?.getTracks().forEach(track => track.stop());
  video.srcObject = null;
  captura.width = captura.height = 0;
}

async function abrirCamara() {
  if (!navigator.mediaDevices?.getUserMedia)
    throw Error("Para habilitar la cámara, abrí localhost en la notebook o el enlace HTTPS en el Android.");
  const actual = ++turno;
  const stream = await navigator.mediaDevices.getUserMedia({
    video: {facingMode: "user", width: {ideal: 960}, height: {ideal: 540}}, audio: false
  });
  if (actual !== turno) {
    stream.getTracks().forEach(track => track.stop());
    return false;
  }
  video.srcObject = stream;
  await video.play();
  return actual === turno;
}

function fotografiar() {
  if (!video.videoWidth) throw Error("Esperá a que la cámara entregue una imagen.");
  const escala = Math.min(1, 960 / Math.max(video.videoWidth, video.videoHeight));
  captura.width = Math.round(video.videoWidth * escala);
  captura.height = Math.round(video.videoHeight * escala);
  captura.getContext("2d").drawImage(video, 0, 0, captura.width, captura.height);
  return new Promise((resolve, reject) => captura.toBlob(
    blob => blob ? resolve(blob) : reject(Error("Reintentá la captura.")), "image/jpeg", 0.88));
}

async function api(ruta, opciones) {
  const r = await fetch("/api/" + ruta, {...opciones, cache: "no-store", signal: AbortSignal.timeout(12000)});
  const datos = await r.json();
  if (!r.ok) throw Error(datos.error || "El puesto no pudo responder.");
  return datos;
}

function explicar(error) {
  if (error.name === "NotAllowedError") return "Permití el acceso a la cámara en el navegador y reintentá.";
  if (error.name === "NotReadableError") return "La cámara está ocupada. Cerrá la otra vista y reintentá.";
  if (error.name === "NotFoundError") return "Conectá una cámara a este puesto y reintentá.";
  if (error.name === "TypeError" || error.name === "TimeoutError") return "Se perdió el enlace con la notebook. Revisá la conexión y reintentá.";
  return error.message;
}

window.addEventListener("pagehide", detener);

if (document.body.dataset.puesto === "alta") {
  if (remoto) {
    $("volver").hidden = true;
    if (location.hash.length > 1) {
      sessionStorage.setItem("puestoAlta", location.hash.slice(1));
      history.replaceState(null, "", location.pathname);
    }
  }
  function cerrarCamara() {
    detener();
    video.hidden = $("cancelar").hidden = true;
    $("continuar").textContent = "Activar cámara frontal";
  }
  $("cancelar").onclick = cerrarCamara;
  $("acepto").onchange = () => { if (!$("acepto").checked) cerrarCamara(); };
  $("formulario").onsubmit = async (evento) => {
    evento.preventDefault();
    if (!$("acepto").checked) return;
    const boton = $("continuar");
    boton.disabled = true;
    mensaje();
    try {
      if (!video.srcObject) {
        if (!await abrirCamara() || !$("acepto").checked) return;
        video.hidden = $("cancelar").hidden = false;
        boton.textContent = "Sacar foto y darme de alta";
      } else {
        const actual = turno;
        const foto = await fotografiar();
        if (actual !== turno || !$("acepto").checked) return;
        const headers = {"Content-Type": "image/jpeg", "X-Consentimiento": "si",
          "X-Apodo": encodeURIComponent($("apodo").value.trim())};
        if (remoto) headers.Authorization = "Bearer " + (sessionStorage.getItem("puestoAlta") || "");
        // Una vez enviada, el alta termina antes de permitir otra operación.
        $("cancelar").disabled = $("acepto").disabled = $("apodo").disabled = true;
        const alta = await api("alta", {method: "POST", headers, body: foto});
        cerrarCamara();
        $("formulario").reset();
        $("formulario").hidden = true;
        $("invitacion").textContent = alta.apodo + ", acercate a la cámara del puesto en vivo.";
        $("exito").hidden = false;
      }
    } catch (err) {
      mensaje(explicar(err), true);
    } finally {
      boton.disabled = $("cancelar").disabled = $("acepto").disabled = $("apodo").disabled = false;
    }
  };
  $("siguiente").onclick = () => {
    $("exito").hidden = true;
    $("invitacion").textContent = "";
    $("formulario").hidden = false;
    $("apodo").focus();
    mensaje();
  };
} else {
  const lienzo = $("resultado");
  const ctx = lienzo.getContext("2d");
  const panel = $("comparacion");
  const nombresModelos = {"mbf-arcface-afin-s0": "ArcFace", "mbf-triplet-afin-s0": "Triplet"};
  let umbrales;
  let totalReferencias = -1;
  function perfiles(preferido) {
    const opciones = Object.entries(umbrales[$("modelo").value]).map(([id, corte]) =>
      new Option((id === "estricto" ? "Estricto" : "Flexible") + " · " + corte.toFixed(3), id));
    $("perfil").replaceChildren(...opciones);
    if (opciones.some(o => o.value === preferido)) $("perfil").value = preferido;
  }
  async function controles() {
    const datos = await api("modelo");
    umbrales = datos.umbrales;
    $("modelo").replaceChildren(...Object.keys(umbrales).map(k => new Option(nombresModelos[k] || k, k)));
    $("modelo").value = datos.modelo;
    perfiles(datos.perfil);
    $("activo").textContent = nombresModelos[datos.modelo] + " · umbral " + umbrales[datos.modelo][datos.perfil].toFixed(3);
    $("aplicar").disabled = false;
  }
  async function referencias() {
    const {apodos} = await api("galeria");
    const previo = $("referencia").value;
    $("referencia").replaceChildren(new Option("Mejor candidato", ""), ...apodos.map(n => new Option(n, n)));
    if (apodos.includes(previo)) $("referencia").value = previo;
    totalReferencias = apodos.length;
  }
  panel.ontoggle = () => {
    if (panel.open) Promise.all([controles(), referencias()]).catch(err => mensaje(explicar(err), true));
  };
  controles().catch(err => mensaje(explicar(err), true));
  $("modelo").onchange = () => perfiles($("perfil").value);
  $("aplicar").onclick = async () => {
    try {
      $("aplicar").disabled = true;
      await api("modelo", {method: "POST", headers: {"X-Modelo": $("modelo").value, "X-Perfil": $("perfil").value}});
      await controles();
      mensaje("Modelo y umbral aplicados a la tanda.");
    } catch (err) { mensaje(explicar(err), true); $("aplicar").disabled = false; }
  };
  function comparar(datos) {
    const filas = [];
    for (const [i, cara] of datos.caras.entries()) {
      const cos = cara.cosenoReferencia ?? cara.coseno;
      if (cos === undefined) continue;
      const margen = cos - datos.umbral;
      const fila = document.createElement("div");
      fila.className = "medicion";
      const texto = document.createElement("span");
      texto.textContent = "Cara " + (i + 1) + " ↔ " + (cara.referencia || cara.candidato) +
        " · cos " + cos.toFixed(3) + " · " + Math.abs(margen).toFixed(3) +
        (margen >= 0 ? " por encima" : " por debajo");
      const escala = document.createElement("div");
      escala.className = "escala";
      const barra = document.createElement("i");
      barra.style.width = (50 * (1 + cos)) + "%";
      barra.style.backgroundColor = margen >= 0 ? "var(--genuine)" : "var(--impostor)";
      const marca = document.createElement("b");
      marca.style.left = (50 * (1 + datos.umbral)) + "%";
      escala.append(barra, marca);
      fila.append(texto, escala);
      filas.push(fila);
    }
    $("lectura").textContent = !datos.inscriptos ? "La tanda todavía no tiene templates." :
      !datos.caras.length ? "Buscando caras en la cámara…" :
      "La barra va de −1 a 1 y muestra el coseno entre la cara y el template. La marca indica el umbral " + datos.umbral.toFixed(3) + ".";
    $("mediciones").replaceChildren(...filas);
  }
  function pausar() {
    $("mediciones").replaceChildren();
    $("lectura").textContent = "Activá la cámara para comparar cada cara con su referencia.";
    detener();
    lienzo.width = lienzo.height = 0;
    lienzo.hidden = $("pausar").hidden = true;
    $("espera").hidden = false;
    mensaje();
  }
  function dibujar(caras) {
    lienzo.width = captura.width;
    lienzo.height = captura.height;
    ctx.drawImage(captura, 0, 0);
    ctx.font = '700 18px "Space Grotesk", system-ui';
    const tono = nombre => getComputedStyle(document.documentElement).getPropertyValue(nombre);
    for (const [i, cara] of caras.entries()) {
      const [x, y, x2, y2] = cara.caja;
      const etiqueta = (panel.open ? (i + 1) + " · " : "") + (cara.apodo || "Sin coincidencia") +
        (cara.coseno == null ? "" : " · cos " + cara.coseno.toFixed(3));
      const color = tono(cara.apodo ? "--genuine" : "--impostor");
      ctx.strokeStyle = ctx.fillStyle = color;
      ctx.lineWidth = 1;
      ctx.strokeRect(x, y, x2 - x, y2 - y);
      const lado = Math.min(x2 - x, y2 - y) / 4;
      ctx.lineWidth = 5;
      ctx.beginPath();
      for (const [ex, ey, dx, dy] of [[x, y, lado, lado], [x2, y, -lado, lado], [x2, y2, -lado, -lado], [x, y2, lado, -lado]]) {
        ctx.moveTo(ex + dx, ey);
        ctx.lineTo(ex, ey);
        ctx.lineTo(ex, ey + dy);
      }
      ctx.stroke();
      const ancho = ctx.measureText(etiqueta).width + 14;
      const izq = Math.max(0, Math.min(x, lienzo.width - ancho));
      const arriba = Math.max(0, Math.min(y - 25, lienzo.height - 25));
      ctx.fillRect(izq, arriba, ancho, 25);
      ctx.fillStyle = tono("--canvas");
      ctx.fillText(etiqueta, izq + 7, arriba + 19);
    }
  }
  async function transmitir(actual) {
    while (actual === turno) {
      const foto = await fotografiar();
      if (actual !== turno) return;
      const datos = await api("reconocer", {method: "POST", headers: {"Content-Type": "image/jpeg",
        "X-Apodo": panel.open ? encodeURIComponent($("referencia").value) : ""}, body: foto});
      if (actual !== turno) return;
      dibujar(datos.caras);
      $("activo").textContent = nombresModelos[datos.modelo] + " · umbral " + datos.umbral.toFixed(3);
      if (panel.open) {
        comparar(datos);
        if (datos.inscriptos !== totalReferencias) await referencias();
      }
      await new Promise(resolve => requestAnimationFrame(resolve));
    }
  }
  $("activar").onclick = async () => {
    const boton = $("activar");
    boton.disabled = true;
    mensaje();
    let actual;
    try {
      if (!await abrirCamara()) return;
      actual = turno;
      lienzo.hidden = $("pausar").hidden = false;
      $("espera").hidden = true;
      boton.disabled = false;
      await transmitir(actual);
    } catch (err) {
      if (actual === undefined || turno === actual) { pausar(); mensaje(explicar(err), true); }
    } finally { boton.disabled = false; }
  };
  $("pausar").onclick = pausar;
  $("pantalla").onclick = async () => {
    try {
      if (document.fullscreenElement) await document.exitFullscreen();
      else await document.documentElement.requestFullscreen();
    } catch (err) { mensaje(explicar(err), true); }
  };
  function lista({apodos}) {
    const select = $("apodos");
    const previo = select.value;
    select.replaceChildren(...apodos.map(n => new Option(n, n)));
    if (apodos.includes(previo)) select.value = previo;
    if (!apodos.length) select.add(new Option("Tanda vacía", ""));
    $("borrar").disabled = $("vaciar").disabled = !apodos.length;
  }
  async function gestionar(accion) {
    const nombre = $("apodos").value;
    if (accion === "vaciar" && !confirm("¿Borrar todos los apodos y vectores de esta tanda?")) return;
    try {
      lista(await api(accion, accion === "galeria" ? {} : {
        method: "POST", headers: {"X-Apodo": encodeURIComponent(nombre)}
      }));
      if (accion !== "galeria") mensaje(accion === "borrar" ? "Apodo borrado." : "Tanda vacía.");
    } catch (err) { mensaje(explicar(err), true); }
  }
  $("admin").ontoggle = () => { if ($("admin").open) gestionar("galeria"); };
  $("borrar").onclick = () => gestionar("borrar");
  $("vaciar").onclick = () => gestionar("vaciar");
}
