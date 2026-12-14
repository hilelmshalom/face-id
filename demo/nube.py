"""Aplicación WSGI de Cloud Run. Un proceso y una única alta en vuelo por puesto."""

import base64
import hashlib
import hmac
import json
import os
import secrets
from http import HTTPStatus
from pathlib import Path
from threading import Condition
from time import monotonic

STATIC = Path(__file__).with_name("static")


def clave_alta(maestra):
    return hmac.new(maestra.encode(), b"face-id/alta/v1", hashlib.sha256).hexdigest()


class Relevo:
    def __init__(self, clave):
        if len(clave) < 32 or not clave.isascii():
            raise ValueError(
                "DEMO_CLAVE requiere una clave ASCII aleatoria de al menos 32 caracteres."
            )
        self.clave = clave
        self.cond = Condition()
        self.pendiente = None
        self.presencia = float("-inf")

    def alta(self, nombre, foto):
        with self.cond:
            if monotonic() - self.presencia > 4:
                return 503, {
                    "error": "La notebook está desconectada. Reintentá en un momento."
                }
            if self.pendiente:
                return 409, {"error": "Hay otra alta en curso. Reintentá."}
            alta = {
                "id": secrets.token_hex(16),
                "nombre": nombre,
                "foto": base64.b64encode(foto).decode(),
                "respuesta": None,
            }
            self.pendiente = alta
            self.cond.notify_all()
            try:
                if self.cond.wait_for(lambda: alta["respuesta"] is not None, timeout=8):
                    return alta["respuesta"]
                return 504, {
                    "error": "Sin confirmación. Consultá al operador antes de repetir el alta."
                }
            finally:
                self.pendiente = None

    def retirar(self):
        with self.cond:
            self.presencia = monotonic()
            if self.pendiente and self.pendiente["foto"]:
                alta = self.pendiente
                foto = alta.pop("foto")
                alta["foto"] = None
                return 200, {"id": alta["id"], "nombre": alta["nombre"], "foto": foto}
            return 200, {}

    def confirmar(self, datos):
        with self.cond:
            alta = self.pendiente
            if not alta or alta["id"] != datos.get("id"):
                return 410, {"error": "Alta vencida."}
            estado, resultado = datos["estado"], datos["resultado"]
            if estado not in (200, 400, 409, 422, 500) or not isinstance(
                resultado, dict
            ):
                raise ValueError("Confirmación inválida")
            alta["respuesta"] = estado, resultado
            self.cond.notify_all()
            return 200, {}


def crear_app(clave):
    relevo = Relevo(clave)
    rutas = {
        "/": "alta.html",
        "/alta": "alta.html",
        "/estilo.css": "estilo.css",
        "/app.js": "app.js",
        "/marca.svg": "marca.svg",
        "/inter.woff2": "inter.woff2",
        "/jetbrains-mono.woff2": "jetbrains-mono.woff2",
        "/space-grotesk.woff2": "space-grotesk.woff2",
    }
    tipos = {
        ".html": "text/html",
        ".js": "text/javascript",
        ".css": "text/css",
        ".svg": "image/svg+xml",
        ".woff2": "font/woff2",
    }

    def atender(e):
        ruta = e["PATH_INFO"]
        if e["REQUEST_METHOD"] == "GET" and ruta in rutas:
            archivo = STATIC / rutas[ruta]
            pagina = archivo.read_bytes()
            if archivo.suffix == ".html":
                pagina = pagina.replace(
                    b"<!-- transferencia -->",
                    (
                        "<p>Para esta demostración educativa, tu foto y apodo viajan a Google Cloud "
                        "en Santiago de Chile y de allí a la notebook del evento. El servidor los "
                        "mantiene en memoria durante el alta.</p>"
                    ).encode(),
                ).replace(
                    b"Acepto participar",
                    b"Acepto esta transferencia a Chile, participar",
                )
            return 200, pagina, tipos[archivo.suffix]
        if e["REQUEST_METHOD"] != "POST" or ruta not in (
            "/api/alta",
            "/retirar",
            "/confirmar",
        ):
            return 404, {"error": "Ruta desconocida."}
        puesto = ruta == "/api/alta"
        esperada = clave_alta(clave) if puesto else clave
        enviada = e.get("HTTP_AUTHORIZATION", "").encode("latin1")
        if not hmac.compare_digest(enviada, ("Bearer " + esperada).encode()):
            return 403, {"error": "Abrí el enlace del puesto."}
        if ruta == "/retirar":
            return relevo.retirar()
        largo = int(e.get("CONTENT_LENGTH") or "0")
        if not 0 < largo <= (1_000_000 if puesto else 2048):
            return 413, {"error": "Tamaño inválido."}
        if puesto:
            if (
                e.get("CONTENT_TYPE") != "image/jpeg"
                or e.get("HTTP_X_CONSENTIMIENTO") != "si"
            ):
                return 400, {"error": "Se requieren consentimiento y una captura JPEG."}
            return relevo.alta(e.get("HTTP_X_APODO", ""), e["wsgi.input"].read(largo))
        return relevo.confirmar(json.loads(e["wsgi.input"].read(largo)))

    def app(environ, start_response):
        try:
            estado, cuerpo, *mime = atender(environ)
        except (KeyError, TypeError, ValueError, AttributeError):
            estado, cuerpo, mime = 400, {"error": "Petición inválida."}, []
        if not mime:
            cuerpo = json.dumps(cuerpo).encode()
        start_response(
            f"{estado} {HTTPStatus(estado).phrase}",
            [
                ("Content-Type", (mime or ["application/json"])[0] + "; charset=utf-8"),
                ("Content-Length", str(len(cuerpo))),
                ("Cache-Control", "no-store"),
                ("Referrer-Policy", "no-referrer"),
                ("X-Content-Type-Options", "nosniff"),
                (
                    "Content-Security-Policy",
                    "default-src 'self'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'",
                ),
            ],
        )
        return [cuerpo]

    return app


def produccion():
    return crear_app(os.environ["DEMO_CLAVE"])
