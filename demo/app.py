"""Dos puestos, una galería efímera. Ejecutar desde la raíz con python -m demo.app."""

import argparse
import hmac
import ipaddress
import json
import math
import os
import secrets
import ssl
import sys
import threading
import unicodedata
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

from demo.modelo import CAPACIDAD, DETECTOR_HASH, PESOS, RUN, Modelo, datos_locales

BASE = Path(__file__).resolve().parent
ESTATICOS = {
    "/": "vivo.html",
    "/alta": "alta.html",
    "/estilo.css": "estilo.css",
    "/app.js": "app.js",
    "/marca.svg": "marca.svg",
    "/inter.woff2": "inter.woff2",
    "/jetbrains-mono.woff2": "jetbrains-mono.woff2",
    "/space-grotesk.woff2": "space-grotesk.woff2",
}
TIPOS = {
    ".html": "text/html",
    ".css": "text/css",
    ".js": "text/javascript",
    ".svg": "image/svg+xml",
    ".woff2": "font/woff2",
}


class ErrorDemo(ValueError):
    def __init__(self, mensaje, estado=400):
        super().__init__(mensaje)
        self.estado = estado


def cargar_perfiles(run):
    archivo = "calibracion.json" if run == RUN else f"calibracion-{run}.json"
    info = json.loads((BASE / archivo).read_text())
    cortes = {"estricto": info["umbral"], "flexible": info["flexible"]["umbral"]}
    if (
        info["fuente"] != "CASIA val"
        or info["galeria"] != CAPACIDAD
        or info["checkpoint_sha256"] != PESOS[run]
        or info["detector_sha256"] != DETECTOR_HASH
        or not all(math.isfinite(t) and -1 <= t <= 1 for t in cortes.values())
    ):
        raise ValueError("Calibración incompatible con el checkpoint.")
    return cortes


def leer_umbral():
    return cargar_perfiles(RUN)["estricto"]


def decodificar(datos):
    try:
        with Image.open(BytesIO(datos), formats=["JPEG"]) as img:
            if min(img.size) < 32 or max(img.size) > 1280:
                raise ErrorDemo(
                    "Usá una captura de cámara de hasta 1280 píxeles por lado."
                )
            return cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2BGR)
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ErrorDemo("No se pudo leer la captura JPEG.") from exc


def apodo_valido(valor):
    nombre = unicodedata.normalize("NFC", valor.strip())
    if not 1 <= len(nombre) <= 24 or not all(
        c.isalnum() or c in " -_." for c in nombre
    ):
        raise ErrorDemo(
            "Elegí un apodo de 1 a 24 caracteres, con letras, números, espacios, puntos o guiones."
        )
    return nombre


class Sesion:
    def __init__(self, modelo, umbral, alternativas=None):
        self.modelo = modelo
        self.umbral = umbral
        self.modelos = alternativas or {RUN: (modelo, {"estricto": umbral})}
        self.run = RUN
        self.perfil = "estricto"
        self.galeria = {}
        self.lock = threading.Lock()

    def alta(self, nombre, imagen):
        nombre = apodo_valido(nombre)
        with self.lock:
            if nombre.casefold() in self.galeria:
                raise ErrorDemo("Ese apodo ya está en uso.", 409)
            if len(self.galeria) >= CAPACIDAD:
                raise ErrorDemo(
                    "La tanda está llena. Pedile al operador que libere un lugar.", 409
                )
            caras = self.modelo.caras(imagen)
            if len(caras) != 1:
                raise ErrorDemo(
                    "Acercate y encuadrá una sola cara para dar el alta.", 422
                )
            vectores = {
                run: red.vectores(imagen, caras.points)[0]
                for run, (red, _) in self.modelos.items()
            }
            self.galeria[nombre.casefold()] = (nombre, vectores)
        return {"apodo": nombre}

    def configurar(self, run=None, perfil=None):
        with self.lock:
            if run is not None:
                if run not in self.modelos or perfil not in self.modelos[run][1]:
                    raise ErrorDemo("Elegí un modelo y un perfil disponibles.")
                self.run, self.perfil = run, perfil
                self.modelo, cortes = self.modelos[run]
                self.umbral = cortes[perfil]
            return {
                "modelo": self.run,
                "perfil": self.perfil,
                "umbrales": {k: cortes for k, (_, cortes) in self.modelos.items()},
            }

    def reconocer(self, imagen, referencia=""):
        with self.lock:
            caras = self.modelo.caras(imagen)
            salida = [{"caja": caja.tolist(), "apodo": None} for caja in caras.boxes]
            if salida and self.galeria:
                nombres, registros = zip(*self.galeria.values())
                galeria = [registro[self.run] for registro in registros]
                scores = (
                    self.modelo.vectores(imagen, caras.points) @ np.stack(galeria).T
                )
                for cara, fila in zip(salida, scores):
                    i = int(np.argmax(fila))
                    cara["candidato"] = nombres[i]
                    cara["coseno"] = float(np.clip(fila[i], -1, 1))
                    if referencia in nombres:
                        cara["referencia"] = referencia
                        cara["cosenoReferencia"] = float(
                            np.clip(fila[nombres.index(referencia)], -1, 1)
                        )
                    if fila[i] >= self.umbral:
                        cara["apodo"] = nombres[i]
            return {
                "caras": salida,
                "inscriptos": len(self.galeria),
                "umbral": self.umbral,
                "modelo": self.run,
                "perfil": self.perfil,
            }

    def administrar(self, accion, nombre=""):
        with self.lock:
            if accion == "vaciar":
                self.galeria.clear()
            elif accion == "borrar":
                self.galeria.pop(apodo_valido(nombre).casefold(), None)
            return {"apodos": sorted(n for n, _ in self.galeria.values())}


class Puesto(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(10)

    def log_message(self, *args):
        pass  # No registrar peticiones ni datos personales.

    def responder(self, estado, contenido, tipo="application/json"):
        if tipo == "application/json":
            contenido = json.dumps(contenido, allow_nan=False).encode()
        self.send_response(estado)
        self.send_header("Content-Type", tipo + "; charset=utf-8")
        self.send_header("Content-Length", str(len(contenido)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
        )
        self.end_headers()
        self.wfile.write(contenido)

    def autorizado(self, escritura=False):
        srv = self.server
        if self.headers.get("Host") not in srv.hosts:
            raise ErrorDemo("Dirección de puesto incorrecta.", 403)
        if escritura:
            esquema = "https" if srv.remoto else "http"
            if self.headers.get("Origin") != f"{esquema}://{self.headers['Host']}":
                raise ErrorDemo("Abrí la página de este puesto.", 403)
        if srv.remoto and self.path.startswith("/api/"):
            if self.path != "/api/alta":
                raise ErrorDemo("Este puesto solo permite altas.", 403)
            enviado = self.headers.get("Authorization", "").encode("latin-1")
            if not hmac.compare_digest(enviado, ("Bearer " + srv.clave).encode()):
                raise ErrorDemo("Abrí el enlace de alta que muestra la notebook.", 403)

    def do_GET(self):
        try:
            self.autorizado()
            if self.path == "/api/modelo":
                self.responder(200, self.server.sesion.configurar())
                return
            if self.path == "/api/galeria":
                self.responder(200, self.server.sesion.administrar("listar"))
                return
            nombre = ESTATICOS.get(self.path)
            if not nombre or (self.server.remoto and self.path == "/"):
                raise ErrorDemo("Página desconocida.", 404)
            archivo = BASE / "static" / nombre
            self.responder(200, archivo.read_bytes(), TIPOS[archivo.suffix])
        except ErrorDemo as exc:
            self.responder(exc.estado, {"error": str(exc)})

    def do_POST(self):
        try:
            self.autorizado(escritura=True)
            sesion = self.server.sesion
            nombre = unquote(self.headers.get("X-Apodo", ""))
            if self.path in ("/api/alta", "/api/reconocer"):
                if (
                    self.path == "/api/alta"
                    and self.headers.get("X-Consentimiento") != "si"
                ):
                    raise ErrorDemo("Se necesita el consentimiento antes del alta.")
                largo = self.headers.get("Content-Length", "")
                if not largo.isdecimal() or not 0 < int(largo) <= 1_000_000:
                    raise ErrorDemo("La captura está vacía o supera el límite.", 413)
                if self.headers.get_content_type() != "image/jpeg":
                    raise ErrorDemo("Se requiere una captura JPEG.", 415)
                imagen = decodificar(self.rfile.read(int(largo)))
                resultado = (
                    sesion.alta(nombre, imagen)
                    if self.path == "/api/alta"
                    else sesion.reconocer(imagen, nombre)
                )
            elif self.path == "/api/modelo":
                resultado = sesion.configurar(
                    self.headers.get("X-Modelo", ""), self.headers.get("X-Perfil", "")
                )
            elif self.path in ("/api/vaciar", "/api/borrar"):
                resultado = sesion.administrar(self.path.rsplit("/", 1)[1], nombre)
            else:
                raise ErrorDemo("Operación desconocida.", 404)
            self.responder(200, resultado)
        except ErrorDemo as exc:
            self.responder(exc.estado, {"error": str(exc)})


def servidor(ip, puerto, sesion, tls=None):
    srv = ThreadingHTTPServer((ip, puerto), Puesto)
    srv.sesion = sesion
    srv.remoto = tls is not None
    srv.clave = secrets.token_urlsafe(24) if tls else ""
    puerto = srv.server_port
    srv.hosts = {f"{ip}:{puerto}"}
    if tls:
        srv.socket = tls.wrap_socket(srv.socket, server_side=True)
    else:
        srv.hosts.add(f"localhost:{puerto}")
    return srv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datos", type=Path, default=datos_locales())
    parser.add_argument("--puerto", type=int, default=8765)
    parser.add_argument("--ip-alta", type=ipaddress.IPv4Address)
    parser.add_argument("--cert", type=Path)
    parser.add_argument("--clave", type=Path)
    parser.add_argument("--gcp", help="URL HTTPS del servicio Cloud Run en Santiago")
    args = parser.parse_args()
    if args.gcp:
        from demo.enlace import recibir
        from demo.nube import clave_alta

        origen = urlsplit(args.gcp)
        clave = os.environ.get("DEMO_CLAVE", "")
        if (
            origen.scheme != "https"
            or not (origen.hostname or "").endswith(".run.app")
            or origen.netloc != origen.hostname
            or origen.path not in ("", "/")
            or origen.query
            or origen.fragment
            or len(clave) < 32
            or not clave.isascii()
        ):
            parser.error("Se requiere el origen HTTPS run.app y DEMO_CLAVE.")
        args.gcp = args.gcp.rstrip("/")
    if any((args.ip_alta, args.cert, args.clave)) and not all(
        (args.ip_alta, args.cert, args.clave)
    ):
        parser.error("El puesto Android requiere --ip-alta, --cert y --clave.")
    if args.ip_alta and not any(
        args.ip_alta in ipaddress.ip_network(red)
        for red in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")
    ):
        parser.error("Elegí la IPv4 privada de la notebook en el hotspot.")
    remoto = None
    try:
        principal = Modelo(args.datos)
        modelos = {RUN: (principal, cargar_perfiles(RUN))}
        for run in PESOS:
            if (
                run != RUN
                and (args.datos / "models/face-recognition" / run / "best.pt").is_file()
            ):
                modelos[run] = (
                    Modelo(args.datos, run, principal.detector),
                    cargar_perfiles(run),
                )
        sesion = Sesion(principal, modelos[RUN][1]["estricto"], modelos)
        with servidor("127.0.0.1", args.puerto, sesion) as local:
            print(
                f"Notebook: http://localhost:{local.server_port} · Ctrl+C finaliza la tanda.",
                flush=True,
            )
            if args.gcp:
                threading.Thread(
                    target=recibir,
                    args=(args.gcp, clave, sesion, decodificar, ErrorDemo),
                    daemon=True,
                ).start()
                print(f"Android: {args.gcp}/alta#{clave_alta(clave)}", flush=True)
            if args.ip_alta:
                try:
                    tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
                    tls.load_cert_chain(args.cert, args.clave)
                    remoto = servidor(str(args.ip_alta), 8443, sesion, tls)
                except OSError as exc:
                    print(
                        f"Alta Android no disponible ({exc}). Usá /alta en la notebook.",
                        file=sys.stderr,
                        flush=True,
                    )
                else:
                    threading.Thread(target=remoto.serve_forever, daemon=True).start()
                    print(
                        f"Android: https://{args.ip_alta}:8443/alta#{quote(remoto.clave)}",
                        flush=True,
                    )
            local.serve_forever()
    except KeyboardInterrupt:
        pass
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"No se pudo iniciar la demo: {exc}\n")
    finally:
        if remoto:
            remoto.shutdown()
            remoto.server_close()


if __name__ == "__main__":
    main()
