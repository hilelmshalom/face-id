"""La notebook inicia todas las conexiones al servicio HTTPS."""

import base64
import json
import sys
import time
from urllib.error import HTTPError
from urllib.parse import unquote
from urllib.request import Request, urlopen


def recibir(url, clave, sesion, decodificar, error_demo):
    def post(ruta, datos=None):
        cuerpo = json.dumps(datos).encode() if datos else b""
        req = Request(
            url + ruta,
            data=cuerpo,
            headers={
                "Authorization": "Bearer " + clave,
                "Content-Type": "application/json",
            },
        )
        with urlopen(req, timeout=5) as r:
            return json.load(r)

    confirmacion = None
    conectado = None
    while True:
        try:
            if confirmacion:
                try:
                    post("/confirmar", confirmacion)
                except HTTPError as exc:
                    if exc.code != 410:
                        raise
                confirmacion = None
            alta = post("/retirar")
            if conectado is not True:
                print("Puesto GCP conectado.", flush=True)
            conectado = True
            if alta:
                try:
                    captura = decodificar(base64.b64decode(alta["foto"], validate=True))
                    resultado = sesion.alta(unquote(alta["nombre"]), captura)
                    estado = 200
                except error_demo as exc:
                    estado, resultado = exc.estado, {"error": str(exc)}
                except (ValueError, RuntimeError, OSError):
                    estado, resultado = (
                        500,
                        {"error": "No se pudo procesar la captura."},
                    )
                finally:
                    alta.pop("foto", None)
                    captura = None
                confirmacion = {
                    "id": alta["id"],
                    "estado": estado,
                    "resultado": resultado,
                }
                continue
        except (OSError, ValueError, KeyError) as exc:
            if conectado is not False:
                print(
                    f"Alta GCP desconectada ({type(exc).__name__}). Reintentando.",
                    file=sys.stderr,
                    flush=True,
                )
            conectado = False
        time.sleep(1 if conectado else 2)
