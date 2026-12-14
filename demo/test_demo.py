"""Casos de la muestra sin fotos de participantes."""

import threading
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import cv2
import numpy as np
import pytest

from demo.app import ESTATICOS, ErrorDemo, Sesion, servidor
from demo.calibrar import medir
from demo.modelo import CAPACIDAD
from faceid.detect import Faces


class ModeloPrueba:
    def __init__(self):
        self.cantidad = 1
        self.vector = np.array([1.0, 0.0])

    def caras(self, imagen):
        n = self.cantidad
        return Faces(np.zeros((n, 4)), np.zeros((n, 5, 2)), np.ones(n))

    def vectores(self, imagen, puntos):
        return np.tile(self.vector, (len(puntos), 1))


def test_tanda():
    modelo = ModeloPrueba()
    s = Sesion(modelo, 0.5)
    imagen = np.zeros((64, 64, 3), np.uint8)
    assert s.reconocer(imagen)["caras"][0]["apodo"] is None
    for n in (0, 2):
        modelo.cantidad = n
        with pytest.raises(ErrorDemo, match="una sola cara"):
            s.alta("Sol", imagen)
    modelo.cantidad = 1
    s.alta("Sol", imagen)
    with pytest.raises(ErrorDemo, match="en uso"):
        s.alta("sol", imagen)
    modelo.cantidad = 5
    assert [c["apodo"] for c in s.reconocer(imagen)["caras"]] == ["Sol"] * 5
    modelo.vector = np.array([0.0, 1.0])
    assert all(c["apodo"] is None for c in s.reconocer(imagen)["caras"])
    modelo.cantidad = 1
    for i in range(CAPACIDAD - 1):
        s.alta(str(i), imagen)
    with pytest.raises(ErrorDemo, match="llena"):
        s.alta("más", imagen)
    assert "Sol" not in s.administrar("borrar", "Sol")["apodos"]
    assert s.administrar("vaciar") == {"apodos": []}


def test_calibracion_excluye_altas():
    etiquetas = np.repeat(np.arange(100), 2)
    datos = np.eye(100, dtype=np.float32)[etiquetas]
    resultados = medir(datos, etiquetas)
    assert resultados["sondas_conocidas"] == resultados["identificadas"] == 50
    assert resultados["sondas_desconocidas"] == 100
    assert resultados["falsas_identificaciones"] == 0


def test_http():
    sesion = Sesion(ModeloPrueba(), 0.5)
    with servidor("127.0.0.1", 0, sesion) as srv:
        hilo = threading.Thread(target=srv.serve_forever, daemon=True)
        hilo.start()
        url = f"http://127.0.0.1:{srv.server_port}"
        jpeg = cv2.imencode(".jpg", np.zeros((64, 64, 3), np.uint8))[1].tobytes()
        headers = {"Origin": url, "Content-Type": "image/jpeg", "X-Apodo": "Sol"}
        try:
            assert urlopen(url + "/alta").headers["Cache-Control"] == "no-store"
            assert all(urlopen(url + ruta).status == 200 for ruta in ESTATICOS)

            def alta():
                return urlopen(Request(url + "/api/alta", data=jpeg, headers=headers))

            with pytest.raises(HTTPError) as error:
                alta()
            assert error.value.code == 400
            headers["X-Consentimiento"] = "si"
            assert alta().status == 200
            headers["Origin"] = "http://otro"
            with pytest.raises(HTTPError) as error:
                alta()
            assert error.value.code == 403
            srv.remoto = True
            with pytest.raises(HTTPError) as error:
                urlopen(url + "/api/galeria")
            assert error.value.code == 403
        finally:
            srv.shutdown()
            hilo.join()


def test_cambiar_modelo_y_ver_distancia_sin_repetir_alta():
    from demo.modelo import RUN

    a, b = ModeloPrueba(), ModeloPrueba()
    b.vector = np.array([0.0, 1.0])
    sesion = Sesion(
        a,
        0.8,
        {RUN: (a, {"estricto": 0.8}), "b": (b, {"estricto": 0.9, "flexible": 0.5})},
    )
    imagen = np.zeros((64, 64, 3), np.uint8)
    sesion.alta("Sol", imagen)
    b.vector = np.array([1.0, 0.0])
    sesion.alta("Luz", imagen)
    sesion.configurar("b", "estricto")
    b.vector = np.array([0.6, 0.8])
    cara = sesion.reconocer(imagen, "Luz")["caras"][0]
    assert cara["apodo"] is None and cara["candidato"] == "Sol"
    assert cara["coseno"] == pytest.approx(0.8)
    assert cara["cosenoReferencia"] == pytest.approx(0.6)
    sesion.configurar("b", "flexible")
    assert sesion.reconocer(imagen)["caras"][0]["apodo"] == "Sol"
    with pytest.raises(ErrorDemo):
        sesion.configurar("desconocido", "flexible")
