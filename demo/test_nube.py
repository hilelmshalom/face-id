import io
import json
from concurrent.futures import ThreadPoolExecutor
from time import monotonic, sleep

from demo.nube import clave_alta, crear_app


def test_estaticos_gcp():
    app = crear_app("a" * 40)
    estado = []
    for ruta in ("/alta", "/marca.svg", "/inter.woff2", "/space-grotesk.woff2"):
        env = {"REQUEST_METHOD": "GET", "PATH_INFO": ruta}
        assert app(env, lambda status, headers: estado.append(status))[0]
    assert estado == ["200 OK"] * 4


def test_alta_gcp():
    clave = "a" * 40
    app = crear_app(clave)

    def llamar(ruta, token, cuerpo=b"", consentimiento="si"):
        estado = []
        env = {
            "REQUEST_METHOD": "POST",
            "PATH_INFO": ruta,
            "CONTENT_LENGTH": str(len(cuerpo)),
            "HTTP_AUTHORIZATION": "Bearer " + token,
            "CONTENT_TYPE": "image/jpeg",
            "HTTP_X_CONSENTIMIENTO": consentimiento,
            "HTTP_X_APODO": "Sol",
            "wsgi.input": io.BytesIO(cuerpo),
        }
        resp = app(env, lambda status, headers: estado.append(int(status.split()[0])))
        return estado[0], json.loads(resp[0])

    android = clave_alta(clave)
    assert llamar("/retirar", android)[0] == 403
    assert llamar("/api/alta", android, b"JPEG")[0] == 503
    assert llamar("/retirar", clave) == (200, {})
    assert llamar("/api/alta", android, b"JPEG", "")[0] == 400
    with ThreadPoolExecutor() as pool:
        espera = pool.submit(llamar, "/api/alta", android, b"JPEG")
        fin = monotonic() + 3
        while not (alta := llamar("/retirar", clave)[1]):
            assert monotonic() < fin
            sleep(0.01)
        assert alta["foto"] == "SlBFRw==" and alta["nombre"] == "Sol"
        assert llamar("/retirar", clave)[1] == {}
        respuesta = {"id": alta["id"], "estado": 200, "resultado": {"apodo": "Sol"}}
        assert llamar("/confirmar", clave, json.dumps(respuesta).encode())[0] == 200
        assert espera.result() == (200, {"apodo": "Sol"})
