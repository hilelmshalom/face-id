# SCRFD en GPU (medido en el laboratorio)

Notebook 02, sección 2. Ejecutado de punta a punta en la RTX 4090 del laboratorio (slot 2) el 2026-12-03,
sobre el commit `935726e` de `main`. Los números salen de [scrfd_gpu_lab_bench.json](scrfd_gpu_lab_bench.json).

## Intuición: por qué corría en CPU

onnxruntime ejecuta el modelo en el primer *execution provider* de la lista que le pasás.
`faceid.detect.SCRFD` tenía la lista fija en `["CPUExecutionProvider"]`: aunque se instalara `onnxruntime-gpu`,
SCRFD nunca tocaba la GPU. Hay dos trampas más:

- `pyproject.toml` pide `onnxruntime` (el paquete CPU).
- Si onnxruntime no puede cargar las librerías de CUDA, **cae a CPU en silencio**: solo se nota con `session.get_providers()`.

## Cambio de código

`SCRFD(model_path, nms_threshold=0.4, providers=None)`. Con `providers=None` elige `CUDAExecutionProvider` si está
disponible y `CPUExecutionProvider` si no (con `onnxruntime` CPU el comportamiento es el de antes). Llama a
`onnxruntime.preload_dlls()` antes de crear la sesión y emite un `RuntimeWarning` si el provider activo no es el pedido.
El notebook no necesitó cambios.

## Medición

300 fotos de LFW (250×250) en memoria, 10 de warm-up, `SCRFD.detect` completo, onnxruntime 1.32.0.
Solo mide tiempo: no se usó LFW para elegir nada.

| | CPU | GPU (RTX 4090) |
|---|---|---|
| provider activo | CPUExecutionProvider | CUDAExecutionProvider |
| imágenes por segundo | 41.5 | 317.1 |
| latencia mediana / p95 (ms) | 23.41 / 28.9 | 3.15 / 3.21 |
| solo la red (`session.run`, mediana, ms) | 21.9 | 2.29 |
| caras detectadas | 406 | 406 |

![SCRFD en CPU vs GPU](scrfd_gpu_lab_timing.png)

- Throughput: **7.64×** (latencia mediana 7.43×; solo la red 9.56×).
- Con GPU, el pre/post-proceso en CPU (letterbox, decodificación de anclas, NMS) pasa de 6.5% a 27.3% del tiempo.
- Consistencia CPU vs GPU: 300/300 imágenes con la misma cantidad de caras;
  diferencia máxima de 0.0128 px en landmarks y 0.0319 px en cajas.
- Durante la ejecución del notebook la memoria de la GPU pasó de 83 a 755 MiB (se creó el contexto CUDA en el kernel).
  Corrió en 5 s, con 0 celdas con error.

## Para usar la GPU

Con el entorno de `uv sync --frozen`, el lock instala `onnxruntime` (CPU): SCRFD funciona igual, en CPU.
Para GPU hizo falta `uv pip install 'onnxruntime-gpu[cuda,cudnn]'` en un venv que todavía no tenía ningún `onnxruntime`.
No probé la secuencia sobre un venv que ya tenga el paquete CPU instalado: ambos comparten directorio y se pisan.

## Límites

- Una sola corrida, con la CPU primero y la GPU después; sin repeticiones ni intervalos. La GPU del lab es compartida (estaba libre).
- **YuNet sigue en CPU**: `cv2.FaceDetectorYN` de `opencv-python-headless` no usa CUDA.
- `nvidia-cudnn-cu13` (extra `cudnn`) comparte directorio con `nvidia-cudnn-cu12`: en ese venv torch cu126 pasó a reportar
  cuDNN 9.29 (antes 9.10.2.21). Una conv de torch y SCRFD en el mismo proceso funcionan, pero no probé entrenamiento.
- No se tocaron `pyproject.toml` ni `uv.lock`. Cambiar `onnxruntime` por `onnxruntime-gpu` es una decisión pendiente
  (y no está probada en la laptop con la 3060).
