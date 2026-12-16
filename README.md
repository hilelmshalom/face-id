# face-id

Verificación facial construida de forma incremental: un notebook a la vez, cada pieza entendida antes de seguir.
Las reglas de trabajo (incluida la pausa didáctica) están en [AGENTS.md](AGENTS.md).

## Setup

Requiere [uv](https://docs.astral.sh/uv/) y una GPU NVIDIA con driver ≥ 560 (torch se instala con CUDA 12.6).

```bash
git clone <url-del-repo> face-id && cd face-id
uv sync                                   # crea .venv con Python 3.12 desde uv.lock
cp .env.example .env                      # completar FACEID_DATA y credenciales
uv run python scripts/check_env.py        # GPU, datos y wandb
uv run nbstripout --install               # limpia outputs de notebooks al commitear
uv run python -m ipykernel install --user --name face-id   # kernel para Jupyter/VS Code
```

En el lab, antes de `uv sync`: `export UV_CACHE_DIR=/scratch/hsalomon/cache/uv` y clonar en `/scratch/hsalomon/face-id`.

## Datos

| Qué | Dónde |
|---|---|
| Fuente única (datasets públicos) | `gs://face-id-public-dataset` (privado, proyecto `watch-wizard-hms`, NAM4) |
| Lab | `/scratch/hsalomon/face-id-data` ← `gcloud storage rsync` desde el bucket |
| Laptop | disco Kingston `/mnt/d/dataset-faceid`: solo subsets empaquetados |
| Webcam propia | solo laptop, nunca sale de ahí (ni git, ni bucket, ni wandb) |
| Detector SCRFD y reconocedor `w600k_r50` (buffalo_l, solo investigación no comercial) | `$FACEID_DATA/models/buffalo_l/{det_10g,w600k_r50}.onnx`, sin versionar: [bajar `buffalo_l.zip`](https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip) (289 MB) y extraer esos dos |
| Detector YuNet (233 KB, MIT; descartado, ver notebook 02) | `$FACEID_DATA/models/face_detection_yunet_2023mar.onnx`, sin versionar: [bajar de opencv_zoo](https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx) |

La ruta activa se toma de `FACEID_DATA` en `.env`.

CASIA se copia al bucket una sola vez, desde el lab, con `scripts/mirror_casia.py` (`download`, `upload`, `check`; revisión fija en `src/faceid/datasets.py`).

| Dataset | Rol |
|---|---|
| CASIA-WebFace | train (real) |
| Split por identidad de train | validación: checkpoint y umbral |
| LFW (6000 pares, 10 folds) | test, nunca para elegir nada |
| Webcam propia | test de dominio + demo |

Fuera del plan: **DigiFace-1M** (sintético). Rinde menos que datos reales en test real; su ventaja es la licencia y el consentimiento (sin personas reales), relevante para un producto, no para este TPF. Posible extensión.

## Cachés derivados (notebook 02)

`scripts/build_derived.py` deja en `$FACEID_DATA/derived/` los crops alineados de LFW (`lfw_112.npy`, `lfw_meta.parquet`) y las medidas de alineación de CASIA validación (`casia_val_landmarks.parquet`). Guarda por tandas: si se corta, el mismo comando sigue donde quedó.

Requisitos en `$FACEID_DATA`: `raw/lfw/`, `models/buffalo_l/det_10g.onnx`, y para CASIA `derived/casia_val.parquet` (`uv run python scripts/extract_casia_val.py`, que necesita los 20 shards en `raw/casia_hf/data/`). `models/face_detection_yunet_2023mar.onnx` es opcional (solo llena una columna de comparación).

| Dónde | Comando |
|---|---|
| Laptop (CPU, ~10 fotos/s) | `uv run python scripts/build_derived.py all` |
| Lab (GPU, 4090) | ver abajo |

En el lab corre en un entorno propio de uv (`uv run --script`), con `onnxruntime-gpu` y sus libs CUDA: no toca el `.venv` ni se mezcla con el cuDNN de torch. `--device cuda` falla si onnxruntime no puede usar la GPU, en vez de caer a CPU en silencio.

```bash
nvidia-smi                                   # la GPU es compartida: mirar antes de lanzar
export UV_CACHE_DIR=/scratch/hsalomon/cache/uv
nohup setsid uv run --script scripts/build_derived.py all --device cuda > build_derived.log 2>&1 &
```

```bash
tail -n 3 build_derived.log                  # progreso; nunca tail -f
```

Si hay un reset (07:30), repetir el mismo `nohup ...`. Al terminar, los archivos de `derived/` se leen desde los notebooks 02, 03 y 05 (en el lab, o copiados a la laptop con `gcloud storage cp`).

## Roadmap

| # | Notebook | Pregunta central |
|---|---|---|
| 01 | `01_eda_datasets` | ¿Qué hay en cada dataset y por qué cada uno es train, validación o test? |
| 02 | `02_deteccion_alineacion` | ¿Cómo paso de una foto cualquiera a un crop 112×112 alineado? |
| 03 | `03_baseline_preentrenado` | ¿Cuánto rinde un modelo preentrenado con mi pipeline? |
| 04 | `04_entrenamiento` | ¿Puedo entrenar mi propio modelo y acercarme a ese techo? |
| 05 | `05_evaluacion_robustez` | ¿Qué tan robusto es ante baja resolución, oclusión y mi webcam? |

Tracking en W&B (`watch-wizards`), dos proyectos:

| Proyecto | Qué tiene |
|---|---|
| `face-id` | análisis de los notebooks (baseline del 03, control de detección) |
| `face-recognition` | todas las corridas de entrenamiento y sus evaluaciones (`scripts/launch_lab.sh` y las colas lo fijan) |

## Entrenamiento en el lab

Los notebooks analizan y los scripts entrenan. El código de entrenamiento vive en `src/faceid/train/`
(índice de módulos en su `__init__.py`), y las configs en `configs/`. En
[configs/README.md](configs/README.md) está cada config con su `plan_id` de W&B.
Este pipeline viene del repo `vision-tpf-research-lab`, que queda solo como procedencia de las corridas.

Variables de entorno (en el lab, `$FR/env.sh` las define; ver `.env.example`):
`FR` (raíz de trabajo en `/scratch`), `FR_DATA` (crops de entrenamiento y LFW) y `FR_ARCFACE_TORCH`.
Esta última apunta a `recognition/arcface_torch` de un clon de
[InsightFace](https://github.com/deepinsight/insightface) en el commit `c6c3af7`, de donde salen MobileFaceNet e IResNet.

1. **Datos** (una vez, en GPU, con su propio entorno de uv):
   `uv run --script scripts/prep_train_data.py casia|lfw|lfw-pares ...` (uso completo en el docstring).
   Deja crops 112×112 alineados en formato memmap. El subset de MS1MV2 se arma con `scripts/wds_to_folders.py`.
2. **Entrenar:** `bash scripts/launch_lab.sh configs/mbf_arcface.yaml run.seed=1` lanza una corrida desacoplada
   (chequea la GPU, `nohup setsid`, retoma desde `last.pt` tras el reset de las 07:30), y
   `scripts/cola_lab.sh` encola varias. El estudio de oclusión tiene su propia cola, `scripts/cola_oclusion.sh`
   (ver [docs/occlusion.md](docs/occlusion.md)).
3. **Evaluar en LFW:** `uv run python scripts/eval_lfw.py --model watch-wizards/face-recognition/<corrida>:best ...`.
   La oclusión se evalúa con `scripts/eval_occlusion.py` y se resume con `scripts/report_occlusion.py`.
   `scripts/casia_val_store.py` arma la validación de CASIA con 100.000 impostores en el mismo formato,
   para fijar el umbral con `eval_occlusion.py` sin usar LFW.
4. **Analizar:** el notebook 04 lee las corridas desde W&B. Resultados de pérdidas en
   [docs/resultados_perdidas.md](docs/resultados_perdidas.md).

Prueba local sin GPU ni W&B:
`uv run python scripts/train.py --config configs/smoke_synth.yaml --no-wandb --fresh`.

### Dos preprocesados de LFW

El 03 (baseline `w600k_r50`) y el pipeline de entrenamiento **no** recortan LFW igual:

| | Notebooks 02/03 (`faceid.preprocess`) | Entrenamiento y `eval_lfw.py` (`prep_train_data.py`) |
|---|---|---|
| Detector | SCRFD `det_10g`, entrada 640 | SCRFD `det_10g`, entrada 320 |
| Umbral | 0,5 (reintento con 0,2) | 0,3 |
| Varias caras | la más cercana al centro | argmax(área − 2·distancia² al centro) |
| Sin cara | recorte central, nunca descarta | la foto no entra y se excluyen sus pares |

Por eso el baseline del 03 y los modelos entrenados no comparten el preprocesado. La diferencia entre ellos mezcla
modelo, datos, receta **y** recorte. La decisión fue documentarlo y no unificarlo, porque unificar implica
regenerar los crops y repetir las corridas.

## Uso de IA

El código se escribió con asistencia de Claude (Anthropic), bajo las reglas de [AGENTS.md](AGENTS.md):
explicar cada paso antes de escribir código y verificar que se entendió antes de seguir.
Los commits asistidos lo indican con `Co-Authored-By`.

## Tests

```bash
uv run pytest -q
```

Corren en CPU con datos sintéticos y sin W&B. Cubren configs (las carga todas), split, pares, pérdida inicial
de ArcFace, smoke de entrenamiento, oclusión, evaluación de oclusión y armado del store.
Los 4 tests con MobileFaceNet real se saltean si no está `FR_ARCFACE_TORCH`.

### Duplicados conocidos

`faceid/evaluate.py` ↔ `faceid/train/verification.py` y `faceid/align.py` ↔ `faceid/train/align.py` hacen lo mismo.
Los primeros los usan los notebooks 01–03, ya cerrados, y los segundos el entrenamiento. No se unificaron para no
cambiar código de notebooks terminados.
