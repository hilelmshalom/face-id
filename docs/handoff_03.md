# Handoff: notebook 03 (baseline preentrenado)

Estado al 2026-12-04. Leer antes `AGENTS.md`: pausa didáctica, un paso por vez, una pregunta de comprensión al cerrar cada paso.

## Hecho

- **Notebook 02 cerrado** (checklist tildado). El preprocesado único es `faceid.preprocess`: `preprocess` (SCRFD → cara central → similitud a `ARCFACE_TEMPLATE_112`) y `to_input` (`(x/255 − 0,5)/0,5`, CHW, float32).
- **Notebook 03, sección 1** (`emb-md`, `emb-lfw`): embeddings de LFW con `w600k_r50.onnx` en CPU (≈ 35 fotos/s, 6 min). La celda guarda en caché, valida la forma y normaliza a largo 1.
- **Chequeo de cordura** (fuera del notebook, con `raw/pairs.txt`): 3000 pares genuinos, similitud media 0,673; 3000 impostores, 0,004.

## Datos (`$FACEID_DATA` = `/mnt/d/dataset-faceid` en la laptop; `/scratch/hsalomon/face-id-data` en el lab)

| Archivo | Qué es |
|---|---|
| `derived/lfw_112.npy` | (13233, 112, 112, 3) uint8 RGB, crops alineados |
| `derived/lfw_meta.parquet` | una fila por crop, mismo orden: `file` (`Nombre/Nombre_0001.jpg`), `status` (ok/multi/retry/fallback), `n_faces`, `score`, `yaw`, `roll`, `points`, `yunet_n_faces` |
| `derived/lfw_emb_w600k_r50.npy` | (13233, 512) float32 **sin normalizar**, mismo orden (solo laptop) |
| `raw/pairs.txt` | protocolo LFW: cabecera `10 300`; 10 folds × (300 genuinos `nombre i j` + 300 impostores `nombre1 i nombre2 j`) |
| `derived/casia_val.parquet` | 9220 fotos de validación: `label`, `k`, `shard`, `row`, `image` (PNG 112×112 **ya alineado**: solo `cv2.imdecode` → RGB → `to_input`) |
| `derived/casia_val_landmarks.parquet` | NME, yaw, roll por foto de validación |
| `splits/casia_val_pairs.csv` (repo) | pares de validación: `same,label_a,k_a,label_b,k_b` |

Para pasar de un archivo de `pairs.txt` a un índice: `f"{nombre}/{nombre}_{i:04d}.jpg"` → posición en `lfw_meta.file`.

## Decisiones ya tomadas (no reabrir)

- **El umbral de verificación se elige en CASIA validación** y se aplica **fijo** a LFW (`docs/diseno_experimentos.md`, punto 2). La accuracy de 10 folds de LFW (umbral en 9, medir en el 10.º) se reporta **además**, solo para comparar con los papers.
- Se distinguen **separabilidad** (EER, ROC: sin umbral) y **calibración** (umbral fijo). Si EER es bueno en LFW pero el umbral de CASIA falla, la distribución de similitudes se corrió entre datasets.
- Nunca se descartan fotos ni pares de LFW (`fallback` incluido): cambia el protocolo y embellece el resultado.
- Estratificar por `status` (`ok` vs alguna foto `multi`) para medir si la regla del centro elige mal. Una diferencia no prueba por sí sola que la regla falle: las fotos `multi` también son más difíciles. Mirar a ojo los genuinos `multi` peor puntuados.

## Sigue (checklist del 03)

1. Función de evaluación en `src/faceid/` (la reusan 04 y 05): de similitudes y etiquetas a ROC, EER, TAR@FAR (1e-3, 1e-4) y accuracy de 10 folds.
2. Embeddings de CASIA val, umbral elegido ahí y aplicado fijo a LFW; comparar con los 10 folds y con lo reportado por insightface para `w600k_r50` (buscar la cifra y citarla, no inventarla).
3. Estratificación `ok` vs `multi` y grilla de los genuinos peor puntuados.
4. Solapamiento CASIA ∩ LFW por embeddings: vecinos más similares y revisión a ojo de los extremos (diferido del 01). Hace falta calcular embeddings de CASIA train: hacerlo en el lab.
5. Corrida en wandb `watch-wizards/face-id`.

## Avisos

- En el lab corre un entrenamiento del usuario (`r18-arcface-afin-s0`), lanzado desde otro chat: GPU compartida, mirar `nvidia-smi` antes de lanzar nada. El clon del lab está en `/scratch/hsalomon/proyecto/face-id`.
- `w600k_r50` (buffalo_l) es solo para investigación no comercial. CASIA y LFW: ninguna imagen de caras al repo público; los notebooks se commitean sin outputs (`nbstripout`).
- El ONNX declara batch 1; con lotes, onnxruntime avisa en cada llamada pero funciona (en la celda se silencia con `log_severity_level = 3`).
