# Verificación facial bajo oclusión

**Pregunta.** ¿Qué arquitectura conserva más información de identidad cuando se tapa una parte del rostro? Todas reciben los mismos recortes y devuelven 512 componentes. El contraste confirmatorio es la diferencia de EER con A al 30 % de oclusión (variante menos referencia, en puntos porcentuales). D−C mide el efecto adicional de aplicar la máscara predicha.

![Pipeline y pérdida de entrenamiento](figures/occlusion_pipeline.svg)

El detector del lab usa el ONNX de buffalo_l, identificado por el catálogo oficial como SCRFD-10GF. El alias histórico del repositorio es retinaface. El piloto usó entrada 320 × 320, umbral 0,3 y elección de la cara más centrada ponderada por área. MediaPipe FaceMesh es una alternativa implementada. La alineación estima una similitud a partir de dos ojos, nariz y comisuras. Su plantilla ArcFace es independiente de la pérdida de identidad. Para inferencia se normalizan los embeddings y se calcula su coseno.

MobileFaceNet combina convoluciones 1 × 1, convoluciones por canal, BatchNorm, PReLU y sumas residuales. Las capas finales son una proyección a 512 canales, una convolución global por canal 7 × 7, una capa lineal y BatchNorm. El estudio previo comparaba Softmax lineal, ArcFace con margen angular y Triplet semi-hard con lotes por identidad. CosFace e IResNet están disponibles y TinyNet sirve para pruebas. En esta ablación la cabeza de identidad siempre usa ArcFace, s=64 y m=0,5.

![Cuatro arquitecturas y sus salidas](figures/occlusion_variants.svg)

| Variante | Mecanismo | Interpretación |
|---|---|---|
| A | MobileFaceNet | Referencia entrenada con idénticas oclusiones |
| B | 49 tokens, posición aprendida, 4 cabezas y MLP residual | Efecto del bloque completo, incluido el cambio de capacidad |
| C | Decoder con conexiones laterales y BCE media de peso 1 | Efecto de agregar supervisión de máscara al encoder |
| D | Como C, con atenuación del mapa por 1 − probabilidad predicha | D−C aísla el uso de la máscara en el camino de identidad |

## Protocolo y procedencia

Las corridas se entrenaron en `vision-tpf-research-lab` (rama `feat/occlusion-ablation`, implementación 8a2b4f8, selección de checkpoint en FP32 desde 23eea94); el código está portado sin cambios de lógica a `faceid.train` (`occlusion.py`, `occlusion_models.py` y los ganchos de `data`, `engine` y `models`). En labo-s004-06 se identificaron InsightFace 2.1, backbone de insightface c6c3af7bd2d0a0bf4b78c78437357f3521aa5d52 y detector det_10g.onnx SHA-256 5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91. CASIA RGB v0-20261119 tiene 490503 recortes de 10572 identidades. Los mapas del encoder tienen (canales, lado) de (128,56), (128,28), (256,14) y (256,7). El archivo LFW v0 (`lfw_eval.npz`, BGR; hoy se regenera en RGB con `scripts/prep_train_data.py lfw-pares`) se convierte a RGB en memoria si hace falta y su hash queda en el resultado de cada evaluación.

Después de alinear, el 50 % de los recortes de entrenamiento recibe un rectángulo gris de área uniforme entre 10 y 40 %. El redondeo a píxeles introduce una pequeña diferencia frente al área nominal. Posición, forma y flip dependen únicamente de semilla, época y fila. Las cuatro variantes comparten split por identidad, SGD, calendario, batch, dimensión y checkpoint seleccionado por EER mínimo en validación de CASIA. C y D suman la misma BCE por píxel. C omite el decoder para verificar y lo usa para el diagnóstico de IoU.

LFW usa la primera imagen limpia y oclusiones deterministas del 15, 30 y 45 % sobre la segunda. Se guarda el rectángulo por ruta de imagen. El umbral de cada checkpoint se fija en limpio a FAR objetivo 0,001 antes de generar los resultados ocluidos. Se reportan EER, TAR y FAR al umbral fijo. Con 3000 impostores, FAR 0,001 corresponde a solo tres falsas aceptaciones. La figura muestra dispersión entre semillas; el intervalo del contraste es un bootstrap pareado de identidades con los mismos pesos para todos los modelos y semillas. El alcance es verificación sobre caras ya detectadas con oclusión sintética.

## Ejecución en el lab

**Pilotos medidos el 20 de noviembre de 2026.** Una época CASIA por variante, semilla 0, RTX 4090 de labo-s004-06, commit 8a2b4f8. El tiempo de pared incluye arranque y validación. Los logs y checkpoints de estos ensayos técnicos quedaron en `/scratch/hsalomon/fr/runs/occlusion-8a2b4f8/pilot-{a,b,c,d}-0`.

| Modelo | Parámetros del backbone | Entrenamiento (imágenes/s) | Tiempo de pared (s) |
|---|---:|---:|---:|
| A · Referencia | 2 059 520 | 4 161 | 121 |
| B · Atención | 2 599 168 | 4 113 | 124 |
| C · Máscara auxiliar | 2 073 281 | 3 476 | 144 |
| D · Máscara activa | 2 073 281 | 3 462 | 144 |

La proyección para 60 épocas por variante es **8,88 horas [E]**, más evaluación y disponibilidad de GPU. El entrenamiento del estudio usa la revisión 23eea94, que unifica la selección del checkpoint en FP32. Para reutilizar las mediciones de estos pilotos al iniciar o retomar la matriz, exportar `OCC_PILOT_ROOT=/scratch/hsalomon/fr/runs/occlusion-8a2b4f8`. La cola guarda los resultados definitivos bajo `/scratch/hsalomon/fr/runs/occlusion-23eea94` y publica el gráfico de EER y los contrastes en el artefacto W&B `occlusion-architecture-report`.

Desde el checkout reproducible, ejecutar secuencialmente:

```bash
bash scripts/cola_oclusion.sh pilot
bash scripts/cola_oclusion.sh study
```

La cola comprueba la ocupación de GPU antes de cada corrida, separa los pilotos de 1 época de las 12 corridas del estudio y guarda la duración en segundos. Para retomar una interrupción usar el mismo checkout y comando. El estudio se registra online en watch-wizards/face-recognition. Al terminar, la cola evalúa los checkpoints y genera la figura final. Para reproducir esa etapa por separado:

```bash
export FR=/scratch/hsalomon/fr FR_ARCFACE_TORCH=/scratch/hsalomon/fr/insightface/recognition/arcface_torch
export WANDB_ENTITY=watch-wizards WANDB_PROJECT=face-recognition
ROOT="$FR/runs/occlusion-$(git log -1 --format=%h -- configs src/faceid/train scripts/train.py)"
for out in "$ROOT"/study-*; do
  uv run python scripts/eval_occlusion.py --model "$out/ckpt/best.pt" \
    --lfw-v0 "$FR/data/lfw112/lfw_eval.npz" --out-dir "$out/eval"
done
uv run python scripts/report_occlusion.py "$ROOT"
```

La evaluación genera ejemplos locales fijos de LFW con máscara real y predicha, IoU global de píxeles, parámetros, latencia FP32 por cara (batch 1, 10 calentamientos y 50 inferencias) y pico de memoria asignada por CUDA. El resumen genera eer_occlusion.svg, metrics.csv y delta_eer_30.json a partir de las 12 evaluaciones.

## Antecedentes de visión artificial

- **Detección.** [RetinaFace](https://arxiv.org/abs/1905.00641) aprende cajas y landmarks en una misma red. [DS-Face, sección 4.3](https://www.mdpi.com/2078-2489/15/5/290) abla un detector híbrido CNN/transformer en WIDER FACE. Su AP mide localización. Aquí se fija el detector para comparar representaciones de identidad.
- **Atención e identidad.** [Face Transformer for Recognition](https://arxiv.org/abs/2103.14803) genera tokens de parches solapados y entrena en CASIA y MS-Celeb-1M. La paridad con CNN comparables se reporta en el conjunto grande. B ensaya una hipótesis más acotada: atención tardía sobre rasgos convolucionales.
- **Máscaras e identidad.** [MSML](https://cdn.aaai.org/ojs/20228/20228-13-24241-1-2-20220628.pdf) aprende segmentación y enmascaramiento multiescala. [FROM](https://arxiv.org/abs/2108.09468) aprende a atenuar rasgos corrompidos. C y D adaptan el principio encoder–decoder con conexiones laterales de [U-Net](https://arxiv.org/abs/1505.04597). La comparación D−C distingue aprender a segmentar de usar la segmentación al verificar.
- **Implementación de referencia.** [Catálogo de modelos](https://github.com/deepinsight/insightface/blob/master/model_zoo/README.md) y [MobileFaceNet](https://github.com/deepinsight/insightface/blob/c6c3af7bd2d0a0bf4b78c78437357f3521aa5d52/recognition/arcface_torch/backbones/mobilefacenet.py).
