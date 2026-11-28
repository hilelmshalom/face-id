# Análisis: plan propuesto por el profesor vs. plan actual

Estado revisado: commit `91ba856`. Marcas: **[C]** recuerdo sin verificar, **[E]** estimación.
Las decisiones posteriores están en [diseno_experimentos.md](diseno_experimentos.md).

## 1. Veredicto

- El plan actual no contradice al propuesto, pero **está incompleto en el centro**: todo el trabajo de losses entra en el notebook 04 con 4 ítems, y no está escrita la pregunta "¿qué loss funciona mejor y por qué?".
- Está **desbalanceado** más que disperso: el 01 creció mucho (splits, pares, copia al bucket, checksums) y los notebooks 02 a 05 tienen solo el temario. Fuentes de dispersión: oclusión, copia al bucket y webcam.
- La propuesta es más enfocada, pero no cubre detección y alineación, protocolo de evaluación, baseline preentrenado, varianza estadística ni la demo.

## 2. Comparación punto por punto

| Propuesta | Plan actual | Estado |
|---|---|---|
| Dejar fuera InfoNCE y CLIP | El checklist del 04 dice "ArcFace vs contrastive con hard mining" | **Contradice** |
| Foco en losses con prototipos | 04 pregunta "¿qué backbone y qué head?" | Parcial |
| Estudiar Triplet → Softmax/Center → CosFace/ArcFace → MagFace/AdaFace | Solo el margen de ArcFace | Falta |
| Backbone para 112×112 (IResNet-34/50) | Sin decidir | Falta |
| ConvNeXt-Tiny adaptada (opcional) | No está | Trabajo futuro |
| `DataLoader` `(imagen, identity_id)` | No figura | Falta |
| Sanity check con Triplet | "Corrida corta: la loss baja" | Parcial |
| `ArcFaceHead` con matriz W | Implícito | Parcial |
| Validación con pares LFW o identidades de CASIA | 211 identidades, 4.220 positivos, 100.000 negativos | **Cubierto** (con CASIA) |
| MagFace / AdaFace (opcional) | No está | Falta |
| Norma L2 según calidad | No está | Falta |
| TAR@FAR fáciles vs. difíciles | 05: baja resolución y oclusión; 02 mide yaw | Parcial |
| Histogramas genuinos vs. impostores | No figura | Falta |
| — | EDA, splits, versión fija de CASIA | Hecho |
| — | Detección/alineación (02), baseline (03), semillas, bootstrap, demo | Complementa la propuesta |

## 3. Afirmaciones contrastadas con fuentes

**Se sostienen**
- Triplet necesita minería: muchas ternas ya se cumplen solas y frenan la convergencia; elegir solo las más difíciles puede colapsar el modelo, de ahí los negativos *semi-hard* ([FaceNet](https://arxiv.org/html/1503.03832v3)).
- ArcFace: bias 0, W y embedding normalizados, s=64, m=0,5, embedding 512, cabeza BN-Dropout-FC-BN ([ArcFace](https://arxiv.org/html/1801.07698v4)).
- La matriz W entra en memoria: 10.361 identidades de train × 512 ≈ 5,3 M de parámetros, unos 20 MB.
- El stem tipo ResNet o ConvNeXt reduce 4× la resolución antes del primer bloque ([ConvNeXt](https://arxiv.org/html/2201.03545v2), entrenado por defecto a 224×224).
- MagFace hace crecer el margen con la magnitud del embedding y el paper afirma que la magnitud mide calidad ([MagFace](https://arxiv.org/html/2103.06627v4)).

**Matices**
- AdaFace usa la norma como *indicador* de calidad, normalizada con estadísticas del batch (EMA) y sin gradiente ([AdaFace](https://arxiv.org/html/2204.00964v2)). No la entrena para medir calidad como MagFace: conviene medir la relación norma–calidad en todos, con ArcFace como control.
- AdaFace se entrenó con 4 a 6 M de imágenes; con CASIA la ventaja puede ser menor o no verse [E].
- CosFace pone el margen en el coseno ([CosFace](https://arxiv.org/abs/1801.09414)). En la historia falta SphereFace ([SphereFace](https://arxiv.org/abs/1704.08063)).
- Contrastiva no implica "sin etiquetas" ([SupCon](https://arxiv.org/abs/2004.11362) las usa); dejarla fuera sigue siendo razonable para acotar el alcance.
- [nizhib/pytorch-insightface](https://github.com/nizhib/pytorch-insightface) (MIT) tiene iresnet34/50/100 y **pesos preentrenados**: usar la arquitectura **sin pesos**. Los pesos de InsightFace son solo para investigación no comercial ([model zoo](https://github.com/deepinsight/insightface/blob/master/model_zoo/README.md)).

## 4. LFW solo no alcanza para comparar las variantes de ArcFace

ResNet50 entrenada en CASIA ([ArcFace, Tabla II](https://arxiv.org/html/1801.07698v4)):

| Loss | LFW | CFP-FP | AgeDB |
|---|---|---|---|
| Triplet (0,35) | 98,98 | 91,90 | 89,98 |
| Softmax | 99,08 | 94,39 | 92,33 |
| CosFace (0,35) | 99,51 | 95,44 | 94,56 |
| ArcFace (0,5) | 99,53 | 95,56 | 95,15 |

- En LFW, CosFace y ArcFace difieren en 0,02 puntos (~1 par de 6.000). El ruido de una accuracy de 99,5 % con 6.000 pares es de ±0,09 puntos, 1σ [E].
- Entre ArcFace y MagFace (ResNet100, MS1MV2): LFW 99,81 vs. 99,83; CFP-FP 98,40 vs. 98,46 ([MagFace](https://arxiv.org/html/2103.06627v4)).
- Para ver diferencias hacen falta pares difíciles: pose (CFP-FP, CPLFW) o calidad (baja resolución sintética, XQLFW).

## 5. Qué cuidar

1. No usar LFW como validación: elegir checkpoint con LFW contamina el test.
2. Nuestro LFW es 250×250 sin alinear: el notebook 02 es obligatorio.
3. CASIA está en parquet con PNG (~18 GB decodificado [E]): decidir entre decodificar al vuelo o preparar un memmap.
4. Al sacar las 211 identidades de validación los labels dejan de ser contiguos: hay que remapearlos para `ArcFaceHead`.
5. Sin semillas ni bootstrap, una diferencia de décimas no prueba nada.

## 6. Ajuste propuesto (5 notebooks)

02 alineación (acotado; el yaw sirve para separar fáciles y difíciles) · 03 baseline, evaluación e histogramas · 04 `DataLoader`, IResNet, Triplet y ArcFace · 05 MagFace/AdaFace, norma vs. calidad, dificultad, demo como extra.
Salen o pasan a futuro: contrastiva/InfoNCE, oclusión y ConvNeXt-Tiny.
El repo viejo `vision-tpf-research` tiene Softmax, Triplet, CosFace y ArcFace: sirve para consultar, no para copiar sin entender.
