# Diseño de experimentos (borrador)

Hipótesis en [preguntas_e_hipotesis.md](preguntas_e_hipotesis.md). Marcas: **[C]** sin verificar, **[E]** estimación.

## Modelos y experimentos

| Exp. | Qué se entrena | Semillas | Para qué |
|---|---|---|---|
| E0 | Triplet corto, subset, laptop | 1 | sanity: la loss baja; no se reporta |
| E1 | Triplet: azar, *semi-hard*, *batch-hard* | 1 (exploratorio) | H2; elegir minería |
| E2 | Triplet (mejor minería) y ArcFace (s=64, m=0,5) | 3 | H1 |
| E3 | MagFace y/o AdaFace | 3 | H3 |
| E4 | sin entrenar: pares por dificultad | — | H3 |
| E5 | sin entrenar: norma vs. calidad | — | H4 |
| Ref. | `buffalo_l` preentrenado | — | techo; **no** comparable (otros datos) |

Opcional: ArcFace con m=0 (softmax normalizado) para aislar el efecto del margen.

**Presupuesto:** unas 14 corridas con MagFace y AdaFace, 11 con solo una (E0 aparte) [E]. Las horas por corrida se miden con un piloto antes de lanzar.

## Qué queda fijo

- Backbone sin pesos preentrenados, 10.361 identidades, un solo preprocesado, augmentation, optimizador, imágenes vistas y semillas.
- Cambia **solo la loss**.
- Confusión a declarar: Triplet necesita batches P×K y ArcFace no. Se iguala la cantidad de imágenes vistas, no el muestreo.

## Cómo se compara

1. El checkpoint se elige por **TAR@FAR=1e-3 en validación** (4.220 positivos, 100.000 negativos). Se fija antes de entrenar.
2. El umbral se calibra en validación y se aplica **fijo** en test.
3. En LFW se reporta además la accuracy de 10 folds, solo para comparar con la literatura.
4. Una diferencia cuenta si el intervalo bootstrap del 95 % **por identidad** excluye 0 y el signo se repite en las semillas.
5. Fáciles y difíciles: baja resolución (1; 0,5; 0,25; 0,125) y pose (yaw del notebook 02 o CFP-FP).
6. Histogramas de similitud de pares genuinos e impostores por modelo.
7. LFW y los sets difíciles **nunca** eligen nada.

## Dónde vive cada cosa

| Notebook | Contenido |
|---|---|
| 02 | alineación, preprocesado, yaw |
| 03 | baseline, función de evaluación, histogramas, sets difíciles |
| 04 | `DataLoader`, IResNet, E0, E1, E2 |
| 05 | E3, E4, E5, conclusiones; demo como extra |

Los checklists de los notebooks todavía **no** reflejan este diseño.

## Decisiones y abiertas

### Sanity check con Triplet (abierta)
En este repo no hay nada de Triplet. El repo viejo tiene el código; sus notas registran pruebas de Triplet con datos sintéticos y la validación con CASIA real fue con ArcFace (las corridas en wandb no se pudieron revisar).
Afecta al notebook 04 (loss y sampler P×K) y al 05 solo si Triplet entra en la comparación. Como la minería sigue en pie, Triplet es además el experimento E1. Recomendación: hacerlo acá.

### Hard mining (recomendado: dentro del 04, sin notebook propio)
La minería es una decisión de cómo se entrena Triplet; ArcFace, MagFace y AdaFace comparan contra todos los prototipos.
Riesgo: usar solo los negativos más difíciles puede colapsar el modelo ([FaceNet](https://arxiv.org/html/1503.03832v3)), y CASIA tiene labels con ruido [C].
Merecería un notebook aparte solo si fuera la pregunta principal.

### IResNet-34 o IResNet-50 (abierta)

| Aspecto | IResNet-34 | IResNet-50 |
|---|---|---|
| Bloques ([código](https://raw.githubusercontent.com/nizhib/pytorch-insightface/main/insightface/iresnet.py)) | 16 | 24 |
| Costo de entrenamiento | menor | ~1,5× [E] |
| Comparable con [ArcFace Tabla II](https://arxiv.org/html/1801.07698v4) (CASIA) | no | sí |
| Comparable en arquitectura con el baseline `w600k_r50` [C] | no | sí |

Afecta al 04 (VRAM, batch, horas; la 3060 de 6 GB solo para pruebas cortas) y al 05 (cuántas corridas entran). No cambia 02 ni 03.
Referencia del repo viejo: MobileFaceNet, 4.168 img/s en la 4090 del lab (~2 min por época). IResNet será bastante más lento; sin medir.
Recomendación: 50 si un piloto de 200 pasos muestra que la matriz entra en el plazo; si no, 34.

### Benchmarks además de LFW (abierta: revisar literatura)

| Set | Estresa | Lectura | Propuesta [E] |
|---|---|---|---|
| LFW degradado (propio) | baja resolución | — | incluir |
| CFP-FP | pose | Sengupta et al. 2016 [C] | incluir si se consigue |
| CPLFW | pose | Zheng y Deng 2018 [C] | alternativa a CFP-FP |
| XQLFW | calidad | [Knoche et al.](https://arxiv.org/pdf/2108.10290) | opcional |
| TinyFace | baja resolución real, identificación 1:N | Cheng et al. 2018 [C] | no: cambia el protocolo |
| AgeDB-30 / CALFW | edad | Moschoglou 2017; Zheng 2017 [C] | no: sin hipótesis de edad |

Panorama: [Goldilocks](https://arxiv.org/html/2405.15965v1). Sin verificar: de dónde descargar CFP-FP y sus licencias.

### Validación (decidida)
Identidades reservadas de CASIA; LFW solo test.

### Demo (decidida)
No se evalúa en producción; opcional para puntos extra, después de cerrar los experimentos.

## Pendiente con el profesor

- ¿Hay una corrida de Triplet con datos reales que valga?
- ¿La minería es pregunta secundaria o principal?
- ¿Alcanza con una de MagFace o AdaFace?
- Fecha de entrega.
