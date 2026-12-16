# Funciones de pérdida en MobileFaceNet: validación CASIA y test LFW

Media ± desvío de 3 semillas, en %. Fuente: wandb `watch-wizards/face-recognition`, corridas
`mbf-<pérdida>-afin-s{0,1,2}` y sus evaluaciones `eval-…-lfw` del 2026-12-10.
Las de MagFace usan un `lfw_112` armado en otra máquina con la misma cadena (mismo `labels_sha256`).
Mismo backbone, datos (CASIA-WebFace, 481.285 imágenes de train), split y 20 épocas; solo cambia la pérdida.

| Pérdida | EER val CASIA ↓ | EER LFW ↓ | Accuracy LFW 10-fold ↑ | TAR@FAR=1e-3 LFW ↑ |
|---|---:|---:|---:|---:|
| Softmax | 10,57 ± 0,22 | 1,52 ± 0,08 | 98,35 ± 0,07 | 93,72 ± 0,40 |
| Triplet | **8,81 ± 0,15** | 1,90 ± 0,26 | 98,06 ± 0,31 | 89,76 ± 1,06 |
| CosFace (m=0,35) | 10,10 ± 0,38 | **0,84 ± 0,08** | 99,12 ± 0,07 | 96,83 ± 1,51 |
| ArcFace (m=0,5) | 10,23 ± 0,12 | 0,91 ± 0,10 | 99,06 ± 0,06 | **97,62 ± 0,28** |
| AdaFace (m=0,4, h=0,333) | 10,24 ± 0,10 | 0,89 ± 0,07 | **99,19 ± 0,08** | 97,61 ± 0,50 |
| MagFace (m de 0,45 a 0,8 según ‖f‖) | 9,87 ± 0,09 | 0,90 ± 0,06 | 99,07 ± 0,11 | 97,41 ± 0,38 |

EER de validación: el mejor de las 20 épocas. TAR@FAR=1e-3 se apoya en solo 3 falsos aceptados
(LFW tiene 3.000 pares impostores): tomarlo como orientativo.

## Lectura

- Las cuatro pérdidas con margen (CosFace, ArcFace, AdaFace, MagFace) bajan el EER de LFW respecto de Softmax y Triplet.
- Entre las cuatro, las diferencias (≤ 0,07 puntos de EER) son del tamaño de la variación entre semillas:
  **con estos datos ni AdaFace ni MagFace mejoran a ArcFace**. LFW tiene fotos de buena calidad; la ventaja que AdaFace
  declara es en imágenes de baja calidad (ver la sección de baja resolución).
- MagFace no llega a adaptar el margen: en MobileFaceNet la norma ‖f‖ se estabiliza cerca de 13
  (`train/mag/norm_mean`), apenas por encima de l_a = 10, así que el margen queda casi fijo en ~0,46.
- Triplet gana en validación CASIA y pierde en LFW.

## LFW en baja resolución: ArcFace contra AdaFace

Una foto de cada par se achica antes de detectar y alinear y se vuelve a agrandar (bicúbico); la otra queda
limpia. Media ± desvío de 3 semillas, en %. Evaluaciones `eval-…-d1_lowres_*` en wandb (2026-12-10).
La detección no falló en ninguna foto.

| Escala de la sonda | EER ArcFace ↓ | EER AdaFace ↓ | Accuracy ArcFace ↑ | Accuracy AdaFace ↑ |
|---|---:|---:|---:|---:|
| ×1 (limpio) | 0,91 ± 0,10 | 0,89 ± 0,07 | 99,06 ± 0,06 | 99,19 ± 0,08 |
| ×0,5 | 0,95 ± 0,07 | 0,90 ± 0,15 | 99,07 ± 0,18 | 99,12 ± 0,08 |
| ×0,25 | 1,73 ± 0,24 | 1,61 ± 0,14 | 98,45 ± 0,09 | 98,40 ± 0,06 |
| ×0,125 | 14,77 ± 0,22 | 14,20 ± 1,28 | 85,18 ± 0,14 | 85,85 ± 1,14 |

**No hay una ventaja consistente de AdaFace.** En ×0,125 su media es 0,6 puntos mejor, pero sale de una sola
semilla (12,73 %); las otras dos (15,10 % y 14,77 %) quedan como ArcFace (14,57–15,00 %).

```bash
uv run --script scripts/prep_train_data.py lfw --out $FR_DATA/lfw_112_lowres0.125 --lfw $FR_DATA/lfw --det .../det_10g.onnx --scale 0.125
uv run python scripts/eval_lfw.py --model watch-wizards/face-recognition/mbf-adaface-afin-s0:best \
    --lfw-store $FR_DATA/lfw_112 --probe-store $FR_DATA/lfw_112_lowres0.125 --degradation lowres:0.125 \
    --tau <umbral de LFW limpio> --pairs $FR_DATA/pairs.txt
```

## Arquitectura: ConvNeXt-Tiny contra MobileFaceNet (ArcFace)

ConvNeXt-Tiny de torchvision (28,2 M parámetros, 14× MobileFaceNet), sin preentrenar,
con stem de paso 2 para 112 px. Una sola semilla (`convnext_t-arcface-mwarm-afin-s0`, evaluación `a85qzdpk`).
**No es una comparación de una sola variable:** ConvNeXt usa AdamW (lr 1e-3, wd 0,05) y el margen de ArcFace
crece de 0 a 0,5 en las primeras 4 épocas; MobileFaceNet usa SGD lr 0,1 con margen fijo.

| Backbone | EER val CASIA ↓ | EER LFW ↓ | Accuracy LFW 10-fold ↑ | TAR@FAR=1e-3 LFW ↑ |
|---|---:|---:|---:|---:|
| MobileFaceNet (3 semillas) | 10,23 ± 0,12 | 0,91 ± 0,10 | 99,06 ± 0,06 | 97,62 ± 0,28 |
| ConvNeXt-Tiny (1 semilla) | 11,47 | 2,27 [1,79–2,85] | 97,53 ± 0,77 | 89,63 |

- **ConvNeXt-Tiny no supera a MobileFaceNet con esta receta y 20 épocas.** Las redes grandes
  suelen necesitar más épocas y más datos que CASIA (≈0,5 M imágenes).
- Con margen fijo 0,5 desde el inicio (`convnext_t-arcface-afin-s0`) el entrenamiento colapsa: todos los pares
  quedan con coseno ≈0,9 (media impostores 0,918, genuinos 0,987), EER LFW 6,47 %. El calentamiento del margen
  lo evita: ahora la media de coseno es 0,03 en impostores y 0,62 en genuinos.

## Reproducir

```bash
uv run --script scripts/prep_train_data.py casia --out $FR_DATA/casia_112 --det .../det_10g.onnx
bash scripts/launch_lab.sh configs/mbf_adaface.yaml run.seed=0
uv run python scripts/eval_lfw.py --model watch-wizards/face-recognition/mbf-adaface-afin-s0:best \
    --lfw-store $FR_DATA/lfw_112 --pairs $FR_DATA/pairs.txt
```
