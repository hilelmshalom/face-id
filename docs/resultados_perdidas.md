# Funciones de pérdida en MobileFaceNet: validación CASIA y test LFW

Media ± desvío de 3 semillas, en %. Fuente: wandb `watch-wizards/face-recognition`, corridas
`mbf-<pérdida>-afin-s{0,1,2}` y sus evaluaciones `eval-…-lfw` del 2026-12-10 (las 15 sobre los mismos crops de LFW).
Mismo backbone, datos (CASIA-WebFace, 481.285 imágenes de train), split y 20 épocas; solo cambia la pérdida.

| Pérdida | EER val CASIA ↓ | EER LFW ↓ | Accuracy LFW 10-fold ↑ | TAR@FAR=1e-3 LFW ↑ |
|---|---:|---:|---:|---:|
| Softmax | 10,57 ± 0,22 | 1,52 ± 0,08 | 98,35 ± 0,07 | 93,72 ± 0,40 |
| Triplet | **8,81 ± 0,15** | 1,90 ± 0,26 | 98,06 ± 0,31 | 89,76 ± 1,06 |
| CosFace (m=0,35) | 10,10 ± 0,38 | **0,84 ± 0,08** | 99,12 ± 0,07 | 96,83 ± 1,51 |
| ArcFace (m=0,5) | 10,23 ± 0,12 | 0,91 ± 0,10 | 99,06 ± 0,06 | **97,62 ± 0,28** |
| AdaFace (m=0,4, h=0,333) | 10,24 ± 0,10 | 0,89 ± 0,07 | **99,19 ± 0,08** | 97,61 ± 0,50 |

EER de validación: el mejor de las 20 épocas. TAR@FAR=1e-3 se apoya en solo 3 falsos aceptados
(LFW tiene 3.000 pares impostores): tomarlo como orientativo.

## Lectura

- Las tres pérdidas con margen (CosFace, ArcFace, AdaFace) bajan el EER de LFW respecto de Softmax y Triplet.
- Entre las tres, las diferencias (≤ 0,07 puntos de EER) son del tamaño de la variación entre semillas:
  **con estos datos AdaFace no mejora a ArcFace**. LFW tiene fotos de buena calidad; la ventaja que AdaFace
  declara es en imágenes de baja calidad (ver la sección de baja resolución).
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

## Reproducir

```bash
uv run --script scripts/prep_train_data.py casia --out $FR_DATA/casia_112 --det .../det_10g.onnx
bash scripts/launch_lab.sh configs/mbf_adaface.yaml run.seed=0
uv run python scripts/eval_lfw.py --model watch-wizards/face-recognition/mbf-adaface-afin-s0:best \
    --lfw-store $FR_DATA/lfw_112 --pairs $FR_DATA/pairs.txt
```
