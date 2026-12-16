# Margen y oclusión: hipótesis y contrastes

Escrito el 14 de diciembre de 2026, **antes de lanzar** las 15 corridas nuevas.

## Qué motivó el estudio

Los modelos ya entrenados sin oclusión muestran, en LFW con el 30 % de la segunda foto tapado, un EER que crece con
el margen de ArcFace: 10,42 % (m=0,2), 12,80 % (m=0,35) y 15,24 % (m=0,5), media de 3 semillas (W&B). Con la cara
libre el orden es el inverso: 1,31, 1,00 y 0,91 %.

Esa observación salió de mirar LFW, que es el test. Por eso H2 es **exploratoria**, y se contrasta también en las
identidades de validación de CASIA con la misma oclusión.

## Margen según la oclusión

    m(o) = 0,5 · max(0, 1 - o/0,4)

`o` es la fracción tapada de la foto de entrenamiento, conocida porque la oclusión es sintética. Con la cara libre es
ArcFace m=0,5; con el 40 % tapado no hay margen. La mitad de las fotos va sin tapar y la otra mitad con 10 a 40 %, así
que el margen medio es 0,344 (medido sobre 20.000 sorteos). **El control es m=0,35 fijo**: casi el mismo margen medio,
repartido por igual. Adaptar el margen por muestra no es una idea nueva (AdaFace, MagFace); acá la señal es la
oclusión conocida.

## Corridas

MobileFaceNet, CASIA, 20 épocas, semillas 0, 1 y 2, receta de `configs/base.yaml`.

| | m=0 | m=0,2 | m=0,35 | m=0,5 | m(o) |
|---|---|---|---|---|---|
| Sin oclusión en train | **nueva** | hecha | hecha | hecha | no aplica |
| Con oclusión en train | **nueva** | **nueva** | **nueva** | hecha (OCC-A) | **nueva** |

## Hipótesis y contrastes

Métrica principal: EER. Intervalo: bootstrap pareado por identidad sobre la media de 3 semillas, 1.000 remuestreos,
95 % (`paired_deltas` en `scripts/report_occlusion.py`). Un contraste se sostiene si el intervalo no incluye el 0.

| | Contraste | Dónde | Qué esperamos |
|---|---|---|---|
| H1a | Softmax - m=0, sin oclusión en train | LFW, 0 % | > 0: normalizar ayuda |
| H1b | m=0 - m=0,5, sin oclusión en train | LFW, 0 % | > 0: el margen ayuda además de normalizar |
| H2 | m=0,5 - m=0,2, con oclusión en train | LFW y CASIA val, 30 % | sin dirección: ¿se mantiene que más margen perjudica? |
| **H3** | **m(o) - m=0,35, con oclusión en train** | LFW, 30 % | **< 0: adaptar sirve a igual margen medio** |
| H3b | m(o) - m=0,5, con oclusión en train | LFW, 30 % | < 0 |
| H3c | m(o) - m=0,5, con oclusión en train | LFW, 0 % | no empeora |

H3 es el contraste principal. Todo se informa aunque el resultado sea nulo o contrario. No se prueban otros valores de
`o_max` ni otras formas de m(o) después de ver LFW.

El checkpoint se elige por menor EER de validación, igual que en las corridas anteriores.
