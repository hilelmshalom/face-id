# Preguntas e hipótesis (borrador)

Borrador para reescribir con palabras propias. Completar las líneas **En mis palabras** antes de entrenar.
Marcas: **[C]** sin verificar, **[E]** estimación.

## Pregunta central

Con CASIA-WebFace y un mismo backbone, ¿qué aporta cada loss y en qué tipo de pares se nota?

**En mis palabras:**

## H1 · ¿Los prototipos le ganan a las ternas?

- **Hipótesis:** con igual cantidad de imágenes vistas, ArcFace supera a Triplet.
- **Se mide con:** TAR@FAR=1e-3 en validación.
- **Se rechaza si:** la diferencia no favorece a ArcFace o su intervalo incluye 0.
- **En mis palabras (y por qué lo espero):**

## H2 · ¿Cuánto importa la minería?

- **Hipótesis:** en Triplet, *semi-hard* supera al muestreo al azar; *batch-hard* es inestable.
- **Se mide con:** TAR@FAR=1e-3 en validación y la curva de loss.
- **Se rechaza si:** *semi-hard* no mejora.
- **En mis palabras:**

## H3 · ¿El margen adaptativo ayuda?

- **Hipótesis:** MagFace/AdaFace empatan en pares fáciles y mejoran en difíciles.
- **Se mide con:** diferencia contra ArcFace por grupo de dificultad.
- **Se rechaza si:** no mejora en los difíciles.
- **En mis palabras:**

## H4 · ¿La norma del embedding indica calidad?

- **Hipótesis:** la norma (antes de normalizar) cae al bajar la calidad, más claramente en MagFace que en ArcFace.
- **Se mide con:** correlación de Spearman con el nivel de degradación y con el yaw.
- **Se rechaza si:** la correlación es similar en ambos o nula.
- **En mis palabras:**

## Expectativa honesta

Con CASIA (0,48 M de imágenes), H3 puede salir negativa [E]. Un resultado negativo bien medido también es un resultado.
