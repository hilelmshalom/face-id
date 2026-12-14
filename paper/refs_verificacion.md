# Verificación de referencias

Consultado el 14 de diciembre de 2026. DBLP y la API de OpenReview bloquean clientes automáticos, así que no se usaron:
los metadatos salen de Crossref (registro DOI de la editorial) y se cruzaron con arXiv o CVF.

## 1. Tabla

`X` abrevia `https://api.crossref.org/works/`.

| Clave | Fuente consultada (URL) | Verificado | Observaciones |
|---|---|---|---|
| facenet | X`10.1109/CVPR.2015.7298682`; https://arxiv.org/abs/1503.03832; CVF | sí | |
| sphereface | X`10.1109/CVPR.2017.713`; https://arxiv.org/abs/1704.08063; CVF | sí | |
| cosface | X`10.1109/CVPR.2018.00552`; https://arxiv.org/abs/1801.09414; CVF | sí | |
| arcface | X`10.1109/CVPR.2019.00482`; CVF | sí | Es la versión CVPR, con 4 autores. arXiv 1801.07698 hoy muestra la versión TPAMI 2022 (44(10):5962-5979), con 6 autores: no mezclar. |
| normface | X`10.1145/3123266.3123359`; https://arxiv.org/abs/1704.06369 | sí | |
| magface | X`10.1109/CVPR46437.2021.01400`; https://arxiv.org/abs/2103.06627; CVF | sí | Páginas IEEE 14220-14229; CVF pone 14225-14234. |
| adaface | X`10.1109/CVPR52688.2022.01819`; https://arxiv.org/abs/2204.00964; CVF | sí | Páginas IEEE 18729-18738; CVF pone 18750-18759. |
| mobilefacenet | X`10.1007/978-3-319-97909-0_46`; https://arxiv.org/abs/1804.07573 | sí | CCBR 2018, LNCS 10996. El título dice "MobileFaceNets", en plural. |
| resnet | X`10.1109/CVPR.2016.90`; https://arxiv.org/abs/1512.03385; CVF | sí | |
| convnext | X`10.1109/CVPR52688.2022.01167`; https://arxiv.org/abs/2201.03545; CVF | sí | Páginas IEEE 11966-11976; CVF pone 11976-11986. |
| scrfd | https://arxiv.org/abs/2105.04714; https://mlanthology.org/iclr/2022/guo2022iclr-sample; https://iclr.cc/virtual/2022/poster/6369 | sí | ICLR 2022. Sin páginas. El repo InsightFace todavía lo cita como preprint de 2021. |
| retinaface | X`10.1109/CVPR42600.2020.00525`; CVF | sí | El preprint (arXiv 1905.00641) tiene **otro título y otros autores** ("Single-stage Dense Face Localisation"). Se cita la versión CVPR. |
| yunet | X`10.1007/s11633-023-1423-y` | sí | |
| casia | https://arxiv.org/abs/1411.7923 (PDF leído) | sí | Solo arXiv; no se encontró versión publicada en congreso o revista. |
| lfw | https://web.archive.org/web/20240102064857/http://vis-www.cs.umass.edu/lfw/ (BibTeX oficial); https://people.cs.umass.edu/~elm/papers/lfw.pdf | sí | El sitio original no respondió; se usó la copia de Internet Archive. |
| msceleb | X`10.1007/978-3-319-46487-9_6`; https://arxiv.org/abs/1607.08221 | sí | ECCV 2016, LNCS 9907. |
| umeyama | X`10.1109/34.88573` | sí | Crossref solo da la inicial "S."; no se completó el nombre. |
| insightface | https://github.com/deepinsight/insightface | sí | Es un repo: no declara autor ni año de cita. Se usa el nombre del proyecto como autor y la fecha de consulta. |
| adamw | https://arxiv.org/abs/1711.05101 (el PDF dice "Published as a conference paper at ICLR 2019") | sí | Sin páginas. |
| from | X`10.1109/TPAMI.2021.3098962`; https://arxiv.org/abs/2108.09468 | sí | El primer autor es **Qiu**, no Deng. Número de octubre de 2022 (aceptado en 2021). |
| occsurvey | X`10.1049/bme2.12029`; https://arxiv.org/abs/2006.11366 | sí | |
| plface | X`10.1016/j.patcog.2022.109142`; https://pmc.ncbi.nlm.nih.gov/articles/PMC9643315/ (texto completo leído) | sí | Volumen de marzo de 2023; 109142 es número de artículo, no página. |
| occbench | X`10.1109/ICASSP39728.2021.9413893`; https://arxiv.org/abs/2103.02805 | sí | El dataset se llama Webface-OCC (804.704 imágenes, 10.575 sujetos). |
| occadaptive | X`10.3390/s26133977`; https://pmc.ncbi.nlm.nih.gov/articles/PMC13364154/ (texto completo leído vía Europe PMC) | sí | Publicado el 23-06-2026. 3977 es número de artículo. |

Sin probar: compilar `refs.bib` con `IEEEtran.bst` (no hay LaTeX en esta máquina). `insightface` usa `\url`, que necesita
`\usepackage{url}` o `hyperref`.

## 2. El artículo PMC13364154 (`occadaptive`)

**Margen** (sección 3.5, sobre ArcFace, `cos(θ + m(q))`):

    q    = Σ_{i=1..K} w_i²                          (K = 3 franjas horizontales de la cara)
    m(q) = m_max − (m_max − m_min)·q,   0 < m_min < m_max

**De qué depende.** Los `w_i` son pesos softmax que una MLP de dos capas predice a partir de las features de cada franja
(superior, media, inferior). `q` mide cuán concentrados están esos pesos: si uno domina, los autores interpretan oclusión
severa y bajan el margen. Es una **estimación aprendida, no la oclusión medida**: "the module does not rely on explicit
occlusion labels".

- No informan `m_max` ni `m_min`. La Tabla 2 solo da `m = 0,5` (entre 0,3 y 0,6).
- La ablación (Tabla 5) varía backbone, fusión por regiones e InfoNCE. **No hay una fila que aísle m(q) contra margen fijo.**
- Deducción nuestra: con K = 3 y softmax, q está entre 1/3 y 1, así que el margen nunca llega a `m_max`. Además, si las tres
  franjas están igual de tapadas, q es mínimo y el margen es el más grande.

**Oclusiones.** Sintéticas, "following the method in [28]" (Li et al., *Look Through Masks*, ACM MM 2020): barbijo, gorro,
anteojos y "random". Forman un conjunto ya generado; el texto no describe un sorteo por época ni el tamaño de las
oclusiones de entrenamiento. En el test hay además ruido gaussiano y sal y pimienta. Solo en el test controlan el porcentaje
tapado (0 a 60 %, 672 imágenes por nivel).

**Datos.** Solo LFW: 3.360 imágenes de 1.680 identidades, de donde arman Ma_LFW (13.600 imágenes; 1.176, 168 y 336
identidades en train, validación y test). Evalúan con 6.000 pares armados por ellos (3.000 y 3.000). **Entrenan con LFW**, así
que su 92,3 % no se compara con una accuracy LFW estándar.

**Diferencias con m(o) = 0,5·max(0, 1 − o/0,4)**

| | `occadaptive` | Este trabajo |
|---|---|---|
| Señal | q: concentración de pesos aprendidos | o: fracción tapada, conocida por construcción |
| Necesita | Red por franjas + MLP, entrenadas juntas | Solo la máscara sintética |
| Forma | Lineal en q, siempre > m_min > 0 | Lineal en o hasta 0,4; después margen 0 |
| Cara libre | Depende de los pesos predichos | Exactamente ArcFace m = 0,5 |
| Pérdida | ArcFace adaptativo + λ·InfoNCE | Solo ArcFace con m(o) |
| Entrenamiento | 1.176 identidades de LFW | CASIA-WebFace; LFW solo como test |
| Control del margen | No lo aíslan | Margen fijo 0,35, de margen medio similar |

**Inconsistencias en el artículo** (cuidado al citar cifras): el Modelo 5 figura con 89,7 % en el texto y 90,7 % en la
Tabla 5; la Tabla 6 llama "Model 5" al modelo completo, que en la Tabla 5 es el 7.

### De qué depende el margen en los otros tres

- **AdaFace** (https://arxiv.org/abs/2204.00964, ec. 18-19): la función de margen depende de la norma del embedding,
  normalizada con la media y el desvío del batch, recortada a [−1, 1] y sin propagar gradiente, como indicador de calidad.
  *No escribir "baja el margen si la calidad es baja"*: cambia la forma del margen, con g_ang = −m·ẑ y g_add = m·ẑ + m. Con
  ẑ = −1 equivale a ArcFace, con ẑ = 0 a CosFace y con ẑ = 1 es un margen angular negativo con desplazamiento.
- **MagFace** (https://arxiv.org/abs/2103.06627, sec. 3.2 y B.2): el margen angular m(a) crece linealmente con la magnitud a
  del embedding, acotada en [l_a, u_a], y un regularizador g(a) premia magnitudes grandes. A diferencia de AdaFace, el
  gradiente sí pasa por la magnitud.
- **PLFace** (https://pmc.ncbi.nlm.nih.gov/articles/PMC9643315/, ec. 7-8): el margen es m si la cara no tiene barbijo
  (z = 0) y α·m si lo tiene (z = 1), donde α es el coseno medio con su clase de las caras sin barbijo del batch y por eso
  crece con el entrenamiento.

## 3. ¿Alguien fija el margen con la fracción de oclusión conocida?

**No apareció ninguno** (4 búsquedas web y títulos en Crossref). Eso no prueba que no exista. Hay dos antecedentes cercanos
que conviene citar:

1. **PLFace** (2023) ya usa una etiqueta de oclusión **conocida** para fijar el margen, pero es **binaria** (barbijo sí/no) y
   el valor depende del avance del entrenamiento, no del área tapada. También prueba margen fijo menor para caras con
   barbijo (0,45 y 0,4 contra 0,5; Tabla 2): mejora sobre usar el mismo margen, aunque según los autores no alcanza para
   eliminar la caída en caras normales.
2. **Biased Feature Learning** (IJCAI 2020, https://www.ijcai.org/proceedings/2020/0093.pdf) relaciona el **peso de la
   pérdida** de las muestras tapadas con el porcentaje no tapado ("λ is empirically associated with the non-occlusion
   percentage"). Es el peso, no el margen; es uno por conjunto, no por muestra; y al final usan λ = 0,5 fijo.

PLGSA-Transformer (https://arxiv.org/abs/2607.03581) ajusta con la severidad **predicha** el umbral de decisión, no el margen.

BibTeX del segundo, por si se cita (no está en `refs.bib`; verificado en Crossref, `10.24963/ijcai.2020/93`):

```bibtex
@inproceedings{bfl,
  author    = {Shao, Changbin and Huo, Jing and Qi, Lei and Feng, Zhen-Hua and Li, Wenbin and Dong, Chuanqi and Gao, Yang},
  title     = {Biased Feature Learning for Occlusion Invariant Face Recognition},
  booktitle = {Proc. 29th Int. Joint Conf. Artif. Intell. (IJCAI)},
  year      = {2020},
  pages     = {666--672},
  doi       = {10.24963/ijcai.2020/93}
}
```

## 4. Cifras de los datasets

| Dato | Valor | Fuente |
|---|---|---|
| CASIA-WebFace | **494.414 imágenes, 10.575 identidades** | Paper, texto y Tabla 1: https://arxiv.org/abs/1411.7923 |
| LFW | **13.233 imágenes, 5.749 personas**; 1.680 con dos o más fotos | README oficial: https://web.archive.org/web/20201027045228/http://vis-www.cs.umass.edu/lfw/README.txt; informe 07-49 |
| Protocolo LFW (View 2) | 10 conjuntos disjuntos por persona; 300 pares positivos y 300 negativos en cada uno: **6.000 pares**, validación cruzada de 10 folds | Mismo README, sec. 3b. El `pairs.txt` archivado empieza con `10 300` y tiene 6.000 líneas de pares |

- El código de este repo usa **10.572** identidades de CASIA (10.361 de train y 211 de validación), no 10.575. El paper tiene
  que dar la cifra oficial como la del dataset y la propia como la usada.
- Los autores de CASIA sacaron 1.043 sujetos con el mismo nombre que en LFW. Ese filtro es por nombre: permite decir que son
  conjuntos disjuntos *según sus autores*, no que esté garantizado.
- En LFW se ajusta con 9 conjuntos y se evalúa en el restante. El README no nombra el umbral; elegirlo con esos 9 es la
  aplicación habitual a un verificador ya entrenado.
