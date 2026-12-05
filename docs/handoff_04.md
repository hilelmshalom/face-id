# Handoff: notebook 04 (arquitecturas y pérdidas) + arranque de hard mining

Estado al 2026-12-05 14:45. Leer antes `AGENTS.md`: pausa didáctica, un paso por vez, una pregunta de comprensión al cerrar cada paso.
Este handoff tiene **dos objetivos**: (1) que el autor **reaprenda** lo hecho en el 04, porque se avanzó rápido y hay huecos; (2) terminar el 04 y arrancar las nociones de **hard mining**.

## Dónde está el trabajo

- **Rama `notebook-04`**, worktree `/home/hms/vision-tpf/face-id-nb04`. **Sin push.** Commits: `1c73008` (sección 1), `70c7f39` (2), `4e0b051` (3), `1f34f03` (4).
  `main` tiene commits del 03 que **no** se mergearon a `notebook-04` (se difiere hasta que haga falta el baseline).
- `.env` del worktree es un symlink a `../face-id/.env` (gitignoreado).
- Ejecutar: desde `notebooks/`, `../../face-id/.venv/bin/jupyter nbconvert --execute --to notebook 04_entrenamiento.ipynb --output-dir <scratch>` (nbstripout: el notebook se commitea sin outputs).
- **El 04 no entrena**: lee W&B `watch-wizards/face-recognition` (corridas del repo `vision-tpf-research-lab`, rama `feat/occlusion-ablation`). El desvío respecto del diseño de `face-id` (preprocesado, split de validación, proyecto de W&B) está declarado en la celda `intro`.
- W&B: el MCP no autentica; `wandb.Api(timeout=60)` desde `face-id/.venv` sí.
- La celda `arch` importa `fr.models` de `../vision-tpf-research-lab/src` e instancia los backbones con arcface_torch en `$FACEID_DATA/insightface` (`c6c3af7`).

## Qué tiene el notebook (celdas por id)

| Sección | Celdas | Qué muestra |
|---|---|---|
| 1 | `runs-md`, `runs` | `df`: una fila por corrida (config + `val/eer.min` de CASIA + LFW `occ_0` y `occ_30` de `eval-occ-<run>`) |
| 2 | `arch-md`, `arch` | tabla de arquitecturas: conv / depthwise / FC, bloques residuales, parámetros, % en FC, GMAC, img/s |
| 3 | `depth-md`, `depth`, `curves-md`, `curves` | profundidad con ArcFace m=0,5: EER contra parámetros (val y LFW) y `val/eer` por época |
| 4 | `loss-md`, `losses` | pérdidas en mbf: validación contra LFW, un punto por semilla, puestos en cada conjunto |

### Resultados (W&B, 2026-12-05; n = semillas)

**Profundidad (ArcFace m 0,5, sin oclusión):** CNN4 0,5 M params, val 16,4 %, LFW 5,93 % (n=3) · mbf 2,1 M, 10,2 / 0,91 · r18 24 M, 10,3 / 1,00 · r34 34 M, 9,9 / 0,95 · r50 44 M, 9,25 / 0,93 (n=2, s2 entrenando).
CNN4 no ajusta ni el train (loss final 18,3 contra 2,7 de r34). Entre las residuales, LFW está saturado (0,1 pp ≈ 3 pares por clase); la validación de CASIA sí ordena por profundidad.

**Pérdidas en mbf (LFW EER %):** CosFace 0,87 ± 0,12 · ArcFace m0,5 0,91 ± 0,10 · m0,35 1,07 (n=1) · m0,2 1,30 (n=1) · Softmax 1,51 ± 0,07 · Triplet 40 ép. 1,60 (n=1) · Triplet 1,91 ± 0,25.
**En validación de CASIA el orden se invierte:** Triplet es la mejor (8,81 %). Softmax s2 tiene val 15,2 % pero LFW normal (1,53 %): outlier de validación, sin explicar.
Con 30 % de oclusión, ArcFace m0,5 es la más frágil (15,2 % contra 10,1 % con m0,2): hipótesis con n=1, esperar las semillas 1 y 2.

**Pérdida × capacidad (semilla 0):** Softmax mbf 1,51 → r18 1,33; ArcFace 0,91 → 1,00; r18 Triplet ya evaluado (leer de `df`).

## Lab (corriendo al escribir esto)

| Slot | ssh | Qué | Fin [E] |
|---|---|---|---|
| 1 | `lab-s004` (labo-s004-14) | `runs/noche_slot1.sh`: r18 Softmax s1 → r18 Triplet s1 → r18 Softmax s2 → r18 Triplet s2 → eval LFW | ~19:40 |
| 2 | `lab-s004-2` (labo-s004-06) | r50 s2 (retomada en época 10 tras reinicio de las 14:15) + eval; después `runs/noche_slot2b.sh`: ArcFace m0,2/m0,35 s1 y s2 + eval | ~18:00 |

- Logs: `/scratch/hsalomon/fr/runs/noche_slot*.log`. Una corrida cortada se retoma relanzando el mismo `noche_slot*.sh` (salta las terminadas, retoma desde `last.pt`). Evaluar a mano: `bash ../runs/eval_dirs.sh <runs>` desde `/scratch/hsalomon/fr/r18`.
- **Nunca** poner la misma corrida en las dos colas: dos runs de W&B con el mismo nombre.
- El slot 1 lo ocupa seguido otro usuario (proceso JAX); `cola_estudio.sh` reintenta cada 5 min.
- Pendiente sin decidir: Triplet 40 épocas s1/s2 (~1,3 h c/u).

## Objetivo 1: reaprender el 04 (lo que el autor respondió)

Repasar en este orden, **una idea por paso**, con la pregunta al final. Lo que ya quedó flojo:

1. **FC contra convolución.** No sabía por qué la FC de r18 tiene el 53 % de los parámetros. Se explicó: flatten 7·7·512 = 25.088 entradas × 512 ≈ 12,8 M pesos; la convolución comparte pesos entre posiciones.
   Pregunta de control: con entrada 224×224, ¿qué pasa con la FC? Respondió "se duplica": **es ×4** (14×14 posiciones). Las convoluciones no cambian: lo entendió bien.
2. **GDC de mbf:** un filtro 7×7 por canal (≈ 25 k pesos) en lugar del flatten + FC; average pooling (CNN4) pesa todas las posiciones igual. Repasar las tres salidas lado a lado.
3. **Residuales.** Identificó que mbf tiene bloques residuales y CNN4 no, pero no sabía por qué ayudan. Ante "si F = 0 en un bloque de r50" respondió "colapsaría": **es al revés**, y = x + 0 = x, el bloque pasa la entrada. Se aclaró; conviene verificar de nuevo con otra pregunta (por ejemplo: ¿qué pasa en una red plana si una capa da cero?). Distinguir **profundidad** (lo que le falta a CNN4) de **residuales** (lo que permite entrenar esa profundidad).
4. **Pérdidas con margen** (CosFace cos θ − m, ArcFace cos(θ + m)): explicó bien que "el margen junta más las fotos de cada persona". Falta la geometría: dibujar ángulos con 2 clases.
5. **Validación contra LFW.** Respondió que "Triplet se parece más a la val de CASIA". **Pregunta abierta, sin respuesta:** ¿qué comparte la validación de CASIA con el entrenamiento que LFW no tiene, y por qué favorece a Triplet? (mismo dominio y fuente de fotos, mismo ruido de etiquetas, pares como el objetivo de Triplet; es hipótesis [E], no está probada).

## Objetivo 2: terminar el 04

Secciones que faltan, en orden (cada una: explicar → OK → celda → pregunta):

5. **Pérdida × capacidad:** Softmax / ArcFace / Triplet en mbf contra r18. ¿Se mantiene el orden? Con 3 semillas desde ~19:40.
6. **Robustez a oclusión por profundidad y por entrenamiento:** columna `lfw_eer_occ30` (r50 con oclusión: 0,69 % limpio, 1,70 % tapado; mbf sin oclusión 15,2 %).
7. **Lectura y checklist:** tildar el checklist de `intro`; agregar el ítem de hard mining si entra en el 04 (ver abajo).

Además: volver a ejecutar las secciones 3 y 4 cuando estén todas las semillas (las barras de desvío aparecen solas). Revisar que las etiquetas del gráfico de la sección 3 no se pisen con n=3.

## Objetivo 3: arrancar hard mining (nociones, todavía sin entrenar)

Contexto: `docs/diseno_experimentos.md` define **E1 = Triplet con minería azar / semi-hard / batch-hard** y recomienda tratarlo **dentro del 04**, sin notebook propio. Riesgo citado ahí: usar solo los negativos más difíciles puede colapsar el modelo (FaceNet) y CASIA tiene etiquetas con ruido [C].

Qué hay en código (`vision-tpf-research-lab/src/fr/losses.py`):
- `TripletHead`: **solo semi-hard**, por batch. Para cada par (a, p) toma el negativo más cercano que cumpla d(a,n) > d(a,p); si no hay, usa el más lejano. Margen 0,2 (FaceNet [C]); distancias al cuadrado.
- `PKSampler`: batches de P identidades × K fotos (config: 64 × 4 = 256).
- Guarda en `last_stats` `frac_active` (tripletas con pérdida > 0) y `frac_semihard` (pares con negativo semi-hard), y `engine.py` los pasa a `tracking.log_train` cada `log_every` pasos. Verificar el nombre exacto de la clave en `run.history` (probablemente `train/frac_semihard` [E]).

Plan sugerido de pasos didácticos (no codear antes del OK):
1. Intuición: tripletas fáciles, semi-hard y hard en un dibujo 2D. Por qué las fáciles dan pérdida 0 y no enseñan, y por qué las más difíciles pueden ser ruido de etiquetas.
2. Leer `TripletHead.forward` línea por línea con un batch chico de juguete (CPU, embeddings 2D) y mostrar qué negativo elige para cada ancla.
3. Mirar en las corridas Triplet existentes cómo evolucionan `frac_semihard` y `frac_active` a lo largo del entrenamiento (ya están en W&B): si casi no quedan tripletas activas, el modelo dejó de aprender de Triplet.
4. Decidir con el autor si E1 se corre: haría falta agregar `mining: random | semihard | batchhard` a `TripletHead` (código del lab, con test de forma y de pérdida, regla de su `AGENTS.md`) y 3 configs. Costo: ~0,65 h por corrida mbf [E]. **No implementar sin OK.**

## Avisos

- No inventar números: todo sale de `df` o de W&B; lo estimado va con [E].
- LFW es test: nada se elige con LFW.
- Antes de push o merge de `notebook-04`, preguntar.
