# Handoff: arrancar el notebook 02 en una sesión nueva

Modelo recomendado: **Sonnet** (pasos chicos y concretos). Pasar a **Opus** para el notebook 04 (diseño de la pérdida, entrenamiento).

Abrir la sesión con `face-id` como carpeta de trabajo y pegar:

```text
Arrancamos el notebook 02 (detección y alineación) del repo face-id, en /home/hms/vision-tpf/face-id.

Antes de nada leé AGENTS.md y respetalo. Lo central: antes de escribir código explicás el qué y el por qué en 3-5 líneas y esperás mi OK; al cerrar cada paso me hacés UNA pregunta de comprensión y no seguís hasta que responda. Un paso = un cambio chico.

Contexto (no lo re-derives, verificalo solo si hace falta):
- Entorno: uv, Python 3.12, torch cu126, kernel de Jupyter "face-id". Las dependencias se agregan con `uv add` solo cuando el notebook las necesita.
- Notebook 01 cerrado: leé su checklist y las secciones 3a (alineación de CASIA) y 7 (rol de cada dataset). Resumen:
  - CASIA-WebFace (HF SaffalPoosh/casia_web_face, revisión fija en src/faceid/datasets.py): train, 10.361 ids, crops 112×112 ya alineados a la plantilla de ArcFace; los perfiles quedan mal alineados del lado oculto.
  - Validación: 211 ids de CASIA en splits/casia_val_ids.txt y pares en splits/casia_val_pairs.csv (imagen = (label, k)).
  - LFW: test, 250×250 SIN recortar, en $FACEID_DATA/raw/lfw y pairs.txt. Nunca se usa para elegir nada.
  - Webcam: solo test de dominio y demo, nunca sale de la laptop (Ley 25.326).
- Código existente en src/faceid/: align.py (ARCFACE_TEMPLATE_112), viz.py (plot_face_grid con landmarks opcionales, plot_landmarks, plot_samples_per_identity), datasets.py. Reusalos.
- Datos: FACEID_DATA=/mnt/d/dataset-faceid (disco Kingston). Los modelos buffalo_l (SCRFD det_10g.onnx y otros) están en /home/hms/vision-tpf/data/models/buffalo_l.
- Restricción vigente: estamos trasladando datos. NO escribas ni descargues en /home/hms/vision-tpf/data/raw, no cambies FACEID_DATA y no borres archivos sin mi confirmación. Subir o borrar en gs://face-id-public-dataset requiere mi autorización explícita.
- Los repos vision-tpf-research* son solo de consulta: no copies código de ahí sin que lo revisemos línea por línea.

Objetivo del notebook 02 (leé su checklist en notebooks/02_deteccion_alineacion.ipynb):
- elegir y justificar el detector (SCRFD de buffalo_l es el candidato);
- visualizar caja + 5 landmarks + crop alineado 112×112 en LFW y CASIA;
- medir la tasa de fallos de detección por dataset;
- medir la calidad de alineación de CASIA (NME contra la plantilla y yaw aproximado; umbral tentativo NME > 0,1 [E]);
- dejar UNA función de preprocesado en src/faceid/ que se use igual en train, test y demo.

El yaw no es solo diagnóstico: el notebook 05 lo usa para separar pares fáciles (frontales) y difíciles (perfil) al comparar losses, y para correlacionarlo con la norma del embedding (ver docs/diseno_experimentos.md y la hipótesis H4 en docs/preguntas_e_hipotesis.md). Por eso:
- el cálculo de yaw va como función en src/faceid/, no suelto en una celda, para aplicarlo igual a validación, LFW y otros sets;
- se guarda por imagen, identificable (en CASIA, (label, k) como en splits/casia_val_pairs.csv), al menos para las imágenes de validación;
- si se fijan cortes de yaw para fácil/difícil, se eligen con CASIA/validación, nunca mirando resultados en LFW.

Empezá proponiéndome el paso 1 (qué y por qué) y esperá mi OK.
```
