# AGENTS.md — reglas para agentes en `face-id`

Este repo existe para **entender** cada pieza de un sistema de verificación facial.
La velocidad no es el objetivo: un paso que el autor no entiende es deuda, no avance.

## 1. Pausa didáctica (obligatoria, sin excepciones)

1. **Explicar antes de codear.** Antes de escribir o modificar código, explicá en 3–5 líneas
   *qué* vas a hacer y *por qué*. Después **esperá el OK explícito** del usuario.
2. **Pregunta de comprensión al cerrar.** Al terminar cada paso, hacé **una** pregunta corta
   que verifique que se entendió lo que se hizo (no de sí/no). **No sigas** hasta recibir la respuesta.
   Si la respuesta muestra una confusión, aclarala antes de avanzar.
3. **Nunca encadenes dos pasos** sin pasar por 1 y 2. Un "dale, seguí" vale para un solo paso.
4. Un paso = un cambio chico y revisable (una función, una celda, un archivo de config).

## 2. Orden incremental

- Los notebooks se trabajan **en orden**: 01 → 02 → 03 → 04 → 05.
- No se empieza el notebook N+1 hasta que el **checklist de salida** del N esté tildado.
  Excepción (2026-12-04): el 04 avanza en paralelo con el 03 en la rama `notebook-04`.
  Sus conclusiones de verificación esperan al umbral de CASIA val y al baseline del 03.
- Código reutilizable va a `src/faceid/` solo cuando un notebook lo usa dos veces o lo necesita un script.
- Una dependencia nueva entra con `uv add <pkg>` **solo** cuando un notebook la necesita, y se commitea con `uv.lock`.
- Nada de carpetas, configs o abstracciones "para después".

## 3. Rigor

- **No inventar números.** Toda cifra (tamaño de dataset, métrica, umbral) sale de una celda ejecutada,
  de wandb o de una fuente citada. Si no, se marca `[E]` (estimado).
- **Scripts entrenan, notebooks analizan.** Los notebooks pueden lanzar corridas cortas de prueba;
  el entrenamiento largo es `uv run python -m ...` lanzado con `nohup setsid`.
- **Un único preprocesado** (detector → alineación → normalización) para train, test y demo.
- **LFW es test.** Nunca se usa para elegir checkpoint, umbral ni hiperparámetros: eso se hace en validación.
- Toda corrida reportable se loguea en wandb `watch-wizards`: entrenamientos y sus evaluaciones en `face-recognition`
  (lo fijan `scripts/launch_lab.sh` y las colas), análisis de notebooks en `face-id`.

## 4. Privacidad y secretos (repo público)

- Imágenes y embeddings de la **webcam propia** son datos personales (Ley 25.326):
  nunca van a git, al bucket ni a wandb. Viven solo en la laptop.
- No commitear `.env`, claves de service account, datos ni pesos. Ante la duda, revisar `.gitignore`.

## 5. Laboratorio (`lab-s004`)

- Trabajar en `/scratch/hsalomon/` (el home tiene 2 GB): repo, datos, cachés de uv y wandb.
- Como máximo 2 conexiones SSH a la vez. Nunca `tail -f`: leer logs con `tail -n`.
- La GPU es compartida: chequear `nvidia-smi` antes de lanzar.
- Hay un reset de procesos a las 07:30 en días hábiles: toda corrida larga guarda `last.pt` y sabe retomar.

## 6. GCP

- El agente **no crea, modifica ni borra** recursos de GCP (buckets, IAM, service accounts).
- Leer y sincronizar desde `gs://face-id-public-dataset` está permitido. **Subir** datos requiere OK explícito.
- El bucket es privado: nunca dar acceso a `allUsers`/`allAuthenticatedUsers`
  (CASIA-WebFace tiene licencia solo para investigación).
