"""Entrenamiento de embeddings faciales (portado de vision-tpf-research-lab `fr`, misma lógica que las corridas de W&B).

Scripts que lo usan: scripts/train.py (entrena y registra en W&B), scripts/eval_lfw.py (test en LFW),
scripts/launch_lab.sh + scripts/cola_lab.sh (lab), scripts/prep_train_data.py (crops de CASIA y LFW).

    config        YAML con herencia (`base:`) y overrides `clave.sub=valor`
    data          crops alineados en memmap uint8, split por identidad, pares de validación, sintético (smoke)
    align         norm_crop a la plantilla ArcFace 112x112
    models        backbones (tiny para smoke; mbf/r18/r34/r50 vía arcface_torch de InsightFace; convnext_t)
    occlusion     oclusión sintética determinista para entrenar (crop + máscara) y evaluar (LFW tapado)
    occlusion_models  variantes de mbf del estudio de oclusión: atención (B), decoder de máscara (C), máscara que atenúa (D)
    losses        cabezas Softmax / CosFace / ArcFace / AdaFace / MagFace / Triplet + PKSampler
    verification  ROC, AUC, EER, TAR@FAR, LFW 10-fold, bootstrap por identidad
    engine        loop de entrenamiento (AMP, checkpoint por época, resume, validación por identidad)
    tracking      todo lo que toca W&B (init_run, log_*, guardas de privacidad)
    results       leer corridas y artifacts de W&B
"""
