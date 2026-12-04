"""Verificación 1:1: de similitudes y etiquetas (mismo/distinto) a ROC, EER, TAR@FAR y accuracy.

No sabe nada del modelo ni del dataset: la usan el 03 (preentrenado), el 04 (mi red) y el 05 (robustez).
Regla de decisión en todo el módulo: "misma persona" si sim >= umbral.
"""

import numpy as np


def roc(sim, same):
    """FAR, TAR y umbral para cada umbral posible, de más estricto (inf: nadie pasa) a más laxo.

    Ordena de mayor a menor similitud: al bajar el umbral hasta la similitud del par i, pasan
    todos los pares 0..i, así que las sumas acumuladas cuentan genuinos e impostores aceptados.
    """
    sim, same = np.asarray(sim, float), np.asarray(same, bool)
    order = np.argsort(-sim, kind="stable")
    s, y = sim[order], same[order]
    last = np.r_[s[1:] != s[:-1], True]  # con empates, el umbral corta después del último par igual
    tar = np.r_[0, np.cumsum(y)[last]] / y.sum()
    far = np.r_[0, np.cumsum(~y)[last]] / (~y).sum()
    return far, tar, np.r_[np.inf, s[last]]


def eer(far, tar):
    """Tasa donde FAR = FRR (= 1 − TAR), interpolando entre los dos puntos de la ROC que la cruzan."""
    d = far - (1 - tar)  # crece de −1 a 1 al bajar el umbral
    return float(np.interp(0, d, far))


def tar_at_far(far, tar, target):
    """Mejor TAR con FAR <= target. Con N impostores, la FAR mínima no nula es 1/N: si target < 1/N
    esto es la TAR con FAR = 0, no una medición a target."""
    return float(tar[far <= target].max())


def threshold_at_far(far, thr, target):
    """Umbral más laxo con FAR <= target: el punto de operación que se fija en validación."""
    return float(thr[far <= target][-1])  # far no decrece al bajar el umbral


def accuracy(sim, same, threshold):
    """Fracción de pares bien decididos con un umbral fijo."""
    return float(((np.asarray(sim) >= threshold) == np.asarray(same, bool)).mean())


def best_threshold(sim, same):
    """Umbral de la ROC que maximiza la accuracy en estos pares (se elige en validación, nunca en test)."""
    far, tar, thr = roc(sim, same)
    same = np.asarray(same, bool)
    acc = tar * same.sum() + (1 - far) * (~same).sum()  # genuinos aceptados + impostores rechazados
    return float(thr[np.argmax(acc)])


def kfold_accuracy(sim, same, fold):
    """Protocolo LFW: por cada fold, umbral elegido en los otros y accuracy medida en ese. Una por fold."""
    sim, same, fold = np.asarray(sim), np.asarray(same, bool), np.asarray(fold)
    return np.array([accuracy(sim[fold == k], same[fold == k],
                              best_threshold(sim[fold != k], same[fold != k]))
                     for k in np.unique(fold)])
