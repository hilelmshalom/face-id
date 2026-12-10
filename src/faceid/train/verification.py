"""[faceid.train.verification] Copia versionada de `eval_verification.py` (skill face-recognition-training, probada con --selftest).
Se edita acá, no en la skill. Selftest: `python -m faceid.train.verification --selftest`.

Métricas de verificación facial: ROC, AUC, EER, FAR/FRR(τ), TAR@FAR, LFW 10-fold,
agregación de templates (promedio / Norm Pooling / max) y bootstrap por identidad.

Solo depende de numpy. Convención: score alto = "misma persona" (coseno).

    from eval_verification import verification_report, bootstrap_by_identity
    rep = verification_report(scores, labels)             # dict con auc, eer, ...
    ci  = bootstrap_by_identity(scores, labels, id_a, id_b, metric="eer")

Selftest con datos sintéticos:   python -m faceid.train.verification --selftest
Sobre un .npz (scores, labels[, id_a, id_b]):
    python eval_verification.py --npz scores.npz [--tau 0.31] [--boot 1000]
"""
from __future__ import annotations

import argparse
import json
from math import erf, sqrt

import numpy as np


# ----------------------------------------------------------------------------- ROC
def roc_points(scores, labels, weights=None):
    """Curva ROC con pesos opcionales (para el bootstrap por identidad).

    Devuelve (far, tar, thr): para cada umbral thr[i] (descendente) se acepta
    s >= thr[i]. far[0] = tar[0] = 0 (umbral +inf).
    """
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels).astype(bool)
    w = np.ones_like(s) if weights is None else np.asarray(weights, dtype=np.float64)
    order = np.argsort(-s, kind="mergesort")
    s, y, w = s[order], y[order], w[order]
    wg, wi = (w * y).sum(), (w * ~y).sum()
    if wg <= 0 or wi <= 0:
        raise ValueError("se necesitan pares genuinos e impostores")
    tp = np.cumsum(w * y)
    fp = np.cumsum(w * ~y)
    last = np.r_[np.diff(s) != 0, True]  # agrupar empates: último índice de cada score
    tar = np.r_[0.0, tp[last] / wg]
    far = np.r_[0.0, fp[last] / wi]
    thr = np.r_[np.inf, s[last]]
    return far, tar, thr


def auc(far, tar):
    return float(np.trapezoid(tar, far)) if hasattr(np, "trapezoid") else float(np.trapz(tar, far))


def eer(far, tar, thr):
    """EER interpolado donde FAR = FRR (= 1 - TAR). Devuelve (eer, tau_eer)."""
    frr = 1.0 - tar
    diff = frr - far  # decrece de 1 a -1 al bajar el umbral
    i = int(np.argmax(diff <= 0))
    if i == 0:
        return 0.0, float(thr[0])
    d0, d1 = diff[i - 1], diff[i]
    a = d0 / (d0 - d1) if d0 != d1 else 0.0
    e = far[i - 1] + a * (far[i] - far[i - 1])
    t1 = thr[i - 1] if np.isfinite(thr[i - 1]) else thr[i]
    tau = t1 + a * (thr[i] - t1)
    return float(e), float(tau)


def threshold_at_far(scores, labels, target_far=1e-3, weights=None):
    """Umbral más bajo (más permisivo) con FAR <= target_far. Para fijar τ_LFW."""
    far, tar, thr = roc_points(scores, labels, weights)
    ok = np.nonzero(far <= target_far + 1e-12)[0]
    return float(thr[ok[-1]])


def tar_at_far(scores, labels, target_far=1e-3, weights=None):
    far, tar, thr = roc_points(scores, labels, weights)
    ok = np.nonzero(far <= target_far + 1e-12)[0]
    return float(tar[ok[-1]])


def far_frr_at(scores, labels, tau, weights=None):
    """FAR(τ) = P(s >= τ | impostor), FRR(τ) = P(s < τ | genuino)."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels).astype(bool)
    w = np.ones_like(s) if weights is None else np.asarray(weights, dtype=np.float64)
    acc = s >= tau
    far = (w * (acc & ~y)).sum() / (w * ~y).sum()
    frr = (w * (~acc & y)).sum() / (w * y).sum()
    return float(far), float(frr)


def verification_report(scores, labels, weights=None, tau=None, fars=(1e-3, 1e-2)):
    far, tar, thr = roc_points(scores, labels, weights)
    e, t_eer = eer(far, tar, thr)
    rep = {"auc": auc(far, tar), "eer": e, "tau_eer": t_eer}
    y = np.asarray(labels).astype(bool)
    n_imp = int((~y).sum())
    for f in fars:
        key = f"tar@far={f:g}"
        rep[key] = tar_at_far(scores, labels, f, weights)
        if n_imp * f < 10:  # menos de 10 falsas aceptaciones posibles: poco confiable
            rep[key + "_warning"] = f"solo {n_imp} impostores: FAR={f:g} = {n_imp * f:.1f} falsas aceptaciones"
    if tau is not None:
        rep["far@tau"], rep["frr@tau"] = far_frr_at(scores, labels, tau, weights)
        rep["tau"] = float(tau)
    rep["n_genuine"], rep["n_impostor"] = int(y.sum()), n_imp
    return rep


# ----------------------------------------------------------------------------- LFW
def parse_lfw_pairs(path):
    """pairs.txt de LFW (View 2): devuelve lista de (img1, img2, is_same, fold).

    Primera línea "10\t300": 10 folds x (300 genuinos + 300 impostores) = 6000 pares.
    Rutas relativas: <nombre>/<nombre>_<NNNN>.jpg
    """
    with open(path) as fh:
        head = fh.readline().split()
        n_folds, n_per = int(head[0]), int(head[1])
        rows = [ln.split() for ln in fh if ln.strip()]
    assert len(rows) == n_folds * 2 * n_per, (len(rows), n_folds, n_per)
    out = []
    for k, r in enumerate(rows):
        fold = k // (2 * n_per)
        if len(r) == 3:
            a = f"{r[0]}/{r[0]}_{int(r[1]):04d}.jpg"
            b = f"{r[0]}/{r[0]}_{int(r[2]):04d}.jpg"
            out.append((a, b, True, fold))
        else:
            a = f"{r[0]}/{r[0]}_{int(r[1]):04d}.jpg"
            b = f"{r[2]}/{r[2]}_{int(r[3]):04d}.jpg"
            out.append((a, b, False, fold))
    return out


def lfw_10fold_accuracy(scores, labels, folds):
    """Accuracy estándar de LFW: umbral elegido en 9 folds, medido en el restante."""
    s = np.asarray(scores, np.float64)
    y = np.asarray(labels).astype(bool)
    folds = np.asarray(folds)
    accs, taus = [], []
    for f in np.unique(folds):
        tr, te = folds != f, folds == f
        cand = np.unique(s[tr])
        acc_tr = np.array([((s[tr] >= t) == y[tr]).mean() for t in cand])
        t = float(cand[np.argmax(acc_tr)])
        accs.append(((s[te] >= t) == y[te]).mean())
        taus.append(t)
    return float(np.mean(accs)), float(np.std(accs)), taus


# ----------------------------------------------------------------------------- templates
def l2n(x, axis=-1, eps=1e-12):
    x = np.asarray(x, np.float64)
    return x / np.maximum(np.linalg.norm(x, axis=axis, keepdims=True), eps)


def aggregate_template(feats_raw, method="mean", lam=1.0):
    """Template (d,) a partir de N embeddings SIN normalizar (N, d).

    mean      : promedio de embeddings L2-normalizados, re-normalizado (baseline ArcFace).
    norm_pool : pesos c_i = softmax(λ·‖f_i‖ / max_j ‖f_j‖) (Norm Pooling, Nanduri 2024).
                λ=1.0 es un placeholder: tomar el valor del paper o barrerlo en val.
                Requiere los embeddings ANTES de la normalización L2.
    max       : no es un template; usar `score_probe` con method="max".
    """
    F = np.asarray(feats_raw, np.float64).reshape(-1, np.shape(feats_raw)[-1])
    Fn = l2n(F)
    if method == "mean":
        return l2n(Fn.mean(0))
    if method == "norm_pool":
        n = np.linalg.norm(F, axis=1)
        z = lam * n / n.max()
        c = np.exp(z - z.max())
        c /= c.sum()
        return l2n((c[:, None] * Fn).sum(0))
    raise ValueError(method)


def score_probe(probe_raw, enroll_raw, method="mean", lam=1.0):
    """Score coseno sonda vs. alta de N fotos con la agregación elegida."""
    p = l2n(probe_raw)
    if method == "max":
        return float((l2n(enroll_raw) @ p).max())
    return float(aggregate_template(enroll_raw, method, lam) @ p)


def webcam_pairs(enroll, probes, n_enroll=1, method="mean", n_rep=20, seed=0, lam=1.0):
    """Protocolo webcam: todas las sondas contra todos los templates (genuinos + impostores).

    enroll: {id: (n_i, d) embeddings crudos de la sesión 1 (alta)}
    probes: {id: (m_i, d) embeddings crudos de la sesión 2 (webcam)}
    Para cada repetición se sortea un subconjunto de N fotos de alta por identidad.
    Devuelve dict de arrays: scores, labels, id_probe, id_template, rep.
    """
    rng = np.random.default_rng(seed)
    ids = sorted(set(enroll) & set(probes))
    out = {k: [] for k in ("scores", "labels", "id_probe", "id_template", "rep")}
    for r in range(n_rep):
        sub = {}
        for i in ids:
            E = np.asarray(enroll[i])
            if len(E) < n_enroll:
                raise ValueError(f"{i}: tiene {len(E)} fotos de alta < N={n_enroll}")
            sub[i] = E[rng.choice(len(E), n_enroll, replace=False)]
        for ip in ids:
            for pr in np.asarray(probes[ip]):
                for it in ids:
                    out["scores"].append(score_probe(pr, sub[it], method, lam))
                    out["labels"].append(ip == it)
                    out["id_probe"].append(ip)
                    out["id_template"].append(it)
                    out["rep"].append(r)
    return {k: np.asarray(v) for k, v in out.items()}


# ----------------------------------------------------------------------------- bootstrap
def identity_weights(id_a, id_b, mult):
    """Peso de cada par cuando las identidades se re-muestrean con multiplicidad `mult`.

    Par genuino (a == b): m_a. Par impostor (a != b): m_a * m_b.
    Pares que tocan una identidad no sorteada pesan 0.
    """
    ma = np.array([mult.get(a, 0) for a in id_a], np.float64)
    mb = np.array([mult.get(b, 0) for b in id_b], np.float64)
    same = np.asarray(id_a) == np.asarray(id_b)
    return np.where(same, ma, ma * mb)


def bootstrap_by_identity(scores, labels, id_a, id_b, metric="eer", n_boot=1000, seed=0,
                          tau=None, target_far=1e-3, alpha=0.05):
    """IC (1-alpha) por bootstrap de identidades (los pares no son independientes).

    metric: "eer" | "auc" | "tar@far" | "far@tau" | "frr@tau" | callable(scores, labels, w)
    """
    s = np.asarray(scores, np.float64)
    y = np.asarray(labels).astype(bool)
    id_a, id_b = np.asarray(id_a), np.asarray(id_b)
    ids = np.unique(np.r_[id_a, id_b])
    rng = np.random.default_rng(seed)

    def m(w):
        if callable(metric):
            return metric(s, y, w)
        if metric in ("eer", "auc"):
            far, tar, thr = roc_points(s, y, w)
            return eer(far, tar, thr)[0] if metric == "eer" else auc(far, tar)
        if metric == "tar@far":
            return tar_at_far(s, y, target_far, w)
        if metric in ("far@tau", "frr@tau"):
            fa, fr = far_frr_at(s, y, tau, w)
            return fa if metric == "far@tau" else fr
        raise ValueError(metric)

    point = m(None)
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(ids, len(ids), replace=True)
        u, c = np.unique(pick, return_counts=True)
        w = identity_weights(id_a, id_b, dict(zip(u, c)))
        if (w * y).sum() == 0 or (w * ~y).sum() == 0:
            continue
        vals.append(m(w))
    vals = np.asarray(vals)
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return {"point": float(point), "lo": float(lo), "hi": float(hi), "n_boot": int(len(vals)),
            "n_ids": int(len(ids))}


def seeds_summary(values):
    """Media ± desvío (ddof=1) entre semillas."""
    v = np.asarray(values, np.float64)
    return {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else float("nan"), "n": int(len(v))}


# ----------------------------------------------------------------------------- selftest
def _phi(x):
    return 0.5 * (1 + erf(x / sqrt(2)))


def selftest():
    rng = np.random.default_rng(0)
    # 1) Gaussianas: genuinos N(d,1), impostores N(0,1)  ->  EER = Φ(-d/2), AUC = Φ(d/√2)
    d, n = 2.0, 200_000
    s = np.r_[rng.normal(d, 1, n), rng.normal(0, 1, n)]
    y = np.r_[np.ones(n, bool), np.zeros(n, bool)]
    rep = verification_report(s, y)
    assert abs(rep["eer"] - _phi(-d / 2)) < 3e-3, rep
    assert abs(rep["auc"] - _phi(d / sqrt(2))) < 3e-3, rep
    assert abs(rep["tau_eer"] - d / 2) < 0.02, rep
    # TAR@FAR=1e-2: τ = z_{0.99} = 2.326 -> TAR = Φ(d - 2.326)
    assert abs(rep["tar@far=0.01"] - _phi(d - 2.3263)) < 5e-3, rep
    t = threshold_at_far(s, y, 1e-2)
    fa, fr = far_frr_at(s, y, t)
    assert fa <= 1e-2 + 1e-9 and abs(fr - (1 - rep["tar@far=0.01"])) < 1e-9
    # 2) pesos = 1 equivalen a sin pesos; pesos enteros = duplicar filas
    sub = rng.choice(len(s), 5000, replace=False)
    ss, ys = s[sub], y[sub]
    far0, tar0, _ = roc_points(ss, ys)
    far1, tar1, _ = roc_points(ss, ys, np.ones(5000))
    assert np.allclose(far0, far1) and np.allclose(tar0, tar1)
    w = rng.integers(0, 3, 1000)
    rs = verification_report(np.repeat(ss[:1000], w), np.repeat(ys[:1000], w))
    rw = verification_report(ss[:1000], ys[:1000], weights=w)
    assert abs(rs["eer"] - rw["eer"]) < 1e-9 and abs(rs["auc"] - rw["auc"]) < 1e-9
    # 3) separación perfecta
    r = verification_report([0.9, 0.8, 0.1, 0.2], [1, 1, 0, 0])
    assert r["eer"] == 0.0 and r["auc"] == 1.0
    # 4) LFW 10-fold con datos sintéticos (6000 pares)
    folds = np.repeat(np.arange(10), 600)
    yl = np.tile(np.r_[np.ones(300, bool), np.zeros(300, bool)], 10)
    sl = np.where(yl, rng.normal(3, 1, 6000), rng.normal(0, 1, 6000))
    acc, sd, _ = lfw_10fold_accuracy(sl, yl, folds)
    assert abs(acc - _phi(1.5)) < 0.02, acc
    # 5) protocolo webcam con embeddings sintéticos: N=3 no debe ser peor que N=1
    dim, n_id = 64, 15
    centers = l2n(rng.normal(size=(n_id, dim)))
    enroll = {f"p{i}": centers[i] * 10 + rng.normal(0, 4, (5, dim)) for i in range(n_id)}
    probes = {f"p{i}": centers[i] * 10 + rng.normal(0, 4, (6, dim)) for i in range(n_id)}
    res = {}
    for N in (1, 3, 5):
        for meth in ("mean", "norm_pool", "max"):
            P = webcam_pairs(enroll, probes, N, meth, n_rep=3, seed=1)
            res[(N, meth)] = verification_report(P["scores"], P["labels"])["eer"]
    assert res[(3, "mean")] <= res[(1, "mean")] + 0.01, res
    assert res[(1, "mean")] == res[(1, "max")]  # con N=1 todas las agregaciones coinciden
    # 6) bootstrap por identidad: el IC contiene el punto y tiene ancho > 0
    P = webcam_pairs(enroll, probes, 1, "mean", n_rep=1)
    ci = bootstrap_by_identity(P["scores"], P["labels"], P["id_probe"], P["id_template"], "eer", n_boot=200)
    assert ci["lo"] <= ci["point"] <= ci["hi"] and ci["hi"] > ci["lo"], ci
    tau = threshold_at_far(P["scores"], P["labels"], 0.05)
    ci2 = bootstrap_by_identity(P["scores"], P["labels"], P["id_probe"], P["id_template"], "frr@tau",
                                n_boot=200, tau=tau)
    assert 0 <= ci2["lo"] <= ci2["hi"] <= 1
    print("eval_verification selftest OK")
    print(json.dumps({"gauss_eer": rep["eer"], "teorico": _phi(-d / 2),
                      "webcam_eer_N": {f"{k[0]}-{k[1]}": round(v, 4) for k, v in res.items()},
                      "ci_eer": ci}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--npz", help="archivo con scores, labels[, id_a, id_b]")
    ap.add_argument("--tau", type=float, default=None, help="τ preregistrado (p. ej. τ_LFW)")
    ap.add_argument("--boot", type=int, default=0)
    a = ap.parse_args()
    if a.npz:
        z = np.load(a.npz, allow_pickle=True)
        out = verification_report(z["scores"], z["labels"], tau=a.tau)
        if a.boot and "id_a" in z:
            out["eer_ci95"] = bootstrap_by_identity(z["scores"], z["labels"], z["id_a"], z["id_b"], "eer", a.boot)
            if a.tau is not None:
                out["frr@tau_ci95"] = bootstrap_by_identity(z["scores"], z["labels"], z["id_a"], z["id_b"],
                                                            "frr@tau", a.boot, tau=a.tau)
        print(json.dumps(out, indent=1))
    else:
        selftest()
