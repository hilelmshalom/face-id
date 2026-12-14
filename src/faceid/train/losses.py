"""[faceid.train.losses] Copia versionada de `arcface_head.py` (skill face-recognition-training, probada con --selftest).
Se edita acá, no en la skill. Selftest: `python -m faceid.train.losses --selftest`.

Cabezas de pérdida para face recognition con UNA interfaz común.

    head = build_head("arcface", emb_dim=512, n_classes=10572)   # o "cosface" | "softmax" | "triplet"
    loss = head.loss(emb, labels)          # emb: (B, d) salida del backbone (sin normalizar)

- softmax / cosface / arcface: `head(emb, labels)` devuelve logits (B, C) para
  CrossEntropy; `head.loss` aplica la CE. La cabeza (matriz W) se descarta al
  terminar: para verificar solo se usa el embedding normalizado.
- triplet: no tiene parámetros; `head.loss` hace batch semi-hard mining sobre un
  batch armado con `PKSampler` (P identidades x K imágenes).

El cálculo del margen se hace en float32 aunque el backbone corra con AMP: en fp16
`acos`/`sqrt(1-cos^2)` y s=64 se desbordan o dan NaN.

Selftest:  python -m faceid.train.losses --selftest
"""
from __future__ import annotations

import argparse
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Sampler


class MarginHead(nn.Module):
    """Softmax / CosFace / ArcFace sobre W (C x d).

    kind="softmax": logits = x W^T + b  (sin normalizar; baseline clásico).
    kind="cosface": logits = s * cos(θ_j), y para la clase verdadera s * (cos θ_y - m).
    kind="arcface": logits = s * cos(θ_j), y para la clase verdadera s * cos(θ_y + m).
    """

    def __init__(self, emb_dim: int, n_classes: int, kind: str = "arcface",
                 s: float | None = None, m: float | None = None, easy_margin: bool = False):
        super().__init__()
        kind = kind.lower()
        if kind not in ("softmax", "cosface", "arcface"):
            raise ValueError(kind)
        self.kind = kind
        defaults = {"softmax": (None, None), "cosface": (64.0, 0.35), "arcface": (64.0, 0.5)}
        ds, dm = defaults[kind]
        self.s = ds if s is None else float(s)
        self.m = dm if m is None else float(m)
        self.easy_margin = easy_margin
        self.weight = nn.Parameter(torch.empty(n_classes, emb_dim))
        nn.init.normal_(self.weight, std=0.01)
        self.bias = nn.Parameter(torch.zeros(n_classes)) if kind == "softmax" else None
        if kind == "arcface":
            self.set_margin(self.m)

    def set_margin(self, m: float) -> None:
        """Cambia m durante el entrenamiento (calentamiento del margen, train.margin_warmup_epochs)."""
        self.m = float(m)
        if self.kind == "arcface":
            self.cos_m, self.sin_m = math.cos(self.m), math.sin(self.m)
            self.th = math.cos(math.pi - self.m)          # si θ + m > π, cos deja de ser monótono
            self.mm = math.sin(math.pi - self.m) * self.m

    def cosine(self, emb: torch.Tensor) -> torch.Tensor:
        return F.linear(F.normalize(emb.float()), F.normalize(self.weight.float())).clamp(-1, 1)

    def forward(self, emb: torch.Tensor, labels: torch.Tensor | None = None) -> torch.Tensor:
        if self.kind == "softmax":
            return F.linear(emb.float(), self.weight.float(), self.bias.float())
        cos = self.cosine(emb)
        if labels is None:  # inferencia / logging: sin margen
            return self.s * cos
        onehot = F.one_hot(labels, cos.size(1)).bool()
        if self.kind == "cosface":
            target = cos - self.m
        else:
            sin = torch.sqrt((1.0 - cos * cos).clamp_min(1e-7))
            phi = cos * self.cos_m - sin * self.sin_m      # cos(θ + m)
            if self.easy_margin:
                phi = torch.where(cos > 0, phi, cos)
            else:
                phi = torch.where(cos > self.th, phi, cos - self.mm)
            target = phi
        return self.s * torch.where(onehot, target, cos)

    def loss(self, emb: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(self(emb, labels), labels)


def cos_margin(cos_y: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    """cos(θ + m) con un margen por muestra; si θ + m > π usa el mismo reemplazo monótono que ArcFace."""
    sin_y = torch.sqrt((1.0 - cos_y * cos_y).clamp_min(1e-7))
    phi = cos_y * torch.cos(m) - sin_y * torch.sin(m)
    return torch.where(cos_y > torch.cos(math.pi - m), phi, cos_y - torch.sin(math.pi - m) * m)


class OccArcFaceHead(MarginHead):
    """ArcFace con margen según la oclusión (docs/margen_oclusion.md): m(o) = m · max(0, 1 - o/o_max).

    o es la fracción de la cara tapada, conocida porque la oclusión es sintética. Sin tapar, es ArcFace(m); desde
    o_max no hay margen: no se exige separar por un ángulo extra una cara a la que le falta información.
    """

    def __init__(self, emb_dim: int, n_classes: int, s: float = 64.0, m: float = 0.5, o_max: float = 0.4):
        super().__init__(emb_dim, n_classes, "arcface", s=s, m=m)
        self.o_max = float(o_max)
        self.last_stats: dict = {}

    def forward(self, emb: torch.Tensor, labels: torch.Tensor | None = None,
                occ: torch.Tensor | None = None) -> torch.Tensor:
        cos = self.cosine(emb)
        if labels is None:
            return self.s * cos
        if occ is None:
            raise ValueError("arcface_occ requiere la fracción tapada de cada foto (data.occlusion=true)")
        m = self.m * (1 - occ.float() / self.o_max).clamp_min(0)
        self.last_stats = {"occ/margin_mean": float(m.mean())}
        target = cos_margin(cos.gather(1, labels[:, None]).squeeze(1), m)
        return self.s * cos.scatter(1, labels[:, None], target[:, None])

    def loss(self, emb: torch.Tensor, labels: torch.Tensor, occ: torch.Tensor | None = None) -> torch.Tensor:
        return F.cross_entropy(self(emb, labels, occ), labels)


class AdaFaceHead(MarginHead):
    """AdaFace (Kim et al., CVPR 2022): el margen depende de la calidad, estimada con la norma ‖f‖.

    ‖f‖ se estandariza con la media y el desvío del lote (EMA) -> ms = clip(h·(‖f‖-μ)/σ, -1, 1).
    Clase verdadera: s·[cos(θ - m·ms) - (m + m·ms)]. Con ms=0 es CosFace(m); con ms=+1 (foto nítida, ‖f‖ alta)
    es cos(θ-m) - 2m: margen aditivo grande y el angular "tira" hacia ejemplos difíciles; con ms=-1 (foto mala)
    es cos(θ+m): margen chico, no se fuerza a separar lo que no se puede reconocer.
    Defaults del código oficial (mk-minchul/AdaFace): m=0.4, h=0.333, s=64, t_alpha=0.01.
    """

    eps = 1e-3

    def __init__(self, emb_dim: int, n_classes: int, s: float = 64.0, m: float = 0.4,
                 h: float = 0.333, t_alpha: float = 0.01):
        super().__init__(emb_dim, n_classes, "cosface", s=s, m=m)
        self.kind, self.h, self.t_alpha = "adaface", float(h), float(t_alpha)
        self.register_buffer("batch_mean", torch.tensor(20.0))
        self.register_buffer("batch_std", torch.tensor(100.0))
        self.last_stats: dict = {}

    def margin_scaler(self, emb: torch.Tensor, update: bool) -> torch.Tensor:
        norms = emb.detach().float().norm(dim=1).clamp(0.001, 100)
        if update:
            with torch.no_grad():
                self.batch_mean.mul_(1 - self.t_alpha).add_(self.t_alpha * norms.mean())
                self.batch_std.mul_(1 - self.t_alpha).add_(self.t_alpha * norms.std())
        return ((norms - self.batch_mean) / (self.batch_std + self.eps) * self.h).clamp(-1, 1)

    def forward(self, emb: torch.Tensor, labels: torch.Tensor | None = None) -> torch.Tensor:
        cos = self.cosine(emb)
        if labels is None:
            return self.s * cos
        ms = self.margin_scaler(emb, update=self.training)
        cos_y = cos.gather(1, labels[:, None]).squeeze(1).clamp(-1 + self.eps, 1 - self.eps)
        theta = (torch.acos(cos_y) - self.m * ms).clamp(self.eps, math.pi - self.eps)
        target = torch.cos(theta) - (self.m + self.m * ms)
        self.last_stats = {"ada/batch_mean": float(self.batch_mean), "ada/batch_std": float(self.batch_std),
                           "ada/ms_mean": float(ms.mean())}
        return self.s * cos.scatter(1, labels[:, None], target[:, None])


class TripletHead(nn.Module):
    """Triplet loss con batch semi-hard mining (estilo FaceNet / tf-addons).

    Para cada par (a, p) de la misma identidad elige el negativo n con la menor
    d(a,n) que cumpla d(a,n) > d(a,p) (semi-hard). Si no hay, usa el negativo más
    lejano. Distancia euclídea al cuadrado sobre embeddings L2-normalizados.
    margin=0.2 es el valor de FaceNet [C, verificar]; ArcFace Tabla 2 reporta Triplet(0.35).
    Memoria O(B^3): con B=256 son ~17 M elementos (bien en GPU).
    """

    def __init__(self, margin: float = 0.2, squared: bool = True):
        super().__init__()
        self.margin, self.squared = float(margin), squared
        self.last_stats: dict = {}

    def forward(self, emb, labels=None):
        return F.normalize(emb.float())

    def loss(self, emb: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        x = F.normalize(emb.float())
        d = (2 - 2 * x @ x.t()).clamp_min(0)
        if not self.squared:
            d = torch.sqrt(d + 1e-12)
        same = labels[:, None] == labels[None, :]
        eye = torch.eye(len(labels), dtype=torch.bool, device=x.device)
        pos_mask = same & ~eye
        neg_mask = ~same
        if pos_mask.sum() == 0 or neg_mask.sum() == 0:
            raise ValueError("el batch necesita >=2 imágenes por identidad y >=2 identidades (usar PKSampler)")
        d_ap = d[:, :, None]                       # (B, B, 1)  a, p
        d_an = d[:, None, :]                       # (B, 1, B)  a, n
        nm = neg_mask[:, None, :]
        semi = nm & (d_an > d_ap)                  # (B, B, B)
        big = torch.finfo(d.dtype).max
        semi_min = torch.where(semi, d_an.expand_as(semi), torch.full_like(semi, big, dtype=d.dtype)).amin(2)
        neg_max = torch.where(neg_mask, d, torch.full_like(d, -big)).amax(1)  # (B,) negativo más lejano
        has_semi = semi.any(2)
        d_neg = torch.where(has_semi, semi_min, neg_max[:, None].expand_as(semi_min))
        l = (d - d_neg + self.margin).clamp_min(0)
        l = l[pos_mask]
        self.last_stats = {"frac_active": float((l > 0).float().mean()),
                           "frac_semihard": float(has_semi[pos_mask].float().mean())}
        return l.mean()


class MagFaceHead(MarginHead):
    """MagFace (Meng et al., CVPR 2021): la norma ‖f‖ = a ES la calidad, y el margen angular crece con ella.

    a se recorta a [l_a, u_a]; margen m(a) lineal de l_m (a = l_a) a u_m (a = u_a); clase verdadera s·cos(θ + m(a)).
    Solo con eso la red bajaría ‖f‖ para achicar el margen: el regularizador g(a) = a/u_a² + 1/a (mínimo en a = u_a)
    empuja a las caras fáciles a normas altas. Pérdida = CE + λ_g·mean(g(a)).
    Defaults del código oficial (IrvingMeng/MagFace): s=64, l_a=10, u_a=110, l_m=0.45, u_m=0.8, λ_g=35.
    """

    def __init__(self, emb_dim: int, n_classes: int, s: float = 64.0, l_a: float = 10.0, u_a: float = 110.0,
                 l_m: float = 0.45, u_m: float = 0.8, lambda_g: float = 35.0):
        super().__init__(emb_dim, n_classes, "cosface", s=s, m=0.0)
        self.kind = "magface"
        self.l_a, self.u_a, self.l_m, self.u_m, self.lambda_g = map(float, (l_a, u_a, l_m, u_m, lambda_g))
        self.last_stats: dict = {}

    def norm_margin(self, emb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        a = emb.float().norm(dim=1).clamp(self.l_a, self.u_a)
        return a, (self.u_m - self.l_m) / (self.u_a - self.l_a) * (a - self.l_a) + self.l_m

    def forward(self, emb: torch.Tensor, labels: torch.Tensor | None = None) -> torch.Tensor:
        cos = self.cosine(emb)
        if labels is None:
            return self.s * cos
        _, m = self.norm_margin(emb)
        phi = cos_margin(cos.gather(1, labels[:, None]).squeeze(1), m)  # cos(θ + m(a))
        return self.s * cos.scatter(1, labels[:, None], phi[:, None])

    def loss(self, emb: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        a, m = self.norm_margin(emb)
        g = (a / self.u_a ** 2 + 1 / a).mean()
        self.last_stats = {"mag/norm_mean": float(a.mean()), "mag/margin_mean": float(m.mean()), "mag/g": float(g)}
        return F.cross_entropy(self(emb, labels), labels) + self.lambda_g * g


def build_head(kind: str, emb_dim: int = 512, n_classes: int | None = None, **kw) -> nn.Module:
    if kind.lower() == "triplet":
        return TripletHead(**kw)
    if n_classes is None:
        raise ValueError("n_classes es obligatorio para softmax/cosface/arcface/arcface_occ/adaface/magface")
    if kind.lower() == "arcface_occ":
        return OccArcFaceHead(emb_dim, n_classes, **kw)
    if kind.lower() == "adaface":
        return AdaFaceHead(emb_dim, n_classes, **kw)
    if kind.lower() == "magface":
        return MagFaceHead(emb_dim, n_classes, **kw)
    return MarginHead(emb_dim, n_classes, kind, **kw)


class PKSampler(Sampler):
    """Batches de P identidades x K imágenes (para Triplet). Muestrea con reemplazo
    dentro de la identidad si tiene menos de K imágenes. Usar como batch_sampler."""

    def __init__(self, labels, P: int = 64, K: int = 4, n_batches: int | None = None, seed: int = 0):
        self.labels = torch.as_tensor(labels)
        self.P, self.K, self.seed = P, K, seed
        self.by_cls = {}
        for i, c in enumerate(self.labels.tolist()):
            self.by_cls.setdefault(c, []).append(i)
        self.classes = list(self.by_cls)
        if len(self.classes) < P:
            raise ValueError(f"hay {len(self.classes)} identidades < P={P}")
        self.n_batches = n_batches or len(self.labels) // (P * K)
        self.epoch = 0

    def set_epoch(self, e: int):
        self.epoch = e

    def __len__(self):
        return self.n_batches

    def __iter__(self):
        g = torch.Generator().manual_seed(self.seed + self.epoch)
        for _ in range(self.n_batches):
            cls = torch.randperm(len(self.classes), generator=g)[: self.P].tolist()
            batch = []
            for ci in cls:
                idx = self.by_cls[self.classes[ci]]
                if len(idx) >= self.K:
                    pick = torch.randperm(len(idx), generator=g)[: self.K]
                else:
                    pick = torch.randint(len(idx), (self.K,), generator=g)
                batch += [idx[j] for j in pick.tolist()]
            yield batch


# ----------------------------------------------------------------------------- selftest
def selftest():
    torch.manual_seed(0)
    B, d, C = 32, 16, 10
    emb = torch.randn(B, d)
    y = torch.randint(0, C, (B,))
    ar = torch.arange(B)
    for kind in ("softmax", "cosface", "arcface"):
        h = build_head(kind, d, C)
        logits = h(emb, y)
        assert logits.shape == (B, C) and torch.isfinite(logits).all(), kind
        if kind != "softmax":
            cos = h.cosine(emb)
            tgt = logits[ar, y] / h.s
            if kind == "cosface":
                ref = cos[ar, y] - h.m
                mask = torch.ones(B, dtype=torch.bool)
            else:
                ref = torch.cos(torch.acos(cos[ar, y]) + h.m)
                mask = torch.acos(cos[ar, y]) + h.m < math.pi
            assert torch.allclose(tgt[mask], ref[mask], atol=1e-4), kind
            off = ~F.one_hot(y, C).bool()
            assert torch.allclose(logits[off] / h.s, cos[off], atol=1e-5)  # sin margen fuera del target
            assert (tgt <= cos[ar, y] + 1e-6).all()  # el margen siempre baja el logit verdadero
    # AdaFace: con ms=0 es CosFace(m); con ms=+1, cos(θ-m) - 2m (θ+m nunca sale de [ε, π-ε] acá)
    ada = build_head("adaface", d, C).eval()
    ada.batch_std.fill_(10.0)  # ‖f‖ se clipea a 100: con σ=100 no se llega a ms=1
    for norm, ms in ((20.0, 0.0), (60.0, 1.0)):
        e = F.normalize(emb) * norm
        cos_y = ada.cosine(e)[ar, y].clamp(-1 + ada.eps, 1 - ada.eps)
        ref = torch.cos(torch.acos(cos_y) - ada.m * ms) - ada.m * (1 + ms)
        assert torch.allclose(ada(e, y)[ar, y] / ada.s, ref, atol=1e-4), ms
    ada.train(); ada(F.normalize(emb) * 30, y)
    assert abs(ada.batch_mean.item() - (0.99 * 20 + 0.01 * 30)) < 1e-4  # EMA solo en train
    # MagFace: con ‖f‖ = l_a el margen es l_m y con ‖f‖ ≥ u_a es u_m; g(a) baja hacia u_a
    mag = build_head("magface", d, C)
    for norm, m in ((mag.l_a, mag.l_m), (mag.u_a, mag.u_m), (500.0, mag.u_m)):
        e = F.normalize(emb) * norm
        th = torch.acos(mag.cosine(e)[ar, y])
        ok = th + m < math.pi  # fuera de eso rige el reemplazo monótono de ArcFace
        assert torch.allclose((mag(e, y)[ar, y] / mag.s)[ok], torch.cos(th + m)[ok], atol=1e-4), norm
    gs = [mag.loss(F.normalize(emb) * n, y).item() - F.cross_entropy(mag(F.normalize(emb) * n, y), y).item()
          for n in (50.0, 110.0)]
    assert gs[1] < gs[0]
    # set_margin deja la cabeza igual que una construida con ese m
    h1, h2 = build_head("arcface", d, C, m=0.5), build_head("arcface", d, C, m=0.2)
    h2.weight.data.copy_(h1.weight.data); h1.set_margin(0.2)
    assert torch.allclose(h1(emb, y), h2(emb, y))
    # ArcFace según oclusión: o=0 es ArcFace(m), o=o_max/2 es ArcFace(m/2) y o>=o_max no tiene margen
    occ = build_head("arcface_occ", d, C)
    for o, m in ((0.0, 0.5), (0.2, 0.25), (0.4, 0.0), (0.45, 0.0)):
        ref = build_head("arcface", d, C, m=m)
        ref.weight.data.copy_(occ.weight.data)
        assert torch.allclose(occ(emb, y, torch.full((B,), o)), ref(emb, y), atol=1e-3), o
    try:
        occ.loss(emb, y)
    except ValueError:
        pass
    else:
        raise AssertionError("arcface_occ sin fracción tapada tiene que fallar")
    # pérdida inicial (W y emb aleatorios): cos θ_j ~ N(0, 1/d), θ_y ≈ π/2
    #   logit target ≈ s·cos(π/2 + m) = -s·sin(m)
    #   logsumexp(resto) ≈ log C + (s²/d)/2      (E[e^X] = e^{σ²/2})
    #   => CE₀ ≈ s·sin(m) + log C + s²/(2d)  ≈ 30.7 + 9.27 + 4.0 ≈ 43.9 con C=10572, d=512
    h = build_head("arcface", 512, 10572)
    e0 = torch.randn(256, 512)
    l0 = h.loss(e0, torch.randint(0, 10572, (256,))).item()
    approx = 64 * math.sin(0.5) + math.log(10572) + 64 ** 2 / (2 * 512)
    assert abs(l0 - approx) < 1.5, (l0, approx)
    # AMP: bf16 en CPU no rompe (el margen corre en fp32)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        lb = build_head("arcface", d, C).loss(emb.bfloat16(), y)
    assert torch.isfinite(lb)
    # entrenamiento mini: clusters gaussianos, la loss tiene que bajar
    centers = F.normalize(torch.randn(C, d)) * 3
    X = centers[torch.arange(C).repeat_interleave(40)] + 0.5 * torch.randn(C * 40, d)
    Y = torch.arange(C).repeat_interleave(40)
    for kind in ("softmax", "cosface", "arcface", "adaface", "magface", "triplet"):
        torch.manual_seed(1)
        net = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Linear(64, 32))
        head = build_head(kind, 32, C, **({"s": 16.0} if kind in ("cosface", "arcface", "adaface") else
                                             {"s": 16.0, "l_a": 1.0, "u_a": 20.0} if kind == "magface" else {}))
        opt = torch.optim.SGD(list(net.parameters()) + list(head.parameters()), lr=0.1, momentum=0.9)
        sampler = PKSampler(Y, P=8, K=4, n_batches=10)
        losses = []
        for ep in range(15):
            sampler.set_epoch(ep)
            for idx in sampler:
                loss = head.loss(net(X[idx]), Y[idx])
                opt.zero_grad(); loss.backward(); opt.step()
                losses.append(loss.item())
        first, last = sum(losses[:10]) / 10, sum(losses[-10:]) / 10
        assert last < first * 0.7, (kind, first, last)
    # triplet: clusters perfectamente separados -> loss 0
    th = TripletHead(margin=0.2)
    e = torch.cat([torch.eye(4)[i].repeat(4, 1) for i in range(4)])
    assert th.loss(e, torch.arange(4).repeat_interleave(4)).item() == 0.0
    # PKSampler: P*K índices, K por identidad
    s = PKSampler(Y, P=5, K=4, n_batches=3)
    for b in s:
        assert len(b) == 20 and all(v == 4 for v in torch.bincount(Y[b]).tolist() if v)
    print("arcface_head selftest OK (softmax/cosface/arcface/adaface/magface/triplet, PKSampler, AMP bf16)")
    print(f"loss inicial ArcFace C=10572: medida {l0:.2f} vs derivada {approx:.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.parse_args()
    selftest()
