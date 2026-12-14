# Configuraciones de entrenamiento

`base.yaml` define todo; cada corrida es un YAML chico que hereda (`base:`) y cambia lo mínimo. W&B guarda la config **resuelta**.
Todas tienen corridas terminadas en W&B `watch-wizards/face-recognition` (3 semillas salvo T2x, 1; Am, 3 por margen).

| Config | plan_id | Qué cambia respecto de A |
|---|---|---|
| `mbf_arcface.yaml` | A | referencia: MobileFaceNet + ArcFace s=64, m=0,5 |
| `mbf_softmax.yaml` | S | `loss.kind: softmax` |
| `mbf_triplet.yaml` | T | Triplet α=0,2, P×K=64×4 |
| `mbf_triplet_40ep.yaml` | T2x | T con 40 épocas (¿Triplet peor = Triplet subentrenado?) |
| `mbf_cosface.yaml` | C | CosFace s=64, m=0,35 |
| `mbf_adaface.yaml` | Ad | AdaFace m=0,4, h=0,333 |
| `mbf_magface.yaml` | Mg | MagFace, margen de 0,45 a 0,8 según ‖f‖ |
| `mbf_arcface_m020.yaml`, `mbf_arcface_m035.yaml` | Am | margen 0,2 / 0,35 |
| `mbf_arcface_m000.yaml` | Am | sin margen (softmax normalizado) |
| `mbf_arcface_ms1mv2.yaml` | M | datos: subset de MS1MV2 del tamaño de CASIA (`scripts/wds_to_folders.py --store`) |
| `cnn4_arcface.yaml`, `r18_arcface.yaml`, `r34_arcface.yaml`, `r50_arcface.yaml` | CAP-CNN4, R18, CAP-R34, CAP-R50 | profundidad: CNN plana de 4 conv / IResNet-18/34/50 |
| `r18_softmax.yaml`, `r18_triplet.yaml` | LxC-S, LxC-T | pérdida × capacidad: S y T con IResNet-18 |
| `convnext_arcface.yaml` | Cx | ConvNeXt-Tiny, AdamW y calentamiento del margen |
| `occ_a.yaml` … `occ_d.yaml` | OCC-A…D | oclusión en train; B/C/D cambian el backbone (`docs/occlusion.md`) |
| `occ_r18.yaml`, `occ_r50.yaml` | OCC-R18, OCC-R50 | `occ_a` con IResNet-18 / 50 |
| `occ_m000.yaml`, `occ_m020.yaml`, `occ_m035.yaml` | MxO | `occ_a` con margen 0 / 0,2 / 0,35 (`docs/margen_oclusion.md`) |
| `occ_mo.yaml` | Mo | `occ_a` con margen según la fracción tapada, m(o) |
| `smoke_synth.yaml` | smoke | datos sintéticos, backbone tiny, 3 épocas (CPU; no va al informe) |

Semillas y cualquier otro cambio puntual van por línea de comandos:
`uv run python scripts/train.py --config configs/mbf_arcface.yaml run.seed=2 train.lr=0.05`.

No se trajo `mbf_arcface_digiface.yaml` del lab: DigiFace-1M nunca se bajó ni se entrenó.
