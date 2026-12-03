# Fracto-Analysis

Cross-dataset TinyViT-21M SEM fracture transfer experiments (zero-shot, INT4 quantized zero-shot, 2-shot prototypical, 2-shot linear probe).

## Setup

```bash
pip install -r requirements.txt
```

## Layout

```text
fracto-analysis/
  fracto_analysis/        # reusable package (models, data, checkpoints, inference, export)
  models/                 # place .pth checkpoints here (nested folders OK)
  target_dataset/
    brittle/
    ductile/
    mixed/
  notebooks/
    fracto-analysis.ipynb # thin driver notebook
  experiment_outputs/     # written by the notebook
```

Package modules mirror the `sem_fracture` pattern used by `modelling-sem.ipynb`:

| Module | Responsibility |
|---|---|
| `constants.py` | Class map, ImageNet stats, timm name |
| `models.py` | TinyViT create/load, embeddings, INT4 quantize |
| `data.py` | Target dataset, transforms, support/query sampling |
| `checkpoints.py` | Recursive discovery + best-model selection |
| `metrics.py` | Scores + confusion matrices |
| `inference.py` | Routes 1 / 2 / 3A / 3B |
| `tip_adapter.py` | Route 3C training-free reference cache |
| `export.py` | Tables, predictions, research report |

## Run

### A) Zero-shot on a few unknown (unlabeled) images

1. `pip install -r requirements.txt`
2. Keep checkpoints under `models/` (already present is fine).
3. Copy your images into `unknown_images/` (flat folder is fine).
4. Open `notebooks/fracto-analysis.ipynb`.
5. Run sections **2 → 6** (setup + checkpoint selection).
6. Run **Quick unlabeled zero-shot**.
7. Read `experiment_outputs/unlabeled_zeroshot_predictions.csv`.

You do **not** need class folders or 2-shot labels for this path.

### B) Full labeled cross-dataset evaluation

1. Put labeled images in `target_dataset/{brittle,ductile,mixed}/` (or a CSV manifest).
2. For few-shot routes, put **at least 2 images per class**.
3. Open the notebook and **Run All** (sections 7–19).

### Route 3C — Tip-Adapter-style cache

Training-free. Frozen TinyViT embeddings of labelled reference images vote on each query. This does not update model weights and does not use CLIP.

**Labelled evaluation:** uses `target_dataset/` and the same `SUPPORT_IMAGES_PER_CLASS` / `FEW_SHOT_SEEDS` as Routes 3A and 3B. Support images form the cache; query images are held out.

**Unlabelled prediction:**

```text
reference_dataset/brittle|ductile|mixed/
unknown_images/
```

Outputs go to `experiment_outputs/tip_adapter/`. Unlabelled CSV confidence is a normalised cache score, not measured accuracy. If either folder is missing, that mode is skipped.

The notebook adds the project root to `sys.path` so `import fracto_analysis` works when the kernel cwd is `notebooks/`. This repo is standalone (no import from `sem-fracture-deep-learning`).

### C) Source-free unsupervised adaptation (unlabelled target domain)

Separate package: `source_free_uda/` (not coupled to the cross-dataset zero-shot code).

1. Put ~190 unlabelled SEM images in `unknown_images/` (or set `DATASET_DIR`).
2. Point `CHECKPOINT_PATH` at your TinyViT-21M `.pth`.
3. Open `notebooks/tinyvit_source_free_unsupervised_adaptation.ipynb`.
4. Run top-to-bottom (GPU recommended for E1–E3).
5. Outputs land in `uda_outputs/` (baseline/adapted predictions, checkpoints, plots).

Label-free validation only — no target accuracy/F1 without ground-truth labels.

### D) JOM few-shot supervised contrastive learning (independent)

Separate package: `jom_fewshot_supcon/` — does not change Routes 1–3C.

1. Put provisional pseudo-labelled images in `jom_dataset/{brittle,ductile,mixed}/`.
2. In `notebooks/fracto-analysis.ipynb`, find **JOM Few-Shot Supervised Contrastive Learning**.
3. Set `RUN_JOM_SUPCON = True` to train, and/or `RUN_JOM_PREDICT = True` to classify an unknown folder.
4. Set `JOM_UNKNOWN_DIR` (default `unknown_images/`).
5. Outputs go under `experiments/jom_fewshot_supcon/run_<timestamp>/` (`unknown_predictions.csv` for inference).

Inference uses the trained **JOM classifier head** (CE + SupCon during training). It is **not** CLIP-style image-to-gallery matching.

Validation metrics only measure agreement with folder pseudo-labels, not verified scientific accuracy.
