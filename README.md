# Fashion Vision DL

Deep learning study that classifies H&M garment photos by product type
(`product_type_name`). It supports the PDRL and MLLB course reports. The goal
is to explain the fundamentals and compare simple, controlled experiments run
locally, not to maximise a leaderboard score.

## The problem

- **Scope:** every product type in the H&M families `Garment Upper body`,
  `Garment Lower body` and `Garment Full body` (26 labels in the catalogue,
  including Top). The families delimit the problem; the model predicts the
  concrete type. Underwear, swimwear, nightwear, shoes and accessories are out
  of scope.
- **Same checks for every photo:** linked and decodable image, minimum side of
  64 px, no contradictory labels within a product group, one representative per
  exact copy, and a visual filter that removes unanimous detail/zoom shots.
- **No quotas:** every photo that passes is kept, so classes keep their natural
  sizes. There is no target total.
- **Product-level splits:** related products stay together, and roughly
  70/15/15 per class goes to train/validation/test. Products already used during
  development keep their split (`config/split_exposure.csv`), so they never
  reappear as "new" test data.
- **Protocol** (`config/experimental_protocol_v1.json`): macro-F1 as the main
  metric, plus accuracy and per-class results. Three seeds per configuration.
  Normalisation statistics are computed on train only. Test stays reserved for
  the final evaluation.

**Active dataset:** publication `20261125T152902-c912cdcc`, with 48.376 photos
and 25 classes (train 33.618, validation 7.515, test 7.243). Costumes has no
validation photos and Tailored Waistcoat has no test photos; their zero support
is reported rather than fixed by moving photos.

## Notebooks

| # | Notebook | What it does | Status |
|---|---|---|---|
| 01 | `01_data_understanding` | Defines the garment scope, audits every image (decoding, EXIF, size, colour mode, copies) and explains the quality checks. | Executed |
| 02 | `02_data_preparation` | Prepares all eligible photos as RGB224 copies, builds the product-level splits, applies the CLIP + edge-contact visual filter to all splits and publishes the dataset with manifests and hashes. | Executed |
| 03 | `03_eda_images` | Explores train (class sizes, galleries, image statistics) and sets classical baselines on validation. Introduces F1 and macro-F1. | Executed |
| 04 | `04_dense_mlp` | First neural network: a Dense MLP on RGB64 input, with and without dropout, three seeds each. Explains epochs, batches, checkpoints and how to read the results. | Executed |
| 05 | `05_cnn` | CNN vs Dense (H1) on the same photos and a similar parameter count, then a second phase that adds BatchNorm. Shows what a convolution does. | Executed |
| 06 | `06_rnn_lstm` | Reads each photo as a sequence of columns: simple RNN, LSTM and GRU, LSTM with attention, and reading by rows instead of columns (H6). | Executed |
| 07 | `07_transfer_learning` | Transfer learning with a frozen DINO ResNet50 encoder and a linear classifier on top. Fine-tuning is explained but not run. | Executed |
| 08 | `08_vision_transformer` | Self-attention computed by hand, then a small Vision Transformer: patches, positions, encoder and analysis of its validation predictions. | Executed |
| 09 | `09_ablation_studies` | One-change comparisons: dropout in the Dense network and mild vs strong data augmentation, with product-group bootstrap intervals. | Executed |
| 10 | `10_final_evaluation` | Final comparison of the executed architectures and single evaluation on the reserved test set. | Plan only |
| 11 | `11_clip_zero_shot` | CLIP zero-shot classification and a linear probe on frozen embeddings. | Plan only |
| 12 | `12_generative_models` | Basic autoregressive generation: a small next-character GRU trained on product descriptions. | Plan only |

`notebooks/auxiliares/revision_visual_interactiva.ipynb` is a helper for the
manual review of doubtful photos. Manual decisions are stored in
`config/training_visual_review.csv` and override the automatic filter.

## Running the notebooks

Run All **loads saved results by default**. CLIP and training never start just
because a cache is missing. Each expensive step has its own flag, set to
`False`:

| Notebook | Flags |
|---|---|
| 02 | `CREAR_ANALISIS_CLIP` |
| 04 | `ENTRENAR_SI_FALTA` |
| 05 | `ENTRENAR_CNN`, `ENTRENAR_BATCHNORM` |
| 06 | `ENTRENAR_CELDAS`, `ENTRENAR_ATENCION`, `ENTRENAR_FILAS` |
| 07 | `DESCARGAR_PESOS`, `EXTRAER_FOTOS`, `MEDIR_COSTE`, `ENTRENAR_CLASIFICADOR` |
| 08 | `ENTRENAR_VIT` |
| 09 | `ENTRENAR_AUMENTOS`, `ENTRENAR_SI_FALTA` |

Setup (Python virtual environment in `.venv`):

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-dl.txt
```

Extra requirements: `requirements-visual-filter.txt` (CLIP filter in 02),
`requirements-transfer.txt` (torchvision for 07) and `requirements-parquet.txt`.

Open the notebooks in order with the project kernel, or run one from the
command line. The runner only saves a notebook if it finishes without errors:

```bash
python scripts/execute_data_notebooks.py 04_dense_mlp.ipynb
```

The prepared photos and model weights stay local (not in Git). Saved metrics
and predictions let you read the results without retraining, but galleries and
weight/activation plots need the local photos and checkpoints. See
[docs/reusing-results.md](docs/reusing-results.md).

## Repository layout

| Path | Contents |
|---|---|
| `config/` | Scope, protocol and one configuration per experiment (`dense_baseline_v1.json`, `cnn_baseline_v1.json`, `sequence_v1.json`, `transfer_v1.json`, `vision_transformer_v1.json`, `ablation_v1.json`), plus split exposure and manual review CSVs |
| `src/data/` | Image audit, local preparation, visual filter, dataset loaders and the data contract |
| `src/models/` | Dense, CNN, sequence (RNN/LSTM/GRU) and Vision Transformer models |
| `src/training/` | Training loops, experiment runners and loading of saved results |
| `src/visualization/` | Shared chart style and tables (see below) |
| `scripts/` | Notebook runner, figure rendering and a standalone Dense run |
| `tests/` | Small tests with synthetic data |
| `tools/` | Photo review helper |
| `docs/` | Data audit, verification records, visualisation rubric, course requirements |
| `data/` | RAW and processed images (not in Git); `data/processed/CURRENT.json` points to the active publication |
| `results/data_preparation/` | Shareable copy of the 02 outputs (CLIP scores, manifests, hashes; no photos) |
| `results/metrics/`, `results/models/` | Saved metrics, predictions and experiment manifests |
| `results/figures/` | Every figure in two styles (below) |

## Figures

Charts follow the fashion-demand-ml style (`src/visualization/style.py`,
`docs/visualization-rubric.md`): Arial, the ML palette and split colours. Chart
texts are in English, with Spanish number format (1.000 and 0,5).

Each figure is drawn twice from the same data in a single run
(`src/visualization/themes.py`):

- `results/figures/ml/`: ML style, the one shown in the notebooks.
- `results/figures/etsit/`: ETSIT style (`style_etsit.py`: Latin Modern, ETSIT
  blue and orange) for the reports.

## Course context

See `ENUNCIADO_TRABAJO_DL_MODA.md` and `docs/requisitos-profesor.md` for the
assignment and its required coverage.
