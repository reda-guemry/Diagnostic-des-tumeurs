# Brain-tumour diagnosis pipelines

Two reproducible workflows for brain-tumour MRI analysis:

- **Classification** with an InceptionV3 backbone and a small dense head,
  followed by fine-tuning of the last InceptionV3 layers.
- **Detection and localisation** with YOLOv8n trained on the YOLO-format
  archive.

The project provides a CLI, a FastAPI inference API, a Streamlit interface, an
Airflow DAG and a Docker Compose stack that keeps the web, tracking and
orchestration services separated.

[![CI](https://github.com/reda-guemry/Diagnostic-des-tumeurs-/actions/workflows/ci.yml/badge.svg)](https://github.com/reda-guemry/Diagnostic-des-tumeurs-/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![Docker](https://img.shields.io/badge/docker-compose-blue.svg)](https://docs.docker.com/compose/)

| Layer | Technology | Entry point |
| --- | --- | --- |
| Classification | TensorFlow / Keras / InceptionV3 | `btd-inception` |
| Detection | Ultralytics / YOLOv8n | `btd-yolo` |
| Inference API | FastAPI + Uvicorn | `diagnostic_des_tumeurs.api:app` |
| Web UI | Streamlit | `app/streamlit_app.py` |
| Orchestration | Airflow 3 | `airflow/dags/brain_tumour_pipeline.py` |
| Tracking | MLflow with SQLite | Compose `mlflow` service |
| GPU training | CUDA 12.8 Docker image | `Dockerfile.train` |

## Test-set results

> **These figures are a historical baseline.** They were measured on the old,
> leaky splits (1,054 classification test images, 255 YOLO test images). The
> splits are now deduplicated and smaller (1,009 and 142 test images). Retrain
> and replace these numbers. See [`docs/TEST_RESULTS.md`](docs/TEST_RESULTS.md).

| Model | Old test data | Main result |
| --- | --- | --- |
| InceptionV3 transfer checkpoint | 1,054 images | **92.41 % accuracy**, **92.12 % macro F1** |
| YOLOv8n final checkpoint | 255 images / 272 boxes | **98.09 % mAP50**, **79.74 % mAP50-95** |

The repository contains the transfer-stage classifier
`models/inceptionv3_transfer.keras` but not a completed
`models/inceptionv3_finetuned.keras`. The classification figures describe the
checkpoint currently deployed by the API, not a fine-tuned model. The YOLO
checkpoint is `models/yolo/brain_tumor_yolov8n.pt`.

## Data integrity

The earlier audit found exact duplicates inside and across the old splits
(classification: 297 extra copies; YOLO: 1,336 extra copies, including 110 of
255 test images). The pipeline now fixes this at the source:

- Every image is hashed with SHA-256 before splitting.
- One copy per hash is kept; copies never cross the train/val/test boundary.
- Classification groups whose identical pixels carry conflicting labels are
  dropped as ambiguous.
- YOLO images are deduplicated across `Train` and `Val` before the `valid` /
  `test` split is carved out.
- `validate_datasets()` fails if any SHA-256 appears in two splits.

Current generated splits:

| Pipeline | Train | Val | Test | Duplicates removed |
| --- | ---: | ---: | ---: | ---: |
| Classification | 4,708 | 1,009 | 1,009 | 297 |
| Detection (YOLO) | 3,627 | 142 | 142 | 1,336 |

The YOLO archive still contains 272 mixed-class images (boxes of a class other
than the folder name) and one empty label. Folder names are provenance only;
detection learns from the boxes, so these are reported but kept.

Model selection uses validation metrics: `val_accuracy` for the classifier and
validation `mAP50-95` for YOLO. Test metrics are logged only for the final
report.

## Quick start with Docker Compose

### Prerequisites

- Docker Engine with the Compose plugin.
- Git LFS (`git lfs install`) because model weights are LFS objects.
- The datasets under `data/` and the model artifacts under `models/`. They are
  mounted into the containers, not baked into the image.
- Enough RAM for TensorFlow and PyTorch. Inference does not need a GPU.

If a clone shows small text files instead of `.pt` / `.keras` weights:

```bash
git lfs install
git lfs pull
```

### Start the inference stack

```bash
cp .env.example .env          # optional: change host ports
docker compose up --build
```

| Service | URL | Purpose |
| --- | --- | --- |
| Streamlit UI | <http://localhost:8501> | Upload an MRI and run classification or detection |
| FastAPI docs | <http://localhost:8000/docs> | Interactive API documentation |
| MLflow | <http://localhost:5000> | Tracking server used by training/evaluation |
| Airflow | <http://localhost:8080> | Optional, only with the `orchestration` profile |

The API health check uses `GET /ready`, which returns HTTP 503 when a model file
is missing; the UI waits for it before starting.

```bash
docker compose down
```

`data/`, `models/`, `mlflow-data/` and `.airflow/` are bind mounts and survive a
`down`.

## Train on a cloud GPU and push the weights

This is the recommended path: clone the repository on a GPU VM, train inside
Docker, then push the weights with Git LFS. Full instructions are in
[`docs/CLOUD_TRAINING.md`](docs/CLOUD_TRAINING.md). Short version:

```bash
# On the GPU VM, after cloning the repository
bash scripts/cloud_setup.sh          # Docker + NVIDIA runtime + SSH deploy key

sudo docker compose -f docker-compose.yml -f docker-compose.train.yml \
  run --rm train btd-inception --epochs 30 --fine-tune-epochs 20

sudo docker compose -f docker-compose.yml -f docker-compose.train.yml \
  run --rm train btd-yolo --epochs 30 --imgsz 640 --batch 32

bash scripts/push_models.sh "Add cloud-trained weights"
```

`scripts/cloud_setup.sh` creates an SSH deploy key and prints it. Add it to
GitHub with **write access** at
`https://github.com/reda-guemry/Diagnostic-des-tumeurs-/settings/keys`.
If deploy keys are disabled, the script also documents the fine-grained PAT
alternative. No personal SSH key needs to be copied to the VM.

The training image targets **CUDA 12.8** (`Dockerfile.train`). Change
`CUDA_VERSION` there if your driver only supports an older runtime. Weights are
written to the host `./models` directory and stored on GitHub through Git LFS;
`scripts/push_models.sh` refuses a model over GitHub's 100 MB limit that is not
in LFS.

## Local Python workflow

Requires Python 3.12 and [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync --group dev
```

### Run the API and UI locally

```bash
# Terminal 1 — FastAPI (Swagger at http://127.0.0.1:8000/docs)
uv run uvicorn diagnostic_des_tumeurs.api:app --port 8000

# Terminal 2 — Streamlit (http://localhost:8501)
uv run streamlit run app/streamlit_app.py
```

Set `BTD_API_URL` to point the UI at another API, and `BTD_PROJECT_ROOT` when
the commands are not run from the project root.

### Run the pipelines from the CLI

```bash
uv run diagnostic-des-tumeurs all
uv run diagnostic-des-tumeurs inception
uv run diagnostic-des-tumeurs yolo

# Installed aliases (btd-yolo avoids Ultralytics' own `yolo` command)
uv run btd-inception
uv run btd-yolo
```

A full run rebuilds derived data, trains and evaluates both models, logs to
MLflow and registers the best runs:

```bash
uv run btd-inception --epochs 10 --fine-tune-epochs 5
uv run btd-yolo --epochs 30 --imgsz 512 --batch 16
```

Training is never triggered by the Docker API/UI services.

## API endpoints

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/health` | Liveness probe; always `{"status": "ok"}` |
| `GET` | `/ready` | Readiness probe; 200 when both model files exist, 503 otherwise |
| `POST` | `/classify` | Multipart `file`; predicted class, confidence and every class score |
| `POST` | `/detect` | Multipart `file` plus optional `conf`, `iou`, `imgsz`; boxes (`xyxy`), class names and confidences |

```bash
curl -F "file=@data/Data/glioma/Tr-gl_0714.jpg" \
  http://127.0.0.1:8000/classify
```

The classifier prefers `models/inceptionv3_finetuned.keras` and falls back to
`models/inceptionv3_transfer.keras`. The detector prefers
`models/yolo/brain_tumor_yolov8n.pt` and then the latest run's `best.pt`. Models
are loaded once and cached. Missing models make `/ready` return 503 and the
related inference endpoint return HTTP 503.

## MLflow

MLflow uses a SQLite backend because the model registry is not available with a
plain file store. In Compose, the database and artifacts live in
`./mlflow-data/`; a local `uv` run uses `mlflow.db` and `mlartifacts/`.

- `inception-brain-tumor` — frozen and fine-tuning runs; best run selected by
  validation accuracy.
- `yolo-brain-tumor` — training and test-evaluation runs; best training run
  selected by validation `mAP50-95`.

Both pipelines register the selected model with the alias `best`:

```python
import mlflow

classifier = mlflow.pyfunc.load_model("models:/inception-brain-tumor@best")
detector = mlflow.pyfunc.load_model("models:/brain-tumor-yolov8@best")
```

The YOLO pyfunc model accepts a DataFrame with an `image` column of local image
paths, plus optional `conf`, `iou` and `imgsz` params.

## Airflow

The DAG prepares and validates data, trains both models, evaluates them, logs to
MLflow, registers the best runs and writes an artifact inventory. It calls the
existing package functions; training and preprocessing logic are not duplicated.

```bash
uv sync
uv pip install -r airflow/requirements.txt

export AIRFLOW_HOME="$PWD/.airflow"
export BTD_PROJECT_ROOT="$PWD"
mkdir -p "$AIRFLOW_HOME"
ln -sfn "$PWD/airflow/dags" "$AIRFLOW_HOME/dags"

uv run --no-sync airflow standalone
```

Or use the optional Compose profile:

```bash
docker compose --profile orchestration up --build airflow
```

The DAG is manual (`schedule=None`); open the Airflow UI and trigger
`brain_tumour_pipeline` when ready.

## Data layout

```text
data/
├── Data/
│   └── {glioma,meningioma,notumor,pituitary}/   # classification images
├── archive/
│   └── {Train,Val}/<class>/{images,labels}/     # YOLO images + .txt labels
└── processed/                                   # generated manifests/splits
```

The classification pipeline writes `data/processed/splits.json`,
`data/processed/train_balanced.json`, `data/processed/image_metadata.csv` and
`data/processed/duplicates_report.json`. The detection pipeline validates the
archive into `data/processed/yolo_manifest.json` and builds `data/yolo/` with a
stratified `train` / `valid` / `test` split.

## Repository structure

```text
.
├── Dockerfile                  # CPU inference / API / UI / Airflow images
├── Dockerfile.train            # CUDA 12.8 GPU training image
├── docker-compose.yml          # inference stack
├── docker-compose.train.yml    # GPU training override
├── scripts/
│   ├── cloud_setup.sh          # GPU VM bootstrap + SSH deploy key
│   └── push_models.sh          # commit and push weights via Git LFS
├── app/streamlit_app.py
├── airflow/
│   ├── dags/brain_tumour_pipeline.py
│   ├── requirements.txt
│   └── README.md
├── src/diagnostic_des_tumeurs/
│   ├── api.py
│   ├── airflow_tasks.py
│   ├── config/
│   ├── helpers/
│   ├── inception/
│   └── yolo/
├── tests/                      # pytest: config, dedup, YOLO labels, API
├── data/
├── models/
├── docs/
└── notebooks/
```

## Testing and CI

```bash
uv run ruff check src tests
uv run pytest
docker compose config >/dev/null
```

GitHub Actions runs lint, the test suite and a Docker build on every push and
pull request. See [`.github/workflows/ci.yml`](.github/workflows/ci.yml).

The tests cover the deduplication invariants
(`tests/test_split_dedup.py`, `tests/test_yolo_dataset_dedup.py`), YOLO label
parsing, configuration defaults and the API probes. They do not load TensorFlow
models or require a GPU.

## Documentation

- [`docs/CLOUD_TRAINING.md`](docs/CLOUD_TRAINING.md) — GPU VM setup, Docker
  training, GitHub push, troubleshooting.
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — services, data flow, module
  responsibilities, Docker topology and extension points.
- [`docs/TEST_RESULTS.md`](docs/TEST_RESULTS.md) — historical test protocol,
  metrics, per-class results and confusion matrix.
- [`airflow/README.md`](airflow/README.md) — DAG operation and deployment.
- [`notebooks/README.md`](notebooks/README.md) — notebook-by-notebook walkthrough.
- [`CONTRIBUTING.md`](CONTRIBUTING.md) — setup, tests and pull-request rules.
- [`SECURITY.md`](SECURITY.md) — vulnerability reporting and prototype limits.

## Models and generated outputs

- `models/inceptionv3_transfer.keras` — frozen-backbone classifier used by the
  API. Committed before LFS was enabled; it remains in git history.
- `models/inceptionv3_finetuned.keras` — produced by the fine-tuning stage.
  Absent from the current repository.
- `models/yolo/brain_tumor_yolov8n.pt` — YOLO checkpoint, stored with Git LFS.
- `models/inception_reports/` — histories, plots, comparisons and registered
  model records (ignored by Git).
- `models/yolo/` — run outputs and evaluation tables (ignored by Git, except
  checkpoints).
- `models/airflow_artifacts.json` — Airflow artifact inventory (ignored).
- `docs/results/` — raw metric JSON files.

## Notes and limitations

- This is a research prototype, not a medical device. Do not use it for
  clinical decisions.
- The API has no authentication, TLS or upload-size limit. Put it behind a
  reverse proxy before exposing it. Never upload identifiable patient data.
- The classifier checkpoint currently deployed is the transfer-stage model
  because the fine-tuned artifact is not present. Re-evaluate after fine-tuning.
- The published test metrics predate the leakage fix and are not comparable with
  new runs. Retrain on the deduplicated splits and update
  [`docs/TEST_RESULTS.md`](docs/TEST_RESULTS.md).
- Containers run as root by default, so files created in `models/` or
  `mlflow-data/` may be owned by root. Fix with
  `sudo chown -R "$USER:$USER" models mlflow-data .airflow`.
- Git LFS is required to clone the weights. GitHub's free LFS quota is limited;
  see `docs/CLOUD_TRAINING.md` for the release-asset alternative.

## License

Proprietary — all rights reserved. See [`LICENSE`](LICENSE). The bundled or
referenced datasets remain subject to their original licences.
