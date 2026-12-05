# Train on a cloud GPU and push the weights

This guide takes a fresh Ubuntu GPU VM from "nothing installed" to "both models
trained in Docker and pushed to GitHub". It assumes the repository is private or
proprietary and that the VM has no personal SSH key yet.

## 1. Create the VM

Any provider works (Lambda, RunPod, Vast.ai, EC2 G5/G6, Azure NC, ...). A single
24 GB GPU (L4, A10G, RTX 4090) is enough. Budget roughly:

| Resource | Minimum | Comfortable |
| --- | --- | --- |
| GPU | 16 GB VRAM | 24 GB VRAM |
| RAM | 16 GB | 32 GB |
| Disk | 30 GB free | 60 GB free |
| Time | 1–2 h | 1–2 h |

Use Ubuntu 22.04 or 24.04 with a recent NVIDIA driver (>= 570 recommended for
CUDA 12.8). Do **not** expose MLflow, the API or the UI to the public internet.

## 2. Clone the repository

The repository is private, so the VM needs read access before anything else.
The simplest path is an SSH deploy key:

```bash
ssh-keygen -t ed25519 -C "btd-cloud-$(hostname)" -f ~/.ssh/id_ed25519 -N ""
cat ~/.ssh/id_ed25519.pub
```

Open <https://github.com/reda-guemry/Diagnostic-des-tumeurs-/settings/keys>, add
the public key as a **Deploy key** and tick **Allow write access**. Then:

```bash
git clone git@github.com:reda-guemry/Diagnostic-des-tumeurs-.git
cd Diagnostic-des-tumeurs-
```

If deploy keys are disabled by the organisation, use a fine-grained personal
access token (PAT) with *Contents: Read and write* instead:

```bash
git clone https://github.com/reda-guemry/Diagnostic-des-tumeurs-.git
cd Diagnostic-des-tumeurs-
git remote set-url origin "https://<TOKEN>@github.com/reda-guemry/Diagnostic-des-tumeurs-.git"
```

Never put the token in a tracked file or in shell history on a shared machine.

## 3. Install Docker, the NVIDIA runtime and git-lfs

```bash
bash scripts/cloud_setup.sh
```

The script installs Docker, `nvidia-container-toolkit`, `git`, `git-lfs`, adds
your user to the `docker` group, creates an SSH key, points `origin` at GitHub
over SSH and prints the deploy key to add. Re-login once so the `docker` group
applies, or prefix Docker commands with `sudo`.

Verify GPU access:

```bash
sudo docker run --rm --gpus all nvidia/cuda:12.8.1-base-ubuntu24.04 nvidia-smi
```

If this fails, fix the driver or the container runtime before training. The most
common causes are a missing NVIDIA driver, a stale Docker service after
installing the toolkit, or a user who has not re-logged in after `usermod`.

## 4. Build the training image

```bash
sudo docker compose --profile train -f docker-compose.yml -f docker-compose.train.yml build
```

This builds the runtime image used by MLflow and the CUDA training image. The
training image is large (TensorFlow + PyTorch + CUDA), roughly 15 GB. The first
build takes 15–30 minutes; later builds reuse the dependency layer.

## 5. Train

The `train` service starts MLflow automatically and mounts the host `./data` and
`./models` directories, so artifacts appear outside the container.

```bash
# Classification (frozen backbone + fine-tuning)
sudo docker compose -f docker-compose.yml -f docker-compose.train.yml \
  run --rm train btd-inception --epochs 30 --fine-tune-epochs 20

# Detection
sudo docker compose -f docker-compose.yml -f docker-compose.train.yml \
  run --rm train btd-yolo --epochs 30 --imgsz 640 --batch 32
```

Both commands run the full pipeline: data preparation, training, evaluation,
MLflow logging and model registration. The classification pipeline selects its
best run on validation accuracy; the test split is only used for the final
report. The YOLO pipeline selects on validation `mAP50-95`.

To watch MLflow, start it on the VM and tunnel it rather than opening a public
port:

```bash
sudo docker compose -f docker-compose.yml -f docker-compose.train.yml up -d mlflow
# from your laptop:
ssh -L 5000:127.0.0.1:5000 <user>@<vm-ip>
# then open http://127.0.0.1:5000
```

## 6. Where the artifacts are

Written to the host through the bind mount:

| Path | Content |
| --- | --- |
| `models/inceptionv3_transfer.keras` | frozen-backbone checkpoint |
| `models/inceptionv3_finetuned.keras` | fine-tuned checkpoint |
| `models/yolo/brain_tumor_yolov8n.pt` | selected YOLO checkpoint |
| `models/inception_reports/` | histories, plots, comparison, registered model record |
| `models/yolo/` | run outputs, evaluation tables/plots, registered model record |
| `mlflow-data/` | MLflow SQLite store and artifacts (Docker) |
| `data/processed/` | regenerated manifests and splits |
| `docs/results/` | raw metric JSON files when evaluation writes them |

Small generated reports are ignored by Git. Checkpoints are tracked through Git
LFS.

## 7. Validate the regenerated data

The training entry points rebuild the splits. Run the validation task once more
before pushing:

```bash
sudo docker compose -f docker-compose.yml -f docker-compose.train.yml \
  run --rm train python -c \
  "from diagnostic_des_tumeurs.airflow_tasks import validate_datasets; print(validate_datasets())"
```

It fails if any SHA-256 appears in more than one split, if a YOLO image/label is
unpaired, if an annotation is invalid, or if the manifest and dataset counts
disagree.

## 8. Push the weights to GitHub

On the VM host (not inside the container):

```bash
bash scripts/push_models.sh "Add cloud-trained weights"
```

The script:

1. Enables Git LFS locally.
2. Refuses a checkpoint over GitHub's 100 MB hard limit that is not in LFS.
3. Stages `.gitattributes` and `models/`.
4. Commits, rebases on the remote branch and pushes.
5. Prints `git lfs ls-files` so you can confirm the weights are LFS objects.

Check the result on GitHub: the file should show a `Stored with Git LFS` label.
If the clone on another machine shows a small text pointer instead of a model,
run `git lfs install && git lfs pull`.

GitHub's free LFS quota is about 1 GB of storage and 1 GB/month of bandwidth.
One Keras checkpoint is ~90 MB and one YOLO checkpoint ~6 MB, so a few training
rounds fit. If you exceed the quota, delete old LFS versions in the repository
settings or publish weights as GitHub Release assets instead.

## 9. Stop the VM

Delete the VM once the weights are pushed. Data that was not pushed is lost.
Before deleting, confirm:

```bash
git status
git log --oneline -3
git lfs ls-files | head
```

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| `could not select device driver "" with capabilities: [[gpu]]` | Install `nvidia-container-toolkit`, run `nvidia-ctk runtime configure --runtime=docker`, restart Docker, re-login. |
| TensorFlow sees no GPU | Check `nvidia-smi` inside the container; the image installs `tensorflow[and-cuda]`; use driver >= 570 and CUDA 12.8. |
| CUDA out of memory | Lower `--batch` (YOLO) or `--batch-size` (classification), or use a smaller image size. |
| Disk full during build | `sudo docker system prune -af` and rebuild. |
| `Permission denied (publickey)` on push | Add the printed key as a deploy key **with write access**; test with `ssh -T git@github.com`. |
| `git-lfs: command not found` | Re-run `scripts/cloud_setup.sh` or install `git-lfs` from apt. |
| A clone contains pointer files | `git lfs install && git lfs pull`. |
| MLflow artifacts point at `/app/...` | Use the Compose MLflow service, not a local SQLite URI. The client now lets the server choose the artifact root over HTTP. |

## Security notes

- Never expose MLflow, the API or the UI without authentication and TLS.
- Do not upload patient data. Use public or synthetic images.
- Rotate the deploy key or PAT after the VM is deleted.
- Do not force-push rewritten history; the repository is shared.
