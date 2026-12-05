import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from diagnostic_des_tumeurs.config.paths import Paths
from diagnostic_des_tumeurs.yolo.functions.dataset import prepare_dataset

CLASSES = ["Glioma", "Meningioma", "No Tumor", "Pituitary"]
CLASS_TO_ID = {name: index for index, name in enumerate(CLASSES)}


def _record(
    root: Path,
    split: str,
    folder: str,
    stem: str,
    label_class: int,
    pixel: int,
) -> dict:
    image = f"data/archive/{split}/{folder}/images/{stem}.png"
    label = f"data/archive/{split}/{folder}/labels/{stem}.txt"
    image_path = root / image
    image_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full((32, 32, 3), pixel, dtype=np.uint8)).save(image_path)
    label_path = root / label
    label_path.parent.mkdir(parents=True, exist_ok=True)
    label_path.write_text(
        f"{label_class} 0.5 0.5 0.2 0.2\n", encoding="utf-8"
    )
    return {
        "image": image,
        "label": label,
        "split": split,
        "folder": folder,
        "folder_class": CLASS_TO_ID[folder],
        "stem": stem,
        "sha256": hashlib.sha256(image_path.read_bytes()).hexdigest(),
        "label_classes": [label_class],
        "valid": True,
    }


def test_duplicates_are_removed_across_splits(tmp_path):
    paths = Paths.from_root(tmp_path)
    paths.ensure_output_dirs()
    records = {
        "Train": [
            _record(tmp_path, "Train", "Glioma", "t1", 0, 10),
            _record(tmp_path, "Train", "Glioma", "t2", 0, 20),
            _record(tmp_path, "Train", "Meningioma", "t3", 1, 30),
            _record(tmp_path, "Train", "Meningioma", "t4", 1, 40),
        ],
        "Val": [
            _record(tmp_path, "Val", "Glioma", "v1", 0, 50),
            _record(tmp_path, "Val", "Glioma", "v2", 0, 10),
            _record(tmp_path, "Val", "Meningioma", "v3", 1, 60),
            _record(tmp_path, "Val", "Meningioma", "v4", 1, 30),
            _record(tmp_path, "Val", "Glioma", "v5", 0, 70),
            _record(tmp_path, "Val", "Meningioma", "v6", 1, 80),
        ],
    }
    manifest = {
        "classes": CLASSES,
        "class_to_id": CLASS_TO_ID,
        "id_to_class": {str(value): key for key, value in CLASS_TO_ID.items()},
        "splits": records,
    }
    paths.yolo_manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    report = prepare_dataset(paths)

    assert report.summary()["duplicates_removed"] == 2
    assert report.summary()["images_per_split"] == {
        "train": 4,
        "valid": 2,
        "test": 2,
    }
    digests = json.loads(
        (paths.yolo_dataset_dir / "split_digests.json").read_text(encoding="utf-8")
    )["sha256"]
    assert not (set(digests["train"]) & set(digests["valid"]))
    assert not (set(digests["train"]) & set(digests["test"]))
    assert not (set(digests["valid"]) & set(digests["test"]))
