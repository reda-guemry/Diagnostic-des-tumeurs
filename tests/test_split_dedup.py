import hashlib
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from diagnostic_des_tumeurs.config.paths import Paths
from diagnostic_des_tumeurs.inception.functions.data import build_splits


def _write_image(path: Path, value: int, size: int = 16) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    array = np.zeros((size, size, 3), dtype=np.uint8)
    array[:, :] = (value, value // 2, 255 - value)
    Image.fromarray(array).save(path)


def _make_dataset(root: Path, copies: int = 6) -> Path:
    data_dir = root / "data" / "Data"
    for index in range(copies):
        _write_image(data_dir / "glioma" / f"g{index}.png", 10 + index)
        _write_image(data_dir / "meningioma" / f"m{index}.png", 100 + index)
    return data_dir


def _split_digests(splits: dict) -> dict[str, set[str]]:
    return {
        split: set(splits[split]["sha256"])
        for split in ("train", "val", "test")
    }


def test_duplicate_image_is_removed(tmp_path):
    data_dir = _make_dataset(tmp_path)
    shutil.copy2(data_dir / "glioma" / "g0.png", data_dir / "glioma" / "g0_copy.png")

    data = build_splits(Paths.from_root(tmp_path))

    assert data.splits["duplicates"]["total_images"] == 13
    assert data.splits["duplicates"]["unique_images"] == 12
    assert data.splits["duplicates"]["removed"] == 1

    digests = _split_digests(data.splits)
    assert not (digests["train"] & digests["val"])
    assert not (digests["train"] & digests["test"])
    assert not (digests["val"] & digests["test"])


def test_conflicting_duplicate_labels_are_dropped(tmp_path):
    data_dir = _make_dataset(tmp_path)
    shutil.copy2(
        data_dir / "glioma" / "g0.png",
        data_dir / "meningioma" / "conflict.png",
    )

    data = build_splits(Paths.from_root(tmp_path))

    conflict = hashlib.sha256(
        (data_dir / "glioma" / "g0.png").read_bytes()
    ).hexdigest()
    all_digests = {
        digest
        for split in ("train", "val", "test")
        for digest in data.splits[split]["sha256"]
    }
    assert conflict not in all_digests
    assert data.splits["duplicates"]["removed"] == 2
