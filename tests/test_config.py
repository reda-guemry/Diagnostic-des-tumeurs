from diagnostic_des_tumeurs.config.hyperparameters import (
    YOLO_CLASS_NAMES,
    InceptionConfig,
)
from diagnostic_des_tumeurs.config.paths import Paths


def test_paths_are_derived_from_root(tmp_path):
    paths = Paths.from_root(tmp_path)

    assert paths.root == tmp_path.resolve()
    assert paths.splits_path == paths.root / "data/processed/splits.json"
    assert paths.yolo_saved_model.name == "brain_tumor_yolov8n.pt"
    assert paths.inception_transfer.name == "inceptionv3_transfer.keras"


def test_inception_defaults_are_stable():
    config = InceptionConfig()

    assert config.image_size == 224
    assert config.seed == 42
    assert config.epochs > 0
    assert config.fine_tune_epochs > 0


def test_yolo_class_order_is_fixed():
    assert YOLO_CLASS_NAMES == ["Glioma", "Meningioma", "No Tumor", "Pituitary"]
