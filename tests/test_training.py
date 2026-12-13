import json

import cv2
import numpy as np
import pytest

from volleyanalytics.provenance import require_model_permission
from volleyanalytics.training import (
    remove_cross_split_duplicates,
    resolve_dataset,
    train_detector,
)
from volleyanalytics.video import file_sha256


def _dataset(root, names="['volleyball']", images=6):
    for split in ("train", "valid"):
        (root / split / "images").mkdir(parents=True)
        (root / split / "labels").mkdir(parents=True)
        for i in range(images):
            image = np.full((64, 64, 3), 40, np.uint8)
            cv2.circle(image, (20 + 4 * i, 30), 5, (0, 220, 255), -1)
            cv2.imwrite(str(root / split / "images" / f"{i}.jpg"), image)
            (root / split / "labels" / f"{i}.txt").write_text(
                f"0 {(20 + 4 * i) / 64:.4f} {30 / 64:.4f} 0.16 0.16\n"
            )
    (root / "data.yaml").write_text(
        f"names: {names}\nroboflow:\n  license: CC BY 4.0\n  url: https://example/1\n  version: 1\n"
    )


def test_dataset_classes_must_mean_the_task(tmp_path):
    _dataset(tmp_path / "ball")
    path, info = resolve_dataset(tmp_path / "ball", "ball", tmp_path)
    assert info["license"] == "CC BY 4.0" and info["roboflow_version"] == 1
    assert "valid/images" in path.read_text()
    _dataset(tmp_path / "mixed", names="['volleyball', 'player']")
    with pytest.raises(ValueError, match="do not belong to 'ball'"):
        resolve_dataset(tmp_path / "mixed", "ball", tmp_path)


def test_action_classes_are_checked_by_name(tmp_path):
    _dataset(tmp_path / "actions", names="['block', 'defense', 'serve', 'set', 'spike']")
    _, info = resolve_dataset(tmp_path / "actions", "actions", tmp_path)
    assert list(info["classes"].values()) == ["block", "defense", "serve", "set", "spike"]
    _dataset(tmp_path / "odd", names="['spike', 'celebration']")
    with pytest.raises(ValueError, match="celebration"):
        resolve_dataset(tmp_path / "odd", "actions", tmp_path)


def test_duplicates_are_removed_from_later_splits_only(tmp_path):
    source = tmp_path / "source"
    _dataset(source)
    (source / "test" / "images").mkdir(parents=True)
    (source / "test" / "labels").mkdir(parents=True)
    # valid/0-2.jpg equal train/0-2.jpg; valid/3-5.jpg differ; test copies valid/1.jpg and
    # valid/4.jpg and has one new image.
    for i in range(3, 6):
        cv2.imwrite(
            str(source / "valid" / "images" / f"{i}.jpg"), np.full((64, 64, 3), 9 * i, np.uint8)
        )
    copies = (("a", "valid/images/1.jpg"), ("c", "valid/images/4.jpg"), ("b", None))
    for name, src in copies:
        split = "test"
        target = source / split / "images" / f"{name}.jpg"
        if src:
            target.write_bytes((source / src).read_bytes())
        else:
            cv2.imwrite(str(target), np.zeros((64, 64, 3), np.uint8))
        (source / split / "labels" / f"{name}.txt").write_text("0 0.5 0.5 0.1 0.1\n")
    summary = remove_cross_split_duplicates(source, tmp_path / "clean")
    assert summary["kept"] == {"train": 6, "valid": 3, "test": 1}
    assert summary["removed"] == {"train": 0, "valid": 3, "test": 2}
    clean = tmp_path / "clean"
    assert sorted(p.name for p in (clean / "test" / "labels").iterdir()) == ["b.txt"]
    assert (clean / "data.yaml").is_file()
    _, info = resolve_dataset(clean, "ball", tmp_path)
    assert info["duplicates_removed"] == {"train": 0, "valid": 3, "test": 2}
    with pytest.raises(ValueError, match="new folder"):
        remove_cross_split_duplicates(source, clean)


def test_training_writes_a_usable_manifest(tmp_path):
    ultralytics = pytest.importorskip("ultralytics")
    _dataset(tmp_path / "ball")
    base = ultralytics.YOLO("yolo26n.yaml")  # random weights; nothing is downloaded
    base.save(str(tmp_path / "base.pt"))
    base_manifest = tmp_path / "base.json"
    base_manifest.write_text(
        json.dumps(
            {
                "model_id": "random base",
                "task": "players",
                "source_url": "fixture",
                "code_license_url": "fixture",
                "weights_license_url": "fixture",
                "reviewed_by": "test",
                "checkpoint": "base.pt",
                "sha256": file_sha256(tmp_path / "base.pt"),
                "usage_decision": "permitted",
                "inference_permitted": True,
                "class_map": {base.names[0]: "player"},
            }
        )
    )
    output = tmp_path / "ball-model"
    manifest = train_detector(
        dataset=tmp_path / "ball",
        task="ball",
        base_manifest=base_manifest,
        output=output,
        model_id="test ball model",
        image_size=64,
        epochs=1,
        batch=2,
        workers=0,
        device="cpu",
        dataset_source_sha256="abc",
        optimizer="AdamW",
        lr0=0.0002,
        freeze=2,
    )
    record, checkpoint = require_model_permission(output / "model.json", "ball")
    assert record["volleyball_specific"] is True and record["class_map"] == {
        "volleyball": "volleyball"
    }
    assert checkpoint == (output / "best.pt").resolve()
    assert manifest["training"]["base_model_id"] == "random base"
    assert manifest["training"]["dataset_source_sha256"] == "abc"
    assert manifest["training"]["epochs_run"] == 1
    settings = manifest["training"]["settings"]
    assert (settings["optimizer"], settings["lr0"], settings["freeze"]) == ("AdamW", 0.0002, 2)
    with pytest.raises(ValueError, match="named optimizer"):
        train_detector(
            dataset=tmp_path / "ball",
            task="ball",
            base_manifest=base_manifest,
            output=tmp_path / "other",
            model_id="auto picks its own rate",
            lr0=0.0002,
        )
    with pytest.raises(ValueError, match="never overwritten"):
        train_detector(
            dataset=tmp_path / "ball",
            task="ball",
            base_manifest=base_manifest,
            output=output,
            model_id="again",
        )
