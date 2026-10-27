"""Train independent video folds; preserve each dataset's annotation provenance."""

import json

import hydra
from omegaconf import OmegaConf

from .build_datasets import resolve, write_json
from .data_loader import download_data_with_dvc


def prepare(cfg, kind, fold):
    root = resolve(cfg.dataset)
    rows = json.loads((root / kind / "manifest.json").read_text())
    train = [row for row in rows if row["fold"] != fold]
    valid = [row for row in rows if row["fold"] == fold]
    assert {row["video"] for row in train}.isdisjoint({row["video"] for row in valid})
    if cfg.smoke:
        train, valid = train[: cfg.smoke_samples], valid[: cfg.smoke_samples]
    if not train or not valid:
        raise ValueError("Empty fold")
    return root, train, valid


def yolo(cfg, fold, output):
    from ultralytics import YOLO

    if not str(cfg.oof.architecture).endswith((".yaml", ".yml")):
        raise ValueError("Independent OOF training requires a fresh YOLO architecture YAML")
    root, training, validation = prepare(cfg, "yolo", fold)
    for name, rows in [("train", training), ("val", validation)]:
        (output / f"{name}.txt").write_text(
            "\n".join(str(root / row["image"]) for row in rows) + "\n"
        )
    data = dict(
        path=str(root),
        train=str(output / "train.txt"),
        val=str(output / "val.txt"),
        names={0: "price_tag"},
    )
    OmegaConf.save(OmegaConf.create(data), output / "data.yaml")
    model = YOLO(cfg.oof.architecture)

    model.train(
        data=str(output / "data.yaml"),
        epochs=cfg.smoke_epochs if cfg.smoke else cfg.oof.epochs,
        imgsz=cfg.oof.size,
        batch=cfg.oof.batch,
        workers=cfg.oof.workers,
        device=cfg.oof.device,
        lr0=cfg.oof.lr,
        optimizer=cfg.oof.get("optimizer", "auto"),
        weight_decay=cfg.oof.get("weight_decay", 0.0005),
        cache=cfg.oof.get("cache", False),
        amp=cfg.oof.get("amp", True),
        seed=cfg.seed + fold,
        project=str(output),
        name="training",
        exist_ok=False,
        patience=0,
        pretrained=False,
        val=False,
        plots=True,
    )
    # Use last, never best selected on the outer validation video.
    trained = YOLO(str(output / "training/weights/last.pt"))
    result = trained.val(
        data=str(output / "data.yaml"),
        imgsz=cfg.oof.size,
        device=cfg.oof.device,
        batch=cfg.oof.batch,
        workers=cfg.oof.workers,
        project=str(output),
        name="evaluation",
    )
    predictions = []
    for row in validation:
        result_image = trained.predict(
            str(root / row["image"]),
            imgsz=cfg.oof.size,
            device=cfg.oof.device,
            conf=cfg.oof.get("predict_conf", 0.25),
            verbose=False,
        )[0]
        predictions.append(dict(**row, detections=result_image.boxes.data.cpu().tolist()))
    write_json(output / "oof_predictions.json", predictions)
    return {key: float(value) for key, value in result.results_dict.items()}


@hydra.main(version_base=None, config_path="../configs", config_name="train_oof")
def main(cfg):
    import torch

    if cfg.cpu_threads < 1 or cfg.smoke_samples < 2 or cfg.smoke_epochs < 1:
        raise ValueError("Invalid control-run or CPU resource configuration")
    torch.set_num_threads(cfg.cpu_threads)
    download_data_with_dvc(cfg.dvc_targets, cfg.pull_dvc)
    if cfg.get("verify_dataset", False):
        if cfg.oof.kind != "yolo":
            raise ValueError("This profile validates a video-grouped YOLO dataset")
        from .yolo_folds import validate_dataset

        validate_dataset(resolve(cfg.dataset), cfg.expected_folds)
    rows = json.loads((resolve(cfg.dataset) / cfg.oof.kind / "manifest.json").read_text())
    available = sorted({row["fold"] for row in rows})
    selected = available if cfg.folds is None else list(cfg.folds)
    if len(set(selected)) != len(selected) or not set(selected).issubset(available):
        raise ValueError(f"Choose unique folds from {available}")
    output = resolve(cfg.output)
    output.mkdir(parents=True, exist_ok=False)
    OmegaConf.save(cfg, output / "config.yaml")
    history = []
    for fold in selected:
        fold_output = output / f"fold_{fold}"
        fold_output.mkdir()
        metrics = yolo(cfg, fold, fold_output)
        history.append(dict(fold=fold, metrics=metrics))
        write_json(output / "metrics.json", history)


if __name__ == "__main__":
    main()
