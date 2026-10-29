"""Train independent video folds; preserve each dataset's annotation provenance."""

import json

import hydra
from omegaconf import OmegaConf

from .build_datasets import resolve, write_json
from .constants import IMAGENET_MEAN, IMAGENET_STD, METRIC_EPSILON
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


def efficient(cfg, fold, output):
    import lightning as lightning
    import timm
    import torch
    from PIL import Image
    from torch.utils.data import DataLoader, Dataset
    from torchvision import transforms

    root, training, validation = prepare(cfg, "efficient", fold)
    transform = transforms.Compose(
        [
            transforms.Resize((cfg.oof.size, cfg.oof.size)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )

    class Crops(Dataset):
        def __init__(self, rows):
            self.rows = rows

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, index):
            row = self.rows[index]
            with Image.open(root / row["image"]) as image:
                pixels = transform(image.convert("RGB"))
            return pixels, torch.tensor(float(row["label"]))

    class Classifier(lightning.LightningModule):
        def __init__(self):
            super().__init__()
            self.model = timm.create_model(
                cfg.oof.architecture, pretrained=cfg.oof.pretrained, num_classes=1
            )

        def forward(self, pixels):
            return self.model(pixels).flatten()

        def training_step(self, batch, batch_index):
            pixels, labels = batch
            loss = torch.nn.functional.binary_cross_entropy_with_logits(self(pixels), labels)
            self.log("train_loss", loss, on_step=False, on_epoch=True, batch_size=len(labels))
            return loss

        def configure_optimizers(self):
            return torch.optim.AdamW(
                self.parameters(), lr=cfg.oof.lr, weight_decay=cfg.oof.weight_decay
            )

    lightning.seed_everything(cfg.seed + fold, workers=True)
    model = Classifier()
    loader = DataLoader(
        Crops(training), batch_size=cfg.oof.batch, shuffle=True, num_workers=cfg.oof.workers
    )
    trainer = lightning.Trainer(
        max_epochs=cfg.smoke_epochs if cfg.smoke else cfg.oof.epochs,
        accelerator=cfg.oof.accelerator,
        devices=1,
        logger=lightning.pytorch.loggers.CSVLogger(str(output), name="history"),
        enable_checkpointing=False,
        deterministic=True,
        default_root_dir=str(output),
        enable_progress_bar=False,
    )
    # Held-out video is evaluated only after fixed-epoch training: no checkpoint selection.
    trainer.fit(model, loader)
    model.cpu().eval()
    torch.save(
        dict(
            state_dict=model.model.state_dict(),
            architecture=cfg.oof.architecture,
            size=cfg.oof.size,
            color="RGB",
            positive_class=1,
        ),
        output / "model.pt",
    )
    probabilities, targets = [], []
    with torch.inference_mode():
        for pixels, labels in DataLoader(Crops(validation), batch_size=cfg.oof.batch):
            probabilities.extend(torch.sigmoid(model(pixels)).tolist())
            targets.extend(labels.tolist())
    scores = torch.tensor(probabilities)
    truth = torch.tensor(targets).bool()
    predicted = scores >= cfg.oof.threshold
    true_positive = int((predicted & truth).sum())
    false_positive = int((predicted & ~truth).sum())
    false_negative = int((~predicted & truth).sum())
    precision = true_positive / max(1, true_positive + false_positive)
    recall = true_positive / max(1, true_positive + false_negative)
    metrics = dict(
        precision=precision,
        recall=recall,
        f1=2 * precision * recall / max(METRIC_EPSILON, precision + recall),
        accuracy=float((predicted == truth).float().mean()),
        val_loss=float(torch.nn.functional.binary_cross_entropy(scores, torch.tensor(targets))),
    )
    predictions = [
        dict(**row, probability=probability) for row, probability in zip(validation, probabilities)
    ]
    write_json(output / "oof_predictions.json", predictions)
    return metrics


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
        metrics = (efficient if cfg.oof.kind == "efficient" else yolo)(cfg, fold, fold_output)
        history.append(dict(fold=fold, metrics=metrics))
        write_json(output / "metrics.json", history)


if __name__ == "__main__":
    main()
