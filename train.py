"""Train a skin-lesion classifier on HAM10000.

Example:
    python train.py --data-dir D:/datasets/HAM10000 --model efficientnet_b0 --epochs 15
    python train.py --data-dir D:/datasets/HAM10000 --model timm/convnextv2_tiny.fcmae_ft_in22k_in1k
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from skinlesion.config import CLASS_CODES, IMG_SIZE
from skinlesion.data import (LesionDataset, build_transforms, class_weights,
                             load_isic2019, load_metadata, split_by_lesion)
from skinlesion.evaluate import compute_metrics, predict_loader
from skinlesion.losses import FocalLoss, WeightedSoftTargetCE
from skinlesion.model import (build_fusion_model, build_model, normalization_for, save_checkpoint,
                              set_backbone_trainable)


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True, help="Folder containing HAM10000_metadata.csv and the images")
    ap.add_argument("--model", default="efficientnet_b0")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--warmup-epochs", type=int, default=2, help="Epochs with the backbone frozen")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--img-size", type=int, default=IMG_SIZE)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--patience", type=int, default=5, help="Early-stop patience on val macro-F1")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default="models")
    ap.add_argument("--extra-isic2019", help="Folder with ISIC 2019 training images + CSVs; added to the TRAIN split only")
    ap.add_argument("--exclude-csv", action="append", default=[],
                    help="Metadata CSV(s) whose image ids must never enter training (e.g. an evaluation set)")
    ap.add_argument("--weight-power", type=float, default=1.0,
                    help="Class-weight exponent: 1 = inverse frequency, 0.5 = softer, 0 = off")
    ap.add_argument("--resume", action="store_true", help="Continue from <out-dir>/last.pt if it exists")
    ap.add_argument("--loss", choices=["ce", "focal"], default="ce", help="ce: weighted CE with label smoothing 0.1")
    ap.add_argument("--focal-gamma", type=float, default=2.0)
    ap.add_argument("--mixup", type=float, default=0.0,
                    help="Probability of applying MixUp/CutMix to a batch (0 = off). Uses soft-target weighted CE.")
    ap.add_argument("--ema", action="store_true", help="Keep an exponential moving average of the weights; "
                                                       "evaluate and save the EMA weights")
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--drop-path", type=float, default=0.0, help="Stochastic depth rate (timm models), e.g. 0.1-0.2 for base-size models")
    ap.add_argument("--layer-decay", type=float, default=None,
                    help="Layer-wise LR decay for the fine-tune phase (e.g. 0.75-0.85): earlier layers learn more slowly")
    ap.add_argument("--accum", type=int, default=1, help="Gradient accumulation steps (effective batch = batch-size x accum)")
    ap.add_argument("--grad-ckpt", action="store_true", help="Gradient checkpointing: less GPU memory, ~25%% slower")
    ap.add_argument("--metadata", action="store_true", help="Also feed age, sex and body site (MetaFusion model)")
    ap.add_argument("--meta-dropout", type=float, default=0.3,
                    help="Training only: chance of hiding a sample's metadata so the model also works without it")
    return ap.parse_args()


def run_epoch(model, loader, criterion, device, optimizer=None, scaler=None, mixup_fn=None, ema=None, accum=1):
    training = optimizer is not None
    model.train(training)
    total, n = 0.0, 0
    if training:
        optimizer.zero_grad(set_to_none=True)
    with torch.set_grad_enabled(training):
        for i, batch in enumerate(loader, 1):
            if len(batch) == 3:
                x, m, y = batch
                m = m.to(device, non_blocking=True)
            else:
                (x, y), m = batch, None
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            if training and mixup_fn is not None:
                x, y = mixup_fn(x, y)          # y becomes a soft target (B, classes); metadata stays per sample
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                loss = criterion(model(x) if m is None else model(x, m), y)
            if training:
                scaler.scale(loss / accum).backward()
                if i % accum == 0 or i == len(loader):
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    if ema is not None:
                        ema.step_count = getattr(ema, "step_count", 0) + 1
                        ema.update(model, step=ema.step_count)
            total += loss.item() * len(x)
            n += len(x)
    return total / n


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    df = load_metadata(args.data_dir)
    splits = split_by_lesion(df, args.seed)
    for name, part in splits.items():
        print(f"{name:5s}: {len(part):5d} images, {part['lesion_id'].nunique():5d} lesions")
    if args.extra_isic2019:
        import pandas as pd
        exclude = set(df["image_id"])  # all of HAM10000 (ISIC 2019 re-contains it)
        for csv in args.exclude_csv:
            exclude |= set(pd.read_csv(csv)["image_id"])
        extra = load_isic2019(args.extra_isic2019, exclude)
        print(f"extra : {len(extra):5d} ISIC 2019 images added to train "
              f"({extra['dx'].value_counts().to_dict()})")
        splits["train"] = pd.concat([splits["train"], extra], ignore_index=True)
    assert not set(splits["train"]["lesion_id"]) & set(splits["test"]["lesion_id"]), "lesion leakage"
    assert not set(splits["train"]["image_id"]) & (set(splits["val"]["image_id"]) | set(splits["test"]["image_id"])), "image leakage"

    model = (build_fusion_model(args.model, pretrained=True) if args.metadata
             else build_model(args.model, pretrained=True, drop_path=args.drop_path)).to(device)
    if args.grad_ckpt and hasattr(model, "set_grad_checkpointing"):
        model.set_grad_checkpointing(True)
    mean, std = normalization_for(model.backbone if args.metadata else model, args.model)
    print(f"normalisation: mean={mean} std={std}")

    # Every worker process holds ~2 GB of committed memory on Windows (torch is imported in each).
    # Only the train loader gets many persistent workers; val/test use a couple, and the test
    # loader (used once, at the end) is not persistent. Keeping 3 x N persistent workers exhausted
    # system memory and hung a training run.
    def make_loader(name, part, meta_dropout=None):
        n = args.workers if name == "train" else min(args.workers, 2)
        drop = meta_dropout if meta_dropout is not None else (args.meta_dropout if name == "train" else 0.0)
        return DataLoader(
            LesionDataset(part, build_transforms(name == "train", args.img_size, mean, std),
                          metadata=args.metadata, meta_dropout=drop),
            batch_size=args.batch_size, shuffle=name == "train", num_workers=n,
            drop_last=name == "train" and args.mixup > 0,
            pin_memory=device.type == "cuda", persistent_workers=n > 0 and name != "test",
        )

    loaders = {name: make_loader(name, part) for name, part in splits.items()}

    weights = class_weights(splits["train"]["label"].to_numpy(), power=args.weight_power).to(device)
    mixup_fn = None
    if args.mixup > 0:
        if args.loss != "ce":
            raise SystemExit("--mixup is implemented with the cross-entropy loss only")
        from timm.data import Mixup
        mixup_fn = Mixup(mixup_alpha=0.2, cutmix_alpha=1.0, prob=args.mixup, switch_prob=0.5,
                         label_smoothing=0.1, num_classes=len(CLASS_CODES))
        criterion = WeightedSoftTargetCE(weights)
    elif args.loss == "focal":
        criterion = FocalLoss(args.focal_gamma, weights)
    else:
        criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.1)
    ema = None
    if args.ema:
        from timm.utils import ModelEmaV3
        ema = ModelEmaV3(model, decay=args.ema_decay, use_warmup=True)  # decay ramps up, so early epochs are not stale
    eval_model = ema.module if ema is not None else model   # what is validated, saved and tested
    print(f"loss={args.loss}{f' (gamma {args.focal_gamma})' if args.loss == 'focal' else ''} "
          f"mixup={args.mixup} ema={args.ema} img_size={args.img_size}")
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_f1, stale, ckpt_path = -1.0, 0, out_dir / "best.pt"
    last_path = out_dir / "last.pt"

    def start_phase(epoch):
        """Optimizer + scheduler for the frozen warm-up (epoch < warmup) or full fine-tune phase."""
        frozen = epoch < args.warmup_epochs
        set_backbone_trainable(model, args.model, not frozen)
        lr = args.lr if frozen else args.lr / 3
        if not frozen and args.layer_decay:
            from timm.optim import create_optimizer_v2
            opt = create_optimizer_v2(model, opt="adamw", lr=lr, weight_decay=1e-2, layer_decay=args.layer_decay)
        else:
            opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-2)
        n = args.warmup_epochs if frozen else args.epochs - args.warmup_epochs
        return opt, torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(n, 1))

    start_epoch = 0
    if args.resume and last_path.exists():
        state = torch.load(last_path, map_location=device, weights_only=True)
        model.load_state_dict(state["model"])
        if ema is not None and "ema" in state:
            ema.module.load_state_dict(state["ema"])
        start_epoch, best_f1, stale = state["epoch"] + 1, state["best_f1"], state["stale"]
        optimizer, scheduler = start_phase(start_epoch)
        if start_epoch != args.warmup_epochs:  # at the phase boundary the saved optimizer is for the other phase
            optimizer.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        print(f"Resumed from {last_path} at epoch {start_epoch + 1}")
    else:
        optimizer, scheduler = start_phase(0)

    for epoch in range(start_epoch, args.epochs):
        if epoch == args.warmup_epochs and epoch > start_epoch:
            optimizer, scheduler = start_phase(epoch)

        t0 = time.time()
        train_loss = run_epoch(model, loaders["train"], criterion, device, optimizer, scaler, mixup_fn, ema, args.accum)
        scheduler.step()
        probs, targets = predict_loader(eval_model, loaders["val"], device)
        val = compute_metrics(probs, targets)
        print(f"epoch {epoch + 1:2d}/{args.epochs} loss {train_loss:.4f} "
              f"val acc {val['accuracy']:.3f} bal-acc {val['balanced_accuracy']:.3f} "
              f"macro-F1 {val['macro_f1']:.3f} mel-recall {val['melanoma_recall']:.3f} "
              f"({time.time() - t0:.0f}s)")

        if val["macro_f1"] > best_f1:
            best_f1, stale = val["macro_f1"], 0
            save_checkpoint(ckpt_path, eval_model, args.model, args.img_size, {"val": val}, mean, std)
        else:
            stale += 1
        state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                 "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                 "epoch": epoch, "best_f1": best_f1, "stale": stale}
        if ema is not None:
            state["ema"] = ema.module.state_dict()
        torch.save(state, last_path)
        if stale >= args.patience:
            print("Early stopping.")
            break

    # Final, one-shot evaluation of the best checkpoint on the untouched test split.
    best = torch.load(ckpt_path, map_location=device, weights_only=True)
    eval_model.load_state_dict(best["state_dict"])
    probs, targets = predict_loader(eval_model, loaders["test"], device)
    test = compute_metrics(probs, targets)
    extra = {}
    if args.metadata:   # the app's quick analyser has no metadata: measure that case too
        p0, t0 = predict_loader(eval_model, make_loader("test", splits["test"], meta_dropout=1.0), device)
        extra["test_without_metadata"] = compute_metrics(p0, t0)
        m0 = extra["test_without_metadata"]
        print(f"TEST without metadata: acc {m0['accuracy']:.3f}  macro-F1 {m0['macro_f1']:.3f}  "
              f"melanoma-recall {m0['melanoma_recall']:.3f}")
    save_checkpoint(ckpt_path, eval_model, args.model, args.img_size,
                    {"val": best["metrics"]["val"], "test": test, **extra}, mean, std)
    (out_dir / "metrics.json").write_text(json.dumps({"classes": CLASS_CODES, "args": vars(args), "test": test, **extra},
                                                     indent=2))
    print(f"\nTEST  acc {test['accuracy']:.3f}  balanced-acc {test['balanced_accuracy']:.3f}  "
          f"macro-F1 {test['macro_f1']:.3f}  melanoma-recall {test['melanoma_recall']:.3f}")
    print(f"Saved {ckpt_path} and {out_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()
    # Persistent DataLoader workers/CUDA context can keep the process alive after training on
    # Windows (a finished run was left hanging and holding GPU memory). Exit explicitly.
    import os
    import sys
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
