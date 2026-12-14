"""Train one detector and keep the weights with the best validation accuracy.

Usage: python -m cifake.train --model cnn
       python -m cifake.train --model resnet18
"""
import argparse
import json
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from . import data
from .models import MODELS, to_input

# The from-scratch CNN needs more epochs and tolerates a larger step than pretrained weights do.
DEFAULTS = {
    "cnn": dict(epochs=30, lr=2e-3, weight_decay=5e-4),
    "resnet18": dict(epochs=8, lr=3e-4, weight_decay=1e-4),
}
BATCH_SIZE = 128
CHECKPOINTS = Path("checkpoints")
RESULTS = Path("results")


def augment(x):
    """Per-image random horizontal flip and random shift of up to 4 pixels (reflect padding)."""
    n, device = len(x), x.device
    flip = torch.rand(n, device=device) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(3), x)
    padded = F.pad(x, (4, 4, 4, 4), mode="reflect")
    offset_y, offset_x = torch.randint(0, 9, (2, n), device=device)
    span = torch.arange(32, device=device)
    rows = (offset_y[:, None] + span)[:, None, :, None]
    cols = (offset_x[:, None] + span)[:, None, None, :]
    batch = torch.arange(n, device=device)[:, None, None, None]
    channel = torch.arange(3, device=device)[None, :, None, None]
    return padded[batch, channel, rows, cols]


def run_epoch(model, x, y, optimizer=None, scheduler=None, scaler=None):
    """One pass over (x, y). Trains when an optimizer is given. Returns (mean loss, accuracy)."""
    training = optimizer is not None
    model.train(training)
    device = x.device
    order = torch.randperm(len(x), device=device) if training else torch.arange(len(x), device=device)
    loss_sum, correct = 0.0, 0
    for start in range(0, len(x), BATCH_SIZE):
        index = order[start:start + BATCH_SIZE]
        inputs, targets = to_input(x[index]), y[index]
        if training:
            inputs = augment(inputs)
        with torch.set_grad_enabled(training), torch.autocast(device.type, enabled=device.type == "cuda"):
            logits = model(inputs).float()
            loss = F.binary_cross_entropy_with_logits(logits, targets)
        if training:
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
        loss_sum += loss.item() * len(index)
        correct += ((logits > 0) == (targets > 0.5)).sum().item()
    return loss_sum / len(x), correct / len(x)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--lr", type=float, help="peak learning rate of the one-cycle schedule")
    parser.add_argument("--weight-decay", type=float)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    settings = {key: getattr(args, key) or default for key, default in DEFAULTS[args.model].items()}

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits = data.load()
    x_train, x_val = (torch.from_numpy(splits[k]).to(device) for k in ("x_train", "x_val"))
    y_train, y_val = (torch.from_numpy(splits[k]).float().to(device) for k in ("y_train", "y_val"))

    model = MODELS[args.model]().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"])
    steps_per_epoch = -(-len(x_train) // BATCH_SIZE)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=settings["lr"], epochs=settings["epochs"], steps_per_epoch=steps_per_epoch
    )
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")

    CHECKPOINTS.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_acc, start = 0.0, time.perf_counter()
    for epoch in range(1, settings["epochs"] + 1):
        train_loss, train_acc = run_epoch(model, x_train, y_train, optimizer, scheduler, scaler)
        val_loss, val_acc = run_epoch(model, x_val, y_val)
        for key, value in zip(history, (train_loss, train_acc, val_loss, val_acc)):
            history[key].append(value)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), CHECKPOINTS / f"{args.model}.pt")
        print(f"epoch {epoch:2d}  train loss {train_loss:.4f} acc {train_acc:.4f}  "
              f"val loss {val_loss:.4f} acc {val_acc:.4f}", flush=True)

    summary = {
        "model": args.model,
        "settings": {**settings, "batch_size": BATCH_SIZE, "seed": args.seed},
        "parameters": sum(p.numel() for p in model.parameters()),
        "train_seconds": round(time.perf_counter() - start, 1),
        "best_epoch": history["val_acc"].index(best_val_acc) + 1,
        "best_val_acc": best_val_acc,
        "history": history,
    }
    (RESULTS / f"{args.model}_history.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
