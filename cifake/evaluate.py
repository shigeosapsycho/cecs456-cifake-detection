"""Evaluate both trained detectors on the clean test set and on modified copies of it.

Usage: python -m cifake.evaluate

Reads checkpoints/ and results/*_history.json, writes results/metrics.json, results/summary.md,
results/high_frequency_energy.json and the figures in results/.
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap
from scipy.ndimage import laplace
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score

from . import data
from .corruptions import CORRUPTIONS
from .models import MODELS, predict
from .train import CHECKPOINTS, RESULTS

THRESHOLD = 0.5
LABELS = {"cnn": "Custom CNN", "resnet18": "ResNet-18 (fine-tuned)"}
COLORS = {"cnn": "#257de0", "resnet18": "#f47230"}
INK, MUTED = "#191919", "#666666"
SEQUENTIAL = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#cce3fd", "#257de0", "#0e3d7e"])

plt.rcParams.update({
    "font.size": 9, "text.color": INK, "axes.titlesize": 9, "axes.titleweight": "bold",
    "axes.edgecolor": MUTED, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True,
    "lines.linewidth": 2, "lines.markersize": 6, "legend.frameon": False,
    "savefig.dpi": 200, "savefig.bbox": "tight",
})


def metrics(y, probabilities):
    """Binary metrics with FAKE as the positive class."""
    predicted = probabilities >= THRESHOLD
    (tn, fp), (fn, tp) = confusion_matrix(y, predicted).tolist()
    return {
        "accuracy": (tp + tn) / len(y),
        "f1": f1_score(y, predicted),
        "roc_auc": roc_auc_score(y, probabilities),
        "fake_recall": tp / (tp + fn),
        "real_recall": tn / (tn + fp),
        "confusion": [[tn, fp], [fn, tp]],
    }


def high_frequency_energy(images, y):
    """Mean absolute Laplacian of the grayscale image, averaged per class. Measures how much
    fine pixel-level detail each class carries, which is what blur removes and noise adds."""
    energy = np.abs(laplace(images.astype(np.float32).mean(-1), mode="nearest", axes=(1, 2))).mean((1, 2))
    return {name: float(energy[y == label].mean()) for label, name in enumerate(data.CLASSES)}


def plot_learning_curves(histories):
    figure, axes = plt.subplots(2, len(histories), figsize=(7, 4.2), sharex="col", squeeze=False)
    for column, (name, summary) in enumerate(histories.items()):
        history = summary["history"]
        epochs = range(1, len(history["val_acc"]) + 1)
        for row, (key, label) in enumerate((("loss", "Loss (BCE)"), ("acc", "Accuracy"))):
            axis = axes[row, column]
            axis.plot(epochs, history[f"train_{key}"], color=COLORS[name], linestyle="--", linewidth=1.5,
                      label="train (augmented)")
            axis.plot(epochs, history[f"val_{key}"], color=COLORS[name], label="validation")
            axis.set_ylabel(label)
        axes[0, column].set_title(LABELS[name])
        axes[0, column].legend()
        axes[1, column].set_xlabel("Epoch")
    figure.savefig(RESULTS / "learning_curves.png")
    plt.close(figure)


def plot_confusion(results):
    figure, axes = plt.subplots(1, len(results), figsize=(6, 2.8), squeeze=False, sharey=True)
    axes[0, 0].set_ylabel("Actual")
    for axis, (name, result) in zip(axes[0], results.items()):
        matrix = np.array(result["clean"]["confusion"])
        share = matrix / matrix.sum(axis=1, keepdims=True)
        axis.imshow(share, cmap=SEQUENTIAL, vmin=0, vmax=1)
        for (row, column), count in np.ndenumerate(matrix):
            axis.text(column, row, f"{count:,}\n{share[row, column]:.1%}", ha="center", va="center",
                      color="#ffffff" if share[row, column] > 0.5 else INK)
        axis.set_xticks([0, 1], data.CLASSES)
        axis.set_yticks([0, 1], data.CLASSES)
        axis.set_xlabel("Predicted")
        axis.set_title(LABELS[name])
        axis.grid(False)
    figure.savefig(RESULTS / "confusion_matrices.png")
    plt.close(figure)


def plot_robustness(results):
    figure, axes = plt.subplots(1, len(CORRUPTIONS), figsize=(7, 2.4), sharey=True)
    for axis, (corruption, (_, axis_label, levels)) in zip(axes, CORRUPTIONS.items()):
        ticks = ["clean", *map(str, levels)]
        for name, result in results.items():
            values = [result["clean"]["accuracy"]] + [result[corruption][str(level)]["accuracy"] for level in levels]
            axis.plot(ticks, values, marker="o", color=COLORS[name], label=LABELS[name])
        axis.set_xlabel(axis_label)
    axes[0].set_ylabel("Accuracy")
    axes[0].legend(loc="lower left")
    figure.savefig(RESULTS / "robustness.png")
    plt.close(figure)


def plot_examples(name, images, y, probabilities, per_row=6):
    """Correct predictions are a random sample; errors are the most confident ones."""
    predicted = probabilities >= THRESHOLD
    rng = np.random.default_rng(0)
    groups = (
        ("Correct: REAL", (y == 0) & ~predicted, None),
        ("Correct: FAKE", (y == 1) & predicted, None),
        ("Error: REAL called FAKE", (y == 0) & predicted, -1),
        ("Error: FAKE called REAL", (y == 1) & ~predicted, 1),
    )
    figure, axes = plt.subplots(len(groups), per_row, figsize=(7, 4.6))
    for row, (title, mask, confidence_order) in enumerate(groups):
        candidates = np.flatnonzero(mask)
        if confidence_order is None:
            chosen = rng.choice(candidates, min(per_row, len(candidates)), replace=False)
        else:
            chosen = candidates[np.argsort(confidence_order * probabilities[candidates])][:per_row]
        for column, axis in enumerate(axes[row]):
            axis.axis("off")
            if column < len(chosen):
                axis.imshow(images[chosen[column]], interpolation="nearest")
                axis.set_title(f"P(fake) = {probabilities[chosen[column]]:.2f}", fontsize=7,
                               fontweight="normal", color=MUTED)
        axes[row, 0].text(0, 1.36, title, transform=axes[row, 0].transAxes, fontweight="bold")
    figure.subplots_adjust(hspace=0.62, wspace=0.08)
    figure.savefig(RESULTS / f"examples_{name}.png")
    plt.close(figure)


def summary_table(results):
    lines = [
        "| Test images | " + " | ".join(f"{LABELS[n]}: acc / F1 / AUC" for n in results) + " |",
        "|---|" + "---|" * len(results),
    ]
    conditions = [("clean", None)] + [(c, str(level)) for c, (_, _, levels) in CORRUPTIONS.items() for level in levels]
    for corruption, level in conditions:
        cells = []
        for result in results.values():
            m = result[corruption] if level is None else result[corruption][level]
            cells.append(f"{m['accuracy']:.4f} / {m['f1']:.4f} / {m['roc_auc']:.4f}")
        lines.append(f"| {corruption if level is None else f'{corruption} {level}'} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits = data.load()
    x_test, y_test = splits["x_test"], splits["y_test"]

    models = {}
    for name, build in MODELS.items():
        model = build().to(device)
        model.load_state_dict(torch.load(CHECKPOINTS / f"{name}.pt", map_location=device))
        models[name] = model

    clean = {name: predict(model, x_test) for name, model in models.items()}
    results = {name: {"clean": metrics(y_test, p)} for name, p in clean.items()}
    for corruption, (function, _, levels) in CORRUPTIONS.items():
        for level in levels:
            modified = function(x_test, level)  # both models see the same modified images
            for name, model in models.items():
                results[name].setdefault(corruption, {})[str(level)] = metrics(y_test, predict(model, modified))

    energy = {"clean": high_frequency_energy(x_test, y_test)}
    energy.update({f"blur {s}": high_frequency_energy(CORRUPTIONS["blur"][0](x_test, s), y_test) for s in (0.5, 1.0)})
    (RESULTS / "high_frequency_energy.json").write_text(json.dumps(energy, indent=2))

    (RESULTS / "metrics.json").write_text(json.dumps(results, indent=2))
    table = summary_table(results)
    (RESULTS / "summary.md").write_text(table)
    print(table)

    histories = {name: json.loads((RESULTS / f"{name}_history.json").read_text()) for name in models}
    plot_learning_curves(histories)
    plot_confusion(results)
    plot_robustness(results)
    for name, probabilities in clean.items():
        plot_examples(name, x_test, y_test, probabilities)


if __name__ == "__main__":
    main()
